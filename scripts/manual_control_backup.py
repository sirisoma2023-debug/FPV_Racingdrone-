#!/usr/bin/env python3
"""
Autonomous figure-eight FPV racer for ROS 2 Humble + Gazebo Sim 8.

Mission:
  1. Calibrate the IMU while the drone is stationary.
  2. Take off to TAKEOFF_HEIGHT above the measured starting height.
  3. Track one figure-eight lap using odometry + IMU.
  4. Return to the starting position and stabilize.
  5. Descend and disarm.
"""

import argparse
import math
import select
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry
from actuator_msgs.msg import Actuators


# --------------------------- ROS topics -------------------------------------
IMU_TOPIC = "/fpv_racer/imu"
ODOM_TOPIC = "/model/fpv_racer/odometry"
MOTOR_TOPIC = "/fpv_racer/gazebo/command/motor_speed"

# --------------------------- Mission settings -------------------------------
TAKEOFF_HEIGHT = 1.20
LANDING_HEIGHT = 0.05
CLIMB_RATE = 0.25
DESCENT_RATE = 0.12

# Figure-eight trajectory
FIGURE8_A = 4.0
FIGURE8_B = 2.5
FIGURE8_OMEGA = 0.15
FIGURE8_LAPS = 1
TRACK_ALTITUDE = 1.20

# Position controller
POS_KP_XY = 1.5
VEL_KD_XY = 2.0
MAX_HORIZONTAL_ACCEL = 2.0
MAX_TILT = 0.30

# Adaptive trajectory speed and return conditions
MIN_PHASE_SCALE = 0.15
PHASE_ERROR_GAIN = 0.45
RETURN_POSITION_TOLERANCE = 0.40
RETURN_SPEED_TOLERANCE = 0.35
RETURN_STABLE_TIME = 1.5

# Softer, better-damped return controller
RETURN_POS_KP = 0.8
RETURN_VEL_KD = 3.0
RETURN_MAX_ACCEL = 1.0
RETURN_MAX_TILT = 0.20

# Motor/control estimates
HOVER_SPEED = 448.0
MAX_SPEED = 1000.0
MOTOR_SLEW = 500.0

ANGLE_KP = 3.0
RATE_ROLL_KP, RATE_ROLL_KD = 35.0, 0.5
RATE_PITCH_KP, RATE_PITCH_KD = 35.0, 0.5
RATE_YAW_KP = 20.0
ALT_KP, ALT_KI, ALT_KD = 90.0, 15.0, 35.0

IMU_CALIBRATION_SAMPLES = 500
GATE_CROSSING_TOLERANCE = 0.85


def clamp(value, low, high):
    return max(low, min(high, value))


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quaternion_to_euler(x, y, z, w):
    roll = math.atan2(
        2.0 * (w*x + y*z),
        1.0 - 2.0 * (x*x + y*y)
    )

    sinp = 2.0 * (w*y - z*x)

    pitch = (
        math.copysign(math.pi/2, sinp)
        if abs(sinp) >= 1
        else math.asin(sinp)
    )

    yaw = math.atan2(
        2.0 * (w*z + x*y),
        1.0 - 2.0 * (y*y + z*z)
    )

    return roll, pitch, yaw


class PID:
    def __init__(
        self,
        kp,
        ki=0.0,
        kd=0.0,
        integral_limit=1.0,
        output_limit=1.0
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.output_limit = output_limit
        self.integral = 0.0
        self.previous_error = None

    def reset(self):
        self.integral = 0.0
        self.previous_error = None

    def update(self, error, dt):
        dt = clamp(dt, 0.001, 0.02)

        self.integral = clamp(
            self.integral + error * dt,
            -self.integral_limit,
            self.integral_limit
        )

        derivative = (
            0.0 if self.previous_error is None
            else (error - self.previous_error) / dt
        )

        self.previous_error = error

        return clamp(
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative,
            -self.output_limit,
            self.output_limit
        )


class AutonomousFigureEight(Node):

    def __init__(self, run_mission):
        super().__init__("autonomous_figure_eight")

        self.run_mission = run_mission

        self.motor_pub = self.create_publisher(
            Actuators, MOTOR_TOPIC, 10
        )

        self.imu_sub = self.create_subscription(
            Imu,
            IMU_TOPIC,
            self.imu_callback,
            qos_profile_sensor_data
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            ODOM_TOPIC,
            self.odom_callback,
            10
        )

        # IMU calibration
        self.calibration_count = 0
        self.gyro_sum = [0.0, 0.0, 0.0]
        self.gyro_bias = [0.0, 0.0, 0.0]
        self.calibrated = False

        self.last_imu_time = None
        self.last_odom_time = None

        # State estimate
        self.roll = self.pitch = self.yaw = 0.0
        self.gx = self.gy = self.gz = 0.0

        self.x = self.y = self.z = 0.0
        self.vx = self.vy = self.vz = 0.0

        self.previous_x = self.previous_y = None
        self.ground_z = None
        self.odom_received = False

        # Attitude controllers
        self.angle_roll = PID(
            ANGLE_KP,
            output_limit=1.0
        )

        self.angle_pitch = PID(
            ANGLE_KP,
            output_limit=1.0
        )

        self.rate_roll = PID(
            RATE_ROLL_KP,
            kd=RATE_ROLL_KD,
            output_limit=90.0
        )

        self.rate_pitch = PID(
            RATE_PITCH_KP,
            kd=RATE_PITCH_KD,
            output_limit=90.0
        )

        self.rate_yaw = PID(
            RATE_YAW_KP,
            output_limit=45.0
        )

        # Altitude controller
        self.altitude_target = 0.0
        self.altitude_integral = 0.0

        # Mission state
        self.mode = "WAITING_FOR_SENSORS"
        self.armed = False
        self.estop = False

        self.phase_start = None
        self.trajectory_start = None
        self.theta = 0.0

        self.phase_scale = 1.0
        self.return_stable_since = None
        self.return_yaw = 0.0

        self.target_roll = 0.0
        self.target_pitch = 0.0
        self.target_yaw = 0.0

        # Gate crossing bookkeeping
        self.previous_y_for_gate = None
        self.gates_seen = set()

        # Timing and motors
        self.last_tick = time.monotonic()
        self.last_status = 0.0
        self.last_motor = [0.0] * 4

        self.timer = self.create_timer(
            0.004,
            self.control_tick
        )

        self.get_logger().info(f"IMU: {IMU_TOPIC}")
        self.get_logger().info(f"Odometry: {ODOM_TOPIC}")
        self.get_logger().info(f"Motor output: {MOTOR_TOPIC}")

        self.get_logger().warning(
            "AUTONOMOUS MISSION REQUESTED"
            if run_mission
            else "MONITOR ONLY: motor output remains disabled"
        )

    def imu_callback(self, msg):
        now = time.monotonic()

        q = msg.orientation

        r, p, y = quaternion_to_euler(
            q.x, q.y, q.z, q.w
        )

        if not self.calibrated:

            self.gyro_sum[0] += msg.angular_velocity.x
            self.gyro_sum[1] += msg.angular_velocity.y
            self.gyro_sum[2] += msg.angular_velocity.z

            self.calibration_count += 1

            if self.calibration_count >= IMU_CALIBRATION_SAMPLES:

                n = float(IMU_CALIBRATION_SAMPLES)

                self.gyro_bias = [
                    v / n for v in self.gyro_sum
                ]

                self.calibrated = True

                self.get_logger().info(
                    f"IMU calibration complete; "
                    f"gyro bias={self.gyro_bias}"
                )

            self.last_imu_time = now
            return

        self.roll = r
        self.pitch = p
        self.yaw = y

        self.gx = (
            msg.angular_velocity.x - self.gyro_bias[0]
        )

        self.gy = (
            msg.angular_velocity.y - self.gyro_bias[1]
        )

        self.gz = (
            msg.angular_velocity.z - self.gyro_bias[2]
        )

        self.last_imu_time = now

    def odom_callback(self, msg):
        now = time.monotonic()

        pos = msg.pose.pose.position
        vel = msg.twist.twist.linear
        q = msg.pose.pose.orientation

        self.x = pos.x
        self.y = pos.y
        self.z = pos.z

        # Rotate body-frame velocity into odom/world frame.
        qx, qy, qz, qw = q.x, q.y, q.z, q.w

        r00 = 1.0 - 2.0 * (qy*qy + qz*qz)
        r01 = 2.0 * (qx*qy - qz*qw)
        r02 = 2.0 * (qx*qz + qy*qw)

        r10 = 2.0 * (qx*qy + qz*qw)
        r11 = 1.0 - 2.0 * (qx*qx + qz*qz)
        r12 = 2.0 * (qy*qz - qx*qw)

        r20 = 2.0 * (qx*qz - qy*qw)
        r21 = 2.0 * (qy*qz + qx*qw)
        r22 = 1.0 - 2.0 * (qx*qx + qy*qy)

        self.vx = (
            r00 * vel.x
            + r01 * vel.y
            + r02 * vel.z
        )

        self.vy = (
            r10 * vel.x
            + r11 * vel.y
            + r12 * vel.z
        )

        self.vz = (
            r20 * vel.x
            + r21 * vel.y
            + r22 * vel.z
        )

        self.odom_received = True
        self.last_odom_time = now

    def sensors_ok(self):
        now = time.monotonic()

        return (
            self.calibrated
            and self.odom_received
            and self.last_imu_time is not None
            and self.last_odom_time is not None
            and now - self.last_imu_time < 0.10
            and now - self.last_odom_time < 0.20
        )

    def publish_motors(self, values):
        msg = Actuators()
        msg.velocity = [float(v) for v in values]
        self.motor_pub.publish(msg)

    def stop(self):
        if rclpy.ok():
            self.publish_motors(
                [0.0, 0.0, 0.0, 0.0]
            )

        self.last_motor = [0.0] * 4
        self.armed = False
        self.mode = "STOPPED"
        self.altitude_integral = 0.0

    def start_mission(self):

        if not self.sensors_ok():
            return False

        if abs(self.roll) > 0.15 or abs(self.pitch) > 0.15:
            self.get_logger().error(
                "Start blocked: racer is not level."
            )
            return False

        self.ground_z = self.z
        self.altitude_target = self.ground_z

        self.theta = 0.0
        self.trajectory_start = None

        self.previous_y_for_gate = self.y
        self.gates_seen.clear()

        self.target_yaw = self.yaw
        self.return_yaw = self.yaw

        self.return_stable_since = None
        self.phase_scale = 1.0

        self.armed = True
        self.mode = "TAKEOFF"

        self.phase_start = time.monotonic()
        self.last_motor = [HOVER_SPEED] * 4

        self.get_logger().warning(
            f"Takeoff started: target altitude="
            f"{self.ground_z + TAKEOFF_HEIGHT:.2f} m"
        )

        return True
    def altitude_control(self, dt):
        error = self.altitude_target - self.z

        self.altitude_integral = clamp(
            self.altitude_integral + error * dt,
            -2.0,
            2.0
        )

        correction = (
            ALT_KP * error
            + ALT_KI * self.altitude_integral
            - ALT_KD * self.vz
        )

        return clamp(
            HOVER_SPEED + correction,
            0.0,
            MAX_SPEED
        )

    def trajectory_reference(self, theta, omega=None):
        """Return desired XY position, velocity and acceleration."""

        w = FIGURE8_OMEGA if omega is None else omega

        a = FIGURE8_A
        b = FIGURE8_B

        xd = a * math.sin(theta)
        yd = b * math.sin(2.0 * theta)

        vxd = a * w * math.cos(theta)
        vyd = 2.0 * b * w * math.cos(2.0 * theta)

        axd = -a * w * w * math.sin(theta)
        ayd = -4.0 * b * w * w * math.sin(2.0 * theta)

        return xd, yd, vxd, vyd, axd, ayd

    def update_gate_crossings(self):

        if self.previous_y_for_gate is not None:

            crossed_down = (
                self.previous_y_for_gate > 0.0
                and self.y <= 0.0
            )

            if crossed_down:

                if (
                    abs(self.x - 4.0) < GATE_CROSSING_TOLERANCE
                    and "right" not in self.gates_seen
                ):
                    self.gates_seen.add("right")
                    self.get_logger().info(
                        "GATE 1 PASSED: right-hand loop."
                    )

                elif (
                    abs(self.x + 4.0) < GATE_CROSSING_TOLERANCE
                    and "left" not in self.gates_seen
                ):
                    self.gates_seen.add("left")
                    self.get_logger().info(
                        "GATE 2 PASSED: left-hand loop."
                    )

        self.previous_y_for_gate = self.y

    def compute_attitude_targets(self, dt):

        if self.mode == "FIGURE_EIGHT":

            xd, yd, _, _, _, _ = self.trajectory_reference(
                self.theta
            )

            position_error = math.hypot(
                xd - self.x,
                yd - self.y
            )

            self.phase_scale = clamp(
                1.0 - PHASE_ERROR_GAIN * position_error,
                MIN_PHASE_SCALE,
                1.0
            )

            effective_omega = (
                FIGURE8_OMEGA * self.phase_scale
            )

            self.theta = min(
                2.0 * math.pi * FIGURE8_LAPS,
                self.theta + effective_omega * dt
            )

            xd, yd, vxd, vyd, axd, ayd = (
                self.trajectory_reference(
                    self.theta,
                    effective_omega
                )
            )

            if math.hypot(vxd, vyd) > 1e-4:
                self.target_yaw = math.atan2(vyd, vxd)

            kp = POS_KP_XY
            kd = VEL_KD_XY
            max_accel = MAX_HORIZONTAL_ACCEL
            max_tilt = MAX_TILT

        elif self.mode == "RETURN":

            xd = 0.0
            yd = 0.0

            vxd = 0.0
            vyd = 0.0

            axd = 0.0
            ayd = 0.0

            self.target_yaw = self.return_yaw

            kp = RETURN_POS_KP
            kd = RETURN_VEL_KD
            max_accel = RETURN_MAX_ACCEL
            max_tilt = RETURN_MAX_TILT

        else:
            return

        ax_world = (
            axd
            + kp * (xd - self.x)
            + kd * (vxd - self.vx)
        )

        ay_world = (
            ayd
            + kp * (yd - self.y)
            + kd * (vyd - self.vy)
        )

        magnitude = math.hypot(
            ax_world,
            ay_world
        )

        if magnitude > max_accel:

            scale = max_accel / magnitude

            ax_world *= scale
            ay_world *= scale

        cy = math.cos(self.yaw)
        sy = math.sin(self.yaw)

        ax_body = (
            cy * ax_world
            + sy * ay_world
        )

        ay_body = (
            -sy * ax_world
            + cy * ay_world
        )

        self.target_pitch = clamp(
            math.atan2(ax_body, 9.81),
            -max_tilt,
            max_tilt
        )

        self.target_roll = clamp(
            -math.atan2(ay_body, 9.81),
            -max_tilt,
            max_tilt
        )

    def control_tick(self):

        now = time.monotonic()

        dt = clamp(
            now - self.last_tick,
            0.001,
            0.02
        )

        self.last_tick = now

        if not self.armed or self.estop:
            return

        if not self.sensors_ok():

            self.get_logger().error(
                "Sensor timeout: stopping and disarming."
            )

            self.stop()
            return

        takeoff_z = self.ground_z + TAKEOFF_HEIGHT
        landing_z = self.ground_z + LANDING_HEIGHT

        if self.mode == "TAKEOFF":

            self.altitude_target = min(
                takeoff_z,
                self.altitude_target + CLIMB_RATE * dt
            )

            if self.z >= takeoff_z - 0.04:

                self.mode = "FIGURE_EIGHT"
                self.trajectory_start = now

                self.previous_y_for_gate = self.y

                self.altitude_target = (
                    self.ground_z + TRACK_ALTITUDE
                )

                self.get_logger().info(
                    "Takeoff complete: starting one figure-eight lap."
                )

        elif self.mode == "FIGURE_EIGHT":

            self.altitude_target = (
                self.ground_z + TRACK_ALTITUDE
            )

            self.compute_attitude_targets(dt)
            self.update_gate_crossings()

            if self.theta >= 2.0 * math.pi * FIGURE8_LAPS:

                self.mode = "RETURN"
                self.return_yaw = self.yaw
                self.return_stable_since = None

                self.get_logger().info(
                    "Figure-eight complete; returning to start."
                )

        elif self.mode == "RETURN":

            self.altitude_target = (
                self.ground_z + TRACK_ALTITUDE
            )

            self.compute_attitude_targets(dt)

            distance_to_start = math.hypot(
                self.x,
                self.y
            )

            horizontal_speed = math.hypot(
                self.vx,
                self.vy
            )

            if (
                distance_to_start < RETURN_POSITION_TOLERANCE
                and horizontal_speed < RETURN_SPEED_TOLERANCE
            ):

                if self.return_stable_since is None:

                    self.return_stable_since = now

                elif (
                    now - self.return_stable_since
                    >= RETURN_STABLE_TIME
                ):

                    self.mode = "LANDING"

                    self.altitude_integral = 0.0
                    self.return_stable_since = None

                    self.get_logger().info(
                        "Start position stabilized; beginning landing."
                    )

            else:
                self.return_stable_since = None

        elif self.mode == "LANDING":

            self.target_roll = 0.0
            self.target_pitch = 0.0
            self.target_yaw = self.yaw

            self.altitude_target = max(
                landing_z,
                self.altitude_target - DESCENT_RATE * dt
            )

            if (
                self.z <= self.ground_z + 0.10
                and abs(self.vz) < 0.25
            ):

                self.get_logger().info(
                    "Landing complete; disarming."
                )

                self.stop()
                return

        if self.mode in ("TAKEOFF", "LANDING"):

            self.target_roll = 0.0
            self.target_pitch = 0.0

            if self.mode == "TAKEOFF":
                self.target_yaw = self.yaw

        roll_error = wrap_angle(
            self.target_roll - self.roll
        )

        pitch_error = wrap_angle(
            self.target_pitch - self.pitch
        )

        yaw_error = wrap_angle(
            self.target_yaw - self.yaw
        )

        desired_roll_rate = self.angle_roll.update(
            roll_error,
            dt
        )

        desired_pitch_rate = self.angle_pitch.update(
            pitch_error,
            dt
        )

        desired_yaw_rate = clamp(
            2.0 * yaw_error,
            -0.6,
            0.6
        )

        roll_out = self.rate_roll.update(
            desired_roll_rate - self.gx,
            dt
        )

        pitch_out = self.rate_pitch.update(
            desired_pitch_rate - self.gy,
            dt
        )

        yaw_out = self.rate_yaw.update(
            desired_yaw_rate - self.gz,
            dt
        )

        base = self.altitude_control(dt)

        # Motor order:
        # 0 front-left, 1 front-right,
        # 2 rear-right, 3 rear-left.
        # Mixer polarity still needs flight verification.

        raw = [
            base + roll_out - pitch_out - yaw_out,
            base - roll_out - pitch_out + yaw_out,
            base - roll_out + pitch_out - yaw_out,
            base + roll_out + pitch_out + yaw_out,
        ]

        raw = [
            clamp(v, 0.0, MAX_SPEED)
            for v in raw
        ]

        max_delta = MOTOR_SLEW * dt

        output = [
            clamp(
                target,
                previous - max_delta,
                previous + max_delta
            )
            for target, previous in zip(
                raw,
                self.last_motor
            )
        ]

        self.last_motor = output

        self.publish_motors(output)

        if now - self.last_status >= 1.0:

            self.last_status = now

            self.get_logger().info(
                f"{self.mode}: "
                f"pos=({self.x:.2f},{self.y:.2f},{self.z:.2f}) "
                f"target=({self.target_roll:.2f},"
                f"{self.target_pitch:.2f},"
                f"{self.target_yaw:.2f}) "
                f"theta={self.theta:.2f} "
                f"phase_scale={self.phase_scale:.2f} "
                f"gates={len(self.gates_seen)}/2 "
                f"motors={[round(v, 1) for v in output]}"
                f"vel=({self.vx:.2f},{self.vy:.2f},{self.vz:.2f}) "
                f"att=({self.roll:.2f},{self.pitch:.2f}) "
                f"alt_target={self.altitude_target:.2f} "
            )

    def keyboard(self, key):

        if key == " ":

            self.estop = True
            self.stop()

            self.get_logger().error(
                "EMERGENCY STOP: motors set to zero."
            )

        elif key.lower() == "q":

            self.stop()
            raise KeyboardInterrupt


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        action="store_true",
        help="Run takeoff, one figure-eight lap, then land."
    )

    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)

    node = AutonomousFigureEight(args.run)

    print("\nAutonomous figure-eight mission")
    print("Mission: take off -> figure-eight -> return -> land")
    print("SPACE = emergency stop | Q = quit")
    print("Keep the racer stationary and level during IMU calibration.\n")

    started = False

    try:

        while rclpy.ok():

            rclpy.spin_once(
                node,
                timeout_sec=0.01
            )

            if args.run and not started and node.sensors_ok():

                started = node.start_mission()

            if sys.stdin.isatty():

                ready, _, _ = select.select(
                    [sys.stdin],
                    [],
                    [],
                    0.0
                )

                if ready:

                    node.keyboard(
                        sys.stdin.read(1)
                    )

    except KeyboardInterrupt:
        pass

    finally:

        if rclpy.ok():
            node.stop()

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()