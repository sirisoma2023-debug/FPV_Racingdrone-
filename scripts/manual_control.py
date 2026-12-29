#!/usr/bin/env python3
"""
Autonomous racing figure-eight for the fpv_racer (ROS 2 Humble + Gazebo Sim 8).

Mission:  calibrate IMU -> take off -> fly the figure-eight through both gates
          at racing speed -> brake to the start point -> land -> disarm.

What changed compared with the previous version (and why)
---------------------------------------------------------
* Time-optimal-style speed profile.  The old code used a constant angular rate
  (omega), which makes the speed 2.8..6.4 * omega and puts a 1.25 1/m corner
  (radius 0.8 m) at the lobe tops at the same rate as the straights.  Now the
  path speed is limited by curvature (v <= sqrt(a_lat / curvature)), then a
  forward/backward pass enforces acceleration and braking limits.  The drone
  flies the straights and gates fast and slows only for the tight corners.
* Correct feed-forward: velocity + acceleration of the *time-scaled* path
  (centripetal + tangential term) + rotor-drag compensation.
* Controller runs inside the IMU callback (250 Hz, dt from Gazebo sim stamps)
  instead of a free-running wall-clock timer.  The old timer beat against the
  IMU rate and made the derivative term spiky.
* Attitude loop is ~10x faster (old: 1 rad/s rate limit, 500 rad/s^2 motor
  slew limit).  Those limits made racing tilt angles impossible.
* Thrust is scheduled on tilt so altitude does not sag in turns.
* Velocity estimate uses odometry header stamps (sim time) and the position
  is extrapolated to the IMU time, removing the 50 Hz staleness.
* Yaw follows the path tangent with a yaw-rate feed-forward.
* Return = the lap itself ends at the start point with a planned braking
  profile (no 4 m / 3 m/s overshooting PD step).  Then hold -> vertical landing.
* Gate crossings are detected by interpolating the odometry segment.
* Safety: tracking-error abort, flip detection, sensor watchdog, e-stop.

NOT flight-tested on your Gazebo setup.  First run slow, e.g.:  --vmax 10 --alat 8
then raise the numbers.  The track in the world file must match --a/--b.  Use --plan-only to see lap time / speeds / tilt.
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


# ============================ ROS topics ====================================
IMU_TOPIC = "/fpv_racer/imu"
ODOM_TOPIC = "/model/fpv_racer/odometry"
MOTOR_TOPIC = "/fpv_racer/gazebo/command/motor_speed"

# ============================ Vehicle (model.sdf) ===========================
GRAVITY = 9.81
MASS = 0.62 + 4 * 0.02                     # base_link + 4 rotor links
MOTOR_KF = 8.54858e-06                     # thrust = KF * w^2
HOVER_SPEED = math.sqrt(MASS * GRAVITY / (4.0 * MOTOR_KF))   # ~448 rad/s
MAX_SPEED = 1000.0
IDLE_SPEED = 40.0                          # lowest motor command in flight
ROTOR_DRAG = 8.06428e-05                   # rotorDragCoefficient
# Half of the hover-speed value: rotor drag only acts on velocity in the rotor plane,
# so it is weaker when the drone is tilted hard at high speed.
DRAG_ACCEL_PER_SPEED = 0.5 * 4.0 * ROTOR_DRAG * HOVER_SPEED / MASS   # ~0.1 1/s

# Mixer polarity (front-left, front-right, rear-right, rear-left)
ROLL_SIGN = 1.0
PITCH_SIGN = 1.0
YAW_SIGN = 1.0       # flip to -1.0 if the drone spins up on the ground

# ============================ Track (racing_world.sdf) ======================
# 30 m/s needs big, gentle curves: radius >= v^2 / a_lat (900 / 16 = 56 m).
# Tightest corner radius = A^2 / (8 B), gate-tip radius = 4 B^2 / A.
# A = 130, B = 42  ->  50 m / 54 m  ->  ~29 m/s through the gates, 30 m/s on the straights.
# (A = 110, B = 36 is slightly smaller: gates at ~27 m/s, even more latency-tolerant.)
# The gates in racing_world.sdf MUST sit at x = +-A.  (Old small track: A=4, B=2.5)
FIGURE8_A = 130.0    # x = A sin(t)   (gates at x = +-A, y = 0)
FIGURE8_B = 42.0     # y = B sin(2t)
GATE_CENTER_Z = 1.25
GATE_TOL = 1.0       # |x offset| for a clean pass (3.0 m opening, drone ~0.35 m)
GATE_Z_TOL = 0.6
START_TOL = 0.40     # drone must start this close to the figure-eight centre

# ============================ Speed profile defaults ========================
DEFAULT_VMAX = 30.0      # m/s top speed
DEFAULT_ALAT = 16.0      # m/s^2 lateral limit (~59 deg tilt; keeps margin for latency)
DEFAULT_ATAN = 12.0      # m/s^2 acceleration limit
DEFAULT_ABRAKE = 14.0    # m/s^2 braking limit
V_START = 0.3
V_END = 0.3
JERK_LIMIT = 40.0        # m/s^3: acceleration ramps up/down smoothly at lap start/end

# ============================ Mission ======================================
CLIMB_RATE = 1.0
CLIMB_ACCEL = 1.0
LAND_FAST = 0.6          # m/s above LAND_SLOW_HEIGHT
LAND_SLOW = 0.25
LAND_SLOW_HEIGHT = 0.5
HOLD_STABLE_TIME = 1.0
HOLD_POS_TOL = 0.20
HOLD_SPEED_TOL = 0.20
MODE_TIMEOUT = 25.0

# Safety
ABORT_TRACK_ERROR = 2.0
ABORT_TRACK_TIME = 0.7
CRASH_TILT = 1.45        # rad (83 deg): flipped -> motors off

# Time-scaling governor (slow the reference down if the drone lags)
PHASE_ERR_DEADBAND = 0.25          # scaled with speed in FlightController
PHASE_ERR_GAIN = 0.8
PHASE_MIN_SCALE = 0.25
PHASE_RECOVER = 0.6      # scale/second

# ============================ Controller gains =============================
POS_KP, POS_KD = 9.0, 5.0
MAX_ACCEL = 30.0         # m/s^2 horizontal (motors can deliver ~47)
MAX_TILT = 1.1           # rad (~63 deg)

HOLD_KP, HOLD_KD = 2.0, 2.8
HOLD_MAX_ACCEL = 3.0

KP_Z, KD_Z, KI_Z = 14.0, 7.0, 4.0
AZ_MIN, AZ_MAX = -6.0, 12.0

ANGLE_KP = 6.0        # lower than at slow speed: stays stable with 20-30 ms latency at 60 deg tilt
MAX_TILT_RATE = 10.0     # rad/s
RATE_KP_RP, RATE_KI_RP = 30.0, 8.0
RATE_OUT_RP = 140.0
YAW_KP = 3.0
MAX_YAW_RATE = 4.0
RATE_KP_YAW, RATE_KI_YAW = 60.0, 20.0
RATE_OUT_YAW = 100.0

IMU_SKIP_SAMPLES = 250           # ignore the drop-to-ground transient
IMU_CALIBRATION_SAMPLES = 500


# ============================ helpers ======================================
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def quaternion_to_euler(x, y, z, w):
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class State:
    __slots__ = ("x", "y", "z", "vx", "vy", "vz",
                 "roll", "pitch", "yaw", "gx", "gy", "gz")

    def __init__(self):
        for n in self.__slots__:
            setattr(self, n, 0.0)


class RatePID:
    def __init__(self, kp, ki, i_lim, out_lim):
        self.kp, self.ki, self.i_lim, self.out_lim = kp, ki, i_lim, out_lim
        self.i = 0.0

    def reset(self):
        self.i = 0.0

    def update(self, err, dt):
        self.i = clamp(self.i + err * dt, -self.i_lim, self.i_lim)
        return clamp(self.kp * err + self.ki * self.i, -self.out_lim, self.out_lim)


# ============================ path planner =================================
class FigureEightPlanner:
    """
    Geometry: r(t) = (A sin t, B sin 2t).  The speed along the path is *not*
    tied to t.  v(s) is computed from curvature and acceleration limits, then
    the controller integrates theta so that ds/dt = v(s).
    """

    def __init__(self, a=FIGURE8_A, b=FIGURE8_B, laps=1,
                 v_max=DEFAULT_VMAX, a_lat=DEFAULT_ALAT,
                 a_tan=DEFAULT_ATAN, a_brake=DEFAULT_ABRAKE, n=1440):
        self.a, self.b = a, b
        self.laps = max(1, int(laps))
        self.n = n
        self.dth = 2.0 * math.pi / n
        self.theta_end = 2.0 * math.pi * self.laps
        self.m = n * self.laps
        self.v_max, self.a_lat, self.a_tan, self.a_brake = v_max, a_lat, a_tan, a_brake

        kap, sp = [], []
        for i in range(n):
            _, _, xd, yd, xdd, ydd = self._derivs(i * self.dth)
            s = math.hypot(xd, yd)
            sp.append(s)
            kap.append((xd * ydd - yd * xdd) / s ** 3)
        self.kap, self.sp = kap, sp

        m = self.m
        ds = [0.5 * (sp[i % n] + sp[(i + 1) % n]) * self.dth for i in range(m)]
        vlim = [min(v_max, math.sqrt(a_lat / max(abs(kap[i % n]), 1e-3)))
                for i in range(m + 1)]

        # Jerk-limited ends: the tangential acceleration may not exceed
        # JERK_LIMIT * (time since the start / until the end of the run).
        v = [0.0] * (m + 1)
        v[0] = min(V_START, vlim[0])
        t_c = 0.0
        for i in range(m):                       # forward: acceleration limit
            lat = v[i] ** 2 * abs(kap[i % n])
            at = min(a_tan * math.sqrt(max(0.05, 1.0 - (lat / a_lat) ** 2)),
                     0.5 + JERK_LIMIT * t_c)
            v[i + 1] = min(vlim[i + 1], math.sqrt(v[i] ** 2 + 2.0 * at * ds[i]))
            t_c += 2.0 * ds[i] / (v[i] + v[i + 1])
        v[m] = min(v[m], V_END)
        t_c = 0.0
        for i in range(m - 1, -1, -1):           # backward: braking limit
            lat = v[i + 1] ** 2 * abs(kap[(i + 1) % n])
            ab = min(a_brake * math.sqrt(max(0.05, 1.0 - (lat / a_lat) ** 2)),
                     0.5 + JERK_LIMIT * t_c)
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * ab * ds[i]))
            t_c += 2.0 * ds[i] / (v[i] + v[i + 1])
        self.v = v
        self.ds = ds
        self.dvds = [(v[i + 1] - v[i]) / ds[i] for i in range(m)]

    def _derivs(self, th):
        a, b = self.a, self.b
        return (a * math.sin(th), b * math.sin(2 * th),
                a * math.cos(th), 2 * b * math.cos(2 * th),
                -a * math.sin(th), -4 * b * math.sin(2 * th))

    def eval(self, theta):
        th = clamp(theta, 0.0, self.theta_end)
        x, y, xd, yd, xdd, ydd = self._derivs(th)
        sp = math.hypot(xd, yd)
        tx, ty = xd / sp, yd / sp
        k = (xd * ydd - yd * xdd) / sp ** 3
        u = th / self.dth
        i = min(int(u), self.m - 1)
        f = u - i
        v = self.v[i] + f * (self.v[i + 1] - self.v[i])
        return x, y, tx, ty, k, v, self.dvds[i], sp

    def start_heading(self):
        _, _, tx, ty, _, _, _, _ = self.eval(0.0)
        return math.atan2(ty, tx)

    def summary(self):
        m = self.m
        t_total = sum(self.ds[i] / (0.5 * (self.v[i] + self.v[i + 1]))
                      for i in range(m))
        length = sum(self.ds)
        peak_acc, peak_at = 0.0, 0.0
        for i in range(m):
            vm = 0.5 * (self.v[i] + self.v[i + 1])
            lat = vm * vm * abs(self.kap[i % self.n])
            tan = vm * self.dvds[i]
            a = math.hypot(lat, tan)
            if a > peak_acc:
                peak_acc, peak_at = a, i * self.dth
        def v_at(th):
            return self.eval(th)[5]
        return {
            "path_length_m": length,
            "time_s": t_total,
            "avg_speed": length / t_total,
            "peak_speed": max(self.v),
            "min_speed_mid": min(self.v[int(0.08 * m):int(0.92 * m)]),
            "gate_speed_right": v_at(math.pi / 2),
            "gate_speed_left": v_at(3 * math.pi / 2),
            "peak_accel": peak_acc,
            "peak_tilt_deg": math.degrees(math.atan2(peak_acc, GRAVITY)),
            "peak_accel_theta": peak_at,
        }


# ============================ odometry estimator ===========================
class OdomEstimator:
    """Velocity from stamped position differences + short extrapolation."""

    def __init__(self, alpha=0.65):
        self.alpha = alpha
        self.t = None
        self.x = self.y = self.z = 0.0
        self.vx = self.vy = self.vz = 0.0
        self.count = 0
        self.fault = False

    def update(self, t, x, y, z):
        if not all(math.isfinite(v) for v in (x, y, z)):
            self.fault = True
            return False
        if self.t is not None:
            dt = t - self.t
            if dt <= 1e-4:
                return False
            if dt <= 0.25:
                rx, ry, rz = (x - self.x) / dt, (y - self.y) / dt, (z - self.z) / dt
                if math.sqrt(rx * rx + ry * ry + rz * rz) > 80.0:
                    self.fault = True
                    return False
                a = self.alpha
                self.vx += a * (rx - self.vx)
                self.vy += a * (ry - self.vy)
                self.vz += a * (rz - self.vz)
        self.x, self.y, self.z, self.t = x, y, z, t
        self.count += 1
        return True

    def predict(self, t):
        h = clamp(t - self.t, 0.0, 0.06)
        return (self.x + self.vx * h, self.y + self.vy * h, self.z + self.vz * h)


# ============================ flight controller ============================
class FlightController:
    """Pure-python (no ROS) so it can be unit-tested in a simulator."""

    def __init__(self, planner, log=None):
        self.p = planner
        self.log = log or (lambda lvl, msg: print(f"[{lvl}] {msg}"))
        self.roll_pid = RatePID(RATE_KP_RP, RATE_KI_RP, 30.0, RATE_OUT_RP)
        self.pitch_pid = RatePID(RATE_KP_RP, RATE_KI_RP, 30.0, RATE_OUT_RP)
        self.yaw_pid = RatePID(RATE_KP_YAW, RATE_KI_YAW, 30.0, RATE_OUT_YAW)
        self.active = False
        self.mode = "IDLE"
        self.telemetry = None
        self.last_status = -1e9
        vm = planner.v_max
        self.dead = max(PHASE_ERR_DEADBAND, 0.04 * vm)          # m
        self.gain = PHASE_ERR_GAIN * 5.0 / max(5.0, vm)         # 1/m
        self.abort_err = max(ABORT_TRACK_ERROR, 0.15 * vm)      # m

    # ---- lifecycle ----
    def start(self, s, t):
        self.ground_z = s.z
        self.launch_x, self.launch_y = s.x, s.y
        self.hold_x, self.hold_y = s.x, s.y
        self.z_ref, self.vz_ref, self.z_int = s.z, 0.0, 0.0
        self.start_heading = self.p.start_heading()
        self.yaw_ref = s.yaw
        self.theta, self.scale = 0.0, 1.0
        self.gates = {"right": 0, "left": 0}
        self.err_since = None
        self.stable_since = None
        self.aborted = False
        self.max_err = 0.0
        self.lap_start_t = None
        for pid in (self.roll_pid, self.pitch_pid, self.yaw_pid):
            pid.reset()
        self.active = True
        self._set_mode("TAKEOFF", t)
        self.log("warn", f"Takeoff: target z={GATE_CENTER_Z:.2f} m (ground z={self.ground_z:.3f})")

    def _set_mode(self, mode, t):
        self.mode, self.mode_t0 = mode, t
        self.stable_since = None

    def finish(self):
        self.active = False
        self.mode = "DONE"

    def abort(self, reason, s, t):
        self.log("error", f"ABORT: {reason}. Holding here, then landing.")
        self.aborted = True
        self.hold_x, self.hold_y = s.x, s.y
        self.yaw_ref = s.yaw
        self._set_mode("HOLD", t)

    # ---- gate bookkeeping (called per odometry sample) ----
    def gate_check(self, p0, p1):
        if not self.active or self.mode != "FIGURE_EIGHT":
            return
        x0, y0, z0 = p0
        x1, y1, z1 = p1
        if y0 > 0.0 >= y1:
            f = y0 / (y0 - y1)
            xc, zc = x0 + f * (x1 - x0), z0 + f * (z1 - z0)
            for name, gx in (("right", self.p.a), ("left", -self.p.a)):
                off = xc - gx
                if abs(off) < 4.0 * GATE_TOL:
                    if abs(off) <= GATE_TOL and abs(zc - GATE_CENTER_Z) <= GATE_Z_TOL:
                        self.gates[name] += 1
                        self.log("info", f"GATE {name.upper()} passed (x off {off:+.2f} m, "
                                         f"z {zc:.2f} m)")
                    else:
                        self.log("warn", f"GATE {name.upper()} MISSED (x off {off:+.2f} m, "
                                         f"z {zc:.2f} m)")

    # ---- main update: returns 4 motor speeds, or None when finished ----
    def update(self, t, dt, s):
        if not self.active:
            return None
        if abs(s.roll) > CRASH_TILT or abs(s.pitch) > CRASH_TILT:
            self.log("error", "Flip detected: motors off.")
            self.finish()
            return None

        tm = t - self.mode_t0
        rx, ry = self.hold_x, self.hold_y
        rvx = rvy = rax = ray = 0.0
        kp, kd, amax = HOLD_KP, HOLD_KD, HOLD_MAX_ACCEL
        yaw_ff = 0.0
        err = 0.0

        if self.mode == "TAKEOFF":
            climb = min(CLIMB_RATE, CLIMB_ACCEL * tm)
            if self.z_ref < GATE_CENTER_Z:
                self.z_ref = min(GATE_CENTER_Z, self.z_ref + climb * dt)
                self.vz_ref = climb
            else:
                self.vz_ref = 0.0
            self.yaw_ref = self.start_heading
            if (self.z_ref >= GATE_CENTER_Z and abs(s.z - GATE_CENTER_Z) < 0.08
                    and abs(s.vz) < 0.25 and math.hypot(s.vx, s.vy) < 0.3
                    and abs(wrap_angle(self.yaw_ref - s.yaw)) < 0.25):
                self.theta, self.scale = 0.0, 1.0
                self.lap_start_t = t
                self._set_mode("FIGURE_EIGHT", t)
                self.log("info", "Takeoff complete: starting figure-eight.")
            elif tm > MODE_TIMEOUT:
                self.abort("takeoff timeout", s, t)

        elif self.mode == "FIGURE_EIGHT":
            x, y, tx, ty, k, v, dvds, sp = self.p.eval(self.theta)
            err = math.hypot(x - s.x, y - s.y)
            self.max_err = max(self.max_err, err)
            target = clamp(1.0 - self.gain * max(0.0, err - self.dead),
                           PHASE_MIN_SCALE, 1.0)
            if target < self.scale:
                self.scale = target
            else:
                self.scale = min(target, self.scale + PHASE_RECOVER * dt)
            sdot = self.scale * v
            sddot = self.scale * dvds * sdot
            rx, ry = x, y
            rvx, rvy = tx * sdot, ty * sdot
            cen = k * sdot * sdot
            rax = -ty * cen + tx * sddot
            ray = tx * cen + ty * sddot
            kp, kd, amax = POS_KP, POS_KD, MAX_ACCEL
            self.yaw_ref = math.atan2(ty, tx)
            yaw_ff = k * sdot
            self.theta += sdot / sp * dt
            self.z_ref, self.vz_ref = GATE_CENTER_Z, 0.0

            if err > self.abort_err:
                if self.err_since is None:
                    self.err_since = t
                elif t - self.err_since > ABORT_TRACK_TIME:
                    self.abort(f"tracking error {err:.2f} m", s, t)
            else:
                self.err_since = None

            if self.mode == "FIGURE_EIGHT" and self.theta >= self.p.theta_end:
                lap_t = t - self.lap_start_t
                self.hold_x, self.hold_y = self.launch_x, self.launch_y
                self._set_mode("HOLD", t)
                self.log("info", f"Lap complete in {lap_t:.2f} s "
                                 f"(max tracking error {self.max_err:.2f} m). "
                                 "Stabilising at start point.")

        elif self.mode == "HOLD":
            self.z_ref, self.vz_ref = GATE_CENTER_Z if not self.aborted else self.z_ref, 0.0
            dist = math.hypot(s.x - self.hold_x, s.y - self.hold_y)
            spd = math.hypot(s.vx, s.vy)
            if dist < HOLD_POS_TOL and spd < HOLD_SPEED_TOL:
                if self.stable_since is None:
                    self.stable_since = t
                elif t - self.stable_since >= HOLD_STABLE_TIME:
                    self._set_mode("LANDING", t)
                    self.z_int = 0.0
                    self.log("info", "Stable: landing.")
            else:
                self.stable_since = None
            if tm > MODE_TIMEOUT and self.mode == "HOLD":
                self._set_mode("LANDING", t)
                self.log("warn", "Hold timeout: landing.")

        elif self.mode == "LANDING":
            rate = LAND_SLOW if s.z - self.ground_z < LAND_SLOW_HEIGHT else LAND_FAST
            self.z_ref = max(self.ground_z - 0.2, self.z_ref - rate * dt)
            self.vz_ref = -rate
            if s.z <= self.ground_z + 0.06 and abs(s.vz) < 0.3:
                self.log("info", f"Landed. Gates: right={self.gates['right']} "
                                 f"left={self.gates['left']} (expected {self.p.laps} each).")
                self.finish()
                return None

        # ---------- horizontal acceleration command ----------
        ax = rax + kp * (rx - s.x) + kd * (rvx - s.vx) + DRAG_ACCEL_PER_SPEED * rvx
        ay = ray + kp * (ry - s.y) + kd * (rvy - s.vy) + DRAG_ACCEL_PER_SPEED * rvy
        mag = math.hypot(ax, ay)
        if mag > amax:
            ax, ay = ax * amax / mag, ay * amax / mag

        # ---------- vertical acceleration command ----------
        ez = self.z_ref - s.z
        if abs(ez) < 0.5:
            self.z_int = clamp(self.z_int + ez * dt, -1.0, 1.0)
        az = clamp(KP_Z * ez + KD_Z * (self.vz_ref - s.vz) + KI_Z * self.z_int,
                   AZ_MIN, AZ_MAX)
        a_up = max(GRAVITY + az, 1.0)

        # ---------- thrust direction -> roll / pitch targets ----------
        cy, sy = math.cos(s.yaw), math.sin(s.yaw)
        axb, ayb = cy * ax + sy * ay, -sy * ax + cy * ay
        norm = math.sqrt(axb * axb + ayb * ayb + a_up * a_up)
        b3x, b3y, b3z = axb / norm, ayb / norm, a_up / norm
        pitch_t = clamp(math.atan2(b3x, b3z), -MAX_TILT, MAX_TILT)
        roll_t = clamp(math.asin(clamp(-b3y, -1.0, 1.0)), -MAX_TILT, MAX_TILT)

        # ---------- collective thrust (tilt compensated) ----------
        tilt_cos = max(0.3, math.cos(s.roll) * math.cos(s.pitch))
        base = HOVER_SPEED * math.sqrt(clamp(a_up / (GRAVITY * tilt_cos), 0.05, 6.0))

        # ---------- attitude -> rate -> motor mixing ----------
        rate_r = clamp(ANGLE_KP * (roll_t - s.roll), -MAX_TILT_RATE, MAX_TILT_RATE)
        rate_p = clamp(ANGLE_KP * (pitch_t - s.pitch), -MAX_TILT_RATE, MAX_TILT_RATE)
        rate_y = clamp(yaw_ff + YAW_KP * wrap_angle(self.yaw_ref - s.yaw),
                       -MAX_YAW_RATE, MAX_YAW_RATE)
        r_out = ROLL_SIGN * self.roll_pid.update(rate_r - s.gx, dt)
        p_out = PITCH_SIGN * self.pitch_pid.update(rate_p - s.gy, dt)
        y_out = YAW_SIGN * self.yaw_pid.update(rate_y - s.gz, dt)

        # 0 front-left, 1 front-right, 2 rear-right, 3 rear-left
        m = [base + r_out - p_out - y_out,
             base - r_out - p_out + y_out,
             base - r_out + p_out - y_out,
             base + r_out + p_out + y_out]
        hi = max(m)
        if hi > MAX_SPEED:
            m = [v - (hi - MAX_SPEED) for v in m]
        lo = min(m)
        if lo < IDLE_SPEED:
            m = [v + (IDLE_SPEED - lo) for v in m]
        m = [clamp(v, 0.0, MAX_SPEED) for v in m]

        self.telemetry = (t, rx, ry, s.x, s.y, err, self.scale, roll_t, pitch_t)
        if t - self.last_status >= 1.0:
            self.last_status = t
            self.log("info",
                     f"{self.mode}: pos=({s.x:.2f},{s.y:.2f},{s.z:.2f}) "
                     f"ref=({rx:.2f},{ry:.2f}) err={err:.2f} "
                     f"spd={math.hypot(s.vx, s.vy):.2f} scale={self.scale:.2f} "
                     f"tilt=({math.degrees(s.roll):.0f},{math.degrees(s.pitch):.0f})deg "
                     f"yaw={math.degrees(s.yaw):.0f} (ref {math.degrees(self.yaw_ref):.0f})deg "
                     f"gates={self.gates['right']}/{self.gates['left']}")
        return m


# ============================ ROS node =====================================
class RacerNode(Node):

    def __init__(self, run_mission, planner, csv_path=None):
        super().__init__("autonomous_figure_eight")
        self.run_mission = run_mission
        self.motor_pub = self.create_publisher(Actuators, MOTOR_TOPIC, 10)
        self.create_subscription(Imu, IMU_TOPIC, self.imu_callback,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, ODOM_TOPIC, self.odom_callback, 10)

        self.controller = FlightController(planner, self.ros_log)
        self.odom = OdomEstimator()
        self.state = State()
        self.estop = False
        self.started = False

        self.cal_seen = 0
        self.cal_n = 0
        self.gyro_sum = [0.0, 0.0, 0.0]
        self.gyro_bias = [0.0, 0.0, 0.0]
        self.calibrated = False
        self.yaw_offset = 0.0
        self.imu_yaw_raw = 0.0
        self.odom_yaw = 0.0
        self.last_imu_t = None
        self.last_imu_wall = 0.0
        self.last_odom_wall = 0.0
        self.prev_odom_pos = None
        self.last_start_msg = 0.0
        self.csv = open(csv_path, "w") if csv_path else None
        if self.csv:
            self.csv.write("t,ref_x,ref_y,x,y,err,scale,roll_t,pitch_t\n")

        self.create_timer(0.05, self.watchdog)
        self.get_logger().warning(
            "AUTONOMOUS MISSION REQUESTED" if run_mission
            else "MONITOR ONLY: motor output remains disabled")

    # ---- logging (one call site per severity: rclpy forbids mixing) ----
    def ros_log(self, level, msg):
        lg = self.get_logger()
        if level == "error":
            lg.error(msg)
        elif level == "warn":
            lg.warning(msg)
        else:
            lg.info(msg)

    # ---- time ----
    def msg_time(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        return t if t > 0.0 else time.monotonic()

    # ---- IMU (also the control clock) ----
    def imu_callback(self, msg):
        t = self.msg_time(msg)
        self.last_imu_wall = time.monotonic()
        q = msg.orientation
        roll, pitch, yaw_raw = quaternion_to_euler(q.x, q.y, q.z, q.w)
        w = msg.angular_velocity

        if not self.calibrated:
            self.cal_seen += 1
            if self.cal_seen > IMU_SKIP_SAMPLES:
                self.gyro_sum[0] += w.x
                self.gyro_sum[1] += w.y
                self.gyro_sum[2] += w.z
                self.cal_n += 1
                if self.cal_n >= IMU_CALIBRATION_SAMPLES:
                    bias = [v / self.cal_n for v in self.gyro_sum]
                    if max(abs(b) for b in bias) > 0.2:
                        self.get_logger().error("Drone moving during calibration; retrying.")
                        self.cal_n, self.gyro_sum = 0, [0.0, 0.0, 0.0]
                    else:
                        self.gyro_bias, self.calibrated = bias, True
                        self.get_logger().info(f"IMU calibrated, gyro bias={bias}")
            self.last_imu_t = t
            return

        s = self.state
        s.roll, s.pitch = roll, pitch
        self.imu_yaw_raw = yaw_raw
        s.yaw = wrap_angle(yaw_raw + self.yaw_offset)
        s.gx, s.gy, s.gz = (w.x - self.gyro_bias[0], w.y - self.gyro_bias[1],
                            w.z - self.gyro_bias[2])

        dt = t - self.last_imu_t if self.last_imu_t is not None else 0.004
        self.last_imu_t = t
        if dt <= 0.0 or dt > 0.05 or self.odom.t is None:
            return
        s.x, s.y, s.z = self.odom.predict(t)
        s.vx, s.vy, s.vz = self.odom.vx, self.odom.vy, self.odom.vz

        if self.controller.active and not self.estop:
            motors = self.controller.update(t, dt, s)
            if motors is None:
                self.stop()
            else:
                self.publish_motors(motors)
                if self.csv and self.controller.telemetry:
                    self.csv.write(",".join(f"{v:.4f}" for v in self.controller.telemetry) + "\n")

    # ---- odometry ----
    def odom_callback(self, msg):
        t = self.msg_time(msg)
        p = msg.pose.pose.position
        o = msg.pose.pose.orientation
        _, _, self.odom_yaw = quaternion_to_euler(o.x, o.y, o.z, o.w)
        prev = self.prev_odom_pos
        if self.odom.update(t, float(p.x), float(p.y), float(p.z)):
            self.last_odom_wall = time.monotonic()
            cur = (float(p.x), float(p.y), float(p.z))
            if prev is not None:
                self.controller.gate_check(prev, cur)
            self.prev_odom_pos = cur
        elif self.odom.fault:
            self.get_logger().error("Odometry fault (NaN or jump).")

    # ---- safety / io ----
    def sensors_ok(self):
        now = time.monotonic()
        return (self.calibrated and self.odom.count > 0 and not self.odom.fault
                and now - self.last_imu_wall < 0.25
                and now - self.last_odom_wall < 0.5)

    def watchdog(self):
        if self.controller.active and not self.sensors_ok():
            self.get_logger().error("Sensor timeout: stopping.")
            self.stop()

    def publish_motors(self, values):
        msg = Actuators()
        msg.velocity = [float(v) for v in values]
        self.motor_pub.publish(msg)

    def stop(self):
        self.controller.active = False
        if self.controller.mode not in ("DONE", "IDLE"):
            self.controller.mode = "STOPPED"
        if rclpy.ok():
            for _ in range(3):
                self.publish_motors([0.0] * 4)

    def try_start(self):
        s = self.state
        now = time.monotonic()
        quiet = now - self.last_start_msg < 2.0

        def block(msg):
            if not quiet:
                self.last_start_msg = now
                self.get_logger().warning(f"Waiting to start: {msg}")
            return False

        if not self.sensors_ok() or self.odom.count < 30:
            return False
        s.x, s.y, s.z = self.odom.x, self.odom.y, self.odom.z
        if abs(s.roll) > 0.15 or abs(s.pitch) > 0.15:
            return block("racer is not level")
        if math.hypot(self.odom.vx, self.odom.vy) > 0.1 or abs(self.odom.vz) > 0.05:
            return block("racer is still moving")
        if math.hypot(s.x, s.y) > START_TOL:
            return block(f"start ({s.x:.2f},{s.y:.2f}) is not at the figure-eight centre")
        self.yaw_offset = wrap_angle(self.odom_yaw - self.imu_yaw_raw)
        if abs(self.yaw_offset) > 0.05:
            self.get_logger().warning(f"IMU/odometry yaw offset {self.yaw_offset:.3f} rad compensated.")
        s.yaw = wrap_angle(self.imu_yaw_raw + self.yaw_offset)
        s.vx = s.vy = s.vz = 0.0
        self.controller.start(s, self.last_imu_t or time.monotonic())
        return True

    def keyboard(self, key):
        if key == " ":
            self.estop = True
            self.stop()
            self.get_logger().error("EMERGENCY STOP: motors set to zero.")
        elif key.lower() == "q":
            self.stop()
            raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true",
                        help="Take off, fly the figure-eight, return and land.")
    parser.add_argument("--vmax", type=float, default=DEFAULT_VMAX, help="top speed m/s")
    parser.add_argument("--alat", type=float, default=DEFAULT_ALAT,
                        help="max lateral accel m/s^2 (limits corner speed)")
    parser.add_argument("--atan", type=float, default=DEFAULT_ATAN, help="accel limit m/s^2")
    parser.add_argument("--abrake", type=float, default=DEFAULT_ABRAKE, help="braking m/s^2")
    parser.add_argument("--laps", type=int, default=1)
    parser.add_argument("--a", type=float, default=FIGURE8_A,
                        help="track half-length: gates at x=+-A (world file must match)")
    parser.add_argument("--b", type=float, default=FIGURE8_B, help="track half-width")
    parser.add_argument("--plan-only", action="store_true",
                        help="print planned lap time/speeds/tilt and exit")
    parser.add_argument("--csv", default=None, help="log reference vs actual path to CSV")
    args, ros_args = parser.parse_known_args()

    planner = FigureEightPlanner(a=args.a, b=args.b, laps=args.laps, v_max=args.vmax, a_lat=args.alat,
                                 a_tan=args.atan, a_brake=args.abrake)
    info = planner.summary()
    print(f"\nTrack: A={args.a:g} B={args.b:g} -> gates at x=+-{args.a:g} m "
          f"(corner radius {args.a**2 / (8 * args.b):.0f} m, gate-tip radius "
          f"{4 * args.b**2 / args.a:.0f} m)")
    print("Planned run:")
    print(f"  path length {info['path_length_m']:.1f} m, time {info['time_s']:.1f} s, "
          f"avg {info['avg_speed']:.2f} m/s, peak {info['peak_speed']:.2f} m/s")
    print(f"  gate speeds: right {info['gate_speed_right']:.2f} m/s, "
          f"left {info['gate_speed_left']:.2f} m/s; slowest corner "
          f"{info['min_speed_mid']:.2f} m/s")
    print(f"  peak horizontal accel {info['peak_accel']:.2f} m/s^2 "
          f"(~{info['peak_tilt_deg']:.0f} deg tilt)")
    if info["peak_speed"] < 0.9 * args.vmax:
        print(f"  NOTE: curvature limits the speed to {info['peak_speed']:.1f} m/s "
              f"(< --vmax {args.vmax:g}); use a bigger track (--a/--b) or higher --alat.")
    if info["peak_accel"] > MAX_ACCEL * 0.9:
        print("  WARNING: plan is close to the controller acceleration limit; lower --alat/--atan.")
    if args.plan_only:
        return

    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = RacerNode(args.run, planner, args.csv)
    print("\nSPACE = emergency stop | Q = quit")
    print("Keep the racer stationary and level during IMU calibration.\n")

    fd, old = None, None
    if sys.stdin.isatty():
        try:
            import termios
            import tty
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except Exception:
            fd = None

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.005)
            if args.run and not node.started and not node.estop:
                node.started = node.try_start()
            if fd is not None and select.select([sys.stdin], [], [], 0.0)[0]:
                node.keyboard(sys.stdin.read(1))
    except KeyboardInterrupt:
        pass
    finally:
        if old is not None:
            import termios
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        if rclpy.ok():
            node.stop()
            if node.csv:
                node.csv.close()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
