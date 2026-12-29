import curses
import time

def main(stdscr):
    curses.curs_set(0)
    stdscr.nodelay(True)

    while True:
        key = stdscr.getch()

        if key == ord('q'):
            break

        if key != -1:
            stdscr.addstr(0, 0, f"Key detected: {key}       ")

        stdscr.refresh()
        time.sleep(0.02)

curses.wrapper(main)