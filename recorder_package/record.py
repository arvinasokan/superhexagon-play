#!/usr/bin/env python3
"""
===========================================================
   Super Hexagon Gameplay Recorder
   --------------------------------
   Records your gameplay so we can train an AI to play!

   Just run this script, play the game, and send back
   the "recordings" folder when you're done.
===========================================================
"""

# ─── Auto-install dependencies ──────────────────────────────────────
import subprocess
import sys

def install_deps():
    """Install required packages if missing."""
    deps = {
        "mss": "mss",
        "pynput": "pynput",
        "cv2": "opencv-python",
        "numpy": "numpy",
    }
    missing = []
    for module, package in deps.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)

    if missing:
        print(f"Installing required packages: {', '.join(missing)}")
        print("(This only happens once)\n")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet"] + missing
        )
        print("Done installing!\n")

install_deps()

# ─── Imports (safe now that deps are installed) ──────────────────────
import os
import csv
import time
import ctypes
import ctypes.wintypes
import threading

import cv2
import mss
import numpy as np
from pynput import keyboard


# ─── Window Detection ───────────────────────────────────────────────

def find_game_window():
    """Find Super Hexagon window on Windows."""
    user32 = ctypes.windll.user32

    # Try exact titles first
    for title in ["Super Hexagon", "SuperHexagon"]:
        hwnd = user32.FindWindowW(None, title)
        if hwnd:
            rect = ctypes.wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            return {
                "left": rect.left,
                "top": rect.top,
                "width": rect.right - rect.left,
                "height": rect.bottom - rect.top,
            }, title

    # Fallback: scan all windows for "hexagon"
    found = {}

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int))
    def enum_cb(hwnd, _):
        length = user32.GetWindowTextLengthW(hwnd)
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if "hexagon" in buf.value.lower():
                rect = ctypes.wintypes.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w > 100 and h > 100:  # skip tiny/hidden windows
                    found["region"] = {
                        "left": rect.left, "top": rect.top,
                        "width": w, "height": h,
                    }
                    found["title"] = buf.value
        return True

    user32.EnumWindows(enum_cb, 0)
    if found:
        return found["region"], found["title"]

    return None, None


# ─── Recorder ────────────────────────────────────────────────────────

class GameplayRecorder:
    def __init__(self, fps=20):
        self.fps = fps
        self.interval = 1.0 / fps
        self._left = False
        self._right = False
        self._stop = False
        self._lock = threading.Lock()
        self.action_log = []

    def _action(self):
        with self._lock:
            if self._left and not self._right:
                return 1
            elif self._right and not self._left:
                return 2
            return 0

    def _on_press(self, key):
        with self._lock:
            try:
                if key == keyboard.Key.left:
                    self._left = True
                elif key == keyboard.Key.right:
                    self._right = True
                elif key == keyboard.Key.esc:
                    self._stop = True
            except:
                pass

    def _on_release(self, key):
        with self._lock:
            try:
                if key == keyboard.Key.left:
                    self._left = False
                elif key == keyboard.Key.right:
                    self._right = False
            except:
                pass

    def record(self, duration, output_prefix):
        # ── Find game window ──
        print("Looking for Super Hexagon window...")
        region, title = find_game_window()
        if region:
            print(f"  Found: \"{title}\" ({region['width']}x{region['height']})")
        else:
            print("  Game window not found!")
            print("  Make sure Super Hexagon is running in WINDOWED mode.")
            print("  Capturing full screen as fallback.\n")

        # ── Set up paths ──
        out_dir = os.path.dirname(output_prefix)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        video_path = f"{output_prefix}_video.avi"
        action_path = f"{output_prefix}_actions.csv"

        # ── Set up capture ──
        sct = mss.mss()
        monitor = region if region else sct.monitors[1]

        test = np.array(sct.grab(monitor))
        h, w = test.shape[:2]
        print(f"  Capture resolution: {w}x{h}")

        writer = cv2.VideoWriter(
            video_path,
            cv2.VideoWriter_fourcc(*"MJPG"),
            self.fps,
            (w, h),
        )
        if not writer.isOpened():
            print("\nERROR: Could not create video file!")
            print("Make sure you have write permissions in this folder.")
            input("\nPress Enter to exit...")
            return

        # ── Start keyboard listener ──
        listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        listener.start()

        # ── Countdown ──
        print(f"\n{'='*50}")
        print(f"  Recording: {duration} seconds")
        print(f"  Press ESC to stop early")
        print(f"{'='*50}")
        for i in range(3, 0, -1):
            print(f"  Starting in {i}... (switch to the game!)")
            time.sleep(1)
        print("\n  >>> RECORDING — PLAY THE GAME! <<<\n")

        # ── Main loop ──
        start = time.time()
        frames = 0
        last_print = start

        try:
            while not self._stop:
                t0 = time.time()
                elapsed = t0 - start
                if elapsed >= duration:
                    break

                img = np.array(sct.grab(monitor))
                bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                action = self._action()

                writer.write(bgr)
                self.action_log.append((frames, elapsed, action))
                frames += 1

                # Progress every 10s
                if t0 - last_print >= 10:
                    arrows = {0: " ", 1: "<", 2: ">"}
                    bar_len = int(50 * elapsed / duration)
                    bar = "#" * bar_len + "-" * (50 - bar_len)
                    print(f"  [{bar}] {elapsed:.0f}s/{duration}s  [{arrows[action]}]")
                    last_print = t0

                dt = time.time() - t0
                if dt < self.interval:
                    time.sleep(self.interval - dt)

        except KeyboardInterrupt:
            pass
        finally:
            listener.stop()
            writer.release()

        total = time.time() - start

        # ── Save actions ──
        with open(action_path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "timestamp", "action"])
            wr.writerows(self.action_log)

        # ── Summary ──
        acts = [a for _, _, a in self.action_log]
        n = max(len(acts), 1)
        vid_size = os.path.getsize(video_path) / 1024 / 1024
        csv_size = os.path.getsize(action_path) / 1024

        print(f"\n{'='*50}")
        print(f"  DONE!")
        print(f"  Duration:  {total:.1f}s")
        print(f"  Frames:    {frames} ({frames/max(total,1):.1f} fps)")
        print(f"  Actions:   nothing={acts.count(0)} left={acts.count(1)} right={acts.count(2)}")
        print(f"")
        print(f"  Saved files:")
        print(f"    {video_path}  ({vid_size:.1f} MB)")
        print(f"    {action_path}  ({csv_size:.0f} KB)")
        print(f"")
        print(f"  >>> Send the entire 'recordings' folder back! <<<")
        print(f"{'='*50}")


# ─── Main ────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("  Super Hexagon Gameplay Recorder")
    print("=" * 50)
    print()

    # ── Check for game ──
    region, title = find_game_window()
    if not region:
        print("Super Hexagon window not detected!")
        print()
        print("Please make sure:")
        print("  1. Super Hexagon is running")
        print("  2. The game is in WINDOWED mode (not fullscreen)")
        print("  3. The game window is visible on screen")
        print()
        resp = input("Continue anyway with full-screen capture? (y/n): ").strip().lower()
        if resp != "y":
            print("Exiting. Start the game and try again!")
            input("\nPress Enter to close...")
            return
    else:
        print(f"Game found: \"{title}\"")

    # ── Ask for duration ──
    print()
    print("How long do you want to record?")
    print("  1) 2 minutes   (quick test)")
    print("  2) 5 minutes   (good amount)")
    print("  3) 10 minutes  (lots of data)")
    print("  4) Custom")
    print()
    choice = input("Pick 1-4 [default=2]: ").strip() or "2"

    durations = {"1": 120, "2": 300, "3": 600}
    if choice in durations:
        duration = durations[choice]
    else:
        try:
            duration = int(input("Enter seconds: ").strip())
        except ValueError:
            duration = 300

    # ── Quick test ──
    print()
    print("Quick test: press LEFT and RIGHT arrow keys now...")
    print("(Checking keyboard monitoring works)")

    test_ok = {"left": False, "right": False}

    def test_press(key):
        try:
            if key == keyboard.Key.left:
                test_ok["left"] = True
                print("  LEFT  detected!")
            elif key == keyboard.Key.right:
                test_ok["right"] = True
                print("  RIGHT detected!")
        except:
            pass

    test_listener = keyboard.Listener(on_press=test_press)
    test_listener.start()

    deadline = time.time() + 8
    while time.time() < deadline:
        if test_ok["left"] and test_ok["right"]:
            break
        time.sleep(0.1)
    test_listener.stop()

    if test_ok["left"] and test_ok["right"]:
        print("  Keyboard monitoring works!\n")
    else:
        print("  Warning: couldn't detect arrow keys.")
        print("  Recording will still work, but make sure to")
        print("  use LEFT/RIGHT arrow keys during gameplay.\n")

    # ── Start recording ──
    ts = time.strftime("%Y%m%d_%H%M%S")
    prefix = f"recordings/session_{ts}"

    recorder = GameplayRecorder(fps=20)
    recorder.record(duration=duration, output_prefix=prefix)

    print()
    input("Press Enter to close...")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        input("\nPress Enter to close...")
