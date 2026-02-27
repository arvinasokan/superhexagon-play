"""
=== Super Hexagon Gameplay Recorder (Windows) ===

Records gameplay video + keyboard actions for training an AI agent.
Just run this script, play the game, and send the output files back.

SETUP:
    pip install mss pynput opencv-python numpy

USAGE:
    python record_windows.py                  # Record for 2 minutes
    python record_windows.py -d 300           # Record for 5 minutes
    python record_windows.py -o my_session    # Custom output name

WHILE RECORDING:
    - Play Super Hexagon normally with arrow keys
    - Press ESC to stop recording early
    - The script just watches — it won't interfere with your gameplay

OUTPUT:
    recordings/<name>_video.avi   — gameplay video
    recordings/<name>_actions.csv — timestamped keyboard actions
    Send BOTH files back!
"""

import os
import sys
import csv
import time
import ctypes
import ctypes.wintypes
import argparse
import threading

import cv2
import mss
import numpy as np
from pynput import keyboard


# ─── Window Detection ───────────────────────────────────────────────

def find_game_window():
    """Find Super Hexagon window on Windows using Win32 API."""
    user32 = ctypes.windll.user32

    # Try common window titles
    titles = ["Super Hexagon", "SuperHexagon"]
    for title in titles:
        hwnd = user32.FindWindowW(None, title)
        if hwnd:
            rect = ctypes.wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            region = {
                "left": rect.left,
                "top": rect.top,
                "width": rect.right - rect.left,
                "height": rect.bottom - rect.top,
            }
            print(f"  Found game window: {region['width']}x{region['height']} at ({region['left']}, {region['top']})")
            return region

    # Fallback: enumerate all windows looking for "hexagon"
    found = {}

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int))
    def enum_callback(hwnd, _):
        length = user32.GetWindowTextLengthW(hwnd)
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value
            if "hexagon" in title.lower():
                rect = ctypes.wintypes.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                found["region"] = {
                    "left": rect.left,
                    "top": rect.top,
                    "width": rect.right - rect.left,
                    "height": rect.bottom - rect.top,
                }
                found["title"] = title
        return True

    user32.EnumWindows(enum_callback, 0)

    if found:
        print(f"  Found window '{found['title']}': {found['region']['width']}x{found['region']['height']}")
        return found["region"]

    return None


# ─── Recorder ────────────────────────────────────────────────────────

class GameplayRecorder:
    def __init__(self, fps=20):
        self.fps = fps
        self.interval = 1.0 / fps

        # Keyboard state
        self._left = False
        self._right = False
        self._stop = False
        self._lock = threading.Lock()

        # Recorded actions: list of (frame_idx, timestamp, action)
        self.action_log = []

    def _current_action(self):
        with self._lock:
            if self._left and not self._right:
                return 1  # left
            elif self._right and not self._left:
                return 2  # right
            else:
                return 0  # nothing (or both)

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

    def record(self, duration=120, output_prefix="recordings/session"):
        """Record gameplay video + actions."""

        # Find game window
        print("\nLooking for Super Hexagon window...")
        region = find_game_window()
        if region is None:
            print("  Could not find Super Hexagon window!")
            print("  Make sure the game is running and visible.")
            print("  Falling back to full primary monitor capture.")
            region = None  # mss will capture full screen

        # Set up output directory
        out_dir = os.path.dirname(output_prefix)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        video_path = f"{output_prefix}_video.avi"
        action_path = f"{output_prefix}_actions.csv"

        # Set up screen capture
        sct = mss.mss()
        if region:
            monitor = region
        else:
            monitor = sct.monitors[1]  # Primary monitor

        # Capture one test frame to get dimensions
        test_frame = np.array(sct.grab(monitor))
        h, w = test_frame.shape[:2]
        print(f"  Capture size: {w}x{h}")

        # Set up video writer
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(video_path, fourcc, self.fps, (w, h))
        if not writer.isOpened():
            print("ERROR: Could not open video writer!")
            return

        # Start keyboard listener
        listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        listener.start()

        print(f"\n{'='*50}")
        print(f"  RECORDING for up to {duration}s")
        print(f"  Video: {video_path}")
        print(f"  Actions: {action_path}")
        print(f"  FPS: {self.fps}")
        print(f"  Press ESC to stop early")
        print(f"{'='*50}")
        print(f"\n  Starting in 3 seconds — switch to the game!")
        time.sleep(3)
        print("  >>> RECORDING NOW — PLAY! <<<\n")

        start_time = time.time()
        frame_idx = 0
        last_status = start_time

        try:
            while not self._stop:
                step_start = time.time()
                elapsed = step_start - start_time

                if elapsed >= duration:
                    break

                # Grab frame
                img = np.array(sct.grab(monitor))
                # mss gives BGRA, convert to BGR for OpenCV
                frame_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

                # Get current action
                action = self._current_action()

                # Write frame
                writer.write(frame_bgr)

                # Log action
                self.action_log.append((frame_idx, elapsed, action))

                frame_idx += 1

                # Status every 10 seconds
                if step_start - last_status >= 10:
                    action_names = {0: "·", 1: "←", 2: "→"}
                    print(f"  [{elapsed:5.1f}s] {frame_idx} frames  action: {action_names[action]}")
                    last_status = step_start

                # Maintain frame rate
                step_time = time.time() - step_start
                sleep = self.interval - step_time
                if sleep > 0:
                    time.sleep(sleep)

        except KeyboardInterrupt:
            pass
        finally:
            listener.stop()
            writer.release()

        total_time = time.time() - start_time

        # Save action log
        with open(action_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "timestamp", "action"])
            w.writerows(self.action_log)

        # Print summary
        actions = [a for _, _, a in self.action_log]
        n = len(actions)
        print(f"\n{'='*50}")
        print(f"  RECORDING COMPLETE!")
        print(f"  Duration: {total_time:.1f}s")
        print(f"  Frames: {frame_idx}")
        print(f"  Actual FPS: {frame_idx / max(total_time, 1):.1f}")
        print(f"  Action distribution:")
        for a, name in [(0, "nothing"), (1, "left"), (2, "right")]:
            c = actions.count(a)
            print(f"    {name:>7}: {c:5d} ({100*c/max(n,1):.1f}%)")
        print(f"\n  Files saved:")
        print(f"    {video_path} ({os.path.getsize(video_path)/1024/1024:.1f} MB)")
        print(f"    {action_path} ({os.path.getsize(action_path)/1024:.0f} KB)")
        print(f"\n  >>> Send BOTH files back! <<<")
        print(f"{'='*50}")


# ─── Main ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Record Super Hexagon gameplay (video + keyboard actions)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-d", "--duration",
        type=int,
        default=120,
        help="Recording duration in seconds (default: 120)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output name prefix (default: session_<timestamp>)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=20,
        help="Capture frame rate (default: 20)",
    )
    args = parser.parse_args()

    if args.output is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        args.output = f"recordings/session_{ts}"
    elif not args.output.startswith("recordings/"):
        args.output = f"recordings/{args.output}"

    print("=" * 50)
    print("  Super Hexagon Gameplay Recorder")
    print("  ─────────────────────────────────")
    print(f"  Duration: {args.duration}s")
    print(f"  FPS: {args.fps}")
    print("=" * 50)

    recorder = GameplayRecorder(fps=args.fps)
    recorder.record(duration=args.duration, output_prefix=args.output)
