"""Test screen capture: verify permissions and display captured frames."""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from capture.window_finder import find_game_window, list_windows
from capture.screen_capture import ScreenCapture


def main():
    print("=== Screen Capture Test ===\n")

    # Step 1: List all windows
    print("Visible windows:")
    for w in list_windows():
        print(f"  [{w['owner']}] {w['name']} — {w['bounds']}")
    print()

    # Step 2: Find game window
    window = find_game_window()
    if window is None:
        print("ERROR: Super Hexagon window not found!")
        print("Make sure the game is running and visible.")
        return
    print(f"Found game window: {window}\n")

    # Step 3: Capture frames and measure FPS
    print("Capturing frames... (press 'q' in the window to quit)")
    cap = ScreenCapture(region=window)

    frame_times = []
    for i in range(300):  # Capture up to 300 frames
        t0 = time.time()
        frame = cap.grab_frame()
        t1 = time.time()
        frame_times.append(t1 - t0)

        # Display the captured frame (scaled down for display)
        h, w = frame.shape[:2]
        display = cv2.resize(frame, (w // 2, h // 2))
        fps = 1.0 / np.mean(frame_times[-30:]) if frame_times else 0
        cv2.putText(
            display, f"FPS: {fps:.1f} | Frame: {i}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
        )
        cv2.imshow("Screen Capture Test", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()

    # Print stats
    avg_fps = 1.0 / np.mean(frame_times)
    print(f"\nCapture stats:")
    print(f"  Frames captured: {len(frame_times)}")
    print(f"  Average FPS: {avg_fps:.1f}")
    print(f"  Frame shape: {frame.shape}")
    print(f"  Min/Max capture time: {min(frame_times)*1000:.1f}ms / {max(frame_times)*1000:.1f}ms")


if __name__ == "__main__":
    main()
