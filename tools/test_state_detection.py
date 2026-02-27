"""Test game state detection in real time.

Captures frames and overlays the detected state (MENU/PLAYING/GAME_OVER).
Play the game and die to verify detection is working.
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from capture.screen_capture import ScreenCapture
from processing.frame_processor import FrameProcessor
from processing.state_detector import StateDetector
from config import Config


def main():
    print("=== State Detection Test ===\n")
    print("Play the game normally. The overlay shows the detected state.")
    print("Press 'q' to quit.\n")

    config = Config()
    cap = ScreenCapture()
    proc = FrameProcessor(obs_width=config.OBS_WIDTH, obs_height=config.OBS_HEIGHT)
    detector = StateDetector(
        flash_intensity_threshold=config.FLASH_INTENSITY_THRESHOLD,
        flash_std_threshold=config.FLASH_STD_THRESHOLD,
        motion_threshold=config.MOTION_THRESHOLD,
        playing_confirm_frames=config.PLAYING_CONFIRM_FRAMES,
    )

    state_colors = {
        StateDetector.MENU: (128, 128, 128),      # Gray
        StateDetector.PLAYING: (0, 255, 0),        # Green
        StateDetector.GAME_OVER: (0, 0, 255),      # Red
    }

    episode_start = None
    while True:
        frame_bgr = cap.grab_frame()
        gray = proc.get_grayscale(frame_bgr)
        state = detector.detect_state(gray)

        # Track survival time
        if state == StateDetector.PLAYING and episode_start is None:
            episode_start = time.time()
        elif state == StateDetector.GAME_OVER and episode_start is not None:
            survival = time.time() - episode_start
            print(f"  Died! Survival time: {survival:.2f}s")
            episode_start = None

        # Display with overlay
        h, w = frame_bgr.shape[:2]
        display = cv2.resize(frame_bgr, (w // 2, h // 2))
        state_name = StateDetector.STATE_NAMES[state]
        color = state_colors[state]

        # State label
        cv2.putText(
            display, f"State: {state_name}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
        )

        # Stats
        mean_i = np.mean(gray)
        std_i = np.std(gray)
        cv2.putText(
            display, f"Mean: {mean_i:.0f}  Std: {std_i:.0f}",
            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
        )

        if episode_start:
            elapsed = time.time() - episode_start
            cv2.putText(
                display, f"Time: {elapsed:.1f}s",
                (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
            )

        cv2.imshow("State Detection Test", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
