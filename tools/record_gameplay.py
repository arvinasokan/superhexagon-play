"""Record human gameplay for behavior cloning.

Captures (polar_frame_stack, action) pairs while the human plays Super Hexagon.
- Listens for left/right arrow keys via pynput (read-only, doesn't inject)
- Captures screen frames at the configured rate
- Saves stacked polar frame observations (N, FRAME_STACK, H, W) uint8 + actions

Usage:
    python tools/record_gameplay.py [--output data/demo_mac.npz] [--duration 120]

Controls:
    - Play the game normally using left/right arrow keys
    - Press ESC to stop recording early
    - The recorder just observes your inputs, it doesn't interfere
"""

import os
import sys
import time
import argparse
import threading
from collections import deque

import numpy as np

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from capture.screen_capture import ScreenCapture
from processing.frame_processor import FrameProcessor
from processing.state_detector import StateDetector

# pynput for READ-ONLY keyboard monitoring (not injection)
from pynput import keyboard


class GameplayRecorder:
    """Records human gameplay as (polar_frame_stack, action) pairs."""

    def __init__(self, config, fps=20):
        self.config = config
        self.fps = fps
        self.interval = 1.0 / fps

        # Components
        self.screen_capture = ScreenCapture()
        self.frame_processor = FrameProcessor(
            obs_width=config.OBS_WIDTH,
            obs_height=config.OBS_HEIGHT,
            center=config.POLAR_CENTER,
        )
        self.state_detector = StateDetector(
            flash_intensity_threshold=config.FLASH_INTENSITY_THRESHOLD,
            flash_std_threshold=config.FLASH_STD_THRESHOLD,
        )

        # Frame stack of polar images
        self.frame_stack = deque(maxlen=config.FRAME_STACK)

        # Current action state (read by capture thread)
        self._current_action = 0  # 0=nothing, 1=left, 2=right
        self._left_pressed = False
        self._right_pressed = False
        self._stop = False

        # Recorded data
        self.observations = []
        self.actions = []
        self.timestamps = []

    def _on_key_press(self, key):
        try:
            if key == keyboard.Key.left:
                self._left_pressed = True
            elif key == keyboard.Key.right:
                self._right_pressed = True
            elif key == keyboard.Key.esc:
                self._stop = True
        except AttributeError:
            pass
        self._update_action()

    def _on_key_release(self, key):
        try:
            if key == keyboard.Key.left:
                self._left_pressed = False
            elif key == keyboard.Key.right:
                self._right_pressed = False
        except AttributeError:
            pass
        self._update_action()

    def _update_action(self):
        if self._left_pressed and not self._right_pressed:
            self._current_action = 1
        elif self._right_pressed and not self._left_pressed:
            self._current_action = 2
        else:
            self._current_action = 0  # Nothing or both pressed

    def record(self, duration=120):
        """Record gameplay for the specified duration (seconds).

        Args:
            duration: Maximum recording duration in seconds.

        Returns:
            Tuple of (observations, actions) numpy arrays.
            observations shape: (N, FRAME_STACK, OBS_HEIGHT, OBS_WIDTH) uint8
            actions shape: (N,) int
        """
        print(f"Recording gameplay for up to {duration}s...")
        print(f"  Frame rate: {self.fps} Hz")
        print(f"  Polar frame size: ({self.config.OBS_HEIGHT}, {self.config.OBS_WIDTH})")
        print(f"  Frame stack: {self.config.FRAME_STACK}")
        print(f"  Observation shape: ({self.config.FRAME_STACK}, {self.config.OBS_HEIGHT}, {self.config.OBS_WIDTH})")
        print()
        print("  Play the game normally! Press ESC to stop early.")
        print("  Recording starts in 3 seconds...")
        time.sleep(3)
        print("  GO! Recording...")
        print()

        # Start keyboard listener (read-only)
        listener = keyboard.Listener(
            on_press=self._on_key_press,
            on_release=self._on_key_release,
        )
        listener.start()

        # Initialize frame stack with first polar frame
        frame = self.screen_capture.grab_frame()
        polar = self.frame_processor.process(frame)
        for _ in range(self.config.FRAME_STACK):
            self.frame_stack.append(polar)

        start_time = time.time()
        step_count = 0
        last_print = start_time

        try:
            while not self._stop:
                step_start = time.time()
                elapsed = step_start - start_time

                if elapsed >= duration:
                    break

                # Capture frame
                frame = self.screen_capture.grab_frame()
                gray = self.frame_processor.get_grayscale(frame)

                # Check for death (skip recording death/menu frames)
                state = self.state_detector.detect_state(gray)
                if state == StateDetector.GAME_OVER:
                    time.sleep(0.1)
                    self.state_detector.reset()
                    # Re-initialize frame stack after death
                    frame = self.screen_capture.grab_frame()
                    polar = self.frame_processor.process(frame)
                    for _ in range(self.config.FRAME_STACK):
                        self.frame_stack.append(polar)
                    continue

                # Get polar frame and update stack
                polar = self.frame_processor.process(frame)
                self.frame_stack.append(polar)

                # Record stacked observation + action
                obs = np.stack(list(self.frame_stack), axis=0).astype(np.uint8)
                action = self._current_action

                self.observations.append(obs)
                self.actions.append(action)
                self.timestamps.append(elapsed)

                step_count += 1

                # Print progress every 5 seconds
                if step_start - last_print >= 5.0:
                    action_names = {0: "none", 1: "left", 2: "right"}
                    print(
                        f"  [{elapsed:.0f}s] {step_count} frames | "
                        f"action: {action_names[action]}"
                    )
                    last_print = step_start

                # Maintain frame rate
                step_elapsed = time.time() - step_start
                sleep_time = self.interval - step_elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        finally:
            listener.stop()

        print()
        print(f"Recording complete!")
        print(f"  Total frames: {step_count}")
        print(f"  Duration: {time.time() - start_time:.1f}s")
        print(f"  Action distribution:")
        actions_arr = np.array(self.actions)
        for a, name in [(0, "nothing"), (1, "left"), (2, "right")]:
            count = np.sum(actions_arr == a)
            pct = 100 * count / max(len(actions_arr), 1)
            print(f"    {name}: {count} ({pct:.1f}%)")

        return np.array(self.observations), np.array(self.actions)


def main():
    parser = argparse.ArgumentParser(description="Record Super Hexagon gameplay")
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="data/demo_mac.npz",
        help="Output file path (.npz)",
    )
    parser.add_argument(
        "--duration", "-d",
        type=int,
        default=120,
        help="Recording duration in seconds (default: 120)",
    )
    args = parser.parse_args()

    config = Config()
    recorder = GameplayRecorder(config, fps=config.ACTIONS_PER_SECOND)
    observations, actions = recorder.record(duration=args.duration)

    # Save
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez_compressed(
        args.output,
        observations=observations,
        actions=actions,
    )
    print(f"\nSaved to {args.output}")
    print(f"  Observations shape: {observations.shape}")
    print(f"  Actions shape: {actions.shape}")


if __name__ == "__main__":
    main()
