"""Rule-based heuristic agent for Super Hexagon.

Works directly on the cartesian game frame (not polar).
Scans rings around the hexagon center to find:
1. The player triangle (small bright spot just outside hexagon)
2. Approaching walls (bright bars at larger radii)
Then steers toward the nearest gap in the walls.
"""

import sys
import os
import time
import math

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from capture.screen_capture import ScreenCapture
from capture.window_finder import focus_game_window
from input.controller import GameController
from processing.frame_processor import FrameProcessor
from processing.state_detector import StateDetector

# Pre-compute angle lookup tables
NUM_ANGLES = 128  # Angular resolution (matching polar width)
ANGLES_RAD = np.linspace(0, 2 * math.pi, NUM_ANGLES, endpoint=False)
COS_TABLE = np.cos(ANGLES_RAD)
SIN_TABLE = np.sin(ANGLES_RAD)


class HeuristicAgent:

    def __init__(self, config):
        self.config = config
        self.screen_capture = ScreenCapture()
        self.controller = GameController(use_global=False)
        self.frame_processor = FrameProcessor(
            obs_width=config.OBS_WIDTH,
            obs_height=config.OBS_HEIGHT,
            center=config.POLAR_CENTER,
        )
        self.state_detector = StateDetector(
            flash_intensity_threshold=config.FLASH_INTENSITY_THRESHOLD,
            flash_std_threshold=config.FLASH_STD_THRESHOLD,
        )
        self.action_interval = 1.0 / config.ACTIONS_PER_SECOND
        self.N = NUM_ANGLES

        # Will be set on first frame
        self.cx = None
        self.cy = None
        self.r_hex = None  # Hexagon edge radius

    def _init_geometry(self, gray):
        """Find hexagon center and edge radius from the game frame."""
        h, w = gray.shape
        self.cx, self.cy = w // 2, h // 2

        # Scan outward to find hex boundary: look for where std jumps
        # (hex interior is alternating pattern, boundary is a bright ring)
        for r in range(30, min(self.cx, self.cy) - 10):
            xs = np.clip((self.cx + r * COS_TABLE).astype(int), 0, w - 1)
            ys = np.clip((self.cy + r * SIN_TABLE).astype(int), 0, h - 1)
            vals = gray[ys, xs].astype(float)
            # The hex outline ring has high max with localized brightness
            if r > 50 and vals.max() > 180 and vals.std() > 40:
                self.r_hex = r
                break
        else:
            self.r_hex = 140  # fallback

    def _ring_sample(self, gray, radius):
        """Sample brightness at NUM_ANGLES points around a ring."""
        h, w = gray.shape
        xs = np.clip((self.cx + radius * COS_TABLE).astype(int), 0, w - 1)
        ys = np.clip((self.cy + radius * SIN_TABLE).astype(int), 0, h - 1)
        return gray[ys, xs].astype(np.float32)

    def _ring_sample_multi(self, gray, r_start, r_end, n_rings=5):
        """Sample multiple rings and take max (catches walls at any radius)."""
        h, w = gray.shape
        result = np.zeros(self.N, dtype=np.float32)
        for r in np.linspace(r_start, r_end, n_rings):
            xs = np.clip((self.cx + r * COS_TABLE).astype(int), 0, w - 1)
            ys = np.clip((self.cy + r * SIN_TABLE).astype(int), 0, h - 1)
            vals = gray[ys, xs].astype(np.float32)
            result = np.maximum(result, vals)
        return result

    def choose_action(self, gray):
        """Decide action from cropped grayscale game frame."""
        if self.cx is None:
            self._init_geometry(gray)

        r_hex = self.r_hex

        # === 1. Find player: scan ring just outside hexagon ===
        # Player triangle extends from hex edge outward, try multiple rings
        player_ring = self._ring_sample_multi(gray, r_hex - 5, r_hex + 25, n_rings=6)

        # Smooth and find peak (player is brightest narrow feature)
        pk = np.pad(player_ring, (3, 3), mode='wrap')
        player_smooth = np.convolve(pk, np.ones(7) / 7, mode='valid')[:self.N]
        player_angle_idx = int(np.argmax(player_smooth))

        # === 2. Detect walls: scan rings further out ===
        # Near walls (about to hit): r_hex+20 to r_hex+80
        near_walls = self._ring_sample_multi(gray, r_hex + 20, r_hex + 80, n_rings=8)
        # Far walls (approaching): r_hex+80 to r_hex+160
        far_walls = self._ring_sample_multi(gray, r_hex + 80, r_hex + 160, n_rings=6)

        # Combine: near walls matter more
        wall_signal = near_walls * 0.7 + far_walls * 0.3

        # Smooth wall signal
        wk = np.pad(wall_signal, (3, 3), mode='wrap')
        wall_smooth = np.convolve(wk, np.ones(7) / 7, mode='valid')[:self.N]

        # === 3. Find the gap (lowest wall brightness) ===
        # Threshold for "wall present"
        wall_thresh = 120  # Walls are bright (180-255), gaps are dark (40-80)
        is_wall = wall_smooth > wall_thresh

        # Find widest gap (circular)
        ext = np.concatenate([~is_wall, ~is_wall])
        best_start, best_len = 0, 0
        curr_start, curr_len = 0, 0
        for i in range(len(ext)):
            if ext[i]:
                if curr_len == 0:
                    curr_start = i
                curr_len += 1
                if curr_len > best_len:
                    best_len = curr_len
                    best_start = curr_start
            else:
                curr_len = 0
        best_len = min(best_len, self.N)
        gap_center = (best_start + best_len // 2) % self.N

        # === 4. Check threat at player position ===
        window = 5
        p_indices = [(player_angle_idx + i) % self.N for i in range(-window, window + 1)]
        threat = np.mean([wall_smooth[i] for i in p_indices])

        if threat < 80:
            # Check far walls too
            f_threat = np.mean([far_walls[i] for i in p_indices])
            if f_threat < 80:
                return 0  # Safe

        # === 5. Steer toward gap ===
        diff = (gap_center - player_angle_idx) % self.N
        if diff == 0:
            return 0
        # In OpenCV warpPolar: increasing angle = clockwise = right arrow
        if diff <= self.N // 2:
            return 2  # right (clockwise toward gap)
        else:
            return 1  # left (counter-clockwise toward gap)

    def run(self, max_duration=300):
        hz = self.config.ACTIONS_PER_SECOND
        print(f"Heuristic Agent — {hz} Hz (cartesian ring scan)")

        focus_game_window()
        time.sleep(0.5)
        self.controller.press_space()
        time.sleep(self.config.LEVEL_LOAD_DELAY)

        episode = 0
        episode_start = time.time()
        total_start = time.time()
        step_count = 0
        grace_steps = int(1.5 * hz)
        action_counts = {0: 0, 1: 0, 2: 0}
        best_survival = 0.0
        survivals = []

        print("Running... Ctrl+C to stop.\n")

        try:
            while time.time() - total_start < max_duration:
                step_start = time.time()

                frame = self.screen_capture.grab_frame()
                gray = self.frame_processor.get_grayscale(frame)

                if step_count >= grace_steps:
                    state = self.state_detector.detect_state(gray)
                    if state == StateDetector.GAME_OVER:
                        survival = time.time() - episode_start
                        survivals.append(survival)
                        if survival > best_survival:
                            best_survival = survival
                        episode += 1

                        recent = survivals[-10:]
                        print(
                            f"  Ep {episode}: {survival:.1f}s | "
                            f"mean(10): {np.mean(recent):.1f}s | "
                            f"best: {best_survival:.1f}s | "
                            f"L={action_counts[1]} R={action_counts[2]} N={action_counts[0]}"
                        )

                        self.controller.release_all()
                        time.sleep(0.3)
                        self.controller.press_space()
                        time.sleep(self.config.LEVEL_LOAD_DELAY)
                        self.state_detector.reset()
                        episode_start = time.time()
                        step_count = 0
                        action_counts = {0: 0, 1: 0, 2: 0}

                        if episode % 5 == 0:
                            focus_game_window()
                            time.sleep(0.1)
                        continue

                action = self.choose_action(gray)
                action_counts[action] = action_counts.get(action, 0) + 1
                self.controller.perform_action(action)
                step_count += 1

                elapsed = time.time() - step_start
                sleep_time = self.action_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            self.controller.release_all()

        print(f"\n=== Results ({len(survivals)} episodes) ===")
        if survivals:
            print(f"  Mean: {np.mean(survivals):.1f}s | Best: {best_survival:.1f}s | Median: {np.median(survivals):.1f}s")


if __name__ == "__main__":
    config = Config()
    agent = HeuristicAgent(config)
    agent.run(max_duration=300)
