"""Gymnasium environment wrapping Super Hexagon for RL training.

Key design decisions (based on game analysis):
- Gap-tracking reward: rewards proximity to gap center, not just survival
- Action repeat with frame-skip: agent decides every 2-3 frames
- Cartesian ring scan for player/gap detection (proven in heuristic agent)
"""

import math
import time
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from capture.screen_capture import ScreenCapture
from capture.window_finder import focus_game_window
from input.controller import GameController
from processing.frame_processor import FrameProcessor
from processing.state_detector import StateDetector

# Pre-compute angle lookup for ring scanning
_NUM_SCAN = 128
_ANGLES = np.linspace(0, 2 * math.pi, _NUM_SCAN, endpoint=False)
_COS = np.cos(_ANGLES)
_SIN = np.sin(_ANGLES)


def _ring_max(gray, cx, cy, r_start, r_end, n_rings=5):
    """Sample max brightness across multiple rings at each angle."""
    h, w = gray.shape
    result = np.zeros(_NUM_SCAN, dtype=np.float32)
    for r in np.linspace(r_start, r_end, n_rings):
        xs = np.clip((cx + r * _COS).astype(int), 0, w - 1)
        ys = np.clip((cy + r * _SIN).astype(int), 0, h - 1)
        vals = gray[ys, xs].astype(np.float32)
        result = np.maximum(result, vals)
    return result


class SuperHexagonEnv(gym.Env):
    """Gymnasium environment for Super Hexagon.

    Observation: uint8 array of shape (FRAME_STACK, OBS_HEIGHT, OBS_WIDTH).
    Actions: 0 = do nothing, 1 = left, 2 = right.
    Reward: survival + gap-tracking (angular proximity to gap center).
    """

    metadata = {"render_modes": ["human"]}

    # Action repeat: execute chosen action for this many env ticks
    FRAME_SKIP = 2

    def __init__(self, config, render_mode=None):
        super().__init__()
        self.config = config
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(config.FRAME_STACK, config.OBS_HEIGHT, config.OBS_WIDTH),
            dtype=np.uint8,
        )

        # Components
        self.screen_capture = ScreenCapture()
        self.controller = GameController()
        self.frame_processor = FrameProcessor(
            obs_width=config.OBS_WIDTH,
            obs_height=config.OBS_HEIGHT,
            center=config.POLAR_CENTER,
        )
        self.state_detector = StateDetector(
            flash_intensity_threshold=config.FLASH_INTENSITY_THRESHOLD,
            flash_std_threshold=config.FLASH_STD_THRESHOLD,
        )

        self.frame_stack = deque(maxlen=config.FRAME_STACK)

        # Timing — base tick rate is ACTIONS_PER_SECOND,
        # but agent only decides every FRAME_SKIP ticks
        self.tick_interval = 1.0 / config.ACTIONS_PER_SECOND
        self.episode_start_time = None
        self.step_count = 0
        self.last_tick_time = None

        # Grace period and limits (in agent steps, not ticks)
        self.GRACE_STEPS = 30   # ~1.5s at 40Hz/2 frame-skip = 20 decisions/s
        self.MAX_EPISODE_STEPS = 2400  # 120s
        self.REFOCUS_INTERVAL = 200    # ~10s

        # Gap detection geometry (initialized on first frame)
        self._geo_cx = None
        self._geo_cy = None
        self._geo_r_hex = None

        # Gap-tracking reward params
        self.GAP_SIGMA = 0.3  # radians (~17 degrees)

    def _init_geometry(self, gray):
        """Find hexagon center and edge radius."""
        h, w = gray.shape
        self._geo_cx, self._geo_cy = w // 2, h // 2
        cx, cy = self._geo_cx, self._geo_cy
        # Scan outward to find hex boundary
        for r in range(30, min(cx, cy) - 10):
            xs = np.clip((cx + r * _COS).astype(int), 0, w - 1)
            ys = np.clip((cy + r * _SIN).astype(int), 0, h - 1)
            vals = gray[ys, xs].astype(float)
            if r > 50 and vals.max() > 180 and vals.std() > 40:
                self._geo_r_hex = r
                return
        self._geo_r_hex = 140  # fallback

    def _detect_player_and_gap(self, gray):
        """Detect player angle and gap center angle using ring scan.

        Returns (player_angle, gap_angle) in radians [0, 2*pi).
        """
        if self._geo_cx is None:
            self._init_geometry(gray)

        cx, cy, r = self._geo_cx, self._geo_cy, self._geo_r_hex

        # Player: brightest spot on ring just outside hexagon
        player_ring = _ring_max(gray, cx, cy, r - 5, r + 25, n_rings=6)
        pk = np.pad(player_ring, (3, 3), mode='wrap')
        player_smooth = np.convolve(pk, np.ones(7) / 7, mode='valid')[:_NUM_SCAN]
        player_idx = int(np.argmax(player_smooth))
        player_angle = _ANGLES[player_idx]

        # Walls: bright bars at larger radii
        near_walls = _ring_max(gray, cx, cy, r + 20, r + 80, n_rings=8)
        far_walls = _ring_max(gray, cx, cy, r + 80, r + 160, n_rings=6)
        wall_signal = near_walls * 0.7 + far_walls * 0.3
        wk = np.pad(wall_signal, (3, 3), mode='wrap')
        wall_smooth = np.convolve(wk, np.ones(7) / 7, mode='valid')[:_NUM_SCAN]

        # Find widest gap (lowest wall brightness, circular)
        is_wall = wall_smooth > 120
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
        best_len = min(best_len, _NUM_SCAN)
        gap_idx = (best_start + best_len // 2) % _NUM_SCAN
        gap_angle = _ANGLES[gap_idx]

        return player_angle, gap_angle

    def _angular_distance(self, a, b):
        """Shortest angular distance between two angles in radians."""
        d = abs(a - b) % (2 * math.pi)
        return min(d, 2 * math.pi - d)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.controller.release_all()
        focus_game_window()
        time.sleep(0.2)
        self.controller.press_space()
        time.sleep(self.config.LEVEL_LOAD_DELAY)
        self.state_detector.reset()

        # Re-detect geometry each episode
        self._geo_cx = None

        polar = self._get_polar()
        for _ in range(self.config.FRAME_STACK):
            self.frame_stack.append(polar)

        self.episode_start_time = time.time()
        self.step_count = 0
        self.last_tick_time = time.time()

        return self._stacked_obs(), {}

    def step(self, action):
        """Execute action with frame-skip (action repeat)."""
        if self.step_count > 0 and self.step_count % self.REFOCUS_INTERVAL == 0:
            focus_game_window()

        terminated = False
        truncated = False
        last_gray = None

        # Frame-skip: repeat action for FRAME_SKIP ticks
        for tick in range(self.FRAME_SKIP):
            self.controller.perform_action(int(action))

            elapsed = time.time() - self.last_tick_time
            sleep_time = self.tick_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            self.last_tick_time = time.time()

            frame = self.screen_capture.grab_frame()
            last_gray = self.frame_processor.get_grayscale(frame)

            # Game-over detection (skip during grace period)
            if self.step_count >= self.GRACE_STEPS:
                state = self.state_detector.detect_state(last_gray)
                if state == StateDetector.GAME_OVER:
                    terminated = True
                    break

            # Update polar frame stack on each tick
            polar = self.frame_processor.process(frame)
            self.frame_stack.append(polar)

        truncated = self.step_count >= self.MAX_EPISODE_STEPS

        # === Gap-tracking reward ===
        survival_time = time.time() - self.episode_start_time
        if terminated:
            reward = self.config.DEATH_PENALTY
            self.controller.release_all()
        elif truncated:
            reward = 0.5  # bonus for maxing out
            self.controller.release_all()
        else:
            # Detect player and gap positions
            if last_gray is not None:
                player_angle, gap_angle = self._detect_player_and_gap(last_gray)
                angular_err = self._angular_distance(player_angle, gap_angle)
            else:
                angular_err = math.pi  # worst case

            # reward = survival_bonus + gap_tracking
            alive_reward = 0.02
            gap_reward = 0.2 * math.exp(-(angular_err ** 2) / (self.GAP_SIGMA ** 2))
            reward = alive_reward + gap_reward

        self.step_count += 1

        info = {
            "survival_time": survival_time,
            "steps": self.step_count,
        }

        return self._stacked_obs(), reward, terminated, truncated, info

    def _get_polar(self):
        frame = self.screen_capture.grab_frame()
        return self.frame_processor.process(frame)

    def _stacked_obs(self):
        return np.stack(list(self.frame_stack), axis=0).astype(np.uint8)

    def close(self):
        self.controller.release_all()

    def render(self):
        pass
