"""Game state detection for Super Hexagon.

Detection methods:
1. Death flash: screen goes uniformly bright (mean ~255, std ~0) — instant
2. Game-over screen: high std (>48) from overlaid text on rotating background.
   Normal gameplay std is 15-35; game-over screen std is 55-58.

Observed values:
  - Death flash: mean=255, std=0
  - Normal gameplay: mean=43-79, std=15-35
  - Game-over screen: mean=55-61, std=55-58 (text overlay creates high contrast)
"""

import numpy as np


class StateDetector:
    MENU = 0
    PLAYING = 1
    GAME_OVER = 2

    STATE_NAMES = {0: "MENU", 1: "PLAYING", 2: "GAME_OVER"}

    def __init__(
        self,
        flash_intensity_threshold=180,
        flash_std_threshold=40,
        gameover_std_threshold=48,
        gameover_confirm_count=4,
        **kwargs,
    ):
        """
        Args:
            flash_intensity_threshold: Mean intensity for death flash detection.
            flash_std_threshold: Max std for death flash detection.
            gameover_std_threshold: Min std that indicates game-over screen.
                Gameplay std is typically 15-35; game-over is 55+.
            gameover_confirm_count: Consecutive high-std frames to confirm game-over.
        """
        self.flash_intensity_threshold = flash_intensity_threshold
        self.flash_std_threshold = flash_std_threshold
        self.gameover_std_threshold = gameover_std_threshold
        self.gameover_confirm_count = gameover_confirm_count

        self.current_state = self.MENU
        self.high_std_count = 0

    def detect_state(self, frame_gray):
        """Detect the current game state from a grayscale frame."""
        mean_intensity = np.mean(frame_gray)
        std_intensity = np.std(frame_gray)

        # Method 1: Death flash (instant detection)
        if (
            mean_intensity > self.flash_intensity_threshold
            and std_intensity < self.flash_std_threshold
        ):
            self.current_state = self.GAME_OVER
            self.high_std_count = 0
            return self.GAME_OVER

        # If already game over, stay there until reset
        if self.current_state == self.GAME_OVER:
            return self.GAME_OVER

        # Method 2: Game-over screen via high std from text overlay
        # During gameplay, std is 15-35. Game-over screen with text has std 55+.
        if self.current_state == self.PLAYING:
            if std_intensity > self.gameover_std_threshold:
                self.high_std_count += 1
                if self.high_std_count >= self.gameover_confirm_count:
                    self.current_state = self.GAME_OVER
                    return self.GAME_OVER
            else:
                self.high_std_count = 0

        return self.current_state

    def reset(self):
        """Reset detector state for a new episode. Sets state to PLAYING."""
        self.current_state = self.PLAYING
        self.high_std_count = 0

    def is_game_over(self):
        return self.current_state == self.GAME_OVER

    def is_playing(self):
        return self.current_state == self.PLAYING
