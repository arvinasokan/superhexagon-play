"""Frame preprocessing pipeline for Super Hexagon.

Pipeline: raw frame → crop game area → grayscale → polar transform
"""

import cv2
import numpy as np

from processing.polar_transform import cartesian_to_polar, find_hexagon_center


class FrameProcessor:
    """Processes raw game frames into observations suitable for the RL agent."""

    # Title bar height in pixels (macOS window chrome)
    TITLE_BAR_HEIGHT = 30

    def __init__(self, obs_width=256, obs_height=64, center=None):
        """
        Args:
            obs_width: Angular resolution (number of angle bins).
            obs_height: Radial resolution (number of distance bins).
            center: (cx, cy) override for hexagon center in the cropped frame.
                    If None, uses geometric center.
        """
        self.obs_width = obs_width
        self.obs_height = obs_height
        self.center = center
        self.max_radius = None
        self._initialized = False

    def _initialize(self, frame_gray):
        """Set center and radius from the cropped game frame."""
        h, w = frame_gray.shape[:2]

        if self.center is None:
            # The hexagon is roughly centered in the game area
            self.center = (w // 2, h // 2)

        cx, cy = self.center
        self.max_radius = int(min(cx, cy, w - cx, h - cy) * 0.90)
        self._initialized = True

    def process(self, frame_bgr):
        """Full processing pipeline: BGR frame → grayscale polar observation.

        Args:
            frame_bgr: Raw BGR frame from screen capture.

        Returns:
            Processed observation as uint8 array of shape (obs_height, obs_width).
        """
        gray = self.to_grayscale(frame_bgr)
        cropped = self.crop_game_area(gray)

        if not self._initialized:
            self._initialize(cropped)

        polar = self.polar_transform(cropped)
        return polar

    def to_grayscale(self, frame_bgr):
        """Convert BGR frame to grayscale."""
        if len(frame_bgr.shape) == 3:
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return frame_bgr

    def crop_game_area(self, frame_gray):
        """Crop to the game area: remove title bar, then crop to centered square."""
        h, w = frame_gray.shape[:2]

        # Remove macOS title bar at top
        game = frame_gray[self.TITLE_BAR_HEIGHT:, :]
        gh, gw = game.shape[:2]

        # Crop to centered square
        size = min(gh, gw)
        y_start = (gh - size) // 2
        x_start = (gw - size) // 2
        return game[y_start:y_start + size, x_start:x_start + size]

    def polar_transform(self, frame_gray):
        """Apply polar coordinate transform on grayscale frame."""
        polar = cartesian_to_polar(
            frame_gray,
            center=self.center,
            max_radius=self.max_radius,
            output_size=(self.obs_width, self.obs_height),
        )
        # CLAHE histogram equalization for cross-platform consistency
        # This normalizes intensity distributions so Windows and macOS
        # recordings produce similar-looking polar frames
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        polar = clahe.apply(polar)
        return polar

    def get_grayscale(self, frame_bgr):
        """Get cropped grayscale game frame (for state detection)."""
        gray = self.to_grayscale(frame_bgr)
        return self.crop_game_area(gray)
