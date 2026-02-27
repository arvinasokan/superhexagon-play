"""Fast screen capture of the Super Hexagon game window using mss."""

import numpy as np
import mss

from capture.window_finder import find_game_window


class ScreenCapture:
    """Captures frames from the Super Hexagon game window."""

    def __init__(self, region=None, retina_scale=2):
        """
        Args:
            region: dict with 'top', 'left', 'width', 'height' (in points).
                    If None, auto-detects the game window.
            retina_scale: Pixel-to-point ratio (2 for Retina displays).
        """
        self.sct = mss.mss()
        self.retina_scale = retina_scale

        if region is None:
            region = find_game_window()
            if region is None:
                raise RuntimeError(
                    "Super Hexagon window not found. "
                    "Launch the game and ensure it is visible."
                )
        self.region = region
        # mss uses pixel coordinates on macOS Retina, but the monitor
        # dict needs point-based coordinates — mss handles scaling internally.
        self._monitor = {
            "top": self.region["top"],
            "left": self.region["left"],
            "width": self.region["width"],
            "height": self.region["height"],
        }

    def grab_frame(self):
        """Capture a single frame from the game window.

        Returns:
            numpy array of shape (H, W, 3) in BGR format.
            On Retina displays, H and W are 2x the logical window size.
        """
        img = self.sct.grab(self._monitor)
        # mss returns BGRA; drop alpha channel
        frame = np.array(img)[:, :, :3]
        return frame

    def update_region(self):
        """Re-detect the game window position (in case it moved)."""
        region = find_game_window()
        if region is not None:
            self.region = region
            self._monitor = {
                "top": region["top"],
                "left": region["left"],
                "width": region["width"],
                "height": region["height"],
            }
        return region is not None
