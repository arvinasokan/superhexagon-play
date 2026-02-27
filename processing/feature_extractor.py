"""Extract compact features from polar-transformed game frames.

For each angular sector, computes the distance to the nearest wall
by finding sharp intensity transitions along the radial axis.
Outputs a 1D "radar" of wall distances suitable for MLP-based RL.
"""

import cv2
import numpy as np


class FeatureExtractor:
    """Extract wall distance features from polar game frames."""

    def __init__(self, num_sectors=36, gradient_threshold=25,
                 radial_min=0.05, radial_max=0.80):
        """
        Args:
            num_sectors: Number of angular sectors (like radar beams).
                36 = one every 10 degrees.
            gradient_threshold: Minimum absolute gradient magnitude to count
                as a wall edge.
            radial_min: Ignore the outermost portion (fraction of height).
                Avoids edge artifacts at the far boundary.
            radial_max: Ignore the innermost portion (fraction of height).
                The central hexagon boundary creates permanent edges at ~85-95%
                of the radial range — must be excluded to see actual walls.
        """
        self.num_sectors = num_sectors
        self.gradient_threshold = gradient_threshold
        self.radial_min = radial_min
        self.radial_max = radial_max

    def extract(self, polar_frame):
        """Extract wall distance features from a polar-transformed frame.

        Args:
            polar_frame: (H, W) uint8 polar image where:
                - W = angular bins (0-360 degrees)
                - H = radial bins (row 0 = far edge, last row = center/player)

        Returns:
            features: float32 array of shape (num_sectors,)
                Each value in [0, 1]:
                - 0.0 = no wall detected (safe)
                - close to 1.0 = wall very close to player (danger!)
        """
        h, w = polar_frame.shape
        sector_width = w / self.num_sectors

        # Define the valid radial scan region (exclude center hex and far edge)
        row_min = int(h * self.radial_min)
        row_max = int(h * self.radial_max)
        scan_h = row_max - row_min

        # Smooth to suppress noise, then compute radial gradient
        smoothed = cv2.GaussianBlur(polar_frame, (3, 3), 0)
        gradient = cv2.Sobel(smoothed, cv2.CV_64F, 0, 1, ksize=3)
        abs_gradient = np.abs(gradient)

        # Only look at the valid region
        scan_region = abs_gradient[row_min:row_max, :]

        features = np.zeros(self.num_sectors, dtype=np.float32)

        for i in range(self.num_sectors):
            col_start = int(i * sector_width)
            col_end = int((i + 1) * sector_width)

            # Average gradient across the sector columns
            sector_grad = scan_region[:, col_start:col_end].mean(axis=1)

            # Find rows where gradient exceeds absolute threshold
            wall_rows = np.where(sector_grad > self.gradient_threshold)[0]

            if len(wall_rows) > 0:
                # Closest wall = highest row index (closest to player)
                closest = wall_rows[-1]
                # Normalize to [0, 1] within the scan region
                features[i] = closest / scan_h
            # else: 0.0 (no wall)

        return features

    @property
    def feature_size(self):
        """Total number of features per frame."""
        return self.num_sectors
