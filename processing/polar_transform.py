"""Polar coordinate transform for Super Hexagon frames.

Converts the radial game view into a linearized representation where:
- X-axis = angle around the hexagon (0-360 degrees)
- Y-axis = distance from center (center at top, edge at bottom)
- Walls from any direction appear as horizontal bars
- The game effectively becomes a side-scroller
"""

import cv2
import numpy as np


def cartesian_to_polar(frame, center, max_radius, output_size=(256, 64)):
    """Transform a game frame from Cartesian to polar coordinates.

    Args:
        frame: Grayscale or binary frame (any shape).
        center: (cx, cy) center of the hexagon in pixel coordinates.
        max_radius: Maximum radius to capture (pixels from center to edge).
        output_size: (width, height) = (angular_bins, radial_bins).
                     width maps 360 degrees, height maps 0 to max_radius.

    Returns:
        Polar image of shape (height, width) where:
        - Columns represent angles around the hexagon
        - Rows represent distance from center (row 0 = center, last row = edge)
    """
    polar = cv2.warpPolar(
        frame,
        dsize=output_size,
        center=center,
        maxRadius=max_radius,
        flags=cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR,
    )
    # warpPolar outputs (height=radial, width=angular) but with radius
    # increasing downward. Flip so that the edge (where walls come from)
    # is at the top and center is at the bottom — walls "fall down" toward
    # the player at the bottom.
    polar = cv2.flip(polar, 0)
    return polar


def find_hexagon_center(frame_gray):
    """Estimate the center of the hexagon in a grayscale frame.

    The center hexagon is typically the darkest region in the middle
    of the frame. We find the centroid of the darkest connected region
    near the frame center.

    Args:
        frame_gray: Grayscale frame.

    Returns:
        (cx, cy) tuple of the estimated center coordinates.
    """
    h, w = frame_gray.shape[:2]

    # Default: geometric center of the frame
    cx, cy = w // 2, h // 2

    # Create a mask for the center region (inner 30% of the frame)
    mask = np.zeros_like(frame_gray)
    r = min(h, w) // 6
    cv2.circle(mask, (cx, cy), r, 255, -1)

    # Find the darkest point within the center region
    masked = frame_gray.copy()
    masked[mask == 0] = 255  # ignore outside
    min_val, _, min_loc, _ = cv2.minMaxLoc(masked)

    # Use a small region around the darkest point to find centroid
    _, thresh = cv2.threshold(frame_gray, int(min_val + 30), 255, cv2.THRESH_BINARY_INV)
    thresh = cv2.bitwise_and(thresh, mask)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

    return (cx, cy)
