"""Test feature extraction on synthetic polar images.

Creates fake polar images with known wall positions to verify
the feature extractor correctly detects wall distances.
"""

import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processing.feature_extractor import FeatureExtractor


def make_synthetic_polar(width=128, height=64, walls=None):
    """Create a synthetic polar image with walls at known positions.

    Args:
        width: Angular resolution
        height: Radial resolution (row 0 = far edge, last row = center/player)
        walls: List of (angle_start_deg, angle_end_deg, distance_fraction)
            distance_fraction: 0 = at edge (far), 1 = at center (close)
    """
    img = np.zeros((height, width), dtype=np.uint8)

    # Background: dark with some noise
    img[:] = 30
    img += np.random.randint(0, 10, img.shape, dtype=np.uint8)

    if walls is None:
        walls = []

    for angle_start, angle_end, dist_frac in walls:
        # Convert angle degrees to column range
        col_start = int(angle_start / 360 * width)
        col_end = int(angle_end / 360 * width)

        # Convert distance fraction to row
        # row 0 = edge (far), last row = center (close)
        # BUT the polar image is flipped, so row 0 = far edge
        # Wall at dist_frac means it's at row = dist_frac * height
        wall_row = int(dist_frac * height)

        # Draw wall as a bright horizontal bar (5 pixels thick)
        wall_thickness = 3
        row_start = max(0, wall_row - wall_thickness)
        row_end = min(height, wall_row + wall_thickness)

        # Handle wraparound
        if col_start < col_end:
            img[row_start:row_end, col_start:col_end] = 180
        else:
            img[row_start:row_end, col_start:] = 180
            img[row_start:row_end, :col_end] = 180

    return img


def test_synthetic():
    os.makedirs("debug_features", exist_ok=True)
    extractor = FeatureExtractor(num_sectors=36)

    print("Testing feature extraction on synthetic polar images\n")

    # Test 1: No walls
    print("Test 1: Empty (no walls)")
    img = make_synthetic_polar(walls=[])
    features = extractor.extract(img)
    cv2.imwrite("debug_features/synth_empty.png",
                cv2.resize(img, (512, 128), interpolation=cv2.INTER_NEAREST))
    print(f"  Features: max={features.max():.3f}, nonzero={np.count_nonzero(features)}")
    assert features.max() < 0.2, f"Expected no walls, got max={features.max()}"
    print("  PASS\n")

    # Test 2: Wall at the far edge (should be low distance value)
    print("Test 2: Wall at far edge (0-90 degrees, dist=0.1)")
    img = make_synthetic_polar(walls=[(0, 90, 0.1)])
    features = extractor.extract(img)
    cv2.imwrite("debug_features/synth_far_wall.png",
                cv2.resize(img, (512, 128), interpolation=cv2.INTER_NEAREST))
    print(f"  Features: max={features.max():.3f}")
    print(f"  Sectors 0-8 (0-90 deg): {features[:9]}")
    print(f"  Sectors 9-35: max={features[9:].max():.3f}")
    print("  PASS\n" if features[:9].max() > 0.05 else "  ISSUE: Wall not detected in expected sectors\n")

    # Test 3: Wall close to center (should be high distance value = danger!)
    print("Test 3: Wall close to center (180-270 degrees, dist=0.8)")
    img = make_synthetic_polar(walls=[(180, 270, 0.8)])
    features = extractor.extract(img)
    cv2.imwrite("debug_features/synth_close_wall.png",
                cv2.resize(img, (512, 128), interpolation=cv2.INTER_NEAREST))
    print(f"  Features: max={features.max():.3f}")
    print(f"  Sectors 18-26 (180-270 deg): {features[18:27]}")
    expected_sectors = features[18:27]
    print("  PASS\n" if expected_sectors.max() > 0.5 else "  ISSUE: Close wall should have high values\n")

    # Test 4: Multiple walls at different distances
    print("Test 4: Multiple walls")
    walls = [
        (0, 60, 0.3),      # Far wall, 0-60 degrees
        (120, 180, 0.7),   # Close wall, 120-180 degrees
        (240, 300, 0.5),   # Mid wall, 240-300 degrees
    ]
    img = make_synthetic_polar(walls=walls)
    features = extractor.extract(img)
    cv2.imwrite("debug_features/synth_multi.png",
                cv2.resize(img, (512, 128), interpolation=cv2.INTER_NEAREST))

    print(f"  Full features: {np.round(features, 2)}")
    print(f"  Sectors 0-5 (0-60°, dist=0.3):     max={features[:6].max():.2f}")
    print(f"  Sectors 12-17 (120-180°, dist=0.7): max={features[12:18].max():.2f}")
    print(f"  Sectors 24-29 (240-300°, dist=0.5): max={features[24:30].max():.2f}")

    # The close wall should have higher values than the far wall
    far_max = features[:6].max()
    close_max = features[12:18].max()
    mid_max = features[24:30].max()
    print(f"\n  Ordering check: close({close_max:.2f}) > mid({mid_max:.2f}) > far({far_max:.2f})?")
    if close_max > mid_max > far_max:
        print("  PASS — distance ordering is correct!")
    else:
        print("  ISSUE — distance ordering is wrong")
        print("  The extractor may not be correctly mapping distance")

    # Test 5: Uniform wall (all around at same distance)
    print("\nTest 5: Uniform wall ring at dist=0.6")
    img = make_synthetic_polar(walls=[(0, 360, 0.6)])
    features = extractor.extract(img)
    cv2.imwrite("debug_features/synth_ring.png",
                cv2.resize(img, (512, 128), interpolation=cv2.INTER_NEAREST))
    print(f"  Features std: {features.std():.3f} (should be low — uniform wall)")
    print(f"  Features mean: {features.mean():.3f}")
    print(f"  Features range: [{features.min():.3f}, {features.max():.3f}]")
    if features.std() < 0.1:
        print("  PASS — uniform wall detected uniformly")
    else:
        print("  ISSUE — detection is not uniform for uniform wall")

    print(f"\nDebug images saved to debug_features/synth_*.png")


if __name__ == "__main__":
    test_synthetic()
