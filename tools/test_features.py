"""Test and visualize the feature extraction pipeline.

Captures live game frames, processes them through the full pipeline,
and saves debug visualizations showing:
1. Raw captured frame
2. Cropped grayscale game area
3. Polar transform
4. Edge detection (what the feature extractor sees)
5. Wall distance "radar" overlay

Usage:
    python tools/test_features.py           # Capture 10 frames
    python tools/test_features.py -n 30     # Capture 30 frames
"""

import os
import sys
import time
import argparse

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from capture.screen_capture import ScreenCapture
from processing.frame_processor import FrameProcessor
from processing.feature_extractor import FeatureExtractor


def draw_radar(features, size=400):
    """Draw a circular radar plot of wall distances."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    max_r = size // 2 - 20

    num_sectors = len(features)

    # Draw concentric circles (distance markers)
    for frac in [0.25, 0.5, 0.75, 1.0]:
        r = int(max_r * frac)
        cv2.circle(img, (cx, cy), r, (40, 40, 40), 1)

    # Draw sector lines and wall distances
    for i in range(num_sectors):
        angle = 2 * np.pi * i / num_sectors
        angle_next = 2 * np.pi * (i + 1) / num_sectors
        angle_mid = (angle + angle_next) / 2

        # Sector line
        x_end = int(cx + max_r * np.cos(angle))
        y_end = int(cy + max_r * np.sin(angle))
        cv2.line(img, (cx, cy), (x_end, y_end), (30, 30, 30), 1)

        # Wall distance bar
        dist = features[i]
        r = int(max_r * dist)
        x_wall = int(cx + r * np.cos(angle_mid))
        y_wall = int(cy + r * np.sin(angle_mid))

        # Color: green (far/safe) to red (close/danger)
        green = int(255 * (1 - dist))
        red = int(255 * dist)
        color = (0, green, red)

        cv2.circle(img, (x_wall, y_wall), 4, color, -1)
        cv2.line(img, (cx, cy), (x_wall, y_wall), color, 2)

    # Center dot
    cv2.circle(img, (cx, cy), 5, (255, 255, 255), -1)

    # Legend
    cv2.putText(img, "0=safe", (5, size - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.putText(img, "1=WALL", (5, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    return img


def draw_features_bar(features, width=400, height=100):
    """Draw a bar chart of wall distances per sector."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    num_sectors = len(features)
    bar_width = width // num_sectors

    for i in range(num_sectors):
        x = i * bar_width
        bar_h = int(features[i] * (height - 20))

        green = int(255 * (1 - features[i]))
        red = int(255 * features[i])
        color = (0, green, red)

        cv2.rectangle(img, (x, height - bar_h), (x + bar_width - 1, height), color, -1)

    # Labels
    cv2.putText(img, "0deg", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)
    cv2.putText(img, "360deg", (width - 45, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)
    cv2.putText(img, "Wall distance per sector (red=close)", (5, height - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    return img


def test_features(num_frames=10, save_dir="debug_features"):
    """Capture frames and visualize the feature extraction pipeline."""
    config = Config()
    os.makedirs(save_dir, exist_ok=True)

    capture = ScreenCapture()
    processor = FrameProcessor(
        obs_width=config.OBS_WIDTH,
        obs_height=config.OBS_HEIGHT,
        center=config.POLAR_CENTER,
    )
    extractor = FeatureExtractor(num_sectors=config.NUM_SECTORS)

    print(f"Capturing {num_frames} frames...")
    print(f"  Polar size: {config.OBS_WIDTH}x{config.OBS_HEIGHT}")
    print(f"  Sectors: {config.NUM_SECTORS}")
    print(f"  Saving to: {save_dir}/")
    print()

    all_features = []

    for i in range(num_frames):
        # Capture
        frame_bgr = capture.grab_frame()

        # Process through pipeline
        gray = processor.to_grayscale(frame_bgr)
        cropped = processor.crop_game_area(gray)
        if not processor._initialized:
            processor._initialize(cropped)
        polar = processor.polar_transform(cropped)

        # Extract features
        features = extractor.extract(polar)
        all_features.append(features)

        # Edge detection visualization (what the extractor sees)
        sobel = cv2.Sobel(polar, cv2.CV_64F, 0, 1, ksize=3)
        edge_mag = np.abs(sobel).astype(np.float32)
        edge_thresh = np.percentile(edge_mag, 85)
        wall_mask = (edge_mag > max(edge_thresh, 15.0)).astype(np.uint8) * 255

        # Build debug composite
        # Row 1: raw frame (resized) | cropped gray
        raw_small = cv2.resize(frame_bgr, (300, 200))
        cropped_color = cv2.cvtColor(cv2.resize(cropped, (200, 200)), cv2.COLOR_GRAY2BGR)

        # Row 2: polar | edge mask | wall mask
        polar_vis = cv2.cvtColor(
            cv2.resize(polar, (400, 100), interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2BGR,
        )
        edge_vis = cv2.cvtColor(
            cv2.resize(wall_mask, (400, 100), interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2BGR,
        )

        # Row 3: radar + bar chart
        radar = draw_radar(features, size=300)
        bar = draw_features_bar(features, width=400, height=100)

        # Save individual components
        cv2.imwrite(f"{save_dir}/frame_{i:03d}_raw.png", raw_small)
        cv2.imwrite(f"{save_dir}/frame_{i:03d}_polar.png",
                     cv2.resize(polar, (512, 128), interpolation=cv2.INTER_NEAREST))
        cv2.imwrite(f"{save_dir}/frame_{i:03d}_edges.png",
                     cv2.resize(wall_mask, (512, 128), interpolation=cv2.INTER_NEAREST))
        cv2.imwrite(f"{save_dir}/frame_{i:03d}_radar.png", radar)
        cv2.imwrite(f"{save_dir}/frame_{i:03d}_bar.png", bar)

        # Print feature stats
        print(
            f"  Frame {i:2d}: "
            f"min={features.min():.3f} max={features.max():.3f} "
            f"mean={features.mean():.3f} "
            f"nonzero={np.count_nonzero(features)}/{len(features)}"
        )

        time.sleep(0.2)  # Small delay between captures

    # Summary statistics
    all_features = np.array(all_features)
    print(f"\n{'='*50}")
    print(f"Feature Statistics ({num_frames} frames):")
    print(f"  Shape: {all_features.shape}")
    print(f"  Range: [{all_features.min():.3f}, {all_features.max():.3f}]")
    print(f"  Mean:  {all_features.mean():.3f}")
    print(f"  Std:   {all_features.std():.3f}")
    print(f"  Non-zero per frame: {np.count_nonzero(all_features, axis=1).mean():.1f}/{config.NUM_SECTORS}")

    # Check for problems
    if all_features.max() < 0.1:
        print(f"\n  WARNING: All features near zero — walls not being detected!")
        print(f"  The edge detection threshold may need tuning.")
    elif np.count_nonzero(all_features, axis=1).mean() > config.NUM_SECTORS * 0.9:
        print(f"\n  WARNING: Almost all sectors show walls — too sensitive!")
        print(f"  The edge detection threshold may be too low.")
    else:
        print(f"\n  Looks reasonable!")

    print(f"\nDebug images saved to {save_dir}/")
    print(f"  *_raw.png   — captured game frame")
    print(f"  *_polar.png — polar transform")
    print(f"  *_edges.png — detected wall edges")
    print(f"  *_radar.png — wall distance radar")
    print(f"  *_bar.png   — wall distance bar chart")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test feature extraction pipeline")
    parser.add_argument("-n", "--num-frames", type=int, default=10)
    parser.add_argument("-o", "--output-dir", default="debug_features")
    args = parser.parse_args()

    test_features(num_frames=args.num_frames, save_dir=args.output_dir)
