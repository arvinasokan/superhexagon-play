"""Convert Windows recordings (video + actions CSV) into training data.

Takes the .avi + .csv files from record_windows.py and produces
the .npz files needed for behavior cloning.

Saves stacked polar frames (4-channel grayscale images) for CNN training.

Usage:
    python tools/convert_recording.py sessions/session1/
    python tools/convert_recording.py sessions/  # Process all session subdirs
"""

import os
import sys
import csv
import glob
import argparse

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from processing.frame_processor import FrameProcessor


def convert_recording(video_path, action_path, output_path, config=None):
    """Convert a single recording into training data.

    Saves polar frames stacked as (N, FRAME_STACK, H, W) uint8 arrays.
    """
    if config is None:
        config = Config()

    print(f"\nConverting: {video_path}")

    # Load actions
    actions = []
    with open(action_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            actions.append(int(row["action"]))
    print(f"  Actions: {len(actions)} entries")

    # Set up frame processing
    processor = FrameProcessor(
        obs_width=config.OBS_WIDTH,
        obs_height=config.OBS_HEIGHT,
        center=config.POLAR_CENTER,
    )

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ERROR: Cannot open {video_path}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"  Video: {total_frames} frames at {fps:.1f} fps")

    # Process frames
    from collections import deque
    frame_stack = deque(maxlen=config.FRAME_STACK)
    observations = []
    valid_actions = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if frame_idx >= len(actions):
            break

        # Process frame through pipeline → polar image
        try:
            polar = processor.process(frame_bgr)
        except Exception as e:
            frame_idx += 1
            continue

        frame_stack.append(polar)

        # Only record once we have a full frame stack
        if len(frame_stack) == config.FRAME_STACK:
            # Stack as (FRAME_STACK, H, W) — channels-first for PyTorch CNN
            obs = np.stack(list(frame_stack), axis=0).astype(np.uint8)
            observations.append(obs)
            valid_actions.append(actions[frame_idx])

        frame_idx += 1

        if frame_idx % 1000 == 0:
            print(f"  Processed {frame_idx}/{total_frames} frames...")

    cap.release()

    if not observations:
        print("  ERROR: No valid observations extracted!")
        return None

    observations = np.array(observations)
    valid_actions = np.array(valid_actions)

    # Save
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(output_path, observations=observations, actions=valid_actions)

    print(f"  Saved: {output_path}")
    print(f"  Observations: {observations.shape} ({observations.dtype})")
    print(f"  Actions: {valid_actions.shape}")
    print(f"  Action distribution:")
    for a, name in [(0, "nothing"), (1, "left"), (2, "right")]:
        c = int(np.sum(valid_actions == a))
        pct = 100 * c / max(len(valid_actions), 1)
        print(f"    {name:>7}: {c:5d} ({pct:.1f}%)")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Convert gameplay recordings to training data")
    parser.add_argument("input", help="Video file, session directory, or parent directory")
    parser.add_argument("actions", nargs="?", help="Actions CSV (optional)")
    parser.add_argument("-o", "--output-dir", default="data", help="Output directory for .npz files")
    args = parser.parse_args()

    config = Config()

    # Find all video files
    videos = []
    if os.path.isfile(args.input) and args.input.endswith(".avi"):
        videos = [(args.input, args.actions)]
    elif os.path.isdir(args.input):
        # Search this directory and subdirectories
        for pattern in ["*_video.avi", "*/*_video.avi"]:
            for v in sorted(glob.glob(os.path.join(args.input, pattern))):
                a = v.replace("_video.avi", "_actions.csv")
                if os.path.exists(a):
                    videos.append((v, a))

    if not videos:
        print(f"No recordings found in {args.input}")
        return

    print(f"Found {len(videos)} recording(s)")
    for i, (video_path, action_path) in enumerate(videos):
        output_path = os.path.join(args.output_dir, f"demo_{i+1}.npz")
        convert_recording(video_path, action_path, output_path, config)


if __name__ == "__main__":
    main()
