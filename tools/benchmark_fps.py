"""Benchmark the full capture + processing pipeline speed."""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from capture.screen_capture import ScreenCapture
from processing.frame_processor import FrameProcessor
from config import Config


def main():
    print("=== Pipeline Benchmark ===\n")

    config = Config()
    cap = ScreenCapture()
    proc = FrameProcessor(obs_width=config.OBS_WIDTH, obs_height=config.OBS_HEIGHT)

    n_frames = 200
    print(f"Capturing and processing {n_frames} frames...\n")

    capture_times = []
    process_times = []
    total_times = []

    for i in range(n_frames):
        t0 = time.time()
        frame = cap.grab_frame()
        t1 = time.time()
        obs = proc.process(frame)
        t2 = time.time()

        capture_times.append(t1 - t0)
        process_times.append(t2 - t1)
        total_times.append(t2 - t0)

    capture_ms = np.array(capture_times) * 1000
    process_ms = np.array(process_times) * 1000
    total_ms = np.array(total_times) * 1000
    total_fps = 1000.0 / np.mean(total_ms)

    print(f"Capture:  mean={np.mean(capture_ms):.1f}ms  "
          f"std={np.std(capture_ms):.1f}ms  "
          f"max={np.max(capture_ms):.1f}ms")
    print(f"Process:  mean={np.mean(process_ms):.1f}ms  "
          f"std={np.std(process_ms):.1f}ms  "
          f"max={np.max(process_ms):.1f}ms")
    print(f"Total:    mean={np.mean(total_ms):.1f}ms  "
          f"std={np.std(total_ms):.1f}ms  "
          f"max={np.max(total_ms):.1f}ms")
    print(f"\nPipeline FPS: {total_fps:.1f}")
    print(f"Output shape: {obs.shape}")

    target_fps = config.ACTIONS_PER_SECOND
    if total_fps >= target_fps:
        print(f"\nPipeline is fast enough for {target_fps} Hz agent ({total_fps:.0f} > {target_fps}).")
    else:
        print(f"\nWARNING: Pipeline too slow for {target_fps} Hz agent "
              f"({total_fps:.0f} < {target_fps}). Consider reducing resolution.")


if __name__ == "__main__":
    main()
