#!/usr/bin/env python3
"""Evaluate the BC CNN policy by playing the live game.

Runs the trained behavior cloning model directly on the game,
without any RL exploration. This shows what the BC model can do.
"""

import os
import sys
import time
import signal

import numpy as np
import torch
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from capture.screen_capture import ScreenCapture
from capture.window_finder import focus_game_window
from input.controller import GameController
from processing.frame_processor import FrameProcessor
from processing.state_detector import StateDetector
from agent.behavior_clone import BCPolicyCNN


def evaluate_bc(model_path="models/bc_policy.pt", num_episodes=20):
    """Run BC policy on the live game."""
    config = Config()

    # Load model
    print(f"Loading BC model from {model_path}...")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = BCPolicyCNN(in_channels=config.FRAME_STACK, num_actions=3)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    print(f"  Val accuracy was: {checkpoint.get('val_accuracy', 'N/A')}")

    # Components
    screen = ScreenCapture()
    controller = GameController()
    processor = FrameProcessor(
        obs_width=config.OBS_WIDTH,
        obs_height=config.OBS_HEIGHT,
        center=config.POLAR_CENTER,
    )
    detector = StateDetector(
        flash_intensity_threshold=config.FLASH_INTENSITY_THRESHOLD,
        flash_std_threshold=config.FLASH_STD_THRESHOLD,
    )

    action_interval = 1.0 / config.ACTIONS_PER_SECOND
    action_names = {0: "·", 1: "←", 2: "→"}

    # Signal handler
    running = True
    original_sigint = signal.getsignal(signal.SIGINT)
    def handler(sig, frame):
        nonlocal running
        print("\nStopping...")
        controller.release_all()
        running = False
    signal.signal(signal.SIGINT, handler)

    print(f"\nEvaluating for {num_episodes} episodes...")
    print("Press Ctrl+C to stop early.\n")

    survival_times = []

    for episode in range(num_episodes):
        if not running:
            break

        # Focus and restart
        focus_game_window()
        time.sleep(0.2)
        controller.press_space()
        time.sleep(config.LEVEL_LOAD_DELAY)
        detector.reset()

        # Init frame stack
        frame_stack = deque(maxlen=config.FRAME_STACK)
        frame = screen.grab_frame()
        polar = processor.process(frame)
        for _ in range(config.FRAME_STACK):
            frame_stack.append(polar)

        episode_start = time.time()
        step = 0
        grace_steps = 30  # Skip game-over detection during BEGIN
        action_counts = {0: 0, 1: 0, 2: 0}

        while running:
            t0 = time.time()

            # Stack observation
            obs = np.stack(list(frame_stack), axis=0).astype(np.float32) / 255.0
            obs_tensor = torch.from_numpy(obs).unsqueeze(0)

            # Get action from BC policy
            with torch.no_grad():
                logits = model(obs_tensor)
                action = logits.argmax(1).item()

            action_counts[action] += 1

            # Execute
            controller.perform_action(action)

            # Wait for next step
            elapsed = time.time() - t0
            if elapsed < action_interval:
                time.sleep(action_interval - elapsed)

            # Capture next frame
            frame = screen.grab_frame()
            gray = processor.get_grayscale(frame)

            # Check game over (after grace period)
            if step >= grace_steps:
                state = detector.detect_state(gray)
                if state == StateDetector.GAME_OVER:
                    break

            # Update frame stack
            polar = processor.process(frame)
            frame_stack.append(polar)
            step += 1

            # Truncate at 120s
            if step >= 2400:
                print("  Truncated at 120s!")
                break

        survival = time.time() - episode_start
        survival_times.append(survival)
        controller.release_all()

        total_actions = sum(action_counts.values())
        pcts = {k: 100 * v / max(total_actions, 1) for k, v in action_counts.items()}
        print(
            f"  Episode {episode+1:2d}: {survival:5.1f}s ({step} steps) | "
            f"nothing:{pcts[0]:.0f}% left:{pcts[1]:.0f}% right:{pcts[2]:.0f}%"
        )

    # Summary
    controller.release_all()
    signal.signal(signal.SIGINT, original_sigint)

    if survival_times:
        print(f"\n{'='*50}")
        print(f"  Episodes: {len(survival_times)}")
        print(f"  Mean survival: {np.mean(survival_times):.2f}s")
        print(f"  Max survival:  {np.max(survival_times):.2f}s")
        print(f"  Min survival:  {np.min(survival_times):.2f}s")
        print(f"  Median:        {np.median(survival_times):.2f}s")
        print(f"{'='*50}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate BC policy on live game")
    parser.add_argument("--model", default="models/bc_policy.pt")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    evaluate_bc(model_path=args.model, num_episodes=args.episodes)
