"""Evaluate a trained Super Hexagon agent."""

import os
import sys
import time

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from environment.superhexagon_env import SuperHexagonEnv


def evaluate(model_path, n_episodes=10, render=False):
    """Run a trained model and report survival statistics.

    Args:
        model_path: Path to the saved model.
        n_episodes: Number of episodes to evaluate.
        render: Whether to show the agent's observation window.
    """
    config = Config()
    render_mode = "human" if render else None
    env = SuperHexagonEnv(config, render_mode=render_mode)
    model = PPO.load(model_path, device=config.DEVICE)

    survival_times = []
    step_counts = []

    print(f"Evaluating {model_path} for {n_episodes} episodes...")
    print("Make sure Super Hexagon is running and focused.")
    print()

    try:
        for ep in range(n_episodes):
            obs, info = env.reset()
            done = False
            total_reward = 0.0

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated

                if render:
                    env.render()

            survival = info.get("survival_time", 0)
            steps = info.get("steps", 0)
            survival_times.append(survival)
            step_counts.append(steps)

            print(
                f"  Episode {ep + 1}/{n_episodes}: "
                f"survival={survival:.2f}s, steps={steps}, reward={total_reward:.1f}"
            )

            # Brief pause between episodes
            time.sleep(0.5)

    finally:
        env.close()

    print()
    print("Results:")
    print(f"  Mean survival: {np.mean(survival_times):.2f}s")
    print(f"  Max survival:  {np.max(survival_times):.2f}s")
    print(f"  Min survival:  {np.min(survival_times):.2f}s")
    print(f"  Std survival:  {np.std(survival_times):.2f}s")
    print(f"  Mean steps:    {np.mean(step_counts):.0f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate trained Super Hexagon agent")
    parser.add_argument("model", type=str, help="Path to saved model")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes")
    parser.add_argument("--render", action="store_true", help="Show agent observation")
    args = parser.parse_args()

    evaluate(args.model, n_episodes=args.episodes, render=args.render)
