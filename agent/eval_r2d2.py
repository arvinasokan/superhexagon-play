"""Evaluate R2D2 agent with epsilon=0 (pure policy)."""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from environment.superhexagon_env import SuperHexagonEnv
from agent.r2d2 import R2D2Agent

def evaluate(model_path, n_episodes=10):
    config = Config()
    device = config.DEVICE

    env = SuperHexagonEnv(config)
    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n

    agent = R2D2Agent(obs_shape, n_actions, config, device=device)
    agent.load(model_path)
    agent.epsilon = 0.0  # Pure policy, no exploration

    print(f"Evaluating: {model_path}")
    print(f"  Loaded epsilon: {agent.epsilon}, total_steps: {agent.total_steps}")
    print(f"  Running {n_episodes} episodes with epsilon=0\n")

    survivals = []
    try:
        for ep in range(n_episodes):
            obs, _ = env.reset()
            agent.reset_hidden()
            done = False
            action_counts = [0, 0, 0]

            while not done:
                action = agent.select_action(obs)
                action_counts[action] += 1
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            survival = info.get('survival_time', 0)
            survivals.append(survival)
            act_str = f"N={action_counts[0]} L={action_counts[1]} R={action_counts[2]}"
            print(f"  Ep {ep+1:2d} | surv={survival:5.1f}s | {act_str}")

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        env.close()

    if survivals:
        print(f"\n  Mean: {np.mean(survivals):.1f}s | Best: {max(survivals):.1f}s | Worst: {min(survivals):.1f}s")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "models/r2d2_ep400.pt"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    evaluate(path, n)
