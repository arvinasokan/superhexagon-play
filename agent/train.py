"""Training script for the Super Hexagon RL agent."""

import os
import sys
import signal

from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import CheckpointCallback

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from environment.superhexagon_env import SuperHexagonEnv
from agent.callbacks import SurvivalTimeCallback, GracefulStopCallback


def make_env(config):
    """Create the Super Hexagon environment."""
    return SuperHexagonEnv(config)


def train(config=None, resume_from=None):
    """Run QRDQN training on Super Hexagon."""
    if config is None:
        config = Config()

    os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)

    print("Setting up environment...")
    print("  Make sure Super Hexagon is running in windowed mode")
    print("  and the game is on the level select or playing screen.")
    print()

    env = make_env(config)

    # Set up signal handler for graceful shutdown
    original_sigint = signal.getsignal(signal.SIGINT)

    def signal_handler(sig, frame):
        print("\nInterrupted! Releasing keys and saving model...")
        env.controller.release_all()
        signal.signal(signal.SIGINT, original_sigint)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, signal_handler)

    policy = getattr(config, "POLICY", "CnnPolicy")

    model_kwargs = dict(
        learning_rate=config.LEARNING_RATE,
        buffer_size=config.BUFFER_SIZE,
        learning_starts=config.LEARNING_STARTS,
        batch_size=config.BATCH_SIZE,
        tau=config.TAU,
        gamma=config.GAMMA,
        train_freq=config.TRAIN_FREQ,
        target_update_interval=config.TARGET_UPDATE_INTERVAL,
        exploration_fraction=config.EXPLORATION_FRACTION,
        exploration_initial_eps=config.EXPLORATION_INITIAL_EPS,
        exploration_final_eps=config.EXPLORATION_FINAL_EPS,
        verbose=1,
        tensorboard_log=config.LOG_DIR,
    )

    if resume_from:
        print(f"Resuming from {resume_from}")
        model = QRDQN.load(resume_from, env=env, device=config.DEVICE, **model_kwargs)
    else:
        print(f"Creating new QRDQN model with {policy}")
        model = QRDQN(policy, env, device=config.DEVICE, **model_kwargs)

    # Callbacks
    callbacks = [
        CheckpointCallback(
            save_freq=config.CHECKPOINT_FREQ,
            save_path=config.MODEL_SAVE_DIR,
            name_prefix="superhexagon",
        ),
        SurvivalTimeCallback(verbose=1),
        GracefulStopCallback(save_path=config.MODEL_SAVE_DIR, verbose=1),
    ]

    print(f"Training for {config.TOTAL_TIMESTEPS} timesteps...")
    print(f"  Algorithm: QRDQN (Quantile Regression DQN)")
    print(f"  Device: {config.DEVICE}")
    print(f"  Actions/second: {config.ACTIONS_PER_SECOND}")
    print(f"  Replay buffer: {config.BUFFER_SIZE}")
    print(f"  Exploration: eps {config.EXPLORATION_INITIAL_EPS} → {config.EXPLORATION_FINAL_EPS}")
    print(f"  Checkpoints: every {config.CHECKPOINT_FREQ} steps in {config.MODEL_SAVE_DIR}/")
    print(f"  TensorBoard: tensorboard --logdir {config.LOG_DIR}")
    print()

    try:
        model.learn(
            total_timesteps=config.TOTAL_TIMESTEPS,
            callback=callbacks,
            progress_bar=True,
        )
        final_path = os.path.join(config.MODEL_SAVE_DIR, "final_model")
        model.save(final_path)
        print(f"Training complete. Final model saved to {final_path}")
    except KeyboardInterrupt:
        print("Training interrupted by user.")
        path = os.path.join(config.MODEL_SAVE_DIR, "interrupted_model")
        model.save(path)
        print(f"Model saved to {path}")
    finally:
        env.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Super Hexagon RL agent")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to saved model to resume training from",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total timesteps",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (mps, cpu, cuda)",
    )
    args = parser.parse_args()

    config = Config()
    if args.timesteps:
        config.TOTAL_TIMESTEPS = args.timesteps
    if args.device:
        config.DEVICE = args.device

    train(config=config, resume_from=args.resume)
