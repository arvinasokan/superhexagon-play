"""Fine-tune a behavior-cloned CNN policy with RL (QRDQN).

Loads BC-trained CNN weights, pre-fills the replay buffer with human
demonstrations, then runs standard RL training.

The BC policy gives the agent a competent starting policy so exploration
is meaningful from the start.
"""

import os
import sys
import glob
import signal

import numpy as np
import torch
from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import CheckpointCallback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from environment.superhexagon_env import SuperHexagonEnv
from agent.callbacks import SurvivalTimeCallback, GracefulStopCallback


def load_bc_weights_into_qrdqn(model, bc_path):
    """Transfer BC CNN weights into QRDQN's quantile network.

    The BC custom CNN and QRDQN's NatureCNN have different architectures,
    so only matching layers can be transferred. The demo replay buffer
    pre-fill is the main benefit of BC here.
    """
    bc_data = torch.load(bc_path, map_location="cpu", weights_only=False)
    bc_state = bc_data["state_dict"]

    qnet = model.policy.quantile_net
    qnet_state = qnet.state_dict()

    # Try to map matching layers
    # BC: features.{0,2,4} (conv), classifier.{1,4} (linear)
    # QRDQN: features_extractor.cnn.{0,2,4} (conv), features_extractor.linear.0, quantile_net.0
    # Kernel sizes differ for conv layers 0 and 2, only conv layer 4 (3x3) matches
    transferred = 0
    for bc_key, bc_val in bc_state.items():
        # Try mapping BC conv to QRDQN conv
        mapped_key = None
        if bc_key.startswith("features.4."):  # 3x3 conv — matches
            mapped_key = bc_key.replace("features.4.", "features_extractor.cnn.4.")

        if mapped_key and mapped_key in qnet_state:
            if bc_val.shape == qnet_state[mapped_key].shape:
                qnet_state[mapped_key] = bc_val
                transferred += 1

    if transferred > 0:
        qnet.load_state_dict(qnet_state)
        model.policy.quantile_net_target.load_state_dict(qnet_state)

    print(f"  Transferred {transferred} params (architecture mismatch limits transfer)")
    print(f"  Demo replay buffer pre-fill is the main BC benefit for RL.")


def prefill_replay_buffer(model, demo_dir="data"):
    """Pre-fill QRDQN replay buffer with human demonstrations."""
    files = sorted(glob.glob(os.path.join(demo_dir, "demo_*.npz")))
    if not files:
        print("  No demo files found for replay buffer pre-fill")
        return 0

    total_added = 0
    for f in files:
        data = np.load(f)
        obs = data["observations"]      # (N, FRAME_STACK, H, W) uint8
        actions = data["actions"]        # (N,)

        # Add transitions to replay buffer
        for i in range(len(actions) - 1):
            reward = 0.1  # Assume survival reward
            done = False
            model.replay_buffer.add(
                obs=obs[i:i+1],
                next_obs=obs[i+1:i+2],
                action=np.array([actions[i]]),
                reward=np.array([reward]),
                done=np.array([done]),
                infos=[{}],
            )
            total_added += 1

        print(f"  Added {len(actions)-1} transitions from {f}")

    print(f"  Total: {total_added} transitions in replay buffer")
    return total_added


def finetune(bc_path="models/bc_policy.pt", demo_dir="data"):
    """Fine-tune BC policy with QRDQN."""
    config = Config()

    os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)

    print("Setting up environment...")
    env = SuperHexagonEnv(config)

    # Signal handler
    original_sigint = signal.getsignal(signal.SIGINT)
    def signal_handler(sig, frame):
        print("\nInterrupted! Releasing keys...")
        env.controller.release_all()
        signal.signal(signal.SIGINT, original_sigint)
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, signal_handler)

    # Create QRDQN model with CnnPolicy
    model = QRDQN(
        config.POLICY,
        env,
        device=config.DEVICE,
        learning_rate=config.LEARNING_RATE,
        buffer_size=config.BUFFER_SIZE,
        learning_starts=0,  # Start learning immediately (we have demo data)
        batch_size=config.BATCH_SIZE,
        tau=config.TAU,
        gamma=config.GAMMA,
        train_freq=config.TRAIN_FREQ,
        target_update_interval=config.TARGET_UPDATE_INTERVAL,
        exploration_fraction=config.EXPLORATION_FRACTION,
        exploration_initial_eps=0.3,   # Less random (BC gives good init)
        exploration_final_eps=config.EXPLORATION_FINAL_EPS,
        verbose=1,
        tensorboard_log=config.LOG_DIR,
    )

    # Try to transfer BC weights
    if os.path.exists(bc_path):
        print(f"\nLoading BC weights from {bc_path}...")
        load_bc_weights_into_qrdqn(model, bc_path)
    else:
        print(f"WARNING: BC weights not found at {bc_path}")

    # Pre-fill replay buffer with demos
    print("\nPre-filling replay buffer...")
    prefill_replay_buffer(model, demo_dir)

    # Callbacks
    callbacks = [
        CheckpointCallback(
            save_freq=config.CHECKPOINT_FREQ,
            save_path=config.MODEL_SAVE_DIR,
            name_prefix="superhexagon_ft",
        ),
        SurvivalTimeCallback(verbose=1),
        GracefulStopCallback(save_path=config.MODEL_SAVE_DIR, verbose=1),
    ]

    print(f"\nFine-tuning for {config.TOTAL_TIMESTEPS} timesteps...")
    print(f"  Algorithm: QRDQN (CnnPolicy)")
    print(f"  Device: {config.DEVICE}")
    print(f"  Exploration: eps 0.3 → {config.EXPLORATION_FINAL_EPS}")

    try:
        model.learn(
            total_timesteps=config.TOTAL_TIMESTEPS,
            callback=callbacks,
            progress_bar=True,
        )
        final_path = os.path.join(config.MODEL_SAVE_DIR, "finetuned_model")
        model.save(final_path)
        print(f"Fine-tuning complete. Model saved to {final_path}")
    except KeyboardInterrupt:
        path = os.path.join(config.MODEL_SAVE_DIR, "finetuned_interrupted")
        model.save(path)
        print(f"Interrupted. Model saved to {path}")
    finally:
        env.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune BC policy with RL")
    parser.add_argument("--bc-model", default="models/bc_policy.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--timesteps", type=int, default=None)
    args = parser.parse_args()

    if args.timesteps:
        Config.TOTAL_TIMESTEPS = args.timesteps

    finetune(bc_path=args.bc_model, demo_dir=args.data_dir)
