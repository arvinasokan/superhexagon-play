"""R2D2-style Recurrent DQN for Super Hexagon.

Architecture: CNN encoder → LSTM → Distributional Q-head
Key features:
- LSTM for temporal memory (learns rhythm/phase of the game)
- Episode sequence replay buffer (off-policy, reuses rare good runs)
- Double DQN with target network
- Prioritized by episode return (longer survival = higher priority)

This is a custom implementation — SB3 doesn't have recurrent DQN.
"""

import argparse
import os
import sys
import time
import math
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from environment.superhexagon_env import SuperHexagonEnv


# ─── Network ────────────────────────────────────────────────────────────────

class R2D2Network(nn.Module):
    """CNN → LSTM → Q-values."""

    def __init__(self, obs_shape, n_actions, lstm_size=256):
        """
        Args:
            obs_shape: (C, H, W) e.g. (4, 64, 128)
            n_actions: number of discrete actions (3)
            lstm_size: LSTM hidden dimension
        """
        super().__init__()
        C, H, W = obs_shape
        self.lstm_size = lstm_size
        self.n_actions = n_actions

        # CNN encoder (NatureCNN-style)
        self.conv = nn.Sequential(
            nn.Conv2d(C, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute CNN output size
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W)
            cnn_out = self.conv(dummy).shape[1]

        # Project to LSTM input
        self.fc_pre = nn.Linear(cnn_out, lstm_size)

        # LSTM for temporal memory
        self.lstm = nn.LSTM(lstm_size, lstm_size, batch_first=True)

        # Q-head: advantage + value (dueling)
        self.fc_val = nn.Linear(lstm_size, 1)
        self.fc_adv = nn.Linear(lstm_size, n_actions)

    def forward(self, obs, hidden=None):
        """
        Args:
            obs: (batch, seq_len, C, H, W) uint8 tensor
            hidden: (h_0, c_0) LSTM state or None

        Returns:
            q_values: (batch, seq_len, n_actions)
            hidden: (h_n, c_n) updated LSTM state
        """
        B, T, C, H, W = obs.shape
        # Encode all frames through CNN
        x = obs.reshape(B * T, C, H, W).float() / 255.0
        x = self.conv(x)
        x = F.relu(self.fc_pre(x))
        x = x.reshape(B, T, -1)

        # LSTM
        if hidden is None:
            lstm_out, hidden = self.lstm(x)
        else:
            lstm_out, hidden = self.lstm(x, hidden)

        # Dueling Q-values
        val = self.fc_val(lstm_out)       # (B, T, 1)
        adv = self.fc_adv(lstm_out)       # (B, T, n_actions)
        q = val + adv - adv.mean(dim=-1, keepdim=True)

        return q, hidden

    def init_hidden(self, batch_size=1, device='cpu'):
        """Create zero-initialized LSTM hidden state."""
        h = torch.zeros(1, batch_size, self.lstm_size, device=device)
        c = torch.zeros(1, batch_size, self.lstm_size, device=device)
        return (h, c)


# ─── Episode Replay Buffer ──────────────────────────────────────────────────

class EpisodeReplayBuffer:
    """Stores complete episodes for sequence training.

    Prioritizes longer-surviving episodes (they're rare and valuable).
    """

    def __init__(self, max_episodes=500, seq_len=40):
        self.max_episodes = max_episodes
        self.seq_len = seq_len  # subsequence length for training
        self.episodes = []  # list of episode dicts

    def add_episode(self, obs_list, action_list, reward_list, done_list):
        """Store a complete episode.

        Args:
            obs_list: list of (C, H, W) uint8 arrays
            action_list: list of int actions
            reward_list: list of float rewards
            done_list: list of bool terminals
        """
        ep_len = len(action_list)
        if ep_len < 2:
            return

        episode = {
            'obs': np.array(obs_list, dtype=np.uint8),     # (T+1, C, H, W)
            'actions': np.array(action_list, dtype=np.int64),  # (T,)
            'rewards': np.array(reward_list, dtype=np.float32),  # (T,)
            'dones': np.array(done_list, dtype=np.bool_),       # (T,)
            'return': sum(reward_list),
            'length': ep_len,
        }
        self.episodes.append(episode)

        # If over capacity, remove shortest/lowest-return episodes
        if len(self.episodes) > self.max_episodes:
            # Sort by return, remove worst
            self.episodes.sort(key=lambda e: e['return'])
            self.episodes.pop(0)

    def sample(self, batch_size):
        """Sample subsequences from stored episodes.

        Returns dict of tensors with shape (batch, seq_len, ...).
        Uses prioritized sampling: longer episodes sampled more often.
        """
        if len(self.episodes) == 0:
            return None

        # Prioritize by episode return (softmax weighting)
        returns = np.array([e['return'] for e in self.episodes])
        # Shift to positive and add small constant
        weights = returns - returns.min() + 1.0
        probs = weights / weights.sum()

        batch_obs, batch_next_obs = [], []
        batch_actions, batch_rewards, batch_dones, batch_masks = [], [], [], []

        for _ in range(batch_size):
            # Sample episode proportional to return
            ep_idx = np.random.choice(len(self.episodes), p=probs)
            ep = self.episodes[ep_idx]
            ep_len = ep['length']

            # Sample random start position
            max_start = max(0, ep_len - self.seq_len)
            start = random.randint(0, max_start)
            end = min(start + self.seq_len, ep_len)
            actual_len = end - start

            # Extract subsequence
            obs = ep['obs'][start:end + 1]       # (actual_len+1, C, H, W)
            actions = ep['actions'][start:end]    # (actual_len,)
            rewards = ep['rewards'][start:end]
            dones = ep['dones'][start:end]

            obs_shape = obs.shape[1:]  # (C, H, W)

            # Validity mask: 1 for real steps, 0 for padding
            valid = np.ones(actual_len, dtype=np.float32)

            # Pad to seq_len if needed
            pad_len = self.seq_len - actual_len
            if pad_len > 0:
                obs_pad = np.zeros((pad_len,) + obs_shape, dtype=np.uint8)
                obs = np.concatenate([obs, obs_pad], axis=0)
                actions = np.concatenate([actions, np.zeros(pad_len, dtype=np.int64)])
                rewards = np.concatenate([rewards, np.zeros(pad_len, dtype=np.float32)])
                dones = np.concatenate([dones, np.ones(pad_len, dtype=np.bool_)])
                valid = np.concatenate([valid, np.zeros(pad_len, dtype=np.float32)])

            # Ensure exact shapes
            batch_obs.append(obs[:self.seq_len])
            batch_next_obs.append(obs[1:self.seq_len+1])
            batch_actions.append(actions[:self.seq_len])
            batch_rewards.append(rewards[:self.seq_len])
            batch_dones.append(dones[:self.seq_len])
            batch_masks.append(valid[:self.seq_len])

        return {
            'obs': torch.from_numpy(np.array(batch_obs)),
            'next_obs': torch.from_numpy(np.array(batch_next_obs)),
            'actions': torch.from_numpy(np.array(batch_actions)),
            'rewards': torch.from_numpy(np.array(batch_rewards)),
            'dones': torch.from_numpy(np.array(batch_dones)),
            'masks': torch.from_numpy(np.array(batch_masks)),
        }

    def __len__(self):
        return len(self.episodes)


# ─── R2D2 Agent ──────────────────────────────────────────────────────────────

class R2D2Agent:
    """R2D2-style recurrent DQN agent."""

    def __init__(self, obs_shape, n_actions, config, device='mps'):
        self.device = device
        self.n_actions = n_actions
        self.gamma = config.GAMMA
        self.tau = 0.005  # soft target update

        # Networks
        self.online = R2D2Network(obs_shape, n_actions).to(device)
        self.target = R2D2Network(obs_shape, n_actions).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.online.parameters(), lr=config.LEARNING_RATE)

        # Replay
        self.buffer = EpisodeReplayBuffer(max_episodes=500, seq_len=20)
        self.batch_size = config.BATCH_SIZE
        self.min_episodes = 10  # minimum episodes before training starts

        # Exploration
        self.epsilon = config.EXPLORATION_INITIAL_EPS
        self.eps_start = config.EXPLORATION_INITIAL_EPS
        self.eps_end = config.EXPLORATION_FINAL_EPS
        self.eps_decay_steps = int(config.TOTAL_TIMESTEPS * config.EXPLORATION_FRACTION)

        # Running LSTM state for inference
        self._hidden = None
        self.total_steps = 0

    def reset_hidden(self):
        """Reset LSTM state at start of episode."""
        self._hidden = self.online.init_hidden(1, self.device)

    def select_action(self, obs):
        """Epsilon-greedy action selection with LSTM state.

        Args:
            obs: (C, H, W) uint8 numpy array

        Returns:
            action: int
        """
        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)

        with torch.no_grad():
            obs_t = torch.from_numpy(obs).unsqueeze(0).unsqueeze(0).to(self.device)
            q, self._hidden = self.online(obs_t, self._hidden)
            return int(q[0, 0].argmax().item())

    def decay_epsilon(self):
        """Linear epsilon decay."""
        frac = min(1.0, self.total_steps / max(1, self.eps_decay_steps))
        self.epsilon = self.eps_start + frac * (self.eps_end - self.eps_start)
        self.total_steps += 1

    def store_episode(self, obs_list, action_list, reward_list, done_list):
        """Add a completed episode to the replay buffer."""
        self.buffer.add_episode(obs_list, action_list, reward_list, done_list)

    def train_step(self):
        """One gradient step on a batch of sequences.

        Returns loss value, or None if not enough data.
        """
        if len(self.buffer) < self.min_episodes:
            return None

        batch = self.buffer.sample(self.batch_size)
        if batch is None:
            return None

        obs = batch['obs'].to(self.device)          # (B, T, C, H, W)
        next_obs = batch['next_obs'].to(self.device)
        actions = batch['actions'].to(self.device)   # (B, T)
        rewards = batch['rewards'].to(self.device)   # (B, T)
        dones = batch['dones'].to(self.device).float()
        masks = batch['masks'].to(self.device)       # (B, T) — 1=valid, 0=padded

        B, T = actions.shape

        # Online Q-values
        hidden = self.online.init_hidden(B, self.device)
        q_online, _ = self.online(obs, hidden)  # (B, T, n_actions)
        q_taken = q_online.gather(2, actions.unsqueeze(2)).squeeze(2)  # (B, T)

        # Target Q-values (Double DQN)
        with torch.no_grad():
            hidden_t = self.target.init_hidden(B, self.device)
            # Use online network to select best action
            q_next_online, _ = self.online(next_obs, hidden)
            best_actions = q_next_online.argmax(dim=2, keepdim=True)
            # Use target network to evaluate
            q_next_target, _ = self.target(next_obs, hidden_t)
            q_next = q_next_target.gather(2, best_actions).squeeze(2)
            # dones zeroes out future Q for terminal steps (correct)
            target = rewards + self.gamma * q_next * (1 - dones)

        # Huber loss — masked by validity (exclude padded steps, include terminal)
        td_error = q_taken - target
        n_valid = masks.sum().clamp(min=1)
        loss = (F.smooth_l1_loss(q_taken, target, reduction='none') * masks).sum() / n_valid

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()

        # Soft update target network
        for p, tp in zip(self.online.parameters(), self.target.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

        return loss.item()

    def save(self, path):
        torch.save({
            'online': self.online.state_dict(),
            'target': self.target.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'total_steps': self.total_steps,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.online.load_state_dict(ckpt['online'])
        self.target.load_state_dict(ckpt['target'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.epsilon = ckpt['epsilon']
        self.total_steps = ckpt['total_steps']


# ─── Training Loop ───────────────────────────────────────────────────────────

def train(resume_path=None):
    config = Config()
    device = config.DEVICE

    print("R2D2 Recurrent DQN — Super Hexagon")
    print(f"  Device: {device}")
    print(f"  Action rate: {config.ACTIONS_PER_SECOND} Hz (frame-skip=2 → ~{config.ACTIONS_PER_SECOND//2} decisions/s)")
    print(f"  Epsilon: {config.EXPLORATION_INITIAL_EPS} → {config.EXPLORATION_FINAL_EPS}")
    print(f"  Reward: 0.02*alive + 0.2*exp(-angular_err²/0.09)")
    print()

    env = SuperHexagonEnv(config)
    obs_shape = env.observation_space.shape  # (4, 64, 128)
    n_actions = env.action_space.n           # 3

    agent = R2D2Agent(obs_shape, n_actions, config, device=device)

    if resume_path:
        agent.load(resume_path)
        print(f"  Resumed from: {resume_path}")
        print(f"  Epsilon: {agent.epsilon:.4f}, Steps: {agent.total_steps}")

    os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)

    best_survival = 0.0
    survivals = []
    total_episodes = 0
    total_steps = agent.total_steps
    train_updates = 0

    print("Starting training...\n")

    try:
        while total_steps < config.TOTAL_TIMESTEPS:
            # === Collect one episode ===
            obs, _ = env.reset()
            agent.reset_hidden()

            ep_obs = [obs.copy()]
            ep_actions = []
            ep_rewards = []
            ep_dones = []
            ep_start = time.time()

            done = False
            ep_steps = 0
            action_counts = [0, 0, 0]
            while not done:
                action = agent.select_action(obs)
                action_counts[action] += 1
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                ep_obs.append(next_obs.copy())
                ep_actions.append(action)
                ep_rewards.append(reward)
                ep_dones.append(done)

                obs = next_obs
                total_steps += 1
                ep_steps += 1
                agent.decay_epsilon()

            # Store episode
            survival = info.get('survival_time', 0)
            survivals.append(survival)
            agent.store_episode(ep_obs, ep_actions, ep_rewards, ep_dones)
            total_episodes += 1

            if survival > best_survival:
                best_survival = survival
                agent.save(os.path.join(config.MODEL_SAVE_DIR, 'r2d2_best.pt'))

            # === Train BETWEEN episodes (not during!) ===
            # Do multiple gradient steps proportional to episode length
            ep_loss = None
            if len(agent.buffer) >= agent.min_episodes:
                n_updates = max(1, ep_steps // 2)
                for _ in range(n_updates):
                    loss = agent.train_step()
                    if loss is not None:
                        ep_loss = loss
                        train_updates += 1

            # Logging
            recent = survivals[-10:]
            ep_return = sum(ep_rewards)
            loss_str = f"loss={ep_loss:.4f}" if ep_loss is not None else "loss=N/A"
            act_str = f"N={action_counts[0]} L={action_counts[1]} R={action_counts[2]}"
            print(
                f"Ep {total_episodes:4d} | "
                f"surv={survival:5.1f}s | "
                f"mean(10)={np.mean(recent):5.1f}s | "
                f"best={best_survival:5.1f}s | "
                f"ret={ep_return:6.1f} | "
                f"eps={agent.epsilon:.3f} | "
                f"{loss_str} | "
                f"{act_str} | "
                f"steps={total_steps}"
            )

            # Periodic checkpoint
            if total_episodes % 50 == 0:
                agent.save(os.path.join(config.MODEL_SAVE_DIR, f'r2d2_ep{total_episodes}.pt'))

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        env.close()
        agent.save(os.path.join(config.MODEL_SAVE_DIR, 'r2d2_final.pt'))

    print(f"\n=== Training Complete ===")
    print(f"  Episodes: {total_episodes}")
    print(f"  Total steps: {total_steps}")
    print(f"  Best survival: {best_survival:.1f}s")
    if survivals:
        print(f"  Mean survival (last 50): {np.mean(survivals[-50:]):.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()
    train(resume_path=args.resume)
