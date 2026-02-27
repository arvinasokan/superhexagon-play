"""Behavior cloning: train a CNN policy to imitate human demonstrations.

Loads recorded (polar_image_stack, action) pairs and trains a CNN
to predict the action given the stacked polar frames.

The trained policy can then be used to initialize RL fine-tuning.
"""

import os
import sys
import glob
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class DemoDataset(Dataset):
    """Dataset of (stacked_polar_frames, action) pairs."""

    def __init__(self, observations, actions):
        # Keep as uint8 in memory, convert to float32 on-the-fly
        self.observations = observations  # (N, FRAME_STACK, H, W) uint8
        self.actions = torch.LongTensor(actions)

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        obs = torch.from_numpy(self.observations[idx].astype(np.float32) / 255.0)
        return obs, self.actions[idx]


class BCPolicyCNN(nn.Module):
    """CNN policy for behavior cloning on polar frames.

    Input: (batch, frame_stack, H, W) normalized polar images.
    Output: logits for 3 actions (nothing, left, right).
    """

    def __init__(self, in_channels=4, num_actions=3):
        super().__init__()
        # Input: (4, 64, 128)
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_actions),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def load_demos(data_dir="data"):
    """Load all .npz demo files from a directory."""
    files = sorted(glob.glob(os.path.join(data_dir, "demo_*.npz")))
    if not files:
        raise FileNotFoundError(f"No demo files found in {data_dir}/")

    all_obs = []
    all_actions = []
    for f in files:
        data = np.load(f)
        all_obs.append(data["observations"])
        all_actions.append(data["actions"])
        print(f"  Loaded {f}: {len(data['actions'])} frames, shape {data['observations'].shape}")

    observations = np.concatenate(all_obs)
    actions = np.concatenate(all_actions)
    print(f"  Total: {len(actions)} frames")
    return observations, actions


def train_bc(data_dir="data", epochs=100, lr=1e-3, batch_size=128,
             save_path="models/bc_policy.pt"):
    """Train behavior cloning CNN policy."""
    config = Config()

    print("Loading demonstrations...")
    observations, actions = load_demos(data_dir)

    # Create dataset
    dataset = DemoDataset(observations, actions)

    # Train/val split (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0)

    print(f"  Train: {train_size}, Val: {val_size}")

    # Model
    in_channels = observations.shape[1]  # FRAME_STACK
    model = BCPolicyCNN(in_channels=in_channels, num_actions=3)
    print(f"  Model: {sum(p.numel() for p in model.parameters())} parameters")
    print(f"  Input shape: ({in_channels}, {observations.shape[2]}, {observations.shape[3]})")

    # Inverse-frequency class weights
    class_counts = np.bincount(actions, minlength=3).astype(np.float32)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    class_weights /= class_weights.min()
    print(f"  Class weights: nothing={class_weights[0]:.2f}, left={class_weights[1]:.2f}, right={class_weights[2]:.2f}")

    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights))
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5,
    )

    best_val_acc = 0.0
    best_state = None

    print(f"\nTraining for {epochs} epochs...")
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        for obs, act in train_loader:
            optimizer.zero_grad()
            logits = model(obs)
            loss = criterion(logits, act)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(act)
            train_correct += (logits.argmax(1) == act).sum().item()
            train_total += len(act)

        # Validate
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        val_preds = []
        val_true = []
        with torch.no_grad():
            for obs, act in val_loader:
                logits = model(obs)
                loss = criterion(logits, act)
                val_loss += loss.item() * len(act)
                val_correct += (logits.argmax(1) == act).sum().item()
                val_total += len(act)
                val_preds.extend(logits.argmax(1).numpy())
                val_true.extend(act.numpy())

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        avg_train_loss = train_loss / train_total
        avg_val_loss = val_loss / val_total

        scheduler.step(avg_val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0 or epoch == 0:
            val_preds = np.array(val_preds)
            val_true = np.array(val_true)
            # Per-class accuracy
            class_info = []
            for a, name in [(0, "none"), (1, "left"), (2, "right")]:
                mask = val_true == a
                if mask.any():
                    cls_acc = (val_preds[mask] == a).mean()
                    cls_pred = (val_preds == a).sum()
                    class_info.append(f"{name}:{cls_acc:.2f}({cls_pred})")
            print(
                f"  Epoch {epoch+1:3d} | "
                f"Train loss: {avg_train_loss:.4f}, acc: {train_acc:.3f} | "
                f"Val loss: {avg_val_loss:.4f}, acc: {val_acc:.3f} | "
                f"{' '.join(class_info)}"
            )

    # Save best model
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "in_channels": in_channels,
        "num_actions": 3,
        "val_accuracy": best_val_acc,
        "obs_shape": observations.shape[1:],  # (FRAME_STACK, H, W)
        "config": {
            "obs_width": config.OBS_WIDTH,
            "obs_height": config.OBS_HEIGHT,
            "frame_stack": config.FRAME_STACK,
        },
    }, save_path)
    print(f"\nBest model saved to {save_path} (val acc: {best_val_acc:.3f})")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train behavior cloning CNN policy")
    parser.add_argument("--data-dir", default="data", help="Directory with demo .npz files")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--save", default="models/bc_policy.pt")
    args = parser.parse_args()

    train_bc(
        data_dir=args.data_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        save_path=args.save,
    )
