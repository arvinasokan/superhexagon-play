#!/usr/bin/env python3
"""End-to-end pipeline: recordings → convert → BC train → RL fine-tune.

Usage:
    # Full pipeline from recordings
    python run_pipeline.py --sessions sessions/

    # Just convert + train (skip if data/ already has .npz files)
    python run_pipeline.py --skip-convert

    # Just BC training (data/ must have .npz files)
    python run_pipeline.py --bc-only

    # Just RL fine-tuning (models/bc_policy.pt must exist)
    python run_pipeline.py --finetune-only
"""

import os
import sys
import glob
import argparse
import subprocess


def step_banner(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}\n")


def run_convert(sessions_dir, output_dir="data"):
    """Step 1: Convert recordings to training data."""
    step_banner("STEP 1: Converting recordings to training data")

    cmd = [sys.executable, "tools/convert_recording.py", sessions_dir, "-o", output_dir]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("ERROR: Conversion failed!")
        return False

    # Check output
    npz_files = sorted(glob.glob(os.path.join(output_dir, "demo_*.npz")))
    if not npz_files:
        print(f"ERROR: No .npz files created in {output_dir}/")
        return False

    print(f"\nConversion complete: {len(npz_files)} demo file(s) in {output_dir}/")
    return True


def run_bc_train(data_dir="data", epochs=100, save_path="models/bc_policy.pt"):
    """Step 2: Train behavior cloning policy."""
    step_banner("STEP 2: Training behavior cloning CNN policy")

    cmd = [
        sys.executable, "agent/behavior_clone.py",
        "--data-dir", data_dir,
        "--epochs", str(epochs),
        "--batch-size", "64",
        "--lr", "1e-3",
        "--save", save_path,
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("ERROR: BC training failed!")
        return False

    if not os.path.exists(save_path):
        print(f"ERROR: Model not saved to {save_path}")
        return False

    print(f"\nBC training complete: {save_path}")
    return True


def run_finetune(bc_path="models/bc_policy.pt", data_dir="data"):
    """Step 3: Fine-tune with RL."""
    step_banner("STEP 3: Fine-tuning with QRDQN (requires game running!)")

    print("IMPORTANT: Make sure Super Hexagon is running in windowed mode!")
    print("The game needs to be visible and on the level select screen.")
    print()
    input("Press Enter when the game is ready...")

    cmd = [
        sys.executable, "agent/finetune.py",
        "--bc-model", bc_path,
        "--data-dir", data_dir,
    ]
    result = subprocess.run(cmd)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="End-to-end Super Hexagon training pipeline")
    parser.add_argument("--sessions", default="sessions/",
                        help="Directory containing session recordings")
    parser.add_argument("--data-dir", default="data",
                        help="Directory for processed training data")
    parser.add_argument("--bc-epochs", type=int, default=100,
                        help="BC training epochs")
    parser.add_argument("--bc-model", default="models/bc_policy.pt",
                        help="BC model save path")
    parser.add_argument("--skip-convert", action="store_true",
                        help="Skip conversion (use existing data/)")
    parser.add_argument("--bc-only", action="store_true",
                        help="Only run BC training")
    parser.add_argument("--finetune-only", action="store_true",
                        help="Only run RL fine-tuning")
    args = parser.parse_args()

    print("Super Hexagon Training Pipeline")
    print("================================")
    print(f"  Sessions dir: {args.sessions}")
    print(f"  Data dir:     {args.data_dir}")
    print(f"  BC model:     {args.bc_model}")

    if args.finetune_only:
        if not os.path.exists(args.bc_model):
            print(f"ERROR: BC model not found at {args.bc_model}")
            print("Run BC training first, or provide a different path.")
            sys.exit(1)
        run_finetune(args.bc_model, args.data_dir)
        return

    if not args.bc_only and not args.skip_convert:
        if not run_convert(args.sessions, args.data_dir):
            sys.exit(1)

    # Check for data
    npz_files = sorted(glob.glob(os.path.join(args.data_dir, "demo_*.npz")))
    if not npz_files:
        print(f"ERROR: No training data found in {args.data_dir}/")
        print("Run conversion first or check your sessions directory.")
        sys.exit(1)

    if not run_bc_train(args.data_dir, args.bc_epochs, args.bc_model):
        sys.exit(1)

    if not args.bc_only:
        run_finetune(args.bc_model, args.data_dir)

    step_banner("PIPELINE COMPLETE")
    print("Next steps:")
    print("  1. Monitor training: tensorboard --logdir logs/")
    print("  2. Evaluate: python agent/evaluate.py")
    print("  3. Add more recordings for better BC initialization")


if __name__ == "__main__":
    main()
