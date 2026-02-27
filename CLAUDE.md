# Super Hexagon RL Agent

An RL agent that learns to play Super Hexagon (Mac App Store / Steam) using behavior cloning from expert demos, then fine-tunes with recurrent DQN (R2D2).

## Architecture

```
Raw screen → Grayscale → Crop → Polar transform (128x64) → Frame stack (4) → CNN → LSTM → Q-values
```

**Polar transform** converts the radial game into a side-scroller-like view where walls appear as horizontal bars. This is the key insight that makes CNNs effective.

## Project Structure

```
config.py                  — All hyperparameters
capture/                   — Screen capture (mss) + window detection (Quartz on macOS)
input/controller.py        — Keyboard input via CGEvent (macOS) or pynput
processing/                — Frame processor, polar transform, state detection
environment/               — Gymnasium env with gap-tracking reward
agent/
  behavior_clone.py        — Supervised learning from expert demos
  r2d2.py                  — R2D2 recurrent DQN (CNN → LSTM → Q-head)
  finetune.py              — BC → QRDQN fine-tuning with demo replay buffer
  heuristic.py             — Rule-based agent (cartesian ring scan)
  eval_r2d2.py             — Evaluate trained R2D2 model
tools/
  record_gameplay.py       — macOS recorder (saves NPZ directly)
  record_windows.py        — Windows recorder (saves video + CSV)
  convert_recording.py     — Convert video+CSV → NPZ format
recorder_package/          — Standalone Windows recorder (run.bat, auto-installs deps)
run_pipeline.py            — End-to-end: convert → BC → RL
```

## Recording Expert Demos

### macOS
```bash
python3 tools/record_gameplay.py
# Saves to data/demo_mac.npz — (N, 4, 64, 128) uint8 polar frames + actions
```

### Windows
```bash
cd recorder_package
run.bat
# Saves video.avi + actions.csv to recordings/
# Then convert:
python3 tools/convert_recording.py sessions/ -o data/
```

## Training Pipeline

### 1. Behavior Clone from expert demos
```bash
python3 agent/behavior_clone.py --data-dir data --epochs 100
# Requires: data/demo_*.npz files
# Outputs: models/bc_policy.pt
```

### 2. Fine-tune with RL (requires game running)
```bash
python3 agent/finetune.py --bc-model models/bc_policy.pt --data-dir data
# Or train R2D2 from scratch / resume:
python3 agent/r2d2.py
python3 agent/r2d2.py --resume models/r2d2_ep400.pt
```

### 3. Full pipeline
```bash
python3 run_pipeline.py --sessions sessions/    # Convert + BC + RL
python3 run_pipeline.py --bc-only               # BC only
python3 run_pipeline.py --finetune-only          # RL only
```

## Key Technical Details

- **Observations**: (4, 64, 128) uint8 stacked polar frames
- **Actions**: Discrete(3) — nothing, left, right
- **Reward**: 0.02/step alive + 0.2*exp(-angular_err²/0.09) gap tracking - 5.0 death
- **R2D2**: CNN → LSTM(256) → Dueling Q-head, episode replay buffer, Double DQN
- **Frame skip**: 2 (action repeated for 2 game ticks at 40Hz → 20 decisions/s)
- **Device**: MPS (Apple Silicon) — don't use pin_memory=True

## Platform Notes

- **macOS**: Requires Screen Recording + Accessibility permissions for Terminal
- **Windows**: recorder_package/ is standalone, auto-installs dependencies
- `pyobjc-framework-Quartz` is macOS-only (window detection + key events)
- `mss` handles screen capture cross-platform
- CLAHE normalization in polar transform unifies cross-platform visual differences

## Current Results

- Heuristic agent (ring scan): 7.9s mean, 21.8s best
- R2D2 from scratch: training in progress, needs expert demos to bootstrap
- BC on expert demos: 83.7% val accuracy (on limited data)
