"""Central configuration for the Super Hexagon RL agent."""


class Config:
    # --- Screen capture ---
    GAME_WINDOW_TITLE = "hexagon"  # Case-insensitive substring match
    RETINA_SCALE = 2  # macOS Retina: physical pixels = 2x logical points

    # --- Frame processing (polar transform) ---
    OBS_WIDTH = 128    # Angular resolution for polar transform
    OBS_HEIGHT = 64    # Radial resolution for polar transform
    FRAME_STACK = 4    # Number of consecutive frames stacked for observation

    # --- Feature extraction ---
    NUM_SECTORS = 36   # Angular sectors for wall distance "radar" (10° each)

    # --- Polar transform ---
    POLAR_CENTER = None  # (cx, cy) override; None = auto-detect

    # --- Game interaction ---
    ACTIONS_PER_SECOND = 40    # Decisions per second — game is very fast
    RESTART_DELAY = 0.15       # Minimal wait before Space after death
    LEVEL_LOAD_DELAY = 1.5     # Wait for BEGIN countdown
    MAX_RESTART_WAIT = 3.0     # Max seconds to wait for PLAYING state after restart

    # --- State detection ---
    FLASH_INTENSITY_THRESHOLD = 180  # Mean intensity for death flash (observed: 255)
    FLASH_STD_THRESHOLD = 40         # Max std for flash (observed: 0-7)

    # --- Reward ---
    SURVIVAL_REWARD = 0.1   # Reward per step survived
    DEATH_PENALTY = -5.0    # Penalty on death

    # --- Training (QRDQN — Quantile Regression DQN, a Rainbow component) ---
    ALGORITHM = "QRDQN"
    POLICY = "CnnPolicy"
    LEARNING_RATE = 5e-5
    BUFFER_SIZE = 50_000
    LEARNING_STARTS = 500
    BATCH_SIZE = 32
    TAU = 1.0
    GAMMA = 0.99
    TRAIN_FREQ = 4
    TARGET_UPDATE_INTERVAL = 1000
    EXPLORATION_FRACTION = 0.1     # Decay over 10% of training (50K steps → ~2hrs)
    EXPLORATION_INITIAL_EPS = 1.0   # Start fully random for from-scratch training
    EXPLORATION_FINAL_EPS = 0.02
    TOTAL_TIMESTEPS = 500_000
    DEVICE = "mps"

    # --- Logging ---
    LOG_DIR = "./logs"
    MODEL_SAVE_DIR = "./models"
    CHECKPOINT_FREQ = 5_000
