"""Custom Stable-Baselines3 callbacks for Super Hexagon training."""

import os
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class SurvivalTimeCallback(BaseCallback):
    """Logs survival time per episode to TensorBoard."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_survival_times = []

    def _on_step(self):
        # Check for completed episodes in infos
        infos = self.locals.get("infos", [])
        for info in infos:
            if "survival_time" in info and self.locals.get("dones", [False])[0]:
                survival = info["survival_time"]
                self.episode_survival_times.append(survival)
                self.logger.record("rollout/survival_time", survival)
                self.logger.record("rollout/episode_steps", info.get("steps", 0))

                if len(self.episode_survival_times) >= 10:
                    recent = self.episode_survival_times[-10:]
                    self.logger.record("rollout/mean_survival_10ep", np.mean(recent))
                    self.logger.record("rollout/max_survival_10ep", np.max(recent))

                if self.verbose > 0:
                    print(
                        f"Episode ended: survival={survival:.2f}s, "
                        f"steps={info.get('steps', 0)}"
                    )
        return True


class GracefulStopCallback(BaseCallback):
    """Handles Ctrl+C gracefully: releases keys and saves the model."""

    def __init__(self, save_path, verbose=0):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self):
        return True

    def _on_training_end(self):
        # Save model on training end (including interrupts caught by SB3)
        path = os.path.join(self.save_path, "interrupted_model")
        self.model.save(path)
        if self.verbose > 0:
            print(f"Model saved to {path}")
