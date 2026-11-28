# 02_catch/env.py
import numpy as np


class CatchEnv:
    """Minimal 7x7 grid Catch game: catch a falling ball with a 1-cell paddle."""

    def __init__(self, width: int = 7, height: int = 7, swap_controls: bool = False):
        self.width = width
        self.height = height
        self.swap_controls = swap_controls
        self.rng = np.random.default_rng()
        self.reset()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.ball_x = int(self.rng.integers(0, self.width))
        self.ball_y = 0
        self.paddle_x = self.width // 2
        return self._obs()

    def _obs(self) -> np.ndarray:
        # Normalize coordinates to [0, 1] so hidden-layer weights stay clean and comparable
        return np.array(
            [
                self.ball_x / (self.width - 1),
                self.paddle_x / (self.width - 1),
                self.ball_y / (self.height - 1),
            ],
            dtype=np.float32,
        )

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        # Actions: 0 = LEFT, 1 = STAY, 2 = RIGHT
        if self.swap_controls:
            if action == 0:
                action = 2
            elif action == 2:
                action = 0

        if action == 0:
            self.paddle_x = max(0, self.paddle_x - 1)
        elif action == 2:
            self.paddle_x = min(self.width - 1, self.paddle_x + 1)

        self.ball_y += 1
        done = self.ball_y >= (self.height - 1)

        # Terminal reward only: +1 for catching the ball, -1 for missing
        reward = 0.0
        if done:
            reward = 1.0 if self.ball_x == self.paddle_x else -1.0

        return self._obs(), reward, done
