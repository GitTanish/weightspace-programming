# 02_catch/train_read_write.py
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from env import CatchEnv


class CatchMLP(nn.Module):
    """59-parameter policy network: 3 inputs -> 8 ReLU hidden -> 3 action logits."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(3, 8)
        self.fc2 = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


@torch.no_grad()
def evaluate(model: CatchMLP, n_episodes: int = 200, swap_controls: bool = False) -> float:
    """Return greedy catch win-rate (%) over fixed seeds."""
    env = CatchEnv(swap_controls=swap_controls)
    wins = 0
    for ep in range(n_episodes):
        obs = env.reset(seed=1000 + ep)
        done = False
        while not done:
            logits = model(torch.from_numpy(obs))
            action = int(torch.argmax(logits).item())
            obs, reward, done = env.step(action)
        if reward > 0:
            wins += 1
    return (wins / n_episodes) * 100.0


def train_reinforce(episodes: int = 6400, batch_eps: int = 32, lr: float = 0.01) -> CatchMLP:
    """Train a 59-parameter policy using batched REINFORCE with baseline + entropy bonus."""
    torch.manual_seed(42)
    model = CatchMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    env = CatchEnv()

    batch_log_probs = []
    batch_entropies = []
    batch_rewards = []

    for ep in range(1, episodes + 1):
        obs = env.reset(seed=ep)
        ep_log_probs = []
        ep_entropies = []
        done = False

        while not done:
            dist = Categorical(logits=model(torch.from_numpy(obs)))
            action = dist.sample()
            ep_log_probs.append(dist.log_prob(action))
            ep_entropies.append(dist.entropy())
            obs, reward, done = env.step(int(action.item()))

        batch_log_probs.append(torch.stack(ep_log_probs).sum())
        batch_entropies.append(torch.stack(ep_entropies).mean())
        # Dense terminal signal: 0.0 for a catch, down to -1.0 for a max-distance miss
        shaped_reward = -abs(env.ball_x - env.paddle_x) / (env.width - 1)
        batch_rewards.append(shaped_reward)

        if ep % batch_eps == 0:
            r = torch.tensor(batch_rewards, dtype=torch.float32)
            # Normalize returns so catches always push up and misses push down proportionally
            adv = (r - r.mean()) / (r.std() + 1e-8)

            policy_loss = -(torch.stack(batch_log_probs) * adv).mean()
            # Entropy bonus keeps exploration alive so the policy doesn't freeze early
            entropy_bonus = torch.stack(batch_entropies).mean()
            loss = policy_loss - 0.02 * entropy_bonus

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_log_probs.clear()
            batch_entropies.clear()
            batch_rewards.clear()

    return model


def compile_from_zeros() -> CatchMLP:
    """
    WRITE: Zero-initialize all 59 parameters and hand-wire a 2-neuron ReLU circuit.
    Grid step size is 1/6 (~0.167), so scaling difference by 10 gives >= 1.67 when misaligned.
    A bias of -0.5 keeps both neurons strictly off (0.0) when ball_x == paddle_x.
    """
    model = CatchMLP()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # Neuron 0 fires iff ball_x > paddle_x  -> push RIGHT (action 2)
        model.fc1.weight[0] = torch.tensor([10.0, -10.0, 0.0])
        model.fc1.bias[0] = -0.5

        # Neuron 1 fires iff paddle_x > ball_x  -> push LEFT (action 0)
        model.fc1.weight[1] = torch.tensor([-10.0, 10.0, 0.0])
        model.fc1.bias[1] = -0.5

        # Route hidden neurons to actions; default to STAY (action 1) when aligned
        model.fc2.weight[2, 0] = 10.0
        model.fc2.weight[0, 1] = 10.0
        model.fc2.bias[1] = 1.0

    return model


def main():
    # 1. TRAIN with RL
    model = train_reinforce()
    print(f"1. Trained RL policy (clean env):            {evaluate(model):6.1f}%")

    # 2. READ: Inspect Layer 1 weights statically (look for opposite signs on ball_x vs paddle_x)
    w1 = model.fc1.weight.detach().numpy()
    print("\n--- STATIC AUDIT: fc1.weight [ball_x, paddle_x, ball_y] ---")
    for i, row in enumerate(w1):
        tag = " <-- tracks (ball_x - paddle_x)" if row[0] * row[1] < -0.5 else ""
        print(f"  Neuron {i}: [{row[0]:+6.2f}, {row[1]:+6.2f}, {row[2]:+6.2f}]{tag}")

    # 3. BREAK & FIX: Swap LEFT/RIGHT controls in the environment
    print(f"\n2. Same RL policy (swapped controls):        {evaluate(model, swap_controls=True):6.1f}%")

    repaired = copy.deepcopy(model)
    with torch.no_grad():
        # Surgical row-swap on output layer: swap action 0 (LEFT) and action 2 (RIGHT)
        repaired.fc2.weight[[0, 2]] = repaired.fc2.weight[[2, 0]].clone()
        repaired.fc2.bias[[0, 2]] = repaired.fc2.bias[[2, 0]].clone()

    print(f"3. Surgically repaired (swapped fc2 rows):   {evaluate(repaired, swap_controls=True):6.1f}%")

    # 4. WRITE: Zero-init sparse compilation (zero RL training)
    hand_written = compile_from_zeros()
    print(f"4. Hand-written from zeros (clean env):      {evaluate(hand_written):6.1f}%")


if __name__ == "__main__":
    main()
