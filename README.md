# Weight-space programming

Two small experiments in reading and editing the weights of tiny policy networks
directly, without retraining.

## Setup

```bash
uv venv
uv pip install gymnasium numpy torch matplotlib
```

## 01 — CartPole sensor-flip repair

`01_cartpole/play_and_patch.py` uses a 4-parameter linear policy on Gymnasium's
`CartPole-v1` and repairs a broken pole-angle sensor by changing one weight.

```bash
.venv/Scripts/python.exe 01_cartpole/play_and_patch.py
```

The policy is `w = [0.1, 0.2, 1.0, 0.5]` over
`[cart_pos, cart_vel, pole_angle, pole_angular_vel]`; it pushes right (action 1)
when `w · obs > 0`, otherwise left. `evaluate_policy()` runs 20 seeded episodes
for three cases:

1. **Clean** — unmodified observations.
2. **Broken** — `obs[2]` (pole angle) is sign-flipped every step, reversing the
   controller's main feedback signal.
3. **Repaired** — only `w[2]` is negated to cancel the sensor flip.

Expected output:

```
Score (clean): 500.0
Score (broken): 69.75
Score (repaired): 500.0
```

## 02 — Catch: train, read, repair, write

`02_catch/env.py` is a minimal 7×7 grid Catch game (3 observations, actions
LEFT/STAY/RIGHT, ±1 terminal reward). `02_catch/train_read_write.py` trains a
59-parameter MLP (3 → 8 ReLU → 3) and then inspects and edits its weights:

```bash
.venv/Scripts/python.exe 02_catch/train_read_write.py
```

1. **Train** — batched REINFORCE with advantage normalization, an entropy bonus,
   and a distance-shaped terminal reward (0 for a catch, down to −1 for a
   max-distance miss).
2. **Read** — print `fc1.weight`; neurons with opposite-sign `ball_x`/`paddle_x`
   coefficients track `ball_x - paddle_x`.
3. **Break & repair** — swap LEFT/RIGHT controls in the environment, then swap
   output rows 0 and 2 to cancel the swap without retraining.
4. **Write** — zero-initialize all 59 parameters and hand-wire a two-neuron ReLU
   circuit that catches the ball with no RL training.

Expected output (fixed seeds, so reproducible):

```
1. Trained RL policy (clean env):              73.0%

--- STATIC AUDIT: fc1.weight [ball_x, paddle_x, ball_y] ---
  Neuron 0: [ +1.39,  +0.19,  +0.30]
  Neuron 1: [ +0.38,  -0.28,  -0.02]
  Neuron 2: [ -1.24,  +1.23,  +0.49] <-- tracks (ball_x - paddle_x)
  Neuron 3: [ -1.18,  +1.44,  +0.31] <-- tracks (ball_x - paddle_x)
  Neuron 4: [ +0.82,  -0.32,  +0.30]
  Neuron 5: [ -0.08,  +0.45,  +0.09]
  Neuron 6: [ -0.91,  +0.81,  -0.28] <-- tracks (ball_x - paddle_x)
  Neuron 7: [ -0.07,  -0.23,  +0.38]

2. Same RL policy (swapped controls):           0.0%
3. Surgically repaired (swapped fc2 rows):     73.0%
4. Hand-written from zeros (clean env):       100.0%
```

## Other folders

`03_mountaincar/` and `04_drone_audit/` are scaffolded but excluded by
`.gitignore`.
