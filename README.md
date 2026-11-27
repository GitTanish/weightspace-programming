# CartPole sensor-flip weight repair

`01_cartpole/play_and_patch.py` demonstrates a 4-parameter linear policy for
Gymnasium's `CartPole-v1`, and repairs a broken pole-angle sensor by changing a
single weight — no retraining.

## Setup

```bash
uv venv
uv pip install gymnasium numpy torch matplotlib
```

## Run

```bash
.venv/Scripts/python.exe 01_cartpole/play_and_patch.py
```

## How it works

The policy is `w = [0.1, 0.2, 1.0, 0.5]` over the observation
`[cart_pos, cart_vel, pole_angle, pole_angular_vel]`. It pushes right (action 1)
when `w · obs > 0`, otherwise left (action 0). Large weights on the two pole
terms keep it balanced; the small position/velocity terms stop it drifting.

`evaluate_policy()` runs 20 seeded episodes and returns mean reward for three
cases:

1. **Clean** — unmodified observations.
2. **Broken** — `obs[2]` (pole angle) is sign-flipped every step, reversing the
   controller's main feedback signal.
3. **Repaired** — only `w[2]` is negated to cancel the sensor flip; the other
   weights are untouched.

## Expected output

```
Score (clean): 500.0
Score (broken): 69.75
Score (repaired): 500.0
```

Episode seeds are fixed (`0..19`), so the numbers are reproducible with
`gymnasium==1.4.0`.

## Other folders

`02_catch/`, `03_mountaincar/` and `04_drone_audit/` are scaffolded but excluded
by `.gitignore`; only `01_cartpole/play_and_patch.py` is tracked.
