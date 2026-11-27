import gymnasium as gym
import numpy as np

def evaluate_policy(
    weights: np.ndarray ,
    n_episodes: int= 20,
    invert_angle_sensor: bool =False,
    ) -> float:
    """4-parameter linear policy on CartPole-v1 and return mean episode reward."""
    env = gym.make("CartPole-v1")
    rewards = []

    for ep in range(n_episodes):
        obs, _ =env.reset(seed=ep)
        total_reward= 0.0

        while True:
            if invert_angle_sensor:
                obs = obs.copy()
                obs[2] *= -1.0

            # linear decision boundary: push right(1) if dot product > 0, else left(0)
            action = 1 if float(np.dot(weights, obs)) > 0.0 else 0
            obs, reward, terminated, truncated , _ = env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        rewards.append(total_reward)

    env.close()
    return float(np.mean(rewards))

def main():
    # obs = [cart_pos, cart_vel, pole_angle, pole_angular_vel]
    # Why these weights work:
        # - Large positive weights on pole_angle (1.0) & pole_angular_vel (0.5):
        #   if the pole tilts or falls right (>0), push the cart right (action=1) to catch it.
        # - Small positive weights on cart_pos (0.1) & cart_vel (0.2):
        #   gently nudge the cart back toward center so it doesn't drift off-screen.
    w = np.array([0.1, 0.2, 1.0, 0.5], dtype=np.float32)

    # 1. zero training policy
    score_clean = evaluate_policy(w, invert_angle_sensor=False)
    print(f"Score (clean): {score_clean}")

    # invert the pole angle sensor in the environment
    score_broken = evaluate_policy(w, invert_angle_sensor=True)
    print(f"Score (broken): {score_broken}")

    # fix : surgical 1-parameter weight edit (cancel the sign flip at the input weights))
    w_repaired = w.copy()
    w_repaired[2] *= -1.0
    score_repaired = evaluate_policy(w_repaired, invert_angle_sensor=True)
    print(f"Score (repaired): {score_repaired}")

if __name__ == "__main__":
    main()
