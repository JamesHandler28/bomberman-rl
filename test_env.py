import numpy as np
from stable_baselines3.common.env_checker import check_env
from train_env import BombermanVsBot

env = BombermanVsBot(opponent="chase", size=5)
check_env(env)
print("check_env passed")

# Random legal actions for a few episodes, using the mask
rng = np.random.default_rng(0)
for ep in range(3):
    obs, _ = env.reset(seed=ep)
    total, steps = 0.0, 0
    while True:
        legal = np.flatnonzero(env.action_masks())
        obs, r, term, trunc, _ = env.step(int(rng.choice(legal)))
        total += r
        steps += 1
        if term or trunc:
            break
    print("episode", ep, "steps", steps, "reward", total)