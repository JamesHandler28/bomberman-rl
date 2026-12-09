import sys
import numpy as np
import os
from sb3_contrib import MaskablePPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from train_env import BombermanVsBot

OPPONENT = sys.argv[1] if len(sys.argv) > 1 else "random"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000
BLOCK_PROB = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
SHAPING = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
SIZE = 5

os.makedirs("logs", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("gifs", exist_ok=True)
suffix = f"_b{int(BLOCK_PROB * 100)}" if BLOCK_PROB > 0 else ""
if SHAPING > 0:
    suffix += f"_shape{round(SHAPING * 100)}"
tag = f"{OPPONENT}_s{SIZE}_seed{SEED}{suffix}"

env = DummyVecEnv([lambda: Monitor(
    BombermanVsBot(opponent=OPPONENT, size=SIZE, block_prob=BLOCK_PROB, shaping=SHAPING),
    filename=f"logs/log_{tag}")])
env.seed(SEED)

model = MaskablePPO("MlpPolicy", env, seed=SEED, verbose=1,
                    n_steps=1024, batch_size=256, learning_rate=3e-4)
model.learn(total_timesteps=STEPS)
model.save(f"models/model_{tag}")

# Evaluation: 100 games on 100 different maps (fixed seeds), deterministic policy
game = BombermanVsBot(opponent=OPPONENT, size=SIZE, block_prob=BLOCK_PROB, shaping=SHAPING)
w = d = l = 0
for g in range(100):
    obs, _ = game.reset(seed=10_000 + g)
    while True:
        a, _ = model.predict(obs, action_masks=game.action_masks(), deterministic=True)
        obs, r, term, trunc, _ = game.step(int(a))
        if term or trunc:
            break
    a0, a1 = game.game.alive
    if a0 and not a1:
        w += 1
    elif a1 and not a0:
        l += 1
    else:
        d += 1
print(f"EVAL vs {OPPONENT} (W, D, L): ({w}, {d}, {l})")