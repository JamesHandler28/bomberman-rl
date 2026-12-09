import os
import sys
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from selfplay_env import SelfPlayEnv
from train_env import BombermanVsBot

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 400_000
BLOCK_PROB = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
SHAPING = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
EVERY = int(sys.argv[5]) if len(sys.argv) > 5 else 25_000
SIZE = 5
MODE = sys.argv[6] if len(sys.argv) > 6 else ""
MIX = MODE in ("mix", "bots", "nochase")

tag = f"selfplay_s{SIZE}_seed{SEED}_b{round(BLOCK_PROB * 100)}"
if SHAPING > 0:
    tag += f"_shape{round(SHAPING * 100)}"
pool_dir = f"pools/{tag}"
if MIX:
    tag += f"_{MODE}"
if len(sys.argv) > 7:
    tag += f"_{sys.argv[7]}"
for d in ("logs", "models", "pools"):
    os.makedirs(d, exist_ok=True)


class PoolCallback(BaseCallback):
    def _on_step(self):
        if self.num_timesteps % EVERY == 0:
            self.model.save(f"{pool_dir}/ckpt_{self.num_timesteps:07d}")
        return True


env = DummyVecEnv([lambda: Monitor(
    SelfPlayEnv(pool_dir, bot_prob={"bots": 1.0, "mix": 0.5, "nochase": 1.0}.get(MODE, 0.2), mix=("nochase" if MODE == "nochase" else MIX), size=SIZE, block_prob=BLOCK_PROB, shaping=SHAPING),
    filename=f"logs/log_{tag}")])
env.seed(SEED)

model = MaskablePPO("MlpPolicy", env, seed=SEED, verbose=1,
                    n_steps=1024, batch_size=256, learning_rate=3e-4)
model.learn(total_timesteps=STEPS, callback=PoolCallback())
model.save(f"models/model_{tag}")


def evaluate(opp):
    game = BombermanVsBot(opponent=opp, size=SIZE, block_prob=BLOCK_PROB)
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
    return w, d, l


for opp in ["random", "danger", "chase"]:
    print(f"EVAL {tag} vs {opp} (W, D, L): {evaluate(opp)}")