import os
import sys
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from selfplay_env import SelfPlayEnv
from train_env import BombermanVsBot

SEED = int(sys.argv[1])
MODE = sys.argv[2] if len(sys.argv) > 2 else "bots"  # "bots" or "mix"
CHUNK = 1_000_000
MAX_CHUNKS = 5
SIZE, BLOCKS, SHAPING, CAP = 11, 0.3, 0.05, 400

tag = f"selfplay_s{SIZE}_seed{SEED}_b30_shape5_{MODE}_cap{CAP}"
pool_dir = f"pools/{tag}"
for d in ("logs", "models", "pools"):
    os.makedirs(d, exist_ok=True)


class PoolCallback(BaseCallback):
    def _on_step(self):
        if self.num_timesteps % 250_000 == 0:
            self.model.save(f"{pool_dir}/ckpt_{self.num_timesteps:07d}")
        return True


env = DummyVecEnv([lambda: Monitor(
    SelfPlayEnv(pool_dir, bot_prob=1.0 if MODE == "bots" else 0.5, mix=True,
                size=SIZE, block_prob=BLOCKS, shaping=SHAPING, max_steps=CAP),
    filename=f"logs/log_{tag}")])
env.seed(SEED)
model = MaskablePPO("MlpPolicy", env, seed=SEED, verbose=0,
                    n_steps=1024, batch_size=256, learning_rate=3e-4)


def evaluate(opp):
    game = BombermanVsBot(opponent=opp, size=SIZE, block_prob=BLOCKS, max_steps=CAP)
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


prev = None
for k in range(1, MAX_CHUNKS + 1):
    model.learn(total_timesteps=CHUNK, reset_num_timesteps=False)
    model.save(f"models/model_{tag}_{k}M")
    res = {o: evaluate(o) for o in ("random", "danger", "chase")}
    for o, r in res.items():
        print(f"EVAL {tag} after {k}M steps vs {o} (W, D, L): {r}", flush=True)
    score = (res["danger"][0] + res["chase"][0]) / 2
    if prev is not None and score < prev + 5:
        print(f"STOP {tag} at {k}M: mean wins {score:.1f} vs {prev:.1f} before", flush=True)
        break
    prev = score