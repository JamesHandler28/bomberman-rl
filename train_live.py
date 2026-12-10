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
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 11
CAP = int(sys.argv[4]) if len(sys.argv) > 4 else (200 if SIZE <= 5 else 400)
TOTAL = int(os.environ.get("TOTAL_STEPS", 5_000_000))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 100_000))
EVAL_MAPS = int(os.environ.get("EVAL_MAPS", 30))
FINAL_MAPS = int(os.environ.get("FINAL_MAPS", 100))
BLOCKS, SHAPING = 0.3, 0.05

tag = f"live_s{SIZE}_seed{SEED}_b30_shape5_{MODE}_cap{CAP}"
pool_dir = f"pools/{tag}"
for d in ("logs", "models", "pools", "tb"):
    os.makedirs(d, exist_ok=True)
try:
    os.remove("STOP")  # a leftover stop file from an earlier run would end this one at once
except OSError:
    pass


def evaluate(model, opp, maps):
    game = BombermanVsBot(opponent=opp, size=SIZE, block_prob=BLOCKS, max_steps=CAP)
    w = d = l = 0
    for g in range(maps):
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


class LiveCallback(BaseCallback):
    """Every EVAL_EVERY steps: play a few games and add the win and draw rates to the graphs.
    Create a file named STOP in the project folder to end training cleanly."""

    def __init__(self):
        super().__init__()
        self.last_eval = 0
        self.last_save = 0
        self.stop = False

    def _on_step(self):
        return not self.stop

    def _on_rollout_end(self):
        t = self.num_timesteps
        if os.path.exists("STOP"):
            self.stop = True
            print(f"STOP file found: ending {tag} at {t} steps", flush=True)
            return
        if t - self.last_save >= 250_000:
            self.last_save = t
            self.model.save(f"{pool_dir}/ckpt_{t:09d}")
            self.model.save(f"models/model_{tag}_latest")
        if t - self.last_eval >= EVAL_EVERY:
            self.last_eval = t
            for opp in ("danger", "chase"):
                w, d, l = evaluate(self.model, opp, EVAL_MAPS)
                self.logger.record(f"eval/wins_{opp}", 100.0 * w / EVAL_MAPS)
                self.logger.record(f"eval/draws_{opp}", 100.0 * d / EVAL_MAPS)


env = DummyVecEnv([lambda: Monitor(
    SelfPlayEnv(pool_dir, bot_prob=1.0 if MODE == "bots" else 0.5, mix=True,
                size=SIZE, block_prob=BLOCKS, shaping=SHAPING, max_steps=CAP),
    filename=f"logs/log_{tag}")])
env.seed(SEED)
RESUME = os.environ.get("RESUME") == "1"
if RESUME:
    # continue from the saved final model (a copy of it is kept as ..._1M by hand)
    model = MaskablePPO.load(f"models/model_{tag}", env=env, tensorboard_log="tb", device="cpu")
    print(f"RESUME {tag} from {model.num_timesteps} steps", flush=True)
else:
    model = MaskablePPO("MlpPolicy", env, seed=SEED, verbose=0, n_steps=1024, batch_size=256,
                        learning_rate=3e-4, tensorboard_log="tb")
model.learn(total_timesteps=TOTAL, callback=LiveCallback(), tb_log_name=tag,
            reset_num_timesteps=not RESUME)
model.save(f"models/model_{tag}")

for opp in ("random", "danger", "chase"):
    print(f"EVAL {tag} after {model.num_timesteps} steps vs {opp} (W, D, L): "
          f"{evaluate(model, opp, FINAL_MAPS)}", flush=True)