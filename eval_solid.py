import os
import sys
from sb3_contrib import MaskablePPO
from train_env import BombermanVsBot

# usage: python eval_solid.py [model_path ...]   (paths with or without .zip)
DEFAULT = [f"models/model_selfplay_s5_seed{s}_b30_shape5_bots_long" for s in range(3)]
models = sys.argv[1:] or DEFAULT
SIZE, BLOCKS, MAPS = 5, 0.3, 100
os.makedirs("results", exist_ok=True)


def evaluate(model, opp, solid):
    game = BombermanVsBot(opponent=opp, size=SIZE, block_prob=BLOCKS, solid_players=solid)
    w = d = l = 0
    for g in range(MAPS):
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


lines = []
for path in models:
    name = os.path.basename(path).replace(".zip", "")
    model = MaskablePPO.load(path[:-4] if path.endswith(".zip") else path, device="cpu")
    for opp in ("random", "danger", "chase"):
        old = evaluate(model, opp, False)
        new = evaluate(model, opp, True)
        line = f"{name} vs {opp}: old rule (W, D, L) {old} | new rule {new}"
        print(line, flush=True)
        lines.append(line)
open("results/eval_solid.txt", "w").write("\n".join(lines))
print("saved results/eval_solid.txt")