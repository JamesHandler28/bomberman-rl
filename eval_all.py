import os
from sb3_contrib import MaskablePPO
from train_env import BombermanVsBot

BLOCK_PROB = 0.3
lines = []

os.makedirs("results", exist_ok=True)

def evaluate(model, opp):
    game = BombermanVsBot(opponent=opp, size=5, block_prob=BLOCK_PROB)
    w = d = l = 0
    for g in range(100):
        obs, _ = game.reset(seed=10_000 + g)
        while True:
            a, _ = model.predict(obs, action_masks=game.action_masks(), deterministic=True)
            obs, r, term, trunc, _ = game.step(int(a))
            if term or trunc:
                break
        if r > 0:
            w += 1
        elif r < 0:
            l += 1
        else:
            d += 1
    return w, d, l


# trained on blocks (_b30), and the old empty-map models tested on block maps
for label, suffix in [("trained on blocks", "_b30"), ("trained on empty map", "")]:
    for opp in ["random", "danger", "chase"]:
        for seed in range(3):
            path = f"models/model_{opp}_s5_seed{seed}{suffix}"
            if not os.path.exists(path + ".zip"):
                line = f"{label} | {opp} seed {seed} -> MISSING {path}.zip"
            else:
                model = MaskablePPO.load(path)
                w, d, l = evaluate(model, opp)
                line = f"{label} | {opp} seed {seed} -> (W, D, L): ({w}, {d}, {l})"
            print(line, flush=True)
            lines.append(line)

with open("results/eval_results.txt", "w") as f:
    f.write("\n".join(lines))
print("saved eval_results.txt")