import glob
import itertools
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sb3_contrib import MaskablePPO
from bomberman_env import BombermanEnv
from bots import random_bot, danger_bot, chase_bot

POOL = sys.argv[1]
TAG = os.path.basename(POOL.rstrip("/\\"))
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 50_000
GAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 40  # per side, per pair
BLOCKS, SIZE = 0.3, 5
os.makedirs("results", exist_ok=True)


def model_player(model):
    def f(env, player):
        act, _ = model.predict(env._obs(player), action_masks=env.action_masks(player),
                               deterministic=True)
        return int(act)
    return f


players = {"random": random_bot, "danger": danger_bot, "chase": chase_bot}
for path in sorted(glob.glob(os.path.join(POOL, "ckpt_*.zip"))):
    step = int(os.path.basename(path)[5:12])
    if step % STRIDE == 0:
        players[f"ckpt_{step // 1000}k"] = model_player(MaskablePPO.load(path, device="cpu"))


def play(f0, f1, seed):
    env = BombermanEnv(size=SIZE, block_prob=BLOCKS)
    env.reset(seed=seed)
    while True:
        _, _, term, trunc, _ = env.step(f0(env, 0), opp_action=f1(env, 1))
        if term or trunc:
            break
    a0, a1 = env.alive
    return 1.0 if (a0 and not a1) else 0.0 if (a1 and not a0) else 0.5


names = list(players)
n = len(names)
pts = np.zeros((n, n))
games = np.zeros((n, n))
for i, j in itertools.combinations(range(n), 2):
    for g in range(GAMES):
        seed = 20_000 + g
        s = play(players[names[i]], players[names[j]], seed)  # i is player 0
        pts[i, j] += s
        pts[j, i] += 1 - s
        s = play(players[names[j]], players[names[i]], seed)  # j is player 0
        pts[j, i] += s
        pts[i, j] += 1 - s
        games[i, j] += 2
        games[j, i] += 2
    print("done", names[i], "vs", names[j], flush=True)

# Fit ratings by maximum likelihood. One virtual draw per pair keeps 100% records finite.
r = np.zeros(n)
for _ in range(3000):
    grad = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if i != j:
                e = 1 / (1 + 10 ** ((r[j] - r[i]) / 400))
                grad[i] += (pts[i, j] + 0.5) - (games[i, j] + 1) * e
    r += 100 * grad / (games.sum(axis=1) + n - 1)
r = r - r[names.index("random")] + 1000

order = np.argsort(-r)
lines = [f"{names[i]:>12}  Elo {r[i]:7.0f}" for i in order]
print("\n".join(lines))
open(f"results/elo_{TAG}.txt", "w").write("\n".join(lines))

rate = pts / np.maximum(games, 1)
rate[np.arange(n), np.arange(n)] = np.nan
M = rate[np.ix_(order, order)]
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1)
ax.set_xticks(range(n), [names[i] for i in order], rotation=60, ha="right")
ax.set_yticks(range(n), [names[i] for i in order])
for y in range(n):
    for x in range(n):
        if y != x:
            ax.text(x, y, f"{M[y, x]:.2f}", ha="center", va="center", fontsize=7)
ax.set_title("Score of row player vs column player (win=1, draw=0.5)")
fig.colorbar(im)
fig.tight_layout()
fig.savefig(f"results/elo_{TAG}_matrix.png", dpi=150)
print(f"saved results/elo_{TAG}.txt and results/elo_{TAG}_matrix.png")