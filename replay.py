import sys
from sb3_contrib import MaskablePPO
from train_env import BombermanVsBot

OPP = sys.argv[1]
SEED = int(sys.argv[2])
MAX_PRINT = 25

env = BombermanVsBot(opponent=OPP, size=5)
model = MaskablePPO.load(f"models/model_{OPP}_s5_seed{SEED}")
g = env.game
NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "STAY", "BOMB"]


def show(step, action):
    grid = [["." for _ in range(g.size)] for _ in range(g.size)]
    for r in range(g.size):
        for c in range(g.size):
            if g.walls[r, c]:
                grid[r][c] = "#"
            elif g.blocks[r, c]:
                grid[r][c] = "+"
    for b in g.bombs:
        r, c = b["pos"]
        grid[r][c] = str(b["timer"])
    for p, ch in enumerate("AB"):
        if g.alive[p]:
            r, c = g.pos[p]
            grid[r][c] = ch
    print(f"step {step}, A did {NAMES[action]}")
    print("\n".join(" ".join(row) for row in grid))
    print()


obs, _ = env.reset(seed=10_000)
step = 0
while True:
    a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
    a = int(a)
    obs, r, term, trunc, _ = env.step(a)
    step += 1
    if step <= MAX_PRINT:
        show(step, a)
    if term or trunc:
        print("game over at step", step, "reward", r, "alive:", g.alive)
        break