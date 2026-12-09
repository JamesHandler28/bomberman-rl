import sys
import os
from PIL import Image, ImageDraw, ImageFont
from sb3_contrib import MaskablePPO
from train_env import BombermanVsBot

OPP = sys.argv[1]
SEED = int(sys.argv[2])
GAME_SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000
BLOCK_PROB = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
MAX_STEPS = 60  # cap GIF length for long stalling games

CELL = 90
FLOOR, WALL, BLOCK = (40, 44, 52), (120, 126, 140), (160, 110, 60)
DANGER, BLAST = (95, 45, 45), (255, 170, 40)
BLUE, RED, GRAY = (80, 150, 255), (255, 90, 90), (90, 90, 90)

try:
    FONT = ImageFont.truetype("arial.ttf", 26)
except OSError:
    FONT = ImageFont.load_default()


def center(r, c):
    return c * CELL + CELL // 2, r * CELL + CELL // 2


def draw_frame(g, blast, label):
    n = g.size
    img = Image.new("RGB", (n * CELL, n * CELL + 44), (20, 20, 24))
    d = ImageDraw.Draw(img)
    danger = set()
    for b in g.bombs:
        danger |= g._blast_cells(b["pos"])
    for r in range(n):
        for c in range(n):
            if g.walls[r, c]:
                color = WALL
            elif g.blocks[r, c]:
                color = BLOCK
            elif (r, c) in blast:
                color = BLAST
            elif (r, c) in danger:
                color = DANGER
            else:
                color = FLOOR
            x, y = c * CELL, r * CELL
            d.rectangle([x + 2, y + 2, x + CELL - 2, y + CELL - 2], fill=color)
    for b in g.bombs:
        r, c = b["pos"]
        cx, cy = center(r, c)
        d.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], fill=(10, 10, 10))
        d.text((c * CELL + CELL - 26, r * CELL + 6), str(b["timer"]), fill="white", font=FONT)
    for p, color in enumerate((BLUE, RED)):
        r, c = g.pos[p]
        cx, cy = center(r, c)
        d.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], fill=color if g.alive[p] else GRAY)
        d.text((cx - 8, cy - 14), "AB"[p], fill="black", font=FONT)
    d.text((8, n * CELL + 8), label, fill="white", font=FONT)
    return img


env = BombermanVsBot(opponent=OPP, size=5, block_prob=BLOCK_PROB)
suffix = f"_b{int(BLOCK_PROB * 100)}" if BLOCK_PROB > 0 else ""
model = MaskablePPO.load(f"models/model_{OPP}_s5_seed{SEED}{suffix}")
g = env.game

obs, _ = env.reset(seed=GAME_SEED)
frames = [draw_frame(g, set(), "start")]
step = 0
while step < MAX_STEPS:
    a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
    obs, r, term, trunc, info = env.step(int(a))
    step += 1
    label = f"step {step}"
    if term:
        label += "  A wins" if r > 0 else ("  B wins" if r < 0 else "  draw")
    frames.append(draw_frame(g, info.get("blast", set()), label))
    if term or trunc:
        break

os.makedirs("gifs", exist_ok=True)
name = f"gifs/{OPP}_seed{SEED}_game{GAME_SEED}.gif"
durations = [450] * len(frames)
durations[-1] = 2000
frames[0].save(name, save_all=True, append_images=frames[1:], duration=durations, loop=0)
print("saved", name, "with", len(frames), "frames")