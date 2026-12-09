"""
Viewer for the Bomberman project.

  python viewer.py maps                              # gallery of random maps -> gifs/maps_5x5.png
  python viewer.py maps --size 11
  python viewer.py watch MODEL OPPONENT              # one match as a GIF in gifs/
  python viewer.py watch MODEL chase --games 3       # three matches on three different maps
  python viewer.py play easy|medium|chase|hard       # play against it (needs: pip install pygame)

MODEL is a path to a saved model, with or without .zip (for example
models/model_selfplay_s5_seed2_b30_shape5_bots_long).
OPPONENT is random, danger, chase, or a path to another saved model.
In every picture, A (blue) is player 0 and B (red) is player 1.
"""
import argparse
import os
import random
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from bomberman_env import BombermanEnv
from bots import random_bot, danger_bot, chase_bot

FLOOR, WALL, BLOCK = (40, 44, 52), (120, 126, 140), (160, 110, 60)
DANGER, BLAST = (95, 45, 45), (255, 170, 40)
BLUE, RED, GRAY = (80, 150, 255), (255, 90, 90), (90, 90, 90)
BOTS = {"random": random_bot, "danger": danger_bot, "chase": chase_bot}
DEFAULT_MODEL = "models/model_selfplay_s5_seed2_b30_shape5_bots_long"


@lru_cache(maxsize=None)
def get_font(size):
    for name in ("arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_board(env, blast=None, label="", cell=90, letters=("A", "B")):
    n = env.size
    bar = max(30, cell // 2)
    img = Image.new("RGB", (n * cell, n * cell + bar), (20, 20, 24))
    d = ImageDraw.Draw(img)
    danger = set()
    for b in env.bombs:
        danger |= env._blast_cells(b["pos"])
    blast = blast or set()
    pad = max(1, cell // 45)
    for r in range(n):
        for c in range(n):
            if env.walls[r, c]:
                color = WALL
            elif env.blocks[r, c]:
                color = BLOCK
            elif (r, c) in blast:
                color = BLAST
            elif (r, c) in danger:
                color = DANGER
            else:
                color = FLOOR
            x, y = c * cell, r * cell
            d.rectangle([x + pad, y + pad, x + cell - pad, y + cell - pad], fill=color)
    big, small = get_font(max(10, int(cell * 0.3))), get_font(max(9, int(cell * 0.27)))
    rb = int(cell * 0.31)
    for b in env.bombs:
        r, c = b["pos"]
        cx, cy = c * cell + cell // 2, r * cell + cell // 2
        d.ellipse([cx - rb, cy - rb, cx + rb, cy + rb], fill=(10, 10, 10))
        d.text((c * cell + cell - int(cell * 0.3), r * cell + 3), str(b["timer"]),
               fill="white", font=small)
    rp = int(cell * 0.22)
    for p, color in enumerate((BLUE, RED)):
        r, c = env.pos[p]
        cx, cy = c * cell + cell // 2, r * cell + cell // 2
        d.ellipse([cx - rp, cy - rp, cx + rp, cy + rp], fill=color if env.alive[p] else GRAY)
        d.text((cx - int(cell * 0.09), cy - int(cell * 0.15)), letters[p], fill="black", font=big)
    d.text((8, n * cell + 6), label, fill="white", font=get_font(max(12, bar // 2)))
    return img


def outcome(env):
    a0, a1 = env.alive
    if a0 and not a1:
        return "A wins"
    if a1 and not a0:
        return "B wins"
    return "draw"


def make_policy(spec, player):
    """Returns f(env) -> action for the given player."""
    if spec in BOTS:
        bot = BOTS[spec]
        return lambda env: bot(env, player)
    from sb3_contrib import MaskablePPO
    path = spec[:-4] if spec.endswith(".zip") else spec
    if not os.path.exists(path + ".zip"):
        raise SystemExit(f"Model not found: {path}.zip  (run from the 496Project folder)")
    model = MaskablePPO.load(path, device="cpu")

    def f(env):
        a, _ = model.predict(env._obs(player), action_masks=env.action_masks(player),
                             deterministic=True)
        return int(a)
    return f


def default_cap(size):
    return 200 if size <= 5 else 400


def cell_for(size):
    return 90 if size <= 7 else 50


# ---------------------------------------------------------------- maps
def cmd_maps(a):
    os.makedirs("gifs", exist_ok=True)
    cell = 44 if a.size <= 7 else 26
    tiles = []
    for i in range(a.count):
        env = BombermanEnv(size=a.size, block_prob=a.blocks)
        env.reset(seed=10_000 + i)
        tiles.append(draw_board(env, label=f"map seed {10_000 + i}", cell=cell))
    cols = 4 if a.count >= 4 else a.count
    rows = (len(tiles) + cols - 1) // cols
    w, h = tiles[0].size
    gap = 10
    sheet = Image.new("RGB", (cols * w + (cols + 1) * gap, rows * h + (rows + 1) * gap), (20, 20, 24))
    for i, t in enumerate(tiles):
        sheet.paste(t, (gap + (i % cols) * (w + gap), gap + (i // cols) * (h + gap)))
    out = f"gifs/maps_{a.size}x{a.size}.png"
    sheet.save(out)
    print("saved", out)


# ---------------------------------------------------------------- watch
def cmd_watch(a):
    os.makedirs("gifs", exist_ok=True)
    cap = a.cap or default_cap(a.size)
    cell = cell_for(a.size)
    max_frames = 120
    results = {"A wins": 0, "B wins": 0, "draw": 0}
    for g in range(a.games):
        seed = a.seed + g
        env = BombermanEnv(size=a.size, block_prob=a.blocks, max_steps=cap)
        env.reset(seed=seed)
        p0, p1 = make_policy(a.model, 0), make_policy(a.opponent, 1)
        frames = [draw_board(env, label=f"map {seed}: start", cell=cell)]
        while True:
            _, _, term, trunc, info = env.step(p0(env), opp_action=p1(env))
            if term or trunc:
                label = f"step {env.steps}: {outcome(env)}"
                frames.append(draw_board(env, info.get("blast"), label, cell))
                break
            if len(frames) < max_frames:
                frames.append(draw_board(env, info.get("blast"), f"step {env.steps}", cell))
        res = outcome(env)
        results[res] += 1
        name = (f"gifs/watch_{os.path.basename(a.model).replace('.zip', '')}"
                f"_vs_{os.path.basename(a.opponent).replace('.zip', '')}_map{seed}.gif")
        dur = [350] * len(frames)
        dur[-1] = 2500
        frames[0].save(name, save_all=True, append_images=frames[1:], duration=dur, loop=0)
        print(f"{name}: {res} after {env.steps} steps")
    if a.games > 1:
        print("totals:", results)


# ---------------------------------------------------------------- play
def cmd_play(a):
    import pygame
    spec = {"easy": "random", "medium": "danger", "chase": "chase", "hard": a.model}[a.mode]
    ai = make_policy(spec, 0)
    cap = a.cap or default_cap(a.size)
    cell = cell_for(a.size)
    env = BombermanEnv(size=a.size, block_prob=a.blocks, max_steps=cap)

    pygame.init()
    bar = max(30, cell // 2)
    screen = pygame.display.set_mode((a.size * cell, a.size * cell + bar))
    pygame.display.set_caption(f"Bomberman vs {a.mode}")
    clock = pygame.time.Clock()
    to_surface = getattr(pygame.image, "frombytes", None) or pygame.image.fromstring
    keymap = {pygame.K_UP: 0, pygame.K_DOWN: 1, pygame.K_LEFT: 2, pygame.K_RIGHT: 3,
              pygame.K_s: 4, pygame.K_PERIOD: 4, pygame.K_SPACE: 5}

    state = {"over": False, "msg": "", "blast": set()}

    def new_game():
        env.reset(seed=random.randrange(1 << 30))
        state.update(over=False, msg="", blast=set())

    def do_step(human_action):
        _, _, term, trunc, info = env.step(ai(env), opp_action=human_action)
        state["blast"] = info.get("blast", set())
        if term or trunc:
            state["over"] = True
            res = outcome(env)
            state["msg"] = {"A wins": "AI wins", "B wins": "YOU WIN", "draw": "Draw"}[res]

    new_game()
    tick_ms = 1000.0 / a.hz
    last_tick = pygame.time.get_ticks()
    pending = None
    frame = 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    new_game()
                elif event.key in keymap and not state["over"]:
                    if a.turns:
                        do_step(keymap[event.key])
                    else:
                        pending = keymap[event.key]
        if a.selftest:
            frame += 1
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=random.choice(list(keymap))))
            if frame > a.selftest:
                running = False
        now = pygame.time.get_ticks()
        if not a.turns and not state["over"] and now - last_tick >= tick_ms:
            act = pending
            if act is None:
                pressed = pygame.key.get_pressed()
                for k, v in keymap.items():
                    if pressed[k]:
                        act = v
                        break
            do_step(4 if act is None else act)
            pending = None
            last_tick = now
        if state["over"]:
            label = f"{state['msg']}!  R = new map, Esc = quit"
        else:
            label = f"vs {a.mode} | step {env.steps}/{cap} | blue A = AI, red B = you"
        img = draw_board(env, state["blast"], label, cell)
        screen.blit(to_surface(img.tobytes(), img.size, "RGB"), (0, 0))
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("maps")
    m.add_argument("--size", type=int, default=5)
    m.add_argument("--blocks", type=float, default=0.3)
    m.add_argument("--count", type=int, default=8)

    w = sub.add_parser("watch")
    w.add_argument("model")
    w.add_argument("opponent")
    w.add_argument("--seed", type=int, default=10_000)
    w.add_argument("--games", type=int, default=1)
    w.add_argument("--size", type=int, default=5)
    w.add_argument("--cap", type=int, default=None)
    w.add_argument("--blocks", type=float, default=0.3)

    g = sub.add_parser("play")
    g.add_argument("mode", choices=["easy", "medium", "chase", "hard"])
    g.add_argument("--model", default=DEFAULT_MODEL)
    g.add_argument("--size", type=int, default=5)
    g.add_argument("--cap", type=int, default=None)
    g.add_argument("--blocks", type=float, default=0.3)
    g.add_argument("--hz", type=float, default=3.0, help="game ticks per second")
    g.add_argument("--turns", action="store_true", help="game advances only when you press a key")
    g.add_argument("--selftest", type=int, default=0, help=argparse.SUPPRESS)

    a = p.parse_args()
    {"maps": cmd_maps, "watch": cmd_watch, "play": cmd_play}[a.cmd](a)


if __name__ == "__main__":
    main()