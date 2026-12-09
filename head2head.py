from sb3_contrib import MaskablePPO
from bomberman_env import BombermanEnv


def act(m, env, p):
    a, _ = m.predict(env._obs(p), action_masks=env.action_masks(p), deterministic=True)
    return int(a)


def play(m0, m1, seed):
    env = BombermanEnv(size=5, block_prob=0.3)
    env.reset(seed=seed)
    while True:
        _, _, term, trunc, _ = env.step(act(m0, env, 0), opp_action=act(m1, env, 1))
        if term or trunc:
            break
    a0, a1 = env.alive
    return "W" if (a0 and not a1) else "L" if (a1 and not a0) else "D"


FLIP = {"W": "L", "L": "W", "D": "D"}
for seed in range(3):
    hero = MaskablePPO.load(f"models/model_selfplay_s5_seed{seed}_b30_shape5_bots", device="cpu")
    for name in ["b30", "b30_shape5", "b30_shape5_mix"]:
        opp = MaskablePPO.load(f"models/model_selfplay_s5_seed{seed}_{name}", device="cpu")
        c = {"W": 0, "D": 0, "L": 0}
        for g in range(100):
            m = 30_000 + g
            c[play(hero, opp, m)] += 1          # bots-only agent as player 0
            c[FLIP[play(opp, hero, m)]] += 1    # bots-only agent as player 1
        print(f"bots-only seed {seed} vs {name} (W, D, L of 200):", (c["W"], c["D"], c["L"]), flush=True)