from sb3_contrib import MaskablePPO
from bomberman_env import BombermanEnv

POOL = "pools/selfplay_s5_seed0_b30"
A = MaskablePPO.load(f"{POOL}/ckpt_0050000", device="cpu")
B = MaskablePPO.load(f"{POOL}/ckpt_0400000", device="cpu")


def act(m, env, p):
    a, _ = m.predict(env._obs(p), action_masks=env.action_masks(p), deterministic=True)
    return int(a)


w = d = l = 0
steps = []
for g in range(40):
    env = BombermanEnv(size=5, block_prob=0.3)
    env.reset(seed=20_000 + g)
    while True:
        _, _, term, trunc, _ = env.step(act(A, env, 0), opp_action=act(B, env, 1))
        if term or trunc:
            break
    a0, a1 = env.alive
    if a0 and not a1:
        w += 1
    elif a1 and not a0:
        l += 1
    else:
        d += 1
    steps.append(env.steps)
print("A=50k (player 0) vs B=400k: W, D, L =", (w, d, l))
print("average game length:", sum(steps) / len(steps))