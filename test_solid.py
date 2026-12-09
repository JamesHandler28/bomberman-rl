from bomberman_env import BombermanEnv as E

U, D, L, R, S, B = range(6)


def setup(p0, p1, solid=True):
    e = E(size=5, block_prob=0.0, solid_players=solid)
    e.reset(seed=0)
    e.pos = [p0, p1]
    return e


checks = []

e = setup((0, 0), (0, 1)); e.step(R, opp_action=S)
checks.append(("walking into the other player is blocked", e.pos == [(0, 0), (0, 1)]))

e = setup((0, 0), (0, 2)); e.step(R, opp_action=L)
checks.append(("both moving into the same empty cell: neither moves", e.pos == [(0, 0), (0, 2)]))

e = setup((0, 0), (0, 1)); e.step(R, opp_action=L)
checks.append(("swapping places is blocked", e.pos == [(0, 0), (0, 1)]))

e = setup((0, 0), (0, 1)); e.step(R, opp_action=R)
checks.append(("following into a cell being vacated is blocked, leader moves", e.pos == [(0, 0), (0, 2)]))

e = setup((0, 0), (0, 1))
checks.append(("action mask hides the move into the other player",
               (not e.action_masks(0)[R]) and e.action_masks(0)[D] and not e.action_masks(1)[L]))

e1 = setup((2, 0), (2, 2)); e1.step(R, opp_action=L)
e2 = setup((2, 2), (2, 0)); e2.step(L, opp_action=R)
checks.append(("no first-mover advantage (mirror cases agree)",
               e1.pos == [(2, 0), (2, 2)] and e2.pos == [(2, 2), (2, 0)]))

e = setup((0, 0), (0, 1), solid=False); e.step(R, opp_action=S)
checks.append(("with the option off, the old behavior is unchanged (players overlap)", e.pos[0] == (0, 1)))

for name, ok in checks:
    print("PASS" if ok else "FAIL", "-", name)
print("ALL PASS" if all(ok for _, ok in checks) else "SOME FAILED")