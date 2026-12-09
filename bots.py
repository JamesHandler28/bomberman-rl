from collections import deque

MOVES = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # UP, DOWN, LEFT, RIGHT


def danger_cells(env):
    cells = set()
    for b in env.bombs:
        cells |= env._blast_cells(b["pos"])
    return cells


def bfs_first_step(env, player, is_goal, max_dist=99):
    """Shortest path to a goal cell. Returns (first_action, distance) or None."""
    start = env.pos[player]
    if is_goal(start):
        return (env.STAY, 0)
    queue = deque([(start, None, 0)])
    seen = {start}
    while queue:
        (r, c), first, d = queue.popleft()
        if d >= max_dist:
            continue
        for a, (dr, dc) in MOVES.items():
            nxt = (r + dr, c + dc)
            if nxt in seen or not env._can_enter(nxt[0], nxt[1], player):
                continue
            seen.add(nxt)
            f = first if first is not None else a
            if is_goal(nxt):
                return (f, d + 1)
            queue.append((nxt, f, d + 1))
    return None


def can_escape_after_bombing(env, player):
    danger = danger_cells(env)
    blast = env._blast_cells(env.pos[player])
    res = bfs_first_step(env, player,
                         lambda p: p not in danger and p not in blast,
                         max_dist=env.fuse - 2)
    return res is not None


def random_bot(env, player):
    legal = [a for a in range(6) if env.action_masks(player)[a]]
    return int(env.np_random.choice(legal))


def danger_bot(env, player, bomb_prob=0.1):
    danger = danger_cells(env)
    me = env.pos[player]
    if me in danger:
        res = bfs_first_step(env, player, lambda p: p not in danger)
        return res[0] if res else env.STAY
    mask = env.action_masks(player)
    if mask[env.BOMB] and env.np_random.random() < bomb_prob:
        if can_escape_after_bombing(env, player):
            return env.BOMB
    options = []
    for a in range(5):
        if not mask[a]:
            continue
        if a in MOVES:
            nxt = (me[0] + MOVES[a][0], me[1] + MOVES[a][1])
            if nxt in danger:
                continue
        options.append(a)
    return int(env.np_random.choice(options))


def chase_bot(env, player):
    danger = danger_cells(env)
    me = env.pos[player]
    if me in danger:
        return danger_bot(env, player, bomb_prob=0.0)
    mask = env.action_masks(player)
    opp = env.pos[1 - player]
    blast = env._blast_cells(me)
    if mask[env.BOMB] and can_escape_after_bombing(env, player):
        if opp in blast or any(env.blocks[r, c] for r, c in blast):
            return env.BOMB
    res = bfs_first_step(env, player,
                         lambda p: p not in danger
                         and abs(p[0] - opp[0]) + abs(p[1] - opp[1]) <= 1)
    if res:
        a = res[0]
        if a in MOVES:
            nxt = (me[0] + MOVES[a][0], me[1] + MOVES[a][1])
            if nxt in danger:
                return env.STAY
        return a
    return danger_bot(env, player, bomb_prob=0.0)