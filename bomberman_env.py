import numpy as np
import gymnasium as gym
from gymnasium import spaces
import os

class BombermanEnv(gym.Env):
    UP, DOWN, LEFT, RIGHT, STAY, BOMB = range(6)

    def __init__(self, size=5, block_prob=0.0, max_steps=200, fuse=5, blast_range=2, shaping=0.0, bonus_cap=10, solid_players=None):
        super().__init__()
        assert size % 2 == 1, "size must be odd so pillars line up"
        self.size = size
        self.block_prob = block_prob
        self.max_steps = max_steps
        self.fuse = fuse
        self.blast_range = blast_range
        self.shaping = shaping
        self.bonus_cap = bonus_cap
        if solid_players is None:
            solid_players = os.environ.get("BOMBERMAN_SOLID") == "1"
        self.solid_players = solid_players
        self.action_space = spaces.Discrete(6)
        # channels: walls, blocks, bomb timer, danger, self, opponent
        self.observation_space = spaces.Box(0.0, 1.0, (6, size, size), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        n = self.size

        # Fixed pillars on every odd row and odd column
        self.walls = np.zeros((n, n), dtype=bool)
        self.walls[1::2, 1::2] = True

        # Random destructible blocks, never on pillars
        self.blocks = np.zeros((n, n), dtype=bool)
        if self.block_prob > 0:
            rand = self.np_random.random((n, n)) < self.block_prob
            self.blocks = rand & ~self.walls

        # Players start in opposite corners
        self.pos = [(0, 0), (n - 1, n - 1)]
        self.alive = [True, True]

        # Keep each spawn corner and its neighbors free of blocks
        for r, c in self.pos:
            for dr, dc in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
                rr, cc = r + dr, c + dc
                if 0 <= rr < n and 0 <= cc < n:
                    self.blocks[rr, cc] = False

        self.bombs = []  # each bomb: {"pos": (r, c), "timer": int, "owner": int}
        self.steps = 0
        self.block_bonus_used = 0
        return self._obs(0), {}

    def _obs(self, player):
        n = self.size
        obs = np.zeros((6, n, n), dtype=np.float32)
        obs[0] = self.walls
        obs[1] = self.blocks
        for b in self.bombs:
            r, c = b["pos"]
            obs[2, r, c] = b["timer"] / self.fuse
            for rr, cc in self._blast_cells(b["pos"]):
                obs[3, rr, cc] = 1.0
        sr, sc = self.pos[player]
        orr, oc = self.pos[1 - player]
        obs[4, sr, sc] = 1.0
        obs[5, orr, oc] = 1.0
        return obs

    def _can_enter(self, r, c, mover):
        n = self.size
        if not (0 <= r < n and 0 <= c < n):
            return False
        if self.walls[r, c] or self.blocks[r, c]:
            return False
        if any(b["pos"] == (r, c) for b in self.bombs):
            return False
        if self.solid_players and self.alive[1 - mover] and self.pos[1 - mover] == (r, c):
            return False
        return True

    def _target(self, player, action):
        deltas = {self.UP: (-1, 0), self.DOWN: (1, 0),
                  self.LEFT: (0, -1), self.RIGHT: (0, 1)}
        r, c = self.pos[player]
        if action in deltas:
            nr, nc = r + deltas[action][0], c + deltas[action][1]
            if self._can_enter(nr, nc, player):
                return (nr, nc)
        return (r, c)

    def _move(self, player, action):
        deltas = {self.UP: (-1, 0), self.DOWN: (1, 0),
                  self.LEFT: (0, -1), self.RIGHT: (0, 1)}
        if action not in deltas:
            return
        dr, dc = deltas[action]
        r, c = self.pos[player]
        if self._can_enter(r + dr, c + dc, player):
            self.pos[player] = (r + dr, c + dc)

    def _place_bomb(self, player):
        if any(b["owner"] == player for b in self.bombs):
            return  # one active bomb per player
        self.bombs.append({"pos": self.pos[player],
                           "timer": self.fuse,
                           "owner": player})

    def action_masks(self, player=0):
        mask = np.ones(6, dtype=bool)
        r, c = self.pos[player]
        for a, (dr, dc) in {self.UP: (-1, 0), self.DOWN: (1, 0),
                            self.LEFT: (0, -1), self.RIGHT: (0, 1)}.items():
            mask[a] = self._can_enter(r + dr, c + dc, player)
        if any(b["owner"] == player for b in self.bombs):
            mask[self.BOMB] = False
        return mask

    def _blast_cells(self, pos):
        n = self.size
        cells = {pos}
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            for k in range(1, self.blast_range + 1):
                r, c = pos[0] + dr * k, pos[1] + dc * k
                if not (0 <= r < n and 0 <= c < n) or self.walls[r, c]:
                    break  # pillars and map edge stop the blast
                cells.add((r, c))
                if self.blocks[r, c]:
                    break  # the blast destroys a block but goes no further
        return cells

    def _explode(self):
        queue = [b for b in self.bombs if b["timer"] <= 0]
        exploded = []
        blast = set()
        destroyed = [set(), set()]
        while queue:
            b = queue.pop()
            if any(b is e for e in exploded):
                continue
            exploded.append(b)
            cells = self._blast_cells(b["pos"])
            blast |= cells
            for (r, c) in cells:
                if self.blocks[r, c]:
                    destroyed[b["owner"]].add((r, c))
            # chain reaction: any bomb caught in this blast also explodes
            for other in self.bombs:
                if other["pos"] in cells and not any(other is e for e in exploded):
                    queue.append(other)
        self.last_destroyed = destroyed
        for r, c in blast:
            self.blocks[r, c] = False
        self.bombs = [b for b in self.bombs if not any(b is e for e in exploded)]
        return blast

    def step(self, action, opp_action=None):
        if opp_action is None:
            opp_action = int(self.np_random.integers(6))  # random placeholder
        actions = [int(action), int(opp_action)]

        # 1. Movement
        if self.solid_players:
            targets = [self._target(p, actions[p]) if self.alive[p] else self.pos[p]
                       for p in (0, 1)]
            if targets[0] == targets[1]:
                targets = list(self.pos)
            self.pos = targets
        else:
            for p in (0, 1):
                if self.alive[p]:
                    self._move(p, actions[p])

        # 2. Bomb placement
        for p in (0, 1):
            if self.alive[p] and actions[p] == self.BOMB:
                self._place_bomb(p)

        # 3. Tick timers
        for b in self.bombs:
            b["timer"] -= 1

        # 4. Explosions (chains and block destruction)
        blast = self._explode()

        # 5. Deaths
        for p in (0, 1):
            if self.alive[p] and self.pos[p] in blast:
                self.alive[p] = False

        # 6. Episode end and reward
        self.steps += 1
        reward = 0.0
        terminated = False
        if not self.alive[0] or not self.alive[1]:
            terminated = True
            if self.alive[0]:
                reward = 1.0
            elif self.alive[1]:
                reward = -1.0
        if self.shaping > 0 and self.block_bonus_used < self.bonus_cap:
            k = min(len(self.last_destroyed[0]), self.bonus_cap - self.block_bonus_used)
            reward += self.shaping * k
            self.block_bonus_used += k
        truncated = (not terminated) and self.steps >= self.max_steps
        return self._obs(0), reward, terminated, truncated, {"blast": blast}