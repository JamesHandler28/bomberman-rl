import glob
import os
import gymnasium as gym
from sb3_contrib import MaskablePPO
from bomberman_env import BombermanEnv
from bots import random_bot, danger_bot, chase_bot


class SelfPlayEnv(gym.Env):
    """Player 0 learns. Player 1 is random_bot or a frozen checkpoint from pool_dir."""

    def __init__(self, pool_dir, bot_prob=0.2, mix=False, **kw):
        super().__init__()
        self.game = BombermanEnv(**kw)
        self.pool_dir = pool_dir
        self.bot_prob = bot_prob
        self.action_space = self.game.action_space
        self.observation_space = self.game.observation_space
        self.cache = {}
        self.opp = None  # None means random_bot
        if mix == "nochase":
            self.bots = [random_bot, danger_bot]
        elif mix:
            self.bots = [random_bot, danger_bot, chase_bot]
        else:
            self.bots = [random_bot]
        self.bot = random_bot
        os.makedirs(pool_dir, exist_ok=True)

    def _pick_opponent(self):
        files = sorted(glob.glob(os.path.join(self.pool_dir, "ckpt_*.zip")))
        if not files or self.game.np_random.random() < self.bot_prob:
            self.opp = None
            self.bot = self.bots[int(self.game.np_random.integers(len(self.bots)))]
            return
        path = files[int(self.game.np_random.integers(len(files)))]
        if path not in self.cache:
            self.cache[path] = MaskablePPO.load(path, device="cpu")
        self.opp = self.cache[path]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        out = self.game.reset(seed=seed, options=options)
        self._pick_opponent()
        return out

    def _opp_action(self):
        g = self.game
        if self.opp is None:
            return self.bot(g, 1)
        a, _ = self.opp.predict(g._obs(1), action_masks=g.action_masks(1),
                                deterministic=False)
        return int(a)

    def step(self, action):
        return self.game.step(action, opp_action=self._opp_action())

    def action_masks(self):
        return self.game.action_masks(0)