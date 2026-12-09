import gymnasium as gym
from bomberman_env import BombermanEnv
from bots import random_bot, danger_bot, chase_bot

BOTS = {"random": random_bot, "danger": danger_bot, "chase": chase_bot}


class BombermanVsBot(gym.Env):
    def __init__(self, opponent="random", **kw):
        super().__init__()
        self.game = BombermanEnv(**kw)
        self.opponent = BOTS[opponent]
        self.action_space = self.game.action_space
        self.observation_space = self.game.observation_space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self.game.reset(seed=seed, options=options)

    def step(self, action):
        opp_action = self.opponent(self.game, 1)
        return self.game.step(action, opp_action=opp_action)

    def action_masks(self):
        return self.game.action_masks(0)