import argparse
import os
import torch
import torch.nn as nn
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv
from train_env import BombermanVsBot

p = argparse.ArgumentParser()
p.add_argument("variant", choices=["base", "nomask", "cnn"])
p.add_argument("opponent")
p.add_argument("seed", type=int)
p.add_argument("steps", type=int)
p.add_argument("--blocks", type=float, default=0.3)
p.add_argument("--shaping", type=float, default=0.0)
p.add_argument("--size", type=int, default=5)
a = p.parse_args()

tag = f"abl_{a.variant}_{a.opponent}_s{a.size}_seed{a.seed}_b{round(a.blocks * 100)}"
if a.shaping > 0:
    tag += f"_shape{round(a.shaping * 100)}"
os.makedirs("logs", exist_ok=True)
os.makedirs("models", exist_ok=True)


class GridCNN(BaseFeaturesExtractor):
    """Keeps the (channels, H, W) structure instead of flattening it."""

    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        c = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]
        self.linear = nn.Sequential(nn.Linear(n, features_dim), nn.ReLU())

    def forward(self, obs):
        return self.linear(self.cnn(obs))


env = DummyVecEnv([lambda: Monitor(
    BombermanVsBot(opponent=a.opponent, size=a.size, block_prob=a.blocks, shaping=a.shaping),
    filename=f"logs/log_{tag}")])
env.seed(a.seed)

kw = dict(seed=a.seed, verbose=1, n_steps=1024, batch_size=256, learning_rate=3e-4)
if a.variant == "nomask":
    model = PPO("MlpPolicy", env, **kw)
elif a.variant == "cnn":
    model = MaskablePPO("MlpPolicy", env, policy_kwargs=dict(
        features_extractor_class=GridCNN, features_extractor_kwargs=dict(features_dim=128)), **kw)
else:
    model = MaskablePPO("MlpPolicy", env, **kw)
model.learn(total_timesteps=a.steps)
model.save(f"models/model_{tag}")

game = BombermanVsBot(opponent=a.opponent, size=a.size, block_prob=a.blocks)
w = d = l = 0
for g in range(100):
    obs, _ = game.reset(seed=10_000 + g)
    while True:
        if a.variant == "nomask":
            act, _ = model.predict(obs, deterministic=True)
        else:
            act, _ = model.predict(obs, action_masks=game.action_masks(), deterministic=True)
        obs, r, term, trunc, _ = game.step(int(act))
        if term or trunc:
            break
    a0, a1 = game.game.alive
    if a0 and not a1:
        w += 1
    elif a1 and not a0:
        l += 1
    else:
        d += 1
print(f"EVAL {tag} vs {a.opponent} (W, D, L): ({w}, {d}, {l})")