import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)
WINDOW = 200  # episodes in the moving average
OPPS = ["random", "danger", "chase"]
SETTINGS = [("Empty map", ""), ("30% blocks", "_b30")]
COLORS = ["tab:blue", "tab:orange", "tab:green"]

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
for row, (setting, suffix) in enumerate(SETTINGS):
    for col, opp in enumerate(OPPS):
        ax = axes[row, col]
        for seed in range(3):
            path = f"logs/log_{opp}_s5_seed{seed}{suffix}.monitor.csv"
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path, skiprows=1)  # first line is a comment header
            steps = df["l"].cumsum()
            smooth = df["r"].rolling(WINDOW, min_periods=20).mean()
            ax.plot(steps, smooth, color=COLORS[seed], label=f"seed {seed}")
        ax.set_title(f"vs {opp}, {setting}")
        ax.set_xlabel("Training steps")
        if col == 0:
            ax.set_ylabel("Mean episode reward")
        ax.set_ylim(-1.05, 1.05)
        ax.axhline(0, color="gray", lw=0.5)
        ax.legend(loc="lower right")

fig.suptitle(f"Training curves ({WINDOW}-episode moving average, win=+1, draw=0, loss=-1)")
for ax in axes.flat:
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
fig.tight_layout()
fig.savefig("results/learning_curves.png", dpi=150)
print("saved results/learning_curves.png")