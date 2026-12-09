# Bomberman RL

A custom 1v1 Bomberman environment (Gymnasium) trained with MaskablePPO against scripted bots and pools of past checkpoints. Course project for CSC 496 (Reinforcement Learning), University of Arizona, Fall 2026.

## Setup

```
pip install gymnasium numpy torch stable-baselines3 sb3-contrib pygame pillow matplotlib tensorboard
```

Tested with Gymnasium 1.4.0, Stable-Baselines3 2.9.2, sb3-contrib 2.9.2, PyTorch 2.14.1, NumPy 2.4.6. CPU only.

## Files

| File | Purpose |
| --- | --- |
| `bomberman_env.py` | The environment (5x5 and 11x11, action masks, optional shaping, optional `solid_players` rule) |
| `bots.py` | Scripted opponents: random, danger, chase |
| `train_env.py` | Single-agent wrapper: learner vs one scripted bot |
| `selfplay_env.py` | Wrapper with a pool of frozen checkpoints and bots |
| `train.py`, `run_all.py` | Train against bots (sparse and shaped reward) |
| `train_selfplay.py`, `run_selfplay.py`, `run_long.py`, `run_holdout.py` | Pool experiments (old pool, mix, bots only, held-out chase) |
| `train_live.py`, `run_live.py` | Long run with live TensorBoard graphs (`python run_live.py bots 5`) |
| `ablate.py`, `run_ablate.py` | Masking and CNN ablations |
| `train_11x11.py`, `run_11x11.py` | 11x11 experiments |
| `eval_all.py`, `eval_solid.py`, `head2head.py`, `elo.py`, `pool_check.py` | Evaluation, Elo and checks |
| `viewer.py` | Watch the agent, or play against it |
| `test_env.py`, `test_solid.py` | Environment tests |

## Evaluation protocol

100 fixed maps (reset seeds 10000 to 10099), deterministic policy, outcomes counted from the final alive flags. Training seeds 0, 1, 2. All per-seed results are in `RESULTS.md`.

## Rules

By default players can share a cell (the rule used for most experiments). Set `BOMBERMAN_SOLID=1` or pass `solid_players=True` to forbid it.

## Watch or play

```
python viewer.py watch models/<model> chase
python viewer.py play hard
```

Trained models are not included in the repository (they are large). Retrain with the run scripts, for example `python run_live.py bots 5`.