# CSC 496 Bomberman: all results (as of Dec 8)

Format everywhere is W-D-L (wins, draws, losses) of the learning agent (player 0).
Default setup: 5x5 map, MaskablePPO, MlpPolicy, n_steps 1024, batch 256, lr 3e-4, 3 training seeds (0, 1, 2).
Evaluation: 100 fixed maps (map seeds 10000 to 10099), deterministic policy. Outcomes are counted from the final game state (alive flags), not from reward.

## 1. Scripted bot round-robin (200 games, empty 5x5)
| Matchup | W-D-L |
| --- | --- |
| danger vs random | 199-0-1 |
| chase vs random | 200-0-0 |
| chase vs danger | 79-81-40 |

## 2. PPO vs scripted bots (rows: opponent; columns: training seed 0 / 1 / 2)

### Trained on the empty map (200k steps; random 100k), evaluated on the empty map
| Opponent | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| random | 100-0-0 | 100-0-0 | 100-0-0 |
| danger | 0-99-1 | 0-100-0 | 86-14-0 |
| chase | 100-0-0 | 100-0-0 | 100-0-0 |

### Same empty-map models, evaluated on 30% block maps
| Opponent | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| random | 100-0-0 | 100-0-0 | 100-0-0 |
| danger | 0-69-31 | 0-62-38 | 66-23-11 |
| chase | 74-13-13 | 12-0-88 | 41-8-51 |

### Trained on 30% block maps (200k steps), evaluated on 30% block maps
| Opponent | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| random | 100-0-0 | 99-0-1 | 100-0-0 |
| danger | 68-26-6 | 0-71-29 | 0-68-32 |
| chase | 99-1-0 | 97-2-1 | 100-0-0 |

Replay of empty-map agent vs chase (seed 0, map seed 10000): one game, win at step 11, via a trap.
This is one replay, not a measured frequency.

## 3. Reward shaping (danger opponent, 30% blocks, 200k steps)
Shaped bonus: 0.05 per block destroyed by the agent, capped at 10 blocks (max +0.5).
| Reward | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| Sparse | 68-26-6 | 0-71-29 | 0-68-32 |
| Shaped | 61-27-12 | 66-20-14 | 72-19-9 |

## 4. Self-play and opponent pools (400k steps, 30% blocks, evaluated vs scripted bots)
Pool details: checkpoint every 25k steps. "Old pool" = frozen past checkpoints, random bot with probability 0.2.
"Mix" = bots with probability 0.5 (random, danger, chase equally) else a checkpoint.
"Bots only" = random, danger and chase equally, no checkpoints.

| Pool | Opponent | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- | --- |
| Old pool, sparse | random | 98-2-0 | 100-0-0 | 100-0-0 |
| | danger | 1-16-83 | 1-42-57 | 1-66-33 |
| | chase | 0-6-94 | 1-23-76 | 2-55-43 |
| Old pool, shaped | random | 97-3-0 | 100-0-0 | 100-0-0 |
| | danger | 7-13-80 | 0-51-49 | 0-28-72 |
| | chase | 13-7-80 | 0-31-69 | 1-4-95 |
| Mix, shaped | random | 98-0-2 | 100-0-0 | 99-1-0 |
| | danger | 33-31-36 | 29-41-30 | 10-74-16 |
| | chase | 66-6-28 | 68-7-25 | 79-11-10 |
| Bots only, shaped | random | 100-0-0 | 100-0-0 | 100-0-0 |
| | danger | 74-19-7 | 75-17-8 | 94-2-4 |
| | chase | 99-1-0 | 89-10-1 | 91-2-7 |

Confound: in "mix" each bot appears in about 17% of games, in "bots only" about 33%.

## 5. Elo and checkpoint matrix (seed 0 pools; 40 maps per side per pair; random anchored at 1000)
| Player | Sparse pool | Shaped pool |
| --- | --- | --- |
| chase | 1980 | 1862 |
| danger | 1877 | 1792 |
| ckpt_50k | 1408 | 1525 |
| ckpt_100k | 1407 | 1518 |
| ckpt_150k | 1422 | 1528 |
| ckpt_200k | 1421 | 1533 |
| ckpt_250k | 1411 | 1529 |
| ckpt_300k | 1407 | 1525 |
| ckpt_350k | 1407 | 1522 |
| ckpt_400k | 1417 | 1520 |
| random | 1000 | 1000 |

Every checkpoint vs checkpoint cell is exactly 0.50. Check: ckpt 50k (p0) vs ckpt 400k on 40 maps = 0-40-0, average game length 200.0.
So checkpoints draw each other, and Elo cannot separate them. Ratings among checkpoints come only from games vs random, danger, chase.

## 6. Head-to-head: bots-only agent vs old self-play agents (200 games each, both seats, map seeds 30000 to 30099)
| Bots-only agent | vs old sparse | vs old shaped | vs mix |
| --- | --- | --- | --- |
| seed 0 | 0-200-0 | 0-200-0 | 38-149-13 |
| seed 1 | 0-200-0 | 0-200-0 | 58-136-6 |
| seed 2 | 1-198-1 | 4-185-11 | 14-173-13 |

## 7. Ablations (chase opponent, 30% blocks, 200k steps)
| Variant | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| Baseline (MaskablePPO, MLP) | 99-1-0 | 97-2-1 | 100-0-0 |
| No masking (plain PPO) | 56-44-0 | 98-1-1 | 94-3-3 |
| Grid CNN (maskable) | 91-1-8 | 95-1-4 | 97-3-0 |

## 8. 11x11 (danger opponent, shaped, 400k steps)
| seed 0 | seed 1 | seed 2 |
| --- | --- | --- |
| 0-95-5 | 7-77-16 | 0-91-9 |

## 4b. Bots-only pool, longer training (1M steps, 30% blocks, shaped; checkpoint every 250k, tag ..._bots_long)
| Opponent | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| random | 100-0-0 | 100-0-0 | 99-0-1 |
| danger | 76-13-11 | 89-8-3 | 94-6-0 |
| chase | 97-2-1 | 98-1-1 | 93-6-1 |

Compare 400k bots-only: danger wins 74 / 75 / 94, chase wins 99 / 89 / 91.
Best candidate for a hard-mode opponent: seed 2 long (94 vs danger, 93 vs chase, 1 loss total).

## 9. Rule change: players cannot enter each other's cell
Old rule (Rule A, used for all experiments above): players may share a cell. New rule (Rule B): they cannot.
Both targets are computed from start-of-tick positions. If both players move into the same empty cell, neither moves.
Switch: environment variable BOMBERMAN_SOLID=1, or BombermanEnv(solid_players=True). Default is off.

### Bot round-robin on the empty 5x5 map, 200 games (W-D-L)
| Matchup | Old rule | New rule |
| --- | --- | --- |
| danger vs random | 199-0-1 | 197-0-3 |
| chase vs random | 200-0-0 | 199-1-0 |
| chase vs danger | 79-81-40 | 147-40-13 |

### Old-rule agents (bots-only, 1M steps, section 4b) evaluated under both rules, 100 maps (W-D-L)
| Seed | Opponent | Old rule | New rule |
| --- | --- | --- | --- |
| 0 | random | 100-0-0 | 100-0-0 |
| 0 | danger | 76-13-11 | 27-52-21 |
| 0 | chase | 97-2-1 | 30-48-22 |
| 1 | random | 100-0-0 | 100-0-0 |
| 1 | danger | 89-8-3 | 79-11-10 |
| 1 | chase | 98-1-1 | 66-18-16 |
| 2 | random | 99-0-1 | 99-0-1 |
| 2 | danger | 94-6-0 | 76-3-21 |
| 2 | chase | 93-6-1 | 40-41-19 |

## 10. Retrained under the new rule (bots-only pool, shaped, 5x5, 1,000,448 steps, 3 seeds; train_live.py, folder 496Project_solid)
Evaluated on 100 fixed maps under both rules (W-D-L):
| Seed | Opponent | Old rule | New rule |
| --- | --- | --- | --- |
| 0 | random | 98-0-2 | 100-0-0 |
| 0 | danger | 12-29-59 | 95-3-2 |
| 0 | chase | 2-10-88 | 93-5-2 |
| 1 | random | 99-1-0 | 100-0-0 |
| 1 | danger | 0-43-57 | 79-16-5 |
| 1 | chase | 0-51-49 | 83-11-6 |
| 2 | random | 98-1-1 | 99-0-1 |
| 2 | danger | 1-21-78 | 88-8-4 |
| 2 | chase | 1-26-73 | 91-8-1 |

## 11. Cross-rule summary, mean wins out of 100 vs danger / chase (3 seeds)
| | Tested: old rule | Tested: new rule |
| --- | --- | --- |
| Trained: old rule | 86 / 96 | 61 / 45 |
| Trained: new rule | 4 / 1 | 87 / 89 |
Hypothesis (untested): new-rule agents never saw boards where both players share a cell.

## 12. Held-out chase (pool: random and danger only, 1M steps, shaped; old rule; 100 maps, W-D-L)
| Opponent | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| random | 100-0-0 | 99-1-0 | 100-0-0 |
| danger | 72-23-5 | 35-57-8 | 70-27-3 |
| chase (held out) | 91-5-4 | 17-70-13 | 94-1-5 |

## 13. 11x11, bots-only pool, 1M steps (new rule, shaped, 400-step cap; python run_live.py bots 11 with BOMBERMAN_SOLID=1; 100 maps, W-D-L)
| Opponent | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| random | 98-0-2 | 98-0-2 | 99-0-1 |
| danger | 58-34-8 | 42-35-23 | 65-23-12 |
| chase | 69-16-15 | 40-34-26 | 48-29-23 |
Mean wins: danger 55, chase 52. Curves were still rising when stopped.

## 14. 11x11 resumed to 7,001,088 steps (same settings; python run_live.py bots 11 with RESUME=1, BOMBERMAN_SOLID=1; 100 maps, W-D-L)
| Opponent | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| random | 99-1-0 | 100-0-0 | 100-0-0 |
| danger | 84-13-3 | 82-11-7 | 91-9-0 |
| chase | 89-8-3 | 94-3-3 | 91-6-3 |
Mean wins: danger 86, chase 91. The 1M models (section 13) were backed up and then trained further.