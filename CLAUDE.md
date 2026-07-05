# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A Reinforcement Learning learning project with three areas:

- `small game/` — Custom-built small games as RL training environments
- `workspace/` — RL training scripts and model implementations
- `teaching materials/` — Educational content about reinforcement learning

## Project Structure

```
small game/
  maze_treasure/
    maze_env.py     # Maze: Gymnasium-aligned env (reset/step/get_grid)
    play.py         # Human-playable with keyboard (arrow keys, R=reset, Q=quit)
    demo_ai.py      # AI plays autonomously (load trained model, watch)
  snake/
    snake_env.py    # Snake: Gymnasium-aligned env, 1944 discrete states
    play.py         # Human-playable with keyboard
    demo_ai.py      # AI plays autonomously
workspace/
  models/
    q_table.py         # Q-table: epsilon-greedy, Q-Learning/SARSA update, save/load
  train_qlearning.py   # Maze training (auto-saves to saved_models/)
  train_snake.py       # Snake training (auto-saves to saved_models/)
  saved_models/        # Trained model files (.npz)
  plot_utils.py        # Training curves + Q-value heatmaps
```

## Two Games, Two Lessons

### Maze Treasure Hunt — Q-table works perfectly
- 64 discrete states (exact grid position), 4 actions
- Q-Learning converges to 100% win rate in ~200 episodes
- **Lesson**: When state representation is complete, tabular RL is extremely efficient

### Snake — Q-table hits a hard ceiling
- 1944 manually-encoded states (food direction × danger × distance × head zone), 3 actions
- Learns basic survival (avoid walls/self) but cannot plan ahead or avoid self-trapping
- Max performance: ~1-4 foods eaten, far from optimal
- **Why**: Snake body configurations are lost in state compression. Q-table sees "food NE, no danger" but doesn't know the body is coiled into a trap.
- **Lesson**: Manual state encoding has limits. When the state space is complex, neural networks (DQN) are needed to learn features from raw input.
- **Hunger penalty**: Steps without eating >100 → -0.1/step, >200 → -1.0/step. Incentivizes food-seeking over survival-loops.

## The "Model" is a Q-Table

This project starts with tabular Q-Learning, not neural networks. The "model" is a 2D NumPy array — each state has N Q-values (one per action). Training fills this table; inference reads it with `argmax`.

A saved `.npz` file only works for the **exact same game configuration** (same size, same seed). Change the config → re-train.

## Commands

```bash
# === Maze ===
cd "small game/maze_treasure" && python play.py          # Play yourself
cd workspace && python train_qlearning.py --episodes 500 # Train Q-Learning
cd workspace && python train_qlearning.py --sarsa        # Train SARSA
cd "small game/maze_treasure" && python demo_ai.py       # Watch AI play

# === Snake ===
cd "small game/snake" && python play.py                   # Play yourself
cd workspace && python train_snake.py --episodes 10000    # Train (needs more episodes)
cd "small game/snake" && python demo_ai.py --speed 15     # Watch AI play
```

Full option lists: `python train_qlearning.py --help`, `python train_snake.py --help`

## Key Design Decisions

- **Environment interface aligned with Gymnasium** (`reset()`, `step(action)`, `done`) — compatible with Stable-Baselines3 later.
- **Q-Table state encoding**: All environments output a scalar state index for direct table lookup.
- **Model persistence**: `.npz` format (NumPy native). Naming convention: `{game}_{size}_{algo}_seed{seed}.npz`.
- **Human-playable versions**: Every game has a `play.py` with keyboard controls — play before training to understand the environment.

## Dependencies

- `numpy` — array operations
- `pygame` — interactive rendering (`play.py`, `demo_ai.py`)
- `matplotlib` — training visualization (`plot_utils.py`)

## Next Step: DQN

The Snake game exposes the limits of tabular Q-Learning. The natural progression is to implement Deep Q-Network (DQN) — feed the raw 10×10 grid into a small CNN, let the network learn features end-to-end. This would be the first model in `workspace/models/` that uses PyTorch.
