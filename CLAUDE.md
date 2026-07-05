# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A Reinforcement Learning learning project with three areas:

- `small game/` — Custom-built small games as RL training environments
- `workspace/` — RL training scripts and model implementations
- `teaching materials/` — Educational content about reinforcement learning

## Project Structure

```
small game/maze_treasure/
  maze_env.py     # 迷宫寻宝环境 (Gymnasium-aligned: reset/step/get_grid)
  play.py         # 键盘控制版本 (方向键移动、R 重置、Q 退出)
  demo_ai.py      # AI 自主演示 (加载训练好的模型，自动走迷宫)
workspace/
  models/
    q_table.py         # Q 表: ε-greedy、Q-Learning/SARSA 更新、save/load
  train_qlearning.py   # 训练脚本，训练完自动保存到 saved_models/
  saved_models/        # 训练好的模型文件 (.npz)
  plot_utils.py        # 训练曲线 + Q 值热力图
```

## The "Model" is a Q-Table

This project starts with tabular Q-Learning, not neural networks. The "model" is a 2D NumPy array of shape `(grid_size², 4)` — each cell has 4 Q-values (up/down/left/right). Training fills this table; inference reads it with `argmax`.

A saved `.npz` file only works for the **exact same maze configuration** (size, obstacle positions). Change the maze → re-train.

## Commands

```bash
# Play the maze game yourself (keyboard)
cd "small game/maze_treasure" && python play.py

# Train Q-Learning (model auto-saved to workspace/saved_models/)
cd workspace && python train_qlearning.py --episodes 500

# Train SARSA for comparison
cd workspace && python train_qlearning.py --sarsa --episodes 500

# Watch trained AI play autonomously
cd "small game/maze_treasure" && python demo_ai.py

# Watch with a specific model / different maze
cd "small game/maze_treasure" && python demo_ai.py --size 10 --obstacles 10 --seed 123
```

## Key Design Decisions

- **Environment interface aligned with Gymnasium** (`reset()`, `step(action)`, `done`) so models work with Stable-Baselines3 later without changes.
- **Q-Table state encoding**: grid position `(row, col)` → scalar index via `row * grid_size + col`. Discrete, easy to debug.
- **Reward shaping**: treasure +1, step -0.01 (efficiency pressure), obstacle -0.5 (avoidance training).
- **Model persistence**: `.npz` format (NumPy native). Naming convention: `maze_{size}x{size}_obs{N}_{algo}_seed{seed}.npz`.

## Dependencies

- `numpy` — array operations
- `pygame` — interactive rendering (`play.py`, `demo_ai.py`)
- `matplotlib` — training visualization (`plot_utils.py`)
