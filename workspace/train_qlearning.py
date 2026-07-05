"""
Q-Learning 训练脚本 —— 在迷宫寻宝中训练 agent。

使用方式:
    python train_qlearning.py           # 训练 + 评估 + 画图
    python train_qlearning.py --sarsa   # 用 SARSA 算法训练对比
"""

import sys
import os
import argparse

# 将 small game 目录加入 path，以便导入 maze_env
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "small game", "maze_treasure"))

import numpy as np
from maze_env import MazeEnv
from models.q_table import QTable
from plot_utils import plot_training_curve, plot_q_heatmap


def train(
    env: MazeEnv,
    qtable: QTable,
    episodes: int = 500,
    max_steps: int = 200,
    use_sarsa: bool = False,
    verbose: bool = True,
) -> list:
    """
    训练主循环。

    参数:
        env: 迷宫环境
        qtable: Q 表
        episodes: 训练轮数
        max_steps: 每轮最大步数（防止死循环）
        use_sarsa: True = SARSA, False = Q-Learning
        verbose: 是否打印进度

    返回:
        total_rewards: 每轮的总奖励列表
    """
    total_rewards = []
    success_count = 0

    for ep in range(1, episodes + 1):
        state = env.reset()
        state_idx = qtable.state_to_idx(tuple(state.astype(int)), env.size)
        total_reward = 0.0

        # SARSA 需要先选动作
        if use_sarsa:
            action = qtable.get_action(state_idx, explore=True)

        for step in range(max_steps):
            if use_sarsa:
                next_state, reward, done, _ = env.step(action)
                next_state_idx = qtable.state_to_idx(
                    tuple(next_state.astype(int)), env.size
                )
                next_action = qtable.get_action(next_state_idx, explore=True)

                # SARSA: 用实际执行的下一动作来更新
                qtable.update(state_idx, action, reward, next_state_idx, next_action)

                state_idx = next_state_idx
                action = next_action
            else:
                # Q-Learning: 先选动作，再更新
                action = qtable.get_action(state_idx, explore=True)
                next_state, reward, done, _ = env.step(action)
                next_state_idx = qtable.state_to_idx(
                    tuple(next_state.astype(int)), env.size
                )

                # Q-Learning: 用 max Q(s', ·) 来更新
                qtable.update(state_idx, action, reward, next_state_idx)

                state_idx = next_state_idx

            total_reward += reward

            if done:
                if reward > 0.5:  # 找到宝藏
                    success_count += 1
                break

        total_rewards.append(total_reward)

        # 衰减探索率
        qtable.decay_epsilon()

        if verbose and ep % 50 == 0:
            avg_reward = np.mean(total_rewards[-50:])
            success_rate = success_count / 50 * 100
            print(
                f"Ep {ep:4d}/{episodes}  |  "
                f"ε={qtable.epsilon:.3f}  |  "
                f"近50轮均奖励={avg_reward:+.3f}  |  "
                f"成功率={success_rate:.0f}%  |  "
                f"Q值范围=[{qtable.q_table.min():.2f}, {qtable.q_table.max():.2f}]"
            )
            success_count = 0

    return total_rewards


def evaluate(env: MazeEnv, qtable: QTable, render: bool = True) -> tuple:
    """用学好的策略跑一遍（纯贪心），返回路径和总奖励"""
    state = env.reset()
    state_idx = qtable.state_to_idx(tuple(state.astype(int)), env.size)
    path = [tuple(env.agent_pos)]
    total_reward = 0.0
    done = False

    while not done:
        action = qtable.get_action(state_idx, explore=False)  # 纯贪心
        next_state, reward, done, _ = env.step(action)
        next_state_idx = qtable.state_to_idx(tuple(next_state.astype(int)), env.size)

        path.append(tuple(env.agent_pos))
        total_reward += reward
        state_idx = next_state_idx

        if len(path) > 200:  # 安全上限
            break

    if render:
        print(f"\n{'='*50}")
        print("训练后评估:")
        print(f"  路径长度: {len(path)} 步")
        print(f"  总奖励:   {total_reward:+.3f}")
        print(f"  是否到达: {'是!' if total_reward > 0.5 else '否'}")
        print(f"  路径: {' -> '.join(f'({r},{c})' for r,c in path)}")
        print(f"{'='*50}")

    return path, total_reward


def render_optimal_path(env: MazeEnv, path: list):
    """在控制台用字符画出最优路径"""
    grid_size = env.size
    # 路径中的格子
    path_set = set(path)

    print("\n最优路径可视化 (S=起点 T=宝藏 X=障碍 .=空地 *=路径):")
    for r in range(grid_size):
        row = ""
        for c in range(grid_size):
            if (r, c) == env.treasure:
                row += " T"
            elif (r, c) in env.obstacles:
                row += " X"
            elif (r, c) == env.start:
                row += " S"
            elif (r, c) in path_set:
                row += " *"
            else:
                row += " ."
        print(f"  {row}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Q-Learning / SARSA 迷宫训练")
    parser.add_argument("--sarsa", action="store_true", help="使用 SARSA 算法")
    parser.add_argument("--episodes", type=int, default=500, help="训练轮数")
    parser.add_argument("--size", type=int, default=8, help="迷宫大小")
    parser.add_argument("--obstacles", type=int, default=5, help="障碍物数量")
    parser.add_argument("--alpha", type=float, default=0.1, help="学习率")
    parser.add_argument("--gamma", type=float, default=0.95, help="折扣因子")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    algo_name = "SARSA" if args.sarsa else "Q-Learning"

    print(f"{'='*50}")
    print(f"{algo_name} 迷宫寻宝训练")
    print(f"  迷宫大小: {args.size}×{args.size}")
    print(f"  障碍物:   {args.obstacles}")
    print(f"  训练轮数: {args.episodes}")
    print(f"  学习率 α: {args.alpha}")
    print(f"  折扣 γ:  {args.gamma}")
    print(f"  随机种子: {args.seed}")
    print(f"{'='*50}\n")

    # 创建环境
    env = MazeEnv(
        size=args.size,
        n_obstacles=args.obstacles,
        random_seed=args.seed,
    )

    # 创建 Q 表
    n_states = args.size * args.size
    qtable = QTable(
        state_size=n_states,
        n_actions=4,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=1.0,
    )

    # 训练
    rewards = train(
        env, qtable,
        episodes=args.episodes,
        use_sarsa=args.sarsa,
    )

    # 评估
    path, final_reward = evaluate(env, qtable)

    # 保存模型（与迷宫参数关联命名）
    model_dir = os.path.join(os.path.dirname(__file__), "saved_models")
    algo = "sarsa" if args.sarsa else "qlearning"
    model_path = os.path.join(
        model_dir,
        f"maze_{args.size}x{args.size}_obs{args.obstacles}_{algo}_seed{args.seed}.npz"
    )
    qtable.save(model_path)

    # 画图
    try:
        plot_training_curve(rewards, window=30)
        plot_q_heatmap(qtable, args.size, env)
    except Exception as e:
        print(f"图形显示失败（可能无显示器）: {e}")

    # 字符画路径
    render_optimal_path(env, path)
