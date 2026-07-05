"""
贪吃蛇 Q-Learning 训练脚本。

状态空间: 72 (食物方向3×3 × 危险检测2×2×2)
动作空间: 3 (直行、左转、右转)
Q 表大小: 72 × 3 = 216 个值

使用方式:
    python train_snake.py                    # Q-Learning 训练
    python train_snake.py --sarsa            # SARSA 对比
    python train_snake.py --episodes 3000    # 自定义训练轮数
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "small game", "snake"))

import numpy as np
from snake_env import SnakeEnv
from models.q_table import QTable
from plot_utils import plot_training_curve


def train_snake(
    env: SnakeEnv,
    qtable: QTable,
    episodes: int = 5000,
    max_steps: int = 500,
    use_sarsa: bool = False,
    decay_rate: float = 0.9995,
    verbose: bool = True,
) -> list:
    """训练贪吃蛇"""
    all_scores = []   # 每轮的得分（吃了多少食物）
    all_rewards = []  # 每轮的总奖励

    best_score = 0

    for ep in range(1, episodes + 1):
        state = env.reset()
        state_idx = int(state[0])
        total_reward = 0.0

        if use_sarsa:
            action = qtable.get_action(state_idx, explore=True)

        for step in range(max_steps):
            if use_sarsa:
                next_state, reward, done, info = env.step(action)
                next_idx = int(next_state[0])
                next_action = qtable.get_action(next_idx, explore=True)
                qtable.update(state_idx, action, reward, next_idx, next_action)
                state_idx = next_idx
                action = next_action
            else:
                action = qtable.get_action(state_idx, explore=True)
                next_state, reward, done, info = env.step(action)
                next_idx = int(next_state[0])
                qtable.update(state_idx, action, reward, next_idx)
                state_idx = next_idx

            total_reward += reward

            if done:
                break

        score = env.score
        all_scores.append(score)
        all_rewards.append(total_reward)

        qtable.decay_epsilon(decay_rate=decay_rate)

        if score > best_score:
            best_score = score

        if verbose and ep % 100 == 0:
            avg_score = np.mean(all_scores[-100:])
            avg_reward = np.mean(all_rewards[-100:])
            print(
                f"Ep {ep:5d}/{episodes}  |  "
                f"eps={qtable.epsilon:.3f}  |  "
                f"近100轮均分={avg_score:.1f}  |  "
                f"均奖励={avg_reward:+.1f}  |  "
                f"最高分={best_score}"
            )

    return all_scores, all_rewards


def evaluate(env: SnakeEnv, qtable: QTable, max_steps: int = 500) -> int:
    """用纯贪心策略评估，返回分数"""
    state = env.reset()
    state_idx = int(state[0])
    done = False

    for _ in range(max_steps):
        action = qtable.get_action(state_idx, explore=False)
        next_state, reward, done, _ = env.step(action)
        next_idx = int(next_state[0])
        state_idx = next_idx
        if done:
            break

    return env.score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Q-Learning 贪吃蛇训练")
    parser.add_argument("--sarsa", action="store_true", help="使用 SARSA")
    parser.add_argument("--episodes", type=int, default=5000, help="训练轮数")
    parser.add_argument("--decay", type=float, default=0.9995, help="epsilon衰减率")
    parser.add_argument("--grid-size", type=int, default=10, help="网格大小")
    parser.add_argument("--alpha", type=float, default=0.1, help="学习率")
    parser.add_argument("--gamma", type=float, default=0.9, help="折扣因子")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    algo_name = "SARSA" if args.sarsa else "Q-Learning"

    env = SnakeEnv(grid_size=args.grid_size, random_seed=args.seed)

    print(f"{'='*50}")
    print(f"{algo_name} 贪吃蛇训练")
    print(f"  网格: {args.grid_size}x{args.grid_size}")
    print(f"  状态数: {env.get_state_dim()}, 动作数: 3, Q表: {env.get_state_dim() * 3}个值")
    print(f"  训练轮数: {args.episodes}")
    print(f"  epsilon衰减: {args.decay}")
    print(f"  学习率 a: {args.alpha}")
    print(f"  折扣 g:  {args.gamma}")
    print(f"{'='*50}\n")
    qtable = QTable(
        state_size=env.get_state_dim(),
        n_actions=env.get_action_dim(),
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=1.0,
    )

    scores, rewards = train_snake(
        env, qtable,
        episodes=args.episodes,
        use_sarsa=args.sarsa,
        decay_rate=args.decay,
    )

    # 评估
    final_score = evaluate(env, qtable)
    print(f"\n{'='*50}")
    print(f"训练后评估: 蛇吃了 {final_score} 个食物 (长度={final_score + 3})")
    print(f"{'='*50}")

    # 保存模型
    model_dir = os.path.join(os.path.dirname(__file__), "saved_models")
    algo = "sarsa" if args.sarsa else "qlearning"
    model_path = os.path.join(
        model_dir,
        f"snake_{args.grid_size}x{args.grid_size}_{algo}_seed{args.seed}.npz"
    )
    qtable.save(model_path)

    # 画图
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # 分数曲线
        axes[0].plot(scores, alpha=0.3, color="steelblue", linewidth=0.5, label="每轮分数")
        smoothed = np.convolve(scores, np.ones(100) / 100, mode="valid")
        axes[0].plot(range(100, len(scores) + 1), smoothed, color="red", linewidth=2,
                     label="100轮滑动平均")
        axes[0].set_title(f"{algo_name} 贪吃蛇训练分数 (最高={max(scores)})")
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("吃到的食物数")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 奖励曲线
        axes[1].plot(rewards, alpha=0.3, color="steelblue", linewidth=0.5, label="每轮奖励")
        smoothed_r = np.convolve(rewards, np.ones(100) / 100, mode="valid")
        axes[1].plot(range(100, len(rewards) + 1), smoothed_r, color="red", linewidth=2,
                     label="100轮滑动平均")
        axes[1].set_title(f"{algo_name} 训练奖励")
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("总奖励")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"图形显示失败: {e}")
