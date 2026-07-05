"""
表格型 Q-Learning / SARSA 实现。

核心概念：
    Q(s, a) ← Q(s, a) + α [r + γ · max Q(s', a') - Q(s, a)]
                                            └─ Q-Learning (off-policy)
    Q(s, a) ← Q(s, a) + α [r + γ · Q(s', a') - Q(s, a)]
                                            └─ SARSA (on-policy)

- α (alpha): 学习率，控制新信息覆盖旧信息的程度
- γ (gamma): 折扣因子，控制未来奖励的重要性
- ε (epsilon): 探索率，ε-greedy 策略中随机动作的概率
"""

import os
import numpy as np
from typing import Tuple, Optional


class QTable:
    """离散状态 × 离散动作的 Q 值表"""

    def __init__(
        self,
        state_size: int,     # 总状态数，如 8×8 = 64
        n_actions: int = 4,
        alpha: float = 0.1,  # 学习率
        gamma: float = 0.95, # 折扣因子
        epsilon: float = 1.0,# 初始探索率
    ):
        # 用小随机数初始化 Q 表（避免全 0 导致 agent 原地打转）
        self.q_table = np.random.uniform(low=-0.01, high=0.01,
                                         size=(state_size, n_actions))
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def state_to_idx(self, pos: Tuple[int, int], grid_size: int) -> int:
        """将 (row, col) 位置转换为状态索引"""
        r, c = pos
        return r * grid_size + c

    def idx_to_pos(self, idx: int, grid_size: int) -> Tuple[int, int]:
        """将状态索引转换回 (row, col)"""
        return (idx // grid_size, idx % grid_size)

    def get_action(self, state_idx: int, explore: bool = True) -> int:
        """
        ε-greedy 策略选择动作。

        参数:
            state_idx: 当前状态索引
            explore: True 则使用 ε-greedy（训练时），False 则纯贪心（评估时）
        """
        if explore and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q_table[state_idx]))

    def update(self, state_idx: int, action: int, reward: float,
               next_state_idx: int, next_action: Optional[int] = None) -> None:
        """
        更新 Q 值。

        如果提供 next_action → SARSA (on-policy):
            target = r + γ · Q(s', a')
        如果不提供 → Q-Learning (off-policy):
            target = r + γ · max Q(s', ·)
        """
        if next_action is not None:
            # SARSA
            target = reward + self.gamma * self.q_table[next_state_idx, next_action]
        else:
            # Q-Learning
            target = reward + self.gamma * np.max(self.q_table[next_state_idx])

        td_error = target - self.q_table[state_idx, action]
        self.q_table[state_idx, action] += self.alpha * td_error

    def decay_epsilon(self, decay_rate: float = 0.999, min_eps: float = 0.01):
        """指数衰减探索率"""
        self.epsilon = max(self.epsilon * decay_rate, min_eps)

    def get_q_values_grid(self, grid_size: int) -> np.ndarray:
        """
        返回每个格子的最大 Q 值，用于热力图可视化。
        shape: (grid_size, grid_size)
        """
        q_max = np.max(self.q_table, axis=1)
        return q_max.reshape(grid_size, grid_size)

    def save(self, filepath: str) -> None:
        """保存 Q 表到 .npz 文件"""
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        np.savez(filepath,
                 q_table=self.q_table,
                 alpha=self.alpha,
                 gamma=self.gamma,
                 epsilon=self.epsilon)
        print(f"Q 表已保存到: {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "QTable":
        """从 .npz 文件加载 Q 表"""
        data = np.load(filepath)
        obj = cls.__new__(cls)
        obj.q_table = data["q_table"]
        obj.n_actions = obj.q_table.shape[1]
        obj.alpha = float(data["alpha"])
        obj.gamma = float(data["gamma"])
        obj.epsilon = float(data["epsilon"])
        print(f"Q 表已加载: {filepath} (状态数={obj.q_table.shape[0]}, 动作数={obj.n_actions})")
        return obj
