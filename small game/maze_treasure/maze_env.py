"""
Maze Treasure Hunt - 迷宫寻宝
一个用于强化学习训练的简单迷宫环境。

游戏规则:
- Agent 从起点出发，目标是到达宝藏位置
- 每一步选择上下左右移动（撞墙/边界原地不动）
- 到达宝藏 +1，每走一步 -0.01
- 可选障碍物：踩上去 -0.5 并弹回原位
"""

import numpy as np
from typing import Tuple, Optional

# 动作映射
ACTIONS = {
    0: (0, -1),   # 上
    1: (0, 1),    # 下
    2: (-1, 0),   # 左
    3: (1, 0),    # 右
}

ACTION_NAMES = {0: "上", 1: "下", 2: "左", 3: "右"}


class MazeEnv:
    """迷宫寻宝环境，接口对齐 Gymnasium"""

    def __init__(
        self,
        size: int = 8,
        n_obstacles: int = 5,
        start: Optional[Tuple[int, int]] = None,
        treasure: Optional[Tuple[int, int]] = None,
        random_seed: Optional[int] = None,
    ):
        self.size = size
        self.n_obstacles = n_obstacles

        if random_seed is not None:
            np.random.seed(random_seed)

        # 起点和宝藏
        self.start = start if start else (0, 0)
        self.treasure = treasure if treasure else (size - 1, size - 1)

        # 生成障碍物
        self._generate_obstacles()

        # 初始化状态
        self.agent_pos = list(self.start)
        self.steps = 0
        self.done = False
        self.total_reward = 0.0

    def _generate_obstacles(self):
        """随机生成不覆盖起点和宝藏的障碍物"""
        self.obstacles = set()
        max_obstacles = min(self.n_obstacles, self.size * self.size - 2)
        candidates = [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if (r, c) != self.start and (r, c) != self.treasure
        ]
        chosen = np.random.choice(len(candidates), size=max_obstacles, replace=False)
        for idx in chosen:
            self.obstacles.add(tuple(candidates[idx]))

    def reset(self) -> np.ndarray:
        """重置环境，返回初始状态"""
        self.agent_pos = list(self.start)
        self.steps = 0
        self.done = False
        self.total_reward = 0.0
        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        执行一步动作。

        参数:
            action: 0=上, 1=下, 2=左, 3=右

        返回:
            (state, reward, done, info)
        """
        if self.done:
            raise RuntimeError("游戏已结束，请先调用 reset()")

        dx, dy = ACTIONS[action]
        new_r = self.agent_pos[0] + dy
        new_c = self.agent_pos[1] + dx
        self.steps += 1

        # 边界检查
        if not (0 <= new_r < self.size and 0 <= new_c < self.size):
            reward = -0.01  # 撞墙
            info = {"event": "wall"}
            return self._get_state(), reward, self.done, info

        # 障碍物检查
        if (new_r, new_c) in self.obstacles:
            reward = -0.5  # 撞障碍物
            info = {"event": "obstacle"}
            return self._get_state(), reward, self.done, info

        # 正常移动
        self.agent_pos = [new_r, new_c]

        # 到达宝藏
        if (new_r, new_c) == self.treasure:
            reward = 1.0
            self.done = True
            info = {"event": "treasure"}
        else:
            reward = -0.01
            info = {"event": "move"}

        self.total_reward += reward
        return self._get_state(), reward, self.done, info

    def _get_state(self) -> np.ndarray:
        """返回当前状态的向量表示 [row, col]"""
        return np.array(self.agent_pos, dtype=np.float32)

    def get_grid(self) -> np.ndarray:
        """
        返回完整网格状态，用于可视化/CNN 输入。

        grid[r][c] 取值:
            0: 空地
            1: agent
            2: 障碍物
            3: 宝藏
        """
        grid = np.zeros((self.size, self.size), dtype=np.int32)
        grid[self.treasure[0], self.treasure[1]] = 3
        for r, c in self.obstacles:
            grid[r, c] = 2
        grid[self.agent_pos[0], self.agent_pos[1]] = 1
        return grid
