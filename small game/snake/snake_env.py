"""
贪吃蛇环境 —— 用于强化学习训练。

游戏规则:
- 蛇在网格中移动，吃食物变长
- 撞墙或撞到自己 → 游戏结束
- 没有终点，分数就是蛇的长度

奖励设计:
- 吃食物: +10
- 死亡:   -10
- 每步:   -0.01 (鼓励走最短路径去吃东西)

状态编码 (Q-table 用，总共 1944 个状态):
- food_dir:  食物在哪方向? 9 种 (3×3 方向矩阵)
- danger:    前/右/左是否有危险? 8 种 (2×2×2)
- food_dist: 食物距离? 3 种 (邻/近/远)
- head_zone: 蛇头在网格哪个区域? 9 种 (3×3 分区)

动作 (3 个，相对于当前方向):
- 0: 直行
- 1: 左转
- 2: 右转
"""

import numpy as np
from collections import deque
from typing import Tuple, Optional

# 绝对方向
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3

DIR_VEC = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
}


class SnakeEnv:
    """贪吃蛇环境，接口对齐 Gymnasium"""

    def __init__(
        self,
        grid_size: int = 10,
        random_seed: Optional[int] = None,
    ):
        self.grid_size = grid_size

        if random_seed is not None:
            np.random.seed(random_seed)

        # 蛇: deque, 头部在 index 0
        self.snake: deque = None
        self.direction: int = None
        self.food: Tuple[int, int] = None
        self.score: int = 0
        self.steps: int = 0
        self.steps_since_eat: int = 0  # 距离上次吃食物的步数（饥饿计时器）
        self.done: bool = False

        self.reset()

    def reset(self) -> np.ndarray:
        """重置环境，返回状态"""
        self.grid_size = self.grid_size  # no-op but keeps existing grid_size
        center = self.grid_size // 2
        # 蛇初始: 头在 center, 身体向左延伸
        self.snake = deque([
            (center, center),
            (center, center - 1),
            (center, center - 2),
        ])
        self.direction = RIGHT
        self.score = 0
        self.steps = 0
        self.steps_since_eat = 0
        self.done = False
        self._place_food()
        return self._get_state()

    def _place_food(self):
        """在空白位置随机放食物"""
        empty = [
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if (r, c) not in self.snake
        ]
        if empty:
            self.food = empty[np.random.randint(len(empty))]

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        执行一步。

        参数:
            action: 0=直行, 1=左转（逆时针）, 2=右转（顺时针）

        返回:
            (state, reward, done, info)
        """
        if self.done:
            raise RuntimeError("游戏已结束，请先调用 reset()")

        self.steps += 1

        # 根据动作确定新方向
        new_direction = self._turn(action)

        # 计算新头部位置
        dr, dc = DIR_VEC[new_direction]
        head_r, head_c = self.snake[0]
        new_head = (head_r + dr, head_c + dc)

        # 检查死亡
        if self._is_collision(new_head):
            self.done = True
            reward = -10.0
            info = {"event": "death", "score": self.score}
            return self._get_state(), reward, True, info

        # 移动蛇
        self.snake.appendleft(new_head)
        self.direction = new_direction

        # 检查是否吃到食物
        if new_head == self.food:
            self.score += 1
            self.steps_since_eat = 0  # 重置饥饿计时器
            reward = 10.0
            self._place_food()
            info = {"event": "eat", "score": self.score}
        else:
            self.snake.pop()  # 移除尾部
            self.steps_since_eat += 1

            # 饥饿惩罚: 长时间不吃东西，惩罚逐步加重
            idle = self.steps_since_eat
            if idle > 200:
                hunger_penalty = -1.0   # 饿疯了
            elif idle > 100:
                hunger_penalty = -0.1   # 开始饿
            else:
                hunger_penalty = 0.0    # 还饱着

            reward = -0.01 + hunger_penalty
            info = {"event": "move", "score": self.score,
                    "idle": self.steps_since_eat}

        return self._get_state(), reward, self.done, info

    def _turn(self, action: int) -> int:
        """
        根据相对动作计算新的绝对方向。

        动作映射:
            0: 直行 → 方向不变
            1: 左转 → 逆时针旋转
            2: 右转 → 顺时针旋转
        """
        if action == 0:
            return self.direction

        # 方向旋转表
        #       UP(0)  DOWN(1)  LEFT(2)  RIGHT(3)
        left_turn = {UP: LEFT, LEFT: DOWN, DOWN: RIGHT, RIGHT: UP}
        right_turn = {UP: RIGHT, RIGHT: DOWN, DOWN: LEFT, LEFT: UP}

        if action == 1:
            return left_turn[self.direction]
        else:
            return right_turn[self.direction]

    def _is_collision(self, pos: Tuple[int, int]) -> bool:
        """检查位置是否撞墙或撞到自己"""
        r, c = pos
        if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
            return True
        # 检查是否撞到身体（tail 的那一格不算，因为尾巴会移走）
        if pos in list(self.snake)[:-1]:
            return True
        return False

    def _get_state(self) -> np.ndarray:
        """
        返回离散状态索引。

        状态编码:
            food_dir:  9种 (食物在哪个方向)
            danger:    8种 (前/右/左是否有危险)
            food_dist: 3种 (相邻/近/远)
            head_zone: 9种 (蛇头在网格的哪个区域: 3×3)

        总状态数: 9 × 8 × 3 × 9 = 1944
        """
        head = self.snake[0]

        # 食物相对方向 (9 种)
        food_dx = np.sign(self.food[1] - head[1])
        food_dy = np.sign(self.food[0] - head[0])
        food_dir = int(food_dx + 1) * 3 + int(food_dy + 1)  # 0~8

        # 三个相对方向的危险检测 (8 种)
        straight_dir = self.direction
        left_dir = {UP: LEFT, LEFT: DOWN, DOWN: RIGHT, RIGHT: UP}[self.direction]
        right_dir = {UP: RIGHT, RIGHT: DOWN, DOWN: LEFT, LEFT: UP}[self.direction]

        danger_code = (
            (int(self._check_danger(head, straight_dir)) << 2) |
            (int(self._check_danger(head, right_dir)) << 1) |
            int(self._check_danger(head, left_dir))
        )  # 0~7

        # 食物距离 (3 种)
        dist = abs(self.food[0] - head[0]) + abs(self.food[1] - head[1])
        if dist <= 1:
            food_dist = 0
        elif dist <= 4:
            food_dist = 1
        else:
            food_dist = 2

        # 蛇头所在区域 (9 种，将网格分成 3×3)
        zone_size = max(1, self.grid_size // 3)
        head_zone_r = min(head[0] // zone_size, 2)
        head_zone_c = min(head[1] // zone_size, 2)
        head_zone = head_zone_r * 3 + head_zone_c  # 0~8

        # 状态索引
        # base = food_dir + danger*9 + food_dist*72 + head_zone*216
        base_stride = 9 * 8 * 3  # = 216
        state_idx = (food_dir + danger_code * 9 + food_dist * 72) + head_zone * base_stride
        return np.array([state_idx], dtype=np.float32)

    def _check_danger(self, head: Tuple[int, int], direction: int) -> bool:
        """检查沿着某个方向走一步是否会撞到"""
        dr, dc = DIR_VEC[direction]
        new_pos = (head[0] + dr, head[1] + dc)
        return self._is_collision(new_pos)

    def get_grid(self) -> np.ndarray:
        """
        返回完整网格状态，用于可视化。

        grid[r][c]:
            0: 空地
            1: 蛇身 (头部=2)
            2: 蛇头
            3: 食物
        """
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)

        # 食物
        if self.food:
            grid[self.food[0], self.food[1]] = 3

        # 蛇身
        for i, (r, c) in enumerate(self.snake):
            grid[r, c] = 2 if i == 0 else 1

        return grid

    def get_state_dim(self) -> int:
        """返回状态空间大小"""
        return 1944  # 9*8*3*9

    def get_action_dim(self) -> int:
        """返回动作空间大小"""
        return 3
