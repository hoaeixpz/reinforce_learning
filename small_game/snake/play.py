"""
贪吃蛇 - 键盘控制版本
方向键: 上/下/左/右
R: 重置
Q/Esc: 退出
"""

import sys
import pygame
import numpy as np
from snake_env import SnakeEnv, UP, DOWN, LEFT, RIGHT

# 颜色
BG_COLOR = (20, 20, 30)
GRID_LINE = (40, 40, 50)
SNAKE_HEAD = (80, 220, 80)
SNAKE_BODY = (60, 180, 60)
FOOD_COLOR = (255, 80, 80)
TEXT_COLOR = (220, 220, 220)

# 键盘 → 绝对方向
KEY_TO_DIR = {
    pygame.K_UP: UP,
    pygame.K_DOWN: DOWN,
    pygame.K_LEFT: LEFT,
    pygame.K_RIGHT: RIGHT,
}


class SnakeGame:
    def __init__(self, env: SnakeEnv, cell_size: int = 40):
        self.env = env
        self.cell_size = cell_size
        self.width = env.grid_size * cell_size
        self.height = env.grid_size * cell_size + 60
        self.game_speed = 8  # 每秒步数

        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("贪吃蛇 - Snake (方向键控制)")
        self.font = pygame.font.SysFont("microsoftyahei", 22)
        self.clock = pygame.time.Clock()

        # 方向输入队列（防止一帧内多次改变方向）
        self.next_dir = None

    def draw(self):
        self.screen.fill(BG_COLOR)
        grid = self.env.get_grid()

        for r in range(self.env.grid_size):
            for c in range(self.env.grid_size):
                x = c * self.cell_size
                y = r * self.cell_size

                cell = grid[r][c]
                if cell == 2:  # 蛇头
                    color = SNAKE_HEAD
                elif cell == 1:  # 蛇身
                    color = SNAKE_BODY
                elif cell == 3:  # 食物
                    color = FOOD_COLOR
                else:
                    color = BG_COLOR

                rect = pygame.Rect(x + 1, y + 1, self.cell_size - 2, self.cell_size - 2)
                pygame.draw.rect(self.screen, color, rect, border_radius=4)

                # 网格线
                pygame.draw.rect(self.screen, GRID_LINE,
                                 (x, y, self.cell_size, self.cell_size), 1)

                # 食物标记
                if cell == 3:
                    cx, cy = x + self.cell_size // 2, y + self.cell_size // 2
                    pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), self.cell_size // 4)

        # 信息栏
        info_y = self.env.grid_size * self.cell_size + 10
        status = "GAME OVER! " if self.env.done else ""

        # 饥饿警告
        idle = self.env.steps_since_eat
        if idle > 200:
            hunger = "[饿疯了!!!]"
        elif idle > 100:
            hunger = "[饿了...]"
        else:
            hunger = ""

        text = (
            f"{status}长度: {self.env.score + 3}  |  吃了: {self.env.score}  |  "
            f"步数: {self.env.steps}  |  空闲: {idle}步 {hunger}"
        )
        surf = self.font.render(text, True, TEXT_COLOR)
        self.screen.blit(surf, (10, info_y))

        pygame.display.flip()

    def run(self):
        step_timer = 0.0
        self.next_dir = self.env.direction

        while True:
            dt = self.clock.tick(60) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

                if event.type == pygame.KEYDOWN:
                    if event.key in KEY_TO_DIR:
                        new_dir = KEY_TO_DIR[event.key]
                        # 防止反向（不能 180 度掉头）
                        opposite = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}
                        if new_dir != opposite.get(self.env.direction):
                            self.next_dir = new_dir
                    elif event.key == pygame.K_r:
                        self.env.reset()
                        self.next_dir = self.env.direction
                    elif event.key in (pygame.K_q, pygame.K_ESCAPE):
                        pygame.quit()
                        sys.exit()

            if not self.env.done:
                step_timer += dt
                if step_timer >= 1.0 / self.game_speed:
                    # 动作: 直行/左转/右转
                    action = self._dir_to_action(self.next_dir)
                    self.env.step(action)
                    self.next_dir = self.env.direction
                    step_timer = 0.0

            self.draw()

    def _dir_to_action(self, target_dir: int) -> int:
        """将绝对方向转换为相对动作"""
        if target_dir == self.env.direction:
            return 0  # 直行
        left_turn = {UP: LEFT, LEFT: DOWN, DOWN: RIGHT, RIGHT: UP}
        if target_dir == left_turn[self.env.direction]:
            return 1  # 左转
        return 2  # 右转


if __name__ == "__main__":
    env = SnakeEnv(grid_size=10, random_seed=42)
    game = SnakeGame(env)
    game.run()
