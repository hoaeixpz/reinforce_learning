"""
迷宫寻宝 - 交互式版本
- 方向键控制 agent 移动
- R 键重置
- 实时显示步数、累计奖励
"""

import sys
import pygame
import numpy as np
from maze_env import MazeEnv, ACTION_NAMES

# 颜色
BG_COLOR = (30, 30, 30)
GRID_COLOR = (60, 60, 60)
AGENT_COLOR = (0, 180, 255)
TREASURE_COLOR = (255, 200, 0)
OBSTACLE_COLOR = (200, 60, 60)
TEXT_COLOR = (220, 220, 220)
WALL_COLOR = (100, 100, 100)


class MazeGame:
    def __init__(self, env: MazeEnv, cell_size: int = 80):
        self.env = env
        self.cell_size = cell_size
        self.width = env.size * cell_size
        self.height = env.size * cell_size + 60  # 底部信息栏

        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("迷宫寻宝 - Maze Treasure Hunt (方向键控制)")
        self.font = pygame.font.SysFont("microsoftyahei", 22)
        self.clock = pygame.time.Clock()

    def draw(self):
        self.screen.fill(BG_COLOR)
        grid = self.env.get_grid()

        for r in range(self.env.size):
            for c in range(self.env.size):
                x = c * self.cell_size
                y = r * self.cell_size

                cell = grid[r][c]
                if cell == 0:
                    color = BG_COLOR
                elif cell == 1:
                    color = AGENT_COLOR
                elif cell == 2:
                    color = OBSTACLE_COLOR
                elif cell == 3:
                    color = TREASURE_COLOR

                rect = pygame.Rect(x + 2, y + 2, self.cell_size - 4, self.cell_size - 4)
                pygame.draw.rect(self.screen, color, rect, border_radius=6)

                # 网格线
                pygame.draw.rect(self.screen, GRID_COLOR,
                                 (x, y, self.cell_size, self.cell_size), 1)

                # 宝藏标记
                if cell == 3:
                    self._draw_treasure_icon(x, y)
                # agent 标记
                if cell == 1:
                    self._draw_agent_icon(x, y)

        # 底部信息栏
        info_y = self.env.size * self.cell_size + 10
        status = "✓ 通关!" if self.env.done else "进行中..."
        text = (
            f"步数: {self.env.steps}  |  累计奖励: {self.env.total_reward:.2f}  |  "
            f"位置: ({self.env.agent_pos[0]}, {self.env.agent_pos[1]})  |  {status}"
        )
        surf = self.font.render(text, True, TEXT_COLOR)
        self.screen.blit(surf, (10, info_y))

        pygame.display.flip()

    def _draw_treasure_icon(self, x, y):
        """绘制宝藏 ⭐"""
        cx, cy = x + self.cell_size // 2, y + self.cell_size // 2
        r = self.cell_size // 3
        points = []
        for i in range(10):
            angle = -np.pi / 2 + i * 2 * np.pi / 5
            if i % 2 == 0:
                px = cx + r * np.cos(angle)
                py = cy + r * np.sin(angle)
            else:
                px = cx + r * 0.4 * np.cos(angle)
                py = cy + r * 0.4 * np.sin(angle)
            points.append((px, py))
        pygame.draw.polygon(self.screen, (255, 255, 255), points)

    def _draw_agent_icon(self, x, y):
        """绘制 agent 圆形"""
        cx, cy = x + self.cell_size // 2, y + self.cell_size // 2
        r = self.cell_size // 3
        pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), r, 2)

    def run(self):
        """主循环 - 键盘控制"""
        action = None

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_UP:
                        action = 0
                    elif event.key == pygame.K_DOWN:
                        action = 1
                    elif event.key == pygame.K_LEFT:
                        action = 2
                    elif event.key == pygame.K_RIGHT:
                        action = 3
                    elif event.key == pygame.K_r:
                        _, _, _, info = self.env.reset(), 0, False, {}
                        print(f"🔄 已重置")
                    elif event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                        pygame.quit()
                        sys.exit()

            if action is not None and not self.env.done:
                _, reward, done, info = self.env.step(action)
                event = info.get("event", "")
                print(
                    f"动作: {ACTION_NAMES[action]:2s}  |  "
                    f"奖励: {reward:+.2f}  |  "
                    f"位置: ({self.env.agent_pos[0]}, {self.env.agent_pos[1]})  |  "
                    f"{'✨ 找到宝藏!' if done and event == 'treasure' else ''}"
                )
                action = None

            self.draw()
            self.clock.tick(30)


if __name__ == "__main__":
    env = MazeEnv(size=8, n_obstacles=6, random_seed=42)
    game = MazeGame(env)
    print("🎮 方向键控制移动 | R 重置 | Q/Esc 退出")
    game.run()
