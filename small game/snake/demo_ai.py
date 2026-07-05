"""
加载训练好的 Q 表，观看 AI 自主玩贪吃蛇。

使用方式:
    python demo_ai.py
    python demo_ai.py --model ../../workspace/saved_models/snake_10x10_qlearning_seed42.npz
    python demo_ai.py --speed 15  # 调速度
"""

import sys
import os
import argparse
import pygame
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "workspace"))

from snake_env import SnakeEnv
from models.q_table import QTable

# 颜色
BG_COLOR = (20, 20, 30)
GRID_LINE = (40, 40, 50)
SNAKE_HEAD = (80, 220, 80)
SNAKE_BODY = (60, 180, 60)
FOOD_COLOR = (255, 80, 80)
TEXT_COLOR = (220, 220, 220)
PATH_COLOR = (40, 120, 40)


class AISnakeDemo:
    def __init__(self, env: SnakeEnv, qtable: QTable,
                 cell_size: int = 40, speed: int = 10):
        self.env = env
        self.qtable = qtable
        self.cell_size = cell_size
        self.width = env.grid_size * cell_size
        self.height = env.grid_size * cell_size + 60
        self.game_speed = speed

        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("AI 贪吃蛇 - 按 R 重置, 空格暂停, Q 退出")
        self.font = pygame.font.SysFont("microsoftyahei", 20)
        self.clock = pygame.time.Clock()

        self.state_idx = None
        self.done = False
        self.paused = False

    def reset(self):
        state = self.env.reset()
        self.state_idx = int(state[0])
        self.done = False

    def step(self):
        if self.done:
            return
        action = self.qtable.get_action(self.state_idx, explore=False)
        next_state, reward, done, _ = self.env.step(action)
        self.state_idx = int(next_state[0])
        self.done = done

    def draw(self):
        self.screen.fill(BG_COLOR)
        grid = self.env.get_grid()

        for r in range(self.env.grid_size):
            for c in range(self.env.grid_size):
                x = c * self.cell_size
                y = r * self.cell_size

                cell = grid[r][c]
                if cell == 2:
                    color = SNAKE_HEAD
                elif cell == 1:
                    color = SNAKE_BODY
                elif cell == 3:
                    color = FOOD_COLOR
                else:
                    color = BG_COLOR

                rect = pygame.Rect(x + 1, y + 1, self.cell_size - 2, self.cell_size - 2)
                pygame.draw.rect(self.screen, color, rect, border_radius=4)
                pygame.draw.rect(self.screen, GRID_LINE,
                                 (x, y, self.cell_size, self.cell_size), 1)

                if cell == 3:
                    cx, cy = x + self.cell_size // 2, y + self.cell_size // 2
                    pygame.draw.circle(self.screen, (255, 255, 255),
                                       (cx, cy), self.cell_size // 4)

        # 信息
        info_y = self.env.grid_size * self.cell_size + 10
        status = "GAME OVER" if self.done else ("暂停" if self.paused else "AI 思考中...")

        idle = self.env.steps_since_eat
        if idle > 200:
            hunger = "[饿疯了!!!]"
        elif idle > 100:
            hunger = "[饿了...]"
        else:
            hunger = ""

        text = (
            f"长度: {self.env.score + 3}  |  吃了: {self.env.score} 个  |  "
            f"步数: {self.env.steps}  |  空闲: {idle}步 {hunger}  |  {status}"
        )
        surf = self.font.render(text, True, TEXT_COLOR)
        self.screen.blit(surf, (10, info_y))

        hint = self.font.render(
            "R=重置  Space=暂停  Q=退出  ->=单步",
            True, (120, 120, 120)
        )
        self.screen.blit(hint, (10, info_y + 24))

        pygame.display.flip()

    def run(self):
        self.reset()
        step_timer = 0.0

        while True:
            dt = self.clock.tick(60) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        self.reset()
                        step_timer = 0.0
                    elif event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_RIGHT:
                        if not self.done:
                            self.step()
                    elif event.key in (pygame.K_q, pygame.K_ESCAPE):
                        pygame.quit()
                        sys.exit()

            if not self.paused and not self.done:
                step_timer += dt
                if step_timer >= 1.0 / self.game_speed:
                    self.step()
                    step_timer = 0.0

            self.draw()


def find_latest_model(model_dir: str) -> str | None:
    if not os.path.isdir(model_dir):
        return None
    files = [f for f in os.listdir(model_dir) if f.startswith("snake") and f.endswith(".npz")]
    if not files:
        return None
    files.sort(key=lambda f: os.path.getmtime(os.path.join(model_dir, f)), reverse=True)
    return os.path.join(model_dir, files[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI 贪吃蛇 Demo")
    parser.add_argument("--model", type=str, default=None, help="模型路径")
    parser.add_argument("--grid-size", type=int, default=10, help="网格大小")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--speed", type=int, default=10, help="每秒步数")
    args = parser.parse_args()

    env = SnakeEnv(grid_size=args.grid_size, random_seed=args.seed)

    if args.model:
        qtable = QTable.load(args.model)
    else:
        model_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "workspace", "saved_models"
        )
        latest = find_latest_model(model_dir)
        if latest:
            print(f"加载: {latest}")
            qtable = QTable.load(latest)
        else:
            print("未找到已保存的模型，请先运行 train_snake.py 训练")
            sys.exit(1)

    qtable.epsilon = 0.0  # 关闭探索

    demo = AISnakeDemo(env, qtable, speed=args.speed)
    demo.run()
