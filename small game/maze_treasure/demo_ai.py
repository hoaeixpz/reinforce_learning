"""
加载训练好的 Q 表，观看 AI agent 自主走迷宫。

使用方式:
    python demo_ai.py                                    # 加载最新保存的模型
    python demo_ai.py --model ../workspace/saved_models/xxx.npz  # 加载指定模型
    python demo_ai.py --size 10 --obstacles 8 --seed 123 # 用不同迷宫从头训练
"""

import sys
import os
import argparse
import time
import pygame
import numpy as np

# 添加 workspace 到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "workspace"))

from maze_env import MazeEnv
from models.q_table import QTable

# 颜色
BG_COLOR = (30, 30, 30)
GRID_COLOR = (60, 60, 60)
AGENT_COLOR = (0, 180, 255)
TREASURE_COLOR = (255, 200, 0)
OBSTACLE_COLOR = (200, 60, 60)
TEXT_COLOR = (220, 220, 220)
PATH_COLOR = (80, 160, 255)


class AIDemo:
    """加载训练好的 Q 表，让 agent 自主走迷宫"""

    def __init__(self, env: MazeEnv, qtable: QTable, cell_size: int = 80, delay: float = 0.3):
        self.env = env
        self.qtable = qtable
        self.cell_size = cell_size
        self.delay = delay  # 每步之间的延迟（秒），方便观察
        self.width = env.size * cell_size
        self.height = env.size * cell_size + 60

        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("AI 自主走迷宫 (Q-Learning) - 按 R 重置, 空格暂停/继续")
        self.font = pygame.font.SysFont("microsoftyahei", 22)
        self.small_font = pygame.font.SysFont("microsoftyahei", 16)
        self.clock = pygame.time.Clock()

        # 状态
        self.state_idx = None
        self.path = []
        self.done = False
        self.paused = False
        self.total_reward = 0.0

    def reset(self):
        state = self.env.reset()
        self.state_idx = self.qtable.state_to_idx(tuple(state.astype(int)), self.env.size)
        self.path = [tuple(self.env.agent_pos)]
        self.done = False
        self.total_reward = 0.0

    def step(self):
        """AI 走一步"""
        if self.done:
            return

        action = self.qtable.get_action(self.state_idx, explore=False)  # 纯贪心
        next_state, reward, done, _ = self.env.step(action)
        next_idx = self.qtable.state_to_idx(tuple(next_state.astype(int)), self.env.size)

        self.path.append(tuple(self.env.agent_pos))
        self.total_reward += reward
        self.state_idx = next_idx
        self.done = done

    def draw(self):
        self.screen.fill(BG_COLOR)
        grid = self.env.get_grid()
        path_set = set(self.path)

        for r in range(self.env.size):
            for c in range(self.env.size):
                x = c * self.cell_size
                y = r * self.cell_size

                cell = grid[r][c]
                if (r, c) in path_set and cell != 3:
                    color = PATH_COLOR  # 走过的路径
                else:
                    color = BG_COLOR

                rect = pygame.Rect(x + 2, y + 2, self.cell_size - 4, self.cell_size - 4)
                pygame.draw.rect(self.screen, color, rect, border_radius=6)
                pygame.draw.rect(self.screen, GRID_COLOR,
                                 (x, y, self.cell_size, self.cell_size), 1)

                if cell == 3:
                    self._draw_treasure(x, y)
                if cell == 1:
                    self._draw_agent(x, y)
                if cell == 2:
                    self._draw_obstacle(x, y)

        # 底部信息
        info_y = self.env.size * self.cell_size + 8
        status = "到达! " if self.done else ("暂停 " if self.paused else "思考中...")
        text = (
            f"步数: {len(self.path)-1}  |  奖励: {self.total_reward:+.2f}  |  "
            f"位置: ({self.env.agent_pos[0]}, {self.env.agent_pos[1]})  |  "
            f"ε={self.qtable.epsilon:.4f}  |  {status}"
        )
        surf = self.font.render(text, True, TEXT_COLOR)
        self.screen.blit(surf, (10, info_y))

        # 操作提示
        hint = self.small_font.render(
            "R=重置  Space=暂停/继续  Q=退出  -> =单步",
            True, (120, 120, 120)
        )
        self.screen.blit(hint, (10, info_y + 28))

        pygame.display.flip()

    def _draw_treasure(self, x, y):
        cx, cy = x + self.cell_size // 2, y + self.cell_size // 2
        r = self.cell_size // 3
        points = []
        for i in range(10):
            angle = -np.pi / 2 + i * 2 * np.pi / 5
            factor = r if i % 2 == 0 else r * 0.4
            points.append((cx + factor * np.cos(angle), cy + factor * np.sin(angle)))
        pygame.draw.polygon(self.screen, (255, 220, 50), points)

    def _draw_agent(self, x, y):
        cx, cy = x + self.cell_size // 2, y + self.cell_size // 2
        r = self.cell_size // 3
        pygame.draw.circle(self.screen, AGENT_COLOR, (cx, cy), r)
        pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), r, 2)

    def _draw_obstacle(self, x, y):
        rect = pygame.Rect(x + 2, y + 2, self.cell_size - 4, self.cell_size - 4)
        pygame.draw.rect(self.screen, OBSTACLE_COLOR, rect, border_radius=6)

    def run(self):
        self.reset()
        step_timer = 0

        while True:
            dt = self.clock.tick(60) / 1000.0  # 秒

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        self.reset()
                        step_timer = 0
                    elif event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_RIGHT:
                        # 单步模式
                        if not self.done:
                            self.step()
                    elif event.key in (pygame.K_q, pygame.K_ESCAPE):
                        pygame.quit()
                        sys.exit()

            # 自动走（非暂停、非结束状态）
            if not self.paused and not self.done:
                step_timer += dt
                if step_timer >= self.delay:
                    self.step()
                    step_timer = 0

            self.draw()


def find_latest_model(model_dir: str) -> str | None:
    """找到 model_dir 下最新的 .npz 文件"""
    if not os.path.isdir(model_dir):
        return None
    files = [f for f in os.listdir(model_dir) if f.endswith(".npz")]
    if not files:
        return None
    files.sort(key=lambda f: os.path.getmtime(os.path.join(model_dir, f)), reverse=True)
    return os.path.join(model_dir, files[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI 自主走迷宫 Demo")
    parser.add_argument("--model", type=str, default=None, help="模型文件路径")
    parser.add_argument("--size", type=int, default=8, help="迷宫大小")
    parser.add_argument("--obstacles", type=int, default=5, help="障碍物数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--delay", type=float, default=0.3, help="每步延迟秒数")
    args = parser.parse_args()

    # 创建环境
    env = MazeEnv(size=args.size, n_obstacles=args.obstacles, random_seed=args.seed)

    # 加载 Q 表
    if args.model:
        qtable = QTable.load(args.model)
    else:
        model_dir = os.path.join(os.path.dirname(__file__), "..", "..", "workspace", "saved_models")
        latest = find_latest_model(model_dir)
        if latest:
            print(f"找到已保存的模型: {latest}")
            qtable = QTable.load(latest)
        else:
            print("未找到已保存的模型，从头训练...")
            from train_qlearning import train as do_train
            qtable = QTable(state_size=args.size * args.size, n_actions=4)
            do_train(env, qtable, episodes=300, use_sarsa=False, verbose=True)

    # 强制关闭探索
    qtable.epsilon = 0.0

    demo = AIDemo(env, qtable, delay=args.delay)
    print(f"迷宫: {args.size}x{args.size}, 障碍物: {args.obstacles}")
    print("操作: R=重置  Space=暂停/继续  ->=单步  Q=退出")
    print("Agent 开始自主走迷宫...\n")
    demo.run()
