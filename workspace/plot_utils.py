"""训练结果可视化工具"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")  # 独立窗口显示
import matplotlib.pyplot as plt

# 中文字体设置（Windows 用微软雅黑）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def plot_training_curve(rewards: list, window: int = 50, save_path: str = None):
    """
    绘制训练奖励曲线（滑动平均平滑）。

    参数:
        rewards: 每个 episode 的总奖励列表
        window: 滑动平均窗口大小
        save_path: 保存路径，None 则显示
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    episodes = np.arange(1, len(rewards) + 1)

    # 原始奖励
    axes[0].plot(episodes, rewards, alpha=0.3, color="steelblue", linewidth=0.6)
    axes[0].set_title("每轮原始奖励")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("总奖励")
    axes[0].axhline(y=0.8, color="green", linestyle="--", alpha=0.5, label="接近最优")
    axes[0].legend()

    # 滑动平均
    smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
    axes[1].plot(range(window, len(rewards) + 1), smoothed, color="steelblue", linewidth=1.5)
    axes[1].set_title(f"滑动平均 (窗口={window})")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("总奖励")
    axes[1].axhline(y=0.8, color="green", linestyle="--", alpha=0.5)

    # 最近 100 轮分布
    recent = rewards[-min(100, len(rewards)):]
    axes[2].hist(recent, bins=20, color="steelblue", edgecolor="white", alpha=0.8)
    axes[2].set_title(f"最近 {len(recent)} 轮奖励分布")
    axes[2].set_xlabel("总奖励")
    axes[2].set_ylabel("频次")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()


def plot_q_heatmap(q_table, grid_size: int, env, save_path: str = None):
    """
    绘制 Q 值热力图——"价值地图"。
    颜色越亮 = 该位置的预期价值越高。
    宝藏位置画 ⭐，障碍物画 ✖。
    """
    fig, ax = plt.subplots(figsize=(8, 7))

    q_values = q_table.get_q_values_grid(grid_size)

    # 热力图
    im = ax.imshow(q_values, cmap="YlOrRd", origin="upper")

    # 标注每个格子的 Q 值
    for r in range(grid_size):
        for c in range(grid_size):
            text = ax.text(c, r, f"{q_values[r, c]:.2f}",
                           ha="center", va="center",
                           fontsize=9,
                           color="black" if q_values[r, c] < 0.5 else "white")

    # 标记宝藏位置
    tr, tc = env.treasure
    ax.text(tc, tr, "T", ha="center", va="center", fontsize=24,
            fontweight="bold", color="gold")

    # 标记障碍物
    for r, c in env.obstacles:
        ax.text(c, r, "X", ha="center", va="center", fontsize=14, color="red",
                fontweight="bold")

    # 标记起点
    sr, sc = env.start
    ax.text(sc, sr, "S", ha="center", va="center", fontsize=12,
            fontweight="bold", color="white",
            bbox=dict(boxstyle="round", facecolor="blue", alpha=0.7))

    ax.set_xticks(range(grid_size))
    ax.set_yticks(range(grid_size))
    ax.set_xticklabels(range(grid_size))
    ax.set_yticklabels(range(grid_size))
    ax.set_title("Q 值热力图 — 价值地图 (越亮 = 价值越高)", fontsize=14)
    ax.set_xlabel("列")
    ax.set_ylabel("行")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("最大 Q 值", fontsize=11)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
