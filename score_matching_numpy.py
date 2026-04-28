"""
去噪得分匹配 (Denoising Score Matching / NCSN) 算法可视化演示
=============================================================
使用纯 numpy 实现，在 2D "two moons" 数据集上演示：
  1. 训练过程：学习不同噪声水平下的得分函数 ∇_x log p_σ(x)
  2. 采样过程：通过退火 Langevin 动力学从噪声生成新样本

算法核心思想 (NCSN — Noise Conditioned Score Network)：
  - 得分函数: s(x) = ∇_x log p(x)       ← 概率密度对数的梯度，指向高概率方向
  - 加噪扰动: x̃ = x + σ·ε,  ε ~ N(0, I)
  - 条件得分: ∇_{x̃} log p(x̃|x) = (x - x̃)/σ² = -ε/σ  ← 最优去噪方向
  - 训练损失 (σ²-加权 DSM):
        L = E_{x, ε, σ} [ || σ·s_θ(x̃, σ) + ε ||² ]
    σ²-权重使得各噪声级别的梯度信号幅度均衡（否则小 σ 时目标幅度极大）
  - 退火 Langevin 采样:
        x ← x + (α/2)·s_θ(x, σ) + √α·z,  z ~ N(0, I)
        σ 从大到小逐步退火，先粗调（大步长）再精化（小步长）

与 Flow Matching 的对比：
  - Flow Matching : 学速度场 v_θ(x_t, t)，ODE 积分采样 → 确定性轨迹
  - Score Matching: 学得分场 s_θ(x̃, σ)，Langevin SDE 采样 → 随机轨迹

可视化说明：
  - 图1: 训练快照 + 损失曲线
  - 图2: 退火采样过程（粒子位置随 σ 从大 → 小的演化）
  - 图3: 不同噪声水平的得分场（方向 + 幅度热图）
  - 图4: 粒子 Langevin 动力学轨迹（含随机游走路径）
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.datasets import make_moons

# ─── macOS 中文字体配置 ───
matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "STHeiti", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ─── 随机种子 ───
np.random.seed(42)

# ─── 超参数 ───
N_LEVELS   = 8      # 噪声级别数
SIGMA_MAX  = 0.8    # 最大噪声标准差（初始采样分布的尺度）
SIGMA_MIN  = 0.04   # 最小噪声标准差（最终精化阶段）
SIGMAS     = np.geomspace(SIGMA_MAX, SIGMA_MIN, N_LEVELS)  # 等比噪声序列
STEP_SCALE = 0.008  # Langevin 步长系数  α = STEP_SCALE · σ
LANGEVIN_K = 100    # 每个噪声级别的 Langevin 步数


# ══════════════════════════════════════════════════════════════════════════════
# 1. 简易 MLP（手动前向 / 反向传播）
# ══════════════════════════════════════════════════════════════════════════════
class MLP:
    """3 层全连接网络: input(3) → 128 → 128 → 128 → 2
    输入: [x̃₁, x̃₂, log(σ)],  输出: 得分估计 s_θ(x̃, σ) ∈ R²
    """

    def __init__(self, input_dim=3, hidden=128, output_dim=2, lr=1e-3):
        scale = lambda fan_in: np.sqrt(2.0 / fan_in)
        self.W1 = np.random.randn(input_dim, hidden) * scale(input_dim)
        self.b1 = np.zeros(hidden)
        self.W2 = np.random.randn(hidden, hidden) * scale(hidden)
        self.b2 = np.zeros(hidden)
        self.W3 = np.random.randn(hidden, hidden) * scale(hidden)
        self.b3 = np.zeros(hidden)
        self.W4 = np.random.randn(hidden, output_dim) * scale(hidden)
        self.b4 = np.zeros(output_dim)
        self.lr = lr
        # Adam 状态
        self.params = ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    def forward(self, x):
        """前向传播，缓存中间值用于反向传播"""
        self.x = x
        self.z1 = x @ self.W1 + self.b1
        self.a1 = np.maximum(self.z1, 0)          # ReLU
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = np.maximum(self.z2, 0)
        self.z3 = self.a2 @ self.W3 + self.b3
        self.a3 = np.maximum(self.z3, 0)
        self.out = self.a3 @ self.W4 + self.b4
        return self.out

    def backward(self, grad_out):
        """反向传播 + Adam 参数更新"""
        N = grad_out.shape[0]
        # 第 4 层
        dW4 = self.a3.T @ grad_out / N
        db4 = grad_out.mean(axis=0)
        da3 = grad_out @ self.W4.T
        # 第 3 层
        dz3 = da3 * (self.z3 > 0)
        dW3 = self.a2.T @ dz3 / N
        db3 = dz3.mean(axis=0)
        da2 = dz3 @ self.W3.T
        # 第 2 层
        dz2 = da2 * (self.z2 > 0)
        dW2 = self.a1.T @ dz2 / N
        db2 = dz2.mean(axis=0)
        da1 = dz2 @ self.W2.T
        # 第 1 层
        dz1 = da1 * (self.z1 > 0)
        dW1 = self.x.T @ dz1 / N
        db1 = dz1.mean(axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2,
                 "W3": dW3, "b3": db3, "W4": dW4, "b4": db4}
        # Adam
        self.t += 1
        for p in self.params:
            g = grads[p]
            self.m[p] = 0.9 * self.m[p] + 0.1 * g
            self.v[p] = 0.999 * self.v[p] + 0.001 * g ** 2
            m_hat = self.m[p] / (1 - 0.9 ** self.t)
            v_hat = self.v[p] / (1 - 0.999 ** self.t)
            setattr(self, p, getattr(self, p) - self.lr * m_hat / (np.sqrt(v_hat) + 1e-8))


# ══════════════════════════════════════════════════════════════════════════════
# 2. 数据集
# ══════════════════════════════════════════════════════════════════════════════
def get_data(n=2000):
    X, _ = make_moons(n_samples=n, noise=0.06)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X.astype(np.float64)


# ══════════════════════════════════════════════════════════════════════════════
# 3. 去噪得分匹配训练
# ══════════════════════════════════════════════════════════════════════════════
def train(model, data, epochs=1500, batch_size=512):
    """
    σ²-加权去噪得分匹配训练循环。

    训练目标:
        L = E_{x, ε, σ} [ || σ·s_θ(x̃, σ) + ε ||² ]

    推导：原始 DSM 目标 || s_θ(x̃,σ) - (-ε/σ) ||² 在小 σ 时梯度幅度约 1/σ²，
    乘以 σ² 使各级别贡献均等。最优解不变: s_θ = -ε/σ = (x-x̃)/σ²。
    """
    N = data.shape[0]
    losses = []
    snapshots = []
    save_at = {0, 1, 5, 20, 50, 100, 200, 400, 700, 1000, 1499}

    for epoch in range(epochs):
        idx = np.random.choice(N, batch_size)
        x = data[idx]  # (B, 2)

        # 随机选择噪声级别
        level_idx = np.random.randint(0, N_LEVELS, batch_size)
        sigma = SIGMAS[level_idx].reshape(-1, 1)  # (B, 1)

        # 加噪: x̃ = x + σ·ε
        eps = np.random.randn(batch_size, 2)
        x_noisy = x + sigma * eps  # (B, 2)

        # 网络输入: [x̃, log(σ)]  ← log(σ) 让网络感知当前噪声级别
        inp = np.concatenate([x_noisy, np.log(sigma)], axis=1)  # (B, 3)
        pred = model.forward(inp)  # s_θ(x̃, σ),  shape: (B, 2)

        # σ²-加权残差: r = σ·s_θ + ε  (最优时 r → 0)
        residual = sigma * pred + eps  # (B, 2)
        loss = (residual ** 2).mean()

        # 链式法则: ∂L/∂pred_i = 2σ·residual_i  (backward 内部再除以 N)
        grad = 2.0 * sigma * residual
        model.backward(grad)
        losses.append(loss)

        if epoch in save_at:
            samples = langevin_sample(model, SIGMAS, n=1000, K=50)
            snapshots.append((epoch, samples.copy()))

        if epoch % 200 == 0:
            print(f"  epoch {epoch:5d}  loss = {loss:.6f}")

    print(f"  epoch {epochs-1:5d}  loss = {losses[-1]:.6f}")
    return losses, snapshots


# ══════════════════════════════════════════════════════════════════════════════
# 4. 退火 Langevin 动力学采样
# ══════════════════════════════════════════════════════════════════════════════
def langevin_sample(model, sigmas, n=1000, K=100):
    """
    退火 Langevin 动力学采样 (Annealed Langevin Dynamics)。

    对每个噪声级别 σ (从大到小)，执行 K 步:
        x ← x + (α/2)·s_θ(x, σ) + √α·z,  z ~ N(0, I)

    步长 α = STEP_SCALE·σ 与噪声成比例，保持信噪比一致。
    大 σ 步长大（快速粗调），小 σ 步长小（精细精化）。
    """
    x = np.random.randn(n, 2) * sigmas[0]
    for sigma in sigmas:
        alpha = STEP_SCALE * sigma
        sqrt_alpha = np.sqrt(alpha)
        log_s = np.full((n, 1), np.log(sigma))
        for _ in range(K):
            inp = np.concatenate([x, log_s], axis=1)
            score = model.forward(inp)
            x = x + (alpha / 2) * score + sqrt_alpha * np.random.randn(n, 2)
    return x


def langevin_trajectory_by_level(model, sigmas, n=500, K=100):
    """记录每个噪声级别结束后的粒子位置，用于采样过程可视化"""
    x = np.random.randn(n, 2) * sigmas[0]
    snapshots = [("初始噪声", x.copy())]
    for sigma in sigmas:
        alpha = STEP_SCALE * sigma
        sqrt_alpha = np.sqrt(alpha)
        log_s = np.full((n, 1), np.log(sigma))
        for _ in range(K):
            inp = np.concatenate([x, log_s], axis=1)
            score = model.forward(inp)
            x = x + (alpha / 2) * score + sqrt_alpha * np.random.randn(n, 2)
        snapshots.append((f"σ={sigma:.3f}", x.copy()))
    return snapshots


def langevin_particle_tracks(model, sigmas, n=80, K=50):
    """记录少量粒子的完整 Langevin 轨迹（每 10 步记录一次）"""
    x = np.random.randn(n, 2) * sigmas[0]
    tracks = [x.copy()]
    for sigma in sigmas:
        alpha = STEP_SCALE * sigma
        sqrt_alpha = np.sqrt(alpha)
        log_s = np.full((n, 1), np.log(sigma))
        for k in range(K):
            inp = np.concatenate([x, log_s], axis=1)
            score = model.forward(inp)
            x = x + (alpha / 2) * score + sqrt_alpha * np.random.randn(n, 2)
            if k % 10 == 0:
                tracks.append(x.copy())
    return tracks


# ══════════════════════════════════════════════════════════════════════════════
# 5. 可视化
# ══════════════════════════════════════════════════════════════════════════════
def plot_training_snapshots(data, snapshots, losses):
    """图 1：训练过程快照 + 损失曲线"""
    n_snap = len(snapshots)
    cols = 4
    rows = (n_snap + cols - 1) // cols + 1

    fig = plt.figure(figsize=(16, rows * 3.5))
    gs = GridSpec(rows, cols, figure=fig, hspace=0.35, wspace=0.3)

    for i, (epoch, samples) in enumerate(snapshots):
        r, c = i // cols, i % cols
        ax = fig.add_subplot(gs[r, c])
        ax.scatter(data[:, 0], data[:, 1], s=2, alpha=0.2, c="steelblue", label="真实数据")
        ax.scatter(samples[:, 0], samples[:, 1], s=2, alpha=0.4, c="orangered", label="生成样本")
        ax.set_title(f"Epoch {epoch}", fontsize=11, fontweight="bold")
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        if i == 0:
            ax.legend(fontsize=7, loc="upper right", markerscale=4)

    ax_loss = fig.add_subplot(gs[rows - 1, :])
    ax_loss.plot(losses, color="darkgreen", linewidth=0.8)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (σ²-加权 DSM)")
    ax_loss.set_title("训练损失曲线", fontsize=12, fontweight="bold")
    ax_loss.set_yscale("log")
    ax_loss.grid(True, alpha=0.3)

    fig.suptitle("去噪得分匹配 (NCSN) 训练过程", fontsize=15, fontweight="bold", y=1.01)
    plt.savefig("score_training_process.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  [已保存] score_training_process.png")


def plot_sampling_process(model, data):
    """图 2：退火采样过程可视化（粒子随 σ 退火的演化）"""
    traj = langevin_trajectory_by_level(model, SIGMAS, n=600, K=100)
    # 9 帧 (1 初始 + 8 级别)，选取有代表性的 7 帧显示
    show_idx = [0, 1, 2, 3, 5, 7, 8]

    fig, axes = plt.subplots(1, len(show_idx), figsize=(22, 3.5))
    for ax, ti in zip(axes, show_idx):
        label, pts = traj[ti]
        ax.scatter(data[:, 0], data[:, 1], s=1, alpha=0.1, c="steelblue")
        ax.scatter(pts[:, 0], pts[:, 1], s=3, alpha=0.5, c="orangered")
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("退火采样过程: 噪声 → 数据  (σ 从大 → 小)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("score_sampling_process.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  [已保存] score_sampling_process.png")


def plot_score_field(model, data):
    """图 3：不同噪声水平的得分场 s_θ(x, σ) ≈ ∇_x log p_σ(x)"""
    show_sigmas = SIGMAS[[0, 2, 4, 6, 7]]  # 5 个代表性噪声级别

    grid = np.linspace(-3, 3, 20)
    gx, gy = np.meshgrid(grid, grid)
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (400, 2)

    fig, axes = plt.subplots(1, len(show_sigmas), figsize=(22, 4))
    for ax, sigma in zip(axes, show_sigmas):
        log_s = np.full((grid_pts.shape[0], 1), np.log(sigma))
        inp = np.concatenate([grid_pts, log_s], axis=1)
        score = model.forward(inp)

        sx = score[:, 0].reshape(gx.shape)
        sy = score[:, 1].reshape(gy.shape)
        speed = np.sqrt(sx ** 2 + sy ** 2) + 1e-8
        # 归一化箭头方向，颜色编码对数幅度
        ax.quiver(gx, gy, sx / speed, sy / speed, np.log(speed + 1),
                  cmap="coolwarm", alpha=0.8)
        ax.scatter(data[:500, 0], data[:500, 1], s=1, alpha=0.15, c="black")
        ax.set_title(f"σ = {sigma:.3f}", fontsize=11, fontweight="bold")
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("学到的得分场 s_θ(x, σ) ≈ ∇_x log p_σ(x)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("score_field.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  [已保存] score_field.png")


def plot_trajectories_detail(model, data):
    """��� 4：粒子 Langevin 动力学轨迹（与 Flow Matching ODE 轨迹对比：含随机性）"""
    tracks = langevin_particle_tracks(model, SIGMAS, n=80, K=50)
    traj_arr = np.array(tracks)  # (T, n, 2)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(data[:, 0], data[:, 1], s=3, alpha=0.15, c="steelblue", label="目标分布")

    cmap = plt.cm.plasma
    for i in range(traj_arr.shape[1]):
        colors = cmap(np.linspace(0, 1, traj_arr.shape[0]))
        for j in range(traj_arr.shape[0] - 1):
            ax.plot(traj_arr[j:j+2, i, 0], traj_arr[j:j+2, i, 1],
                    c=colors[j], alpha=0.3, linewidth=0.5)

    ax.scatter(traj_arr[0, :, 0], traj_arr[0, :, 1],
               s=15, c="lime", edgecolors="black", linewidth=0.3, zorder=5, label="起点 (纯噪声)")
    ax.scatter(traj_arr[-1, :, 0], traj_arr[-1, :, 1],
               s=15, c="red", edgecolors="black", linewidth=0.3, zorder=5, label="终点 (生成样本)")

    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_aspect("equal")
    ax.legend(fontsize=9, loc="upper right", markerscale=2)
    ax.set_title("粒子 Langevin 轨迹（退火采样，含随机扰动）", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("score_trajectories.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  [已保存] score_trajectories.png")


# ══════════════════════════════════════════════════════════════════════════════
# 6. 主程序
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  去噪得分匹配 (DSM / NCSN) 算法可视化演示")
    print("  数据集: Two Moons (2D)")
    print("  实现: 纯 NumPy (手动反向传播 + Adam)")
    print("=" * 60)
    print(f"\n  噪声级别 ({N_LEVELS} 个, 等比): ",
          " → ".join(f"{s:.3f}" for s in SIGMAS))

    print("\n[1/5] 生成数据集 ...")
    data = get_data(n=3000)
    print(f"  数据形状: {data.shape}")

    print("\n[2/5] 训练得分网络 ...")
    model = MLP(input_dim=3, hidden=128, output_dim=2, lr=3e-3)
    losses, snapshots = train(model, data, epochs=1500, batch_size=512)

    print("\n[3/5] 绘制训练过程 ...")
    plot_training_snapshots(data, snapshots, losses)

    print("\n[4/5] 绘制采样过程 & 得分场 ...")
    plot_sampling_process(model, data)
    plot_score_field(model, data)

    print("\n[5/5] 绘制粒子轨迹 ...")
    plot_trajectories_detail(model, data)

    print("\n" + "=" * 60)
    print("  演示完成！生成的图片：")
    print("    - score_training_process.png  (训练快照 + 损失曲线)")
    print("    - score_sampling_process.png  (退火采样过程)")
    print("    - score_field.png             (得分场可视化)")
    print("    - score_trajectories.png      (粒子轨迹)")
    print("=" * 60)
