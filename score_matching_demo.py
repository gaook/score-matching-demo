"""
Score Matching 学习演示程序
===========================

本程序演示如何使用去噪得分匹配（Denoising Score Matching, DSM）
从一个 2D 花环形混合高斯分布中学习得分函数和能量场。

数学原理
--------
能量函数:  E(x) = -log p(x)
得分函数:  s(x) = ∇_x log p(x) = -∇_x E(x)

去噪得分匹配训练目标:
    L = E_{x~p(x), x̃~N(x,σ²I)} [ ||s_θ(x̃) - (x - x̃)/σ²||² ]

本程序使用能量网络 E_θ(x) → 标量，得分通过自动微分获得:
    s_θ(x) = -∇_x E_θ(x)

这样能量场和得分场天然一致，可视化更直观。

为什么不直接学 score?
---------------------
如果直接用网络输出 s_θ(x) ∈ R²，我们只能得到一个向量场，
无法保证它是某个标量场（能量/概率）的梯度。
通过让网络输出标量能量 E_θ(x)，再用 autograd 求梯度得到 s_θ = -∇E_θ，
可以保证:
  1. 得分场一定是某个势函数的梯度（即"无旋"的保守场）
  2. 能量和得分天然一致，可以同时可视化
  3. 物理意义清晰：能量低的地方 = 概率密度高的地方

可视化面板
----------
① 目标分布密度        ② 学习到的能量场 E_θ(x)
③ 目标得分场          ④ 学习到的得分场 s_θ(x)
⑤ 朗之万动力学采样    ⑥ 训练损失曲线

训练结束后点击画布触发交互式朗之万采样动画。
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import gridspec
import platform

# ============================================================
# 中文字体配置
# ============================================================
# matplotlib 默认不支持中文，需要根据操作系统选择合适的中文字体
_sys = platform.system()
if _sys == "Darwin":
    matplotlib.rcParams["font.family"] = ["Arial Unicode MS", "Heiti TC"]
elif _sys == "Windows":
    matplotlib.rcParams["font.family"] = ["Microsoft YaHei", "SimHei"]
else:
    matplotlib.rcParams["font.family"] = ["WenQuanYi Micro Hei", "Noto Sans CJK SC"]
matplotlib.rcParams["axes.unicode_minus"] = False  # 解决负号显示为方块的问题

# ============================================================
# 超参数
# ============================================================
SEED = 42
N_COMPONENTS = 8        # 环上高斯分量数（围成一圈的"花瓣"数量）
RING_RADIUS = 3.0       # 环半径（花瓣中心距原点的距离）
COMP_STD = 0.40         # 每个高斯分量的标准差（花瓣的"胖瘦"）
CENTER_WEIGHT = 0.15    # 中心分量的混合权重（花心占总概率的比例）
N_SAMPLES = 12000       # 从目标分布采样的训练样本总数
NOISE_STD = 0.15        # DSM 中添加的噪声标准差 σ（太大模糊细节，太小学习慢）
HIDDEN = 256            # 网络隐藏层维度
EPOCHS = 300            # 训练轮数
BATCH = 512             # 每批样本数
LR = 2e-3               # Adam 优化器初始学习率
LANG_STEPS = 400        # 朗之万采样的迭代步数
LANG_LR = 0.02          # 朗之万采样的步长 ε
GRID_R = 5.5            # 可视化网格的半径范围 [-GRID_R, GRID_R]
GRID_N = 80             # 可视化网格每个维度的分辨率
VIS_EVERY = 15          # 每隔多少轮更新一次可视化
DEVICE = "cpu"

# --- DSM 不可约损失的理论下界 ---
# 对于标准差 σ_d 的高斯分量在噪声 σ 下，不可约损失(每维) = σ_d²/((σ_d²+σ²)·σ²)
# 这是因为不同的干净样本 x 加噪后可能重叠到同一个 x̃，模型只能预测条件均值，
# 无法消除这种"目标方差"。下界不是 0，而是由 σ_d 和 σ 决定的常数。
_ring_irr = COMP_STD**2 / ((COMP_STD**2 + NOISE_STD**2) * NOISE_STD**2)
_center_std = 0.55
_center_irr = _center_std**2 / ((_center_std**2 + NOISE_STD**2) * NOISE_STD**2)
DSM_FLOOR = 2 * ((1 - CENTER_WEIGHT) * _ring_irr + CENTER_WEIGHT * _center_irr)


# ============================================================
# 目标分布: 花环形混合高斯
# ============================================================
# 我们人工设计一个复杂但可解析的分布作为学习目标。
# 选择混合高斯是因为:
#   - 可以精确计算 log p(x) 和得分 ∇log p(x)
#   - 多模态结构对 score matching 有足够挑战性
#   - 花环形状美观，便于可视化观察学习效果
# ============================================================

def _logsumexp(a):
    """
    数值稳定的 logsumexp: log(Σ exp(a_i))

    直接计算 log(Σ exp(a_i)) 会因为 exp 溢出而失败。
    技巧: log(Σ exp(a_i)) = m + log(Σ exp(a_i - m))，其中 m = max(a_i)。
    减去最大值后 exp 不会溢出，且数学上等价。
    """
    m = np.max(a, axis=1, keepdims=True)
    return (np.log(np.sum(np.exp(a - m), axis=1)) + m.squeeze())


class FlowerDistribution:
    """
    2D 花环混合高斯分布。

    形状: 8 个高斯分量均匀排列在半径为 3 的圆环上（花瓣），
          加上 1 个在原点的高斯分量（花心），共 9 个分量。

    混合分布的概率密度:
        p(x) = Σ_k  w_k · N(x | μ_k, σ_k² I)

    其中 w_k 是第 k 个分量的权重（所有权重加起来 = 1），
    μ_k 是第 k 个分量的中心，σ_k 是标准差。
    """

    def __init__(self):
        # 在圆环上均匀放置 N_COMPONENTS 个高斯中心
        # 角度: [0, 2π/8, 2·2π/8, ..., 7·2π/8]
        angles = np.linspace(0, 2 * np.pi, N_COMPONENTS, endpoint=False)
        ring = np.column_stack([RING_RADIUS * np.cos(angles),
                                RING_RADIUS * np.sin(angles)])
        # 加上原点处的中心分量，共 9 个中心
        self.centers = np.vstack([ring, [[0.0, 0.0]]])   # shape: (9, 2)
        # 各分量的标准差。中心分量稍宽 (0.55)，让花心看起来更"蓬松"
        self.stds = np.append(np.full(N_COMPONENTS, COMP_STD), 0.55)
        # 混合权重: 环上每个分量平分 85% 的权重，中心独占 15%
        w = np.append(np.full(N_COMPONENTS, (1 - CENTER_WEIGHT) / N_COMPONENTS),
                      CENTER_WEIGHT)
        self.weights = w / w.sum()  # 归一化确保和为 1

    def sample(self, n):
        """
        从混合分布采样 n 个点。

        步骤:
        1. 按权重随机选择每个样本属于哪个分量
        2. 从对应分量的高斯分布中采样
        """
        # 先掷"加权骰子"，决定每个样本由哪个分量生成
        idx = np.random.choice(len(self.weights), n, p=self.weights)
        pts = np.empty((n, 2))
        for k in range(len(self.weights)):
            m = idx == k   # 属于第 k 个分量的样本掩码
            # 从 N(μ_k, σ_k² I) 采样: 先采标准正态，再缩放平移
            pts[m] = np.random.randn(m.sum(), 2) * self.stds[k] + self.centers[k]
        return pts

    def log_prob(self, x):
        """
        计算 log p(x)，即对数概率密度。

        混合高斯的概率:
            p(x) = Σ_k  w_k · N(x | μ_k, σ_k²)

        取对数时需要用到 logsumexp 技巧保证数值稳定:
            log p(x) = logsumexp_k [ log w_k + log N(x | μ_k, σ_k²) ]

        其中单个高斯的对数密度:
            log N(x | μ, σ²) = -||x-μ||² / (2σ²) - log(2πσ²)
        """
        lps = []
        for k in range(len(self.weights)):
            d = x - self.centers[k]                          # 离中心的偏移
            lp = -0.5 * np.sum(d ** 2, 1) / self.stds[k] ** 2  # 指数项
            lp -= np.log(2 * np.pi * self.stds[k] ** 2)     # 归一化常数
            lp += np.log(self.weights[k])                    # 混合权重
            lps.append(lp)
        # 用 logsumexp 合并所有分量的贡献
        return _logsumexp(np.column_stack(lps))

    def score(self, x):
        """
        计算真实得分函数 ∇_x log p(x)。

        这里用有限差分近似: 对每个维度 d，
            ∂/∂x_d log p(x) ≈ [log p(x + εe_d) - log p(x - εe_d)] / (2ε)

        这比解析推导更简单，精度足够（ε=1e-4 时误差约 O(ε²) = 1e-8）。
        对于混合高斯也可以解析求导，但有限差分更通用，适合教学演示。
        """
        eps = 1e-4
        g = np.zeros_like(x)
        for d in range(2):
            xp, xm = x.copy(), x.copy()
            xp[:, d] += eps   # 正方向微扰
            xm[:, d] -= eps   # 负方向微扰
            g[:, d] = (self.log_prob(xp) - self.log_prob(xm)) / (2 * eps)
        return g


# ============================================================
# 能量网络: E_θ(x) → 标量, 得分 s_θ = -∇E_θ
# ============================================================
# 核心思想:
#   - 网络直接输出标量能量 E_θ(x)
#   - 得分 s_θ(x) = -∇_x E_θ(x) 通过 PyTorch autograd 自动计算
#   - 训练目标: 让 s_θ 逼近真实得分 ∇log p(x)
#   - 训练好后: E_θ(x) ≈ -log p(x) + C（差一个常数）
# ============================================================

class EnergyNet(nn.Module):
    """
    能量网络:  x ∈ R²  →  E(x) ∈ R  (标量)

    架构: 4 层全连接 MLP
        x(2) → Linear(256) → SiLU → Linear(256) → SiLU
             → Linear(256) → SiLU → Linear(1)

    使用 SiLU (= x·sigmoid(x), 又叫 Swish) 激活函数，
    比 ReLU 更平滑，有利于 autograd 计算二阶梯度。
    """

    def __init__(self, h=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, h), nn.SiLU(),   # 输入层: 2D → 256
            nn.Linear(h, h), nn.SiLU(),   # 隐藏层 1
            nn.Linear(h, h), nn.SiLU(),   # 隐藏层 2
            nn.Linear(h, 1),              # 输出层: → 1 (标量能量)
        )

    def energy(self, x):
        """前向传播，输出标量能量 E(x)"""
        return self.net(x).squeeze(-1)    # 去掉最后一维, shape: (N,)

    def score(self, x):
        """
        计算得分: s(x) = -∇_x E(x)

        关键步骤:
        1. x.detach().requires_grad_(True) — 断开 x 与之前计算图的连接，
           但开启对 x 的梯度追踪（我们要对 x 求导，不是对参数求导）
        2. torch.autograd.grad(e.sum(), x) — 计算 ∂(ΣE)/∂x
           对 batch 中每个样本的能量求和后求梯度，等价于分别求 ∂E_i/∂x_i
        3. create_graph=True — 保留梯度的计算图，这样训练时 loss.backward()
           可以继续反向传播，更新网络参数
        """
        x = x.detach().requires_grad_(True)
        e = self.energy(x)
        grad = torch.autograd.grad(e.sum(), x, create_graph=True)[0]
        return -grad   # 得分 = 能量梯度的负值


# ============================================================
# 朗之万动力学采样 (Langevin Dynamics MCMC)
# ============================================================
# 朗之万动力学是一种只需要得分函数就能采样的 MCMC 方法。
# 不需要知道归一化常数 Z（这通常是难以计算的），
# 只需要得分 ∇log p(x) 就够了——这正是我们学到的东西。
#
# 迭代公式:
#     x_{t+1} = x_t + (ε/2) · s_θ(x_t) + √ε · z_t
#
#     - 第一项 (ε/2)·s_θ: 沿得分方向移动，即向高概率区域"爬坡"
#     - 第二项 √ε·z:      随机噪声，防止陷入局部极值，保证遍历性
#
# 当 ε → 0 且步数 → ∞ 时，x 的分布收敛到 p(x)。
# ============================================================

def langevin_sample(model, n=600, steps=LANG_STEPS, lr=LANG_LR):
    """
    使用学到的得分函数进行朗之万动力学采样。

    参数:
        model: 训练好的 EnergyNet
        n:     采样粒子数
        steps: 迭代步数
        lr:    步长 ε

    返回:
        最终样本位置, 中间轨迹快照列表
    """
    # 从宽高斯 N(0, 9I) 初始化粒子（覆盖整个可视化区域）
    x = torch.randn(n, 2) * 3.0
    traj = [x.detach().numpy().copy()]

    for t in range(steps):
        # 1. 计算当前位置的得分（不需要追踪梯度，因为不训练）
        s = model.score(x.detach()).detach()
        # 2. 朗之万更新: 确定性爬坡 + 随机扰动
        #    ε/2 · s 是爬坡项（向高概率方向移动）
        #    √ε · 0.1 · z 是噪声项（0.1 是额外缩放，减小噪声让轨迹更稳定）
        x = x + lr / 2 * s + np.sqrt(lr) * 0.1 * torch.randn_like(x)
        # 每隔一段保存快照，用于可视化轨迹
        if t % (steps // 8) == 0:
            traj.append(x.detach().numpy().copy())

    traj.append(x.detach().numpy().copy())
    return x.detach().numpy(), traj


# ============================================================
# 可视化
# ============================================================
# 使用 matplotlib 的 gridspec 布局 2×3 = 6 个面板，
# 实时更新展示训练过程中各个量的变化。
# ============================================================

class Visualizer:
    def __init__(self, dist):
        self.dist = dist

        # 创建 2 行 3 列的子图布局
        self.fig = plt.figure(figsize=(18, 11))
        self.fig.suptitle("Score Matching 学习演示 — 去噪得分匹配 (DSM)",
                          fontsize=15, fontweight="bold")
        gs = gridspec.GridSpec(2, 3, figure=self.fig, hspace=0.32, wspace=0.28)
        self.ax = [self.fig.add_subplot(gs[i, j])
                   for i in range(2) for j in range(3)]

        # --- 预计算: 密度网格 (用于等高线图) ---
        # 在 [-5.5, 5.5]² 区域创建 80×80 的网格
        lin = np.linspace(-GRID_R, GRID_R, GRID_N)
        self.gx, self.gy = np.meshgrid(lin, lin)
        gp = np.column_stack([self.gx.ravel(), self.gy.ravel()])  # (6400, 2)
        # 计算每个网格点的真实概率密度（只算一次，后续复用）
        self.density = np.exp(dist.log_prob(gp)).reshape(GRID_N, GRID_N)

        # --- 预计算: 箭头网格 (用于向量场/quiver 图) ---
        # 用更稀疏的 20×20 网格画箭头，否则太密看不清
        al = np.linspace(-GRID_R, GRID_R, 20)
        self.ax_, self.ay_ = np.meshgrid(al, al)
        ap = np.column_stack([self.ax_.ravel(), self.ay_.ravel()])  # (400, 2)
        # 计算每个箭头位置的真实得分（只算一次）
        self.true_score = dist.score(ap)

        # 预转换为 tensor，避免每次 update 重复转换
        self.gp_tensor = torch.tensor(gp, dtype=torch.float32)
        self.ap_tensor = torch.tensor(ap, dtype=torch.float32)

        self.losses = []          # 记录每轮的损失值
        self.last_samples = None  # 缓存最近一次朗之万采样结果

        # 开启交互模式: plt.ion() 使图表非阻塞更新
        plt.ion()
        self.fig.show()

    def update(self, model, epoch, loss):
        """每次调用时重绘全部 6 个面板"""
        self.losses.append(loss)
        for a in self.ax:
            a.clear()  # 清空旧图

        # ────────────────────────────────────────────
        # ① 目标分布密度 p(x) — 用等高线填充图展示
        # 这个面板始终不变，作为参考基准
        # ────────────────────────────────────────────
        a = self.ax[0]
        a.contourf(self.gx, self.gy, self.density, levels=30, cmap="YlOrRd")
        a.set_title("① 目标分布密度 p(x)", fontsize=11)
        self._fmt(a)

        # ────────────────────────────────────────────
        # ② 能量场 E_θ(x) — 网络直接输出的标量场
        # 低能量区域（蓝色）对应高概率区域
        # 随着训练进行，应该看到蓝色区域逐渐与 ① 的红色区域重合
        # ────────────────────────────────────────────
        a = self.ax[1]
        with torch.no_grad():  # 只需前向传播，不需要梯度
            E = model.energy(self.gp_tensor).numpy().reshape(GRID_N, GRID_N)
        # 裁剪极端值，避免 colormap 被极端值压缩
        E = np.clip(E, np.percentile(E, 1), np.percentile(E, 99))
        a.contourf(self.gx, self.gy, E, levels=30, cmap="coolwarm_r")
        a.set_title(f"② 能量场 E_θ(x)  [轮次 {epoch}]", fontsize=11)
        self._fmt(a)

        # ────────────────────────────────────────────
        # ③ 目标得分场 ∇log p(x) — 真实的得分向量场
        # 每个箭头指向概率增大最快的方向
        # 箭头颜色表示得分大小（亮 = 梯度陡峭）
        # ────────────────────────────────────────────
        a = self.ax[2]
        U = self.true_score[:, 0].reshape(self.ax_.shape)  # x 方向分量
        V = self.true_score[:, 1].reshape(self.ay_.shape)  # y 方向分量
        mag = np.sqrt(U ** 2 + V ** 2)                     # 向量大小
        a.quiver(self.ax_, self.ay_, U, V, mag, cmap="viridis",
                 scale=80, alpha=0.8, width=0.004)
        a.set_title("③ 目标得分场 ∇log p(x)", fontsize=11)
        self._fmt(a)

        # ────────────────────────────────────────────
        # ④ 学到的得分场 s_θ(x) = -∇E_θ(x)
        # 随着训练进行，这个向量场应该越来越接近 ③
        # ────────────────────────────────────────────
        a = self.ax[3]
        pts = self.ap_tensor.detach().requires_grad_(True)
        s = model.score(pts).detach().numpy()
        Ul = s[:, 0].reshape(self.ax_.shape)
        Vl = s[:, 1].reshape(self.ay_.shape)
        mag_l = np.sqrt(Ul ** 2 + Vl ** 2)
        a.quiver(self.ax_, self.ay_, Ul, Vl, mag_l, cmap="viridis",
                 scale=80, alpha=0.8, width=0.004)
        a.set_title(f"④ 学到的得分场 s_θ(x)  [轮次 {epoch}]", fontsize=11)
        self._fmt(a)

        # ────────────────────────────────────────────
        # ⑤ 朗之万动力学采样 — 用学到的得分从噪声生成样本
        # 如果得分学得好，采样结果应该重现目标分布的形状
        # 比较耗时，所以不是每轮都更新
        # ────────────────────────────────────────────
        a = self.ax[4]
        if epoch >= 30 and epoch % (VIS_EVERY * 2) == 0 or epoch == EPOCHS:
            samples, _ = langevin_sample(model, n=800)
            self.last_samples = samples
        if self.last_samples is not None:
            # 蓝点 = 朗之万采样点, 红线 = 真实密度等高线（参考）
            a.scatter(self.last_samples[:, 0], self.last_samples[:, 1],
                      s=2, alpha=0.5, c="steelblue")
            a.contour(self.gx, self.gy, self.density, levels=5,
                      colors="red", alpha=0.3, linewidths=0.5)
        else:
            a.text(0, 0, f"每 {VIS_EVERY * 2} 轮更新\n（需计算朗之万链）",
                   ha="center", va="center", fontsize=10, color="gray")
        a.set_title("⑤ 朗之万动力学采样", fontsize=11)
        self._fmt(a)

        # ────────────────────────────────────────────
        # ⑥ 损失曲线 — 应该整体下降
        # DSM loss 的理论最小值不是 0，而是与噪声水平相关的常数
        # 红色虚线标注理论下界，蓝线逼近红线说明模型已收敛
        # ────────────────────────────────────────────
        a = self.ax[5]
        a.plot(self.losses, color="steelblue", linewidth=1.5, label="训练损失")
        a.axhline(y=DSM_FLOOR, color="red", linestyle="--", linewidth=1,
                  alpha=0.7, label=f"理论下界 ≈ {DSM_FLOOR:.1f}")
        a.legend(fontsize=9, loc="upper right")
        a.set_title("⑥ 训练损失 (DSM Loss)", fontsize=11)
        a.set_xlabel("轮次")
        a.set_ylabel("损失")
        a.grid(True, alpha=0.3)
        if len(self.losses) > 1:
            a.set_xlim(0, len(self.losses) - 1)

        # 刷新画布
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.01)

    def _fmt(self, a):
        """统一设置坐标轴范围和等比例"""
        a.set_xlim(-GRID_R, GRID_R)
        a.set_ylim(-GRID_R, GRID_R)
        a.set_aspect("equal")


# ============================================================
# 训练
# ============================================================
# 训练流程:
#   1. 从目标分布采样训练数据
#   2. 每个 batch:
#      a. 给数据加高斯噪声:  x̃ = x + σε,  ε ~ N(0,I)
#      b. 计算条件得分（加噪方向的反方向）:
#         ∇_{x̃} log p(x̃|x) = (x - x̃) / σ² = -ε / σ
#         直觉: 最可能的去噪方向就是"噪声来的反方向"
#      c. 让网络的得分 s_θ(x̃) 逼近这个条件得分
#      d. 损失 = ||s_θ(x̃) - (-ε/σ²)||²
#   3. 重复直到收敛
#
# 为什么这样做就能学到 ∇log p(x)?
#   Vincent (2011) 证明: 当 σ→0 时，DSM 目标的最优解
#   就是真实得分 ∇log p(x)。实际使用有限的 σ 是一个近似，
#   但只要 σ 远小于数据的特征尺度，效果就很好。
# ============================================================

def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 58)
    print("  Score Matching 学习演示")
    print("=" * 58)
    print(f"  目标分布: {N_COMPONENTS} 分量环形 + 中心高斯混合")
    print(f"  算法: 去噪得分匹配 (DSM), σ = {NOISE_STD}")
    print(f"  能量网络: 4 层 MLP, 隐藏维度 = {HIDDEN}")
    print(f"  训练: {EPOCHS} 轮, 批大小 = {BATCH}, lr = {LR}")
    print(f"  DSM 损失理论下界: ≈ {DSM_FLOOR:.1f} (非零！)")
    print("=" * 58)

    # --- 准备数据 ---
    dist = FlowerDistribution()
    # 一次性从目标分布采样所有训练数据（"离线"模式）
    data = torch.tensor(dist.sample(N_SAMPLES), dtype=torch.float32)

    # --- 初始化模型和优化器 ---
    model = EnergyNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    # 余弦退火: 学习率从 LR 平滑降到 ~0，帮助后期精细收敛
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    vis = Visualizer(dist)

    print("\n开始训练...\n")

    for ep in range(1, EPOCHS + 1):
        # 每轮随机打乱数据顺序
        perm = torch.randperm(N_SAMPLES)
        ep_loss, nb = 0.0, 0

        for i in range(0, N_SAMPLES, BATCH):
            batch = data[perm[i:i + BATCH]]    # 取一个 mini-batch

            # ---- 去噪得分匹配 (DSM) 核心步骤 ----

            # 步骤 1: 给干净数据加噪声
            #   x̃ = x + σ·ε,  ε ~ N(0, I)
            noise = torch.randn_like(batch) * NOISE_STD
            x_noisy = batch + noise

            # 步骤 2: 计算"目标得分"（监督信号）
            #   条件分布 p(x̃|x) = N(x̃ | x, σ²I) 的得分:
            #   ∇_{x̃} log p(x̃|x) = (x - x̃) / σ² = -ε / σ²
            #   直觉理解: 从加噪点看，得分指向原始干净数据的方向
            target_score = -noise / (NOISE_STD ** 2)

            # 步骤 3: 网络预测得分
            #   s_θ(x̃) = -∇_{x̃} E_θ(x̃)，通过 autograd 计算
            pred_score = model.score(x_noisy)

            # 步骤 4: DSM 损失
            #   L = E[ ||s_θ(x̃) - target||² ]
            #   对每个样本计算 2D 向量差的平方和，再取 batch 均值
            loss = ((pred_score - target_score) ** 2).sum(1).mean()

            # 步骤 5: 反向传播 + 参数更新
            #   梯度链: loss → pred_score → autograd.grad → energy → 网络参数
            #   注意这里 autograd 嵌套了两层:
            #     - 内层: 对 x 求梯度得到 score（create_graph=True 保留计算图）
            #     - 外层: 对网络参数求梯度更新权重
            opt.zero_grad()
            loss.backward()
            opt.step()

            ep_loss += loss.item()
            nb += 1

        sched.step()  # 更新学习率
        avg = ep_loss / nb

        # 定期打印进度并更新可视化
        if ep % VIS_EVERY == 0 or ep == 1:
            lr_now = sched.get_last_lr()[0]
            print(f"  轮次 {ep:4d}/{EPOCHS}  损失={avg:.4f}  lr={lr_now:.5f}")
            vis.update(model, ep, avg)
        else:
            vis.losses.append(avg)

    print("\n训练完成！点击画布触发朗之万采样动画，关闭窗口退出。")
    vis.update(model, EPOCHS, vis.losses[-1])

    # ---- 交互模式: 点击触发朗之万采样动画 ----
    # 训练结束后，用户可以点击画布上的任意位置，
    # 程序会从该位置附近释放 300 个粒子，
    # 实时动画展示这些粒子沿着学到的得分场"流动"，
    # 最终汇聚到目标分布的高密度区域。

    def on_click(event):
        if event.inaxes is None:
            return
        cx, cy = event.xdata, event.ydata
        print(f"  点击 ({cx:.1f}, {cy:.1f})，启动朗之万采样...")
        n_pts = 300
        # 在点击位置附近初始化粒子（小范围高斯云）
        x = torch.randn(n_pts, 2) * 0.5
        x[:, 0] += cx
        x[:, 1] += cy
        ax5 = vis.ax[4]
        for t in range(300):
            # 朗之万一步: 爬坡 + 噪声
            s = model.score(x.detach()).detach()
            x = x + LANG_LR / 2 * s + np.sqrt(LANG_LR) * 0.1 * torch.randn_like(x)
            # 每 30 步刷新一帧动画
            if t % 30 == 0:
                ax5.clear()
                p = x.detach().numpy()
                ax5.scatter(p[:, 0], p[:, 1], s=3, alpha=0.6, c="steelblue")
                ax5.contour(vis.gx, vis.gy, vis.density, levels=5,
                            colors="red", alpha=0.3, linewidths=0.5)
                ax5.set_title(f"⑤ 朗之万采样 (步 {t})", fontsize=11)
                vis._fmt(ax5)
                vis.fig.canvas.draw_idle()
                vis.fig.canvas.flush_events()
                plt.pause(0.03)
        print("  采样完成！")

    vis.fig.canvas.mpl_connect("button_press_event", on_click)
    plt.ioff()   # 关闭交互模式，让 plt.show() 阻塞
    plt.show()   # 保持窗口打开直到用户关闭


if __name__ == "__main__":
    train()
