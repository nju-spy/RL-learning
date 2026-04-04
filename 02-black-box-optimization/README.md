# 02 - Black-Box Optimization

## 交叉熵方法（Cross-Entropy Method）

交叉熵方法（CEM）是一种**无梯度的黑盒优化算法**，不依赖环境的可微性，也不需要 Bellman 方程或策略梯度。它把策略参数视为一个待优化的向量，用"进化"的思路直接搜索让回报最大的参数。

---

## 算法原理

### 策略表示

本实现使用最简单的**线性策略**：状态向量 $s$ 与参数向量 $W$ 做内积，结果的符号决定动作：

$$
a = \mathbb{1}[\,W \cdot s > 0\,]
$$

$W$ 的维度与状态空间相同（CartPole-v1 为 4 维），因此整个策略只有 **4 个参数**。

### 迭代流程

CEM 将参数分布建模为**逐维独立的高斯分布** $\mathcal{N}(\mu, \sigma^2)$，每一代执行以下步骤：

$$
\underbrace{\text{采样种群}}_{\text{Step 1}} \rightarrow \underbrace{\text{评估回报}}_{\text{Step 2}} \rightarrow \underbrace{\text{选精英}}_{\text{Step 3}} \rightarrow \underbrace{\text{更新分布}}_{\text{Step 4}}
$$

1. **采样**：从当前 $(\mu, \sigma)$ 采样 $n=40$ 个参数向量
2. **评估**：每个参数向量跑一个完整 episode，记录累积奖励
3. **选精英**：取奖励最高的 $p=8$ 个向量（Top 20%）
4. **更新分布**：用精英集的均值和标准差更新 $(\mu, \sigma)$

$$
\mu \leftarrow \frac{1}{p}\sum_{i \in \text{elite}} W_i, \qquad
\sigma \leftarrow \text{std}(\{W_i\}_{i \in \text{elite}}) + \epsilon_{\text{decay}}
$$

### 衰减噪声

为防止过早收敛，标准差中加入随迭代步数衰减的噪声：

$$
\epsilon_{\text{decay}}(t) = \max\!\left(5 - \frac{t}{10},\ 0\right)
$$

前 50 代保留大量探索，之后噪声归零，分布完全由精英集决定。

---

## 代码结构

```
01_cross_entropy.py
├── evaluation(env, W)       # 用参数 W 跑一个 episode，返回累积奖励
├── init_params(mu, sigma, n) # 从高斯分布采样 n 个参数向量
├── get_decay_noise(step)    # 计算当前步的衰减噪声
└── 主循环                   # CEM 迭代 + 早停 + 测试
```

### 关键超参数

| 参数 | 值 | 含义 |
|------|----|------|
| `n` | 40 | 每代种群大小 |
| `p` | 8 | 精英集大小（Top 20%） |
| `n_iter` | 30 | 最大迭代次数 |
| 早停条件 | 平均奖励 > 480 | 接近满分（满分 500）即停止 |

### 核心代码片段

```python
# 线性策略：内积的正负决定 0/1 动作
action = int(np.dot(W, state) > 0)

# 精英选择：取奖励最高的 p 个
rankings = np.argsort(reward_sums)[-p:]
top_vectors = w[rankings, :]

# 用精英集更新高斯分布参数
mu[q]    = top_vectors[:, q].mean()
sigma[q] = top_vectors[:, q].std() + get_decay_noise(i)
```

---

## 为什么 CEM 在 CartPole 上效果好

CartPole 是一个**低维、近线性**的控制问题，这恰好契合了 CEM 的优势所在：

### 1. 问题本身足够简单

CartPole 的状态空间只有 4 维，最优策略接近线性可分——一个 4 维向量就能完美解决。DRL 方法（DQN、REINFORCE 等）用的神经网络有数千个参数，相当于用大炮打蚊子，反而引入了不必要的复杂度。

### 2. 无需样本效率

DRL 方法需要大量样本来估计梯度或 Q 值，在 CartPole 上往往需要数万步交互才能收敛。CEM 每代只用 40 个 episode（每个最多 500 步），30 代内即可求解，**总交互量极少**。

### 3. 没有梯度估计的噪声

策略梯度方法（REINFORCE）的梯度估计方差极高，需要大量样本平均才能得到可靠信号。CEM 完全跳过梯度计算，直接对回报排序选精英，**信号更干净**。

### 4. 不存在过估计或训练不稳定问题

DQN 面临经验回放、目标网络更新、Q 值过估计等稳定性挑战。CEM 的更新规则是简单的统计量计算，**天然稳定**，不会出现训练崩溃。

### 什么时候 CEM 会失效

| 场景 | 原因 |
|------|------|
| 高维动作空间（如 Walker2d 6 维连续动作） | 参数空间爆炸，采样效率急剧下降 |
| 非线性复杂策略（Atari 图像输入） | 线性策略根本无法表达，需要深度网络 |
| 需要长期规划的稀疏奖励任务 | 单 episode 评估的方差太大，精英集不可靠 |

---

## 运行

```bash
cd 02-black-box-optimization
python 01_cross_entropy.py
# 训练时 render_mode=None（不渲染）
# 训练完成后自动切换 render_mode="human" 可视化测试
```
