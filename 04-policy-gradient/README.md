# 04 - Policy Gradient

策略梯度方法直接对策略 $\pi_\theta(a|s)$ 参数化并优化，与值函数方法（DQN 系列）的核心区别在于：**直接输出动作概率，而非 Q 值**。本节三个算法在 CartPole-v1 上递进式演进。

---

## 策略梯度定理

所有策略梯度方法的出发点是同一个目标：最大化期望累积回报：

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_t r_t\right]
$$

策略梯度定理给出梯度的解析形式：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[\nabla_\theta \log \pi_\theta(a|s) \cdot G_t\right]
$$

三个算法的演进本质上是对 $G_t$（回报估计）的逐步改进。

---

## 算法列表

| 文件 | 算法 | 回报估计 $G_t$ |
|------|------|----------------|
| `01_reinforce.py` | REINFORCE | 蒙特卡洛完整回报 |
| `02_actor_critic.py` | Actor-Critic | TD 误差（单步） |
| `03_trpo.py` | TRPO | GAE 优势函数 + KL 信赖域约束 |
| `04-ppo/04_ppo.py` | PPO-Clip | GAE 优势函数 |


---

## 1. REINFORCE

### 理论

REINFORCE 是最基础的策略梯度算法，使用**蒙特卡洛**方式估计回报：等一个完整回合跑完，再用真实的累积折扣回报 $G_t$ 作为梯度权重：

$$
G_t = \sum_{k=t}^{T} \gamma^{k-t} r_k
$$

$$
\nabla_\theta J(\theta) = \sum_t \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot G_t
$$

**缺点**：$G_t$ 是完整轨迹的蒙特卡洛估计，方差极大，训练不稳定。

### 代码

```python
# 网络：输出动作概率分布
class PolicyNet(nn.Module):
    def forward(self, x):
        return F.softmax(self.fc2(F.relu(self.fc1(x))), dim=1)

# 从后往前累积折扣回报，逐步反向传播
def update(self, transition_dict):
    G = 0
    for i in reversed(range(len(reward_list))):
        G = self.gamma * G + reward_list[i]          # 累积折扣回报
        log_prob = log π(a_i | s_i)
        loss = -log_prob * G                          # 梯度上升 → 损失下降
        loss.backward()                               # 累积梯度
    self.optimizer.step()
```

---

## 2. Actor-Critic

### 理论

Actor-Critic 引入 **价值网络(Critic)** 来替代蒙特卡洛回报，用 TD 误差作为优势估计，将方差降低：

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t) \quad \text{（TD 误差，作为优势估计）}
$$

- **Actor**（策略网络）：用 $\delta_t$ 加权，指导策略朝更好的动作更新
- **Critic**（价值网络）：用 TD 目标回归，学习准确的状态价值

$$
\mathcal{L}_{\text{actor}} = -\mathbb{E}\left[\log \pi_\theta(a|s) \cdot \delta_t\right]
$$
$$
\mathcal{L}_{\text{critic}} = \mathbb{E}\left[(r + \gamma V(s') - V(s))^2\right]
$$

**相对 REINFORCE 的改进**：不再等完整回合，每步都可更新，方差更低，但引入了 Critic 的偏差。

### 代码

```python
# 两个网络，两个优化器
self.actor  = PolicyNet(...)   # 输出动作概率
self.critic = ValueNet(...)    # 输出 V(s)，标量

def update(self, transition_dict):
    td_target = r + γ * V(s') * (1 - done)     # Critic 目标
    td_delta  = td_target - V(s)                # TD 误差 ≈ 优势

    actor_loss  = mean(-log π(a|s) * td_delta.detach())  # Actor 损失
    critic_loss = MSE(V(s), td_target.detach())           # Critic 损失
```

> `td_delta.detach()`：TD 误差仅作为 Actor 的加权系数，不对 Critic 图求梯度。

---

## 3. PPO（Proximal Policy Optimization）

### 理论

PPO ：通过截断（Clip）约束每次更新的幅度，防止策略崩塌。

Actor-Critic 每步只能用一次数据，样本效率低，PPO将同一批数据多次复用。

**重要性采样比**：衡量新旧策略的差距

$$
r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}
$$

**PPO-Clip 损失**：截断比值，限制更新步长

$$
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t,\ \text{clip}(r_t(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_t\right)\right]
$$

**GAE（广义优势估计）**：用 $\lambda$ 在偏差和方差之间权衡，比单步 TD 误差更稳定：

$$
\hat{A}_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}
$$

### 代码

```python
# GAE 计算优势（从后往前递推）
def compute_advantage(gamma, lmbda, td_delta):
    advantage = 0.0
    for delta in reversed(td_delta):
        advantage = gamma * lmbda * advantage + delta  # GAE 递推
    return advantage_list

def update(self, transition_dict):
    advantage    = compute_advantage(γ, λ, td_delta)
    old_log_prob = log π_old(a|s)   # 旧策略，.detach() 固定

    for _ in range(self.epochs):    # 同一批数据复用多次
        ratio = exp(log π_new - log π_old)              # 重要性采样比
        surr1 = ratio * advantage
        surr2 = clamp(ratio, 1-ε, 1+ε) * advantage     # 截断
        actor_loss = -mean(min(surr1, surr2))            # 取悲观估计
```

> `self.epochs = 10`：同一条轨迹数据被重复利用 10 次，显著提升样本效率。

---

## 4. TRPO（Trust Region Policy Optimization）

### 理论

PPO 用 Clip 软性限制更新幅度，TRPO 则从理论上给出了严格的约束：每次更新必须满足新旧策略之间的 KL 散度不超过阈值 $\delta$。

实现上，与 PPO 的主要区别为，策略网络的更新复杂很多。

**约束优化问题**：

$$
\max_\theta \quad \mathcal{L}(\theta) = \mathbb{E}\left[\frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)} \hat{A}\right]
$$

$$
\text{s.t.} \quad \mathbb{E}\left[D_{\text{KL}}\!\left(\pi_{\theta_{\text{old}}} \,\|\, \pi_\theta\right)\right] \leq \delta
$$

直接对这个约束问题求解代价极高，TRPO 做了两个近似：

1. **自然梯度方向**：对 KL 约束做二阶泰勒展开，问题转化为求解线性方程组：

$$
H x = g \quad \Longrightarrow \quad x = H^{-1}g
$$

其中 $H$ 是 KL 散度关于策略参数的 **Fisher 信息矩阵**（即 Hessian），$g$ 是代理目标的梯度。

2. **最大步长**：满足 KL 约束的最大系数为：

$$
\beta^* = \sqrt{\frac{2\delta}{x^\top H x}}
$$

参数更新方向为 $\Delta\theta = \beta^* \cdot x$。

**求解 $H^{-1}g$：共轭梯度法**

直接构造并求逆 Fisher 矩阵开销是 $O(n^2)$，不可行。共轭梯度法只需要计算 **矩阵-向量乘积** $Hp$，通过自动微分实现：

$$
Hp = \nabla_\theta \left[ (\nabla_\theta D_{\text{KL}})^\top p \right]
$$

迭代 10 步即可得到 $H^{-1}g$ 的近似解，无需显式构造矩阵。

**满足约束：回溯线搜索**

二阶近似不精确，直接用 $\beta^* x$ 未必真正满足 KL 约束。因此沿搜索方向做回溯：

$$
\theta_{\text{new}} = \theta_{\text{old}} + \alpha^i \cdot \beta^* x, \quad i = 0, 1, 2, \ldots
$$

找到第一个同时满足**目标提升** $\mathcal{L}(\theta_{\text{new}}) > \mathcal{L}(\theta_{\text{old}})$ 且 **KL 不超限** $D_{\text{KL}} \leq \delta$ 的步长。

### 代码

```python
def policy_learn(self, states, actions, old_action_dists, old_log_probs, advantage):
    # 1. 计算代理目标梯度 g
    surrogate_obj = compute_surrogate_obj(...)
    grads = torch.autograd.grad(surrogate_obj, self.actor.parameters())
    obj_grad = torch.cat([grad.view(-1) for grad in grads]).detach()

    # 2. 共轭梯度求 x = H^{-1}g（Hv 通过两次自动微分计算）
    descent_direction = self.conjugate_gradient(obj_grad, states, old_action_dists)

    # 3. 计算满足 KL 约束的最大步长系数
    Hd = self.hessian_matrix_vector_product(states, old_action_dists, descent_direction)
    max_coef = sqrt(2δ / (d^T H d + ε))

    # 4. 回溯线搜索，找到真正满足约束的参数
    new_para = self.line_search(..., descent_direction * max_coef)
    vector_to_parameters(new_para, self.actor.parameters())
```

> Critic 仍用 Adam 直接更新，只有 Actor 走信赖域流程。

**与 PPO 的对比**：PPO 用 Clip 隐式约束更新幅度，实现简单但无理论保证；TRPO 严格满足 KL 约束，理论更扎实，但每次更新需要共轭梯度迭代 + 线搜索，计算开销更高，工程上较少使用。

---

## 四者对比

环境均为 CartPole-v1

```
REINFORCE
 ├─ 回报：完整回合蒙特卡洛 G_t          ← 无偏，高方差
 ├─ 网络：PolicyNet（仅 Actor）
 └─ 更新：每回合一次，数据用完即丢

Actor-Critic（改进回报估计）
 ├─ 回报：单步 TD 误差 δ_t             ← 低方差，有偏
 ├─ 网络：PolicyNet + ValueNet
 └─ 更新：每步一次，数据用完即丢

TRPO（严格信赖域约束）
 ├─ 回报：GAE λ 加权优势              ← 偏差/方差可调
 ├─ 网络：PolicyNet + ValueNet
 └─ 更新：每回合一次，共轭梯度求自然梯度方向 + 线搜索保证 KL ≤ δ

PPO（改进更新机制）
 ├─ 回报：GAE λ 加权优势              ← 偏差/方差可调
 ├─ 网络：PolicyNet + ValueNet
 └─ 更新：每回合，同批数据复用 epochs 次 + Clip 约束步长
```