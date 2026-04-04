# 06 - Offline RL

## BCQ（Batch-Constrained Q-learning）

BCQ 是离线强化学习（Offline RL）的代表性算法。与在线 RL 不同，离线 RL **不允许与环境交互**，只能从一个固定的历史数据集中学习策略。

---

## 离线 RL 的核心挑战：分布外动作

在线算法（DDPG、TD3、SAC）训练时可以不断采集新数据来修正错误估计。离线算法只有固定数据集，一旦策略选出数据集中**从未出现过的动作**（Out-of-Distribution，OOD），Critic 对这些动作的 Q 值估计会**严重失真**，通常是虚高的——因为没有真实回报来纠正它。这导致策略不断追逐"幻象高分动作"，最终崩溃。

BCQ 的解法：**将策略约束在行为数据集的支撑集内**，只从数据集中"像"的动作里选择，彻底避免 OOD 问题。

---

## 算法原理

BCQ 用三个网络协作实现这一约束：

```
VAE（行为克隆）──生成候选动作──► Actor（扰动优化）──► 选 Q 值最大的动作
                                                          ▲
                                              Critic（双 Q 网络评估）
```

### Step 1：VAE 学习行为分布

变分自编码器（VAE）从数据集中学习行为策略 $\beta(a|s)$ 的生成模型，使其能够在推理时根据状态 $s$ **采样出数据集中出现过的动作**。

**训练目标**（标准 ELBO）：

$$
\mathcal{L}_{\text{VAE}} = \underbrace{\|a - \hat{a}\|^2}_{\text{重构损失}} + 0.5 \cdot \underbrace{D_{\text{KL}}\!\left(\mathcal{N}(\mu, \sigma^2) \,\|\, \mathcal{N}(0,1)\right)}_{\text{KL 散度}}
$$

```python
recon, mean, std = self.vae(state, action)
recon_loss = F.mse_loss(recon, action)
KL_loss    = -0.5 * (1 + log(σ²) - μ² - σ²).mean()
vae_loss   = recon_loss + 0.5 * KL_loss
```

### Step 2：Actor 在候选动作上施加小扰动

Actor 不从零生成动作，而是接收 VAE 生成的候选动作 $a_{\text{VAE}}$，输出一个受 $\Phi$ 限制的扰动量：

$$
a = \text{clip}\!\left(a_{\text{VAE}} + \underbrace{\Phi \cdot a_{\max} \cdot \tanh(\cdot)}_{\text{Actor 扰动，}\in[-\Phi a_{\max},\,\Phi a_{\max}]},\ -a_{\max},\ a_{\max}\right)
$$

$\Phi = 0.05$ 是扰动幅度，保证最终动作仍在数据集支撑集附近。

```python
class Actor(nn.Module):
    def forward(self, state, action):  # action 是 VAE 生成的候选动作
        a = self.phi * self.max_action * torch.tanh(self.l3(...))  # 扰动量
        return (a + action).clamp(-self.max_action, self.max_action)
```

### Step 3：推理时选 Q 值最大的动作（100 选 1）

推理时对同一状态采样 100 个候选动作，全部经 Actor 扰动后，用 Critic 评估 Q 值，取最大者：

```python
def select_action(self, state):
    state  = state.repeat(100, 1)          # 复制 100 份
    action = self.actor(state, self.vae.decode(state))  # 100 个扰动动作
    q1     = self.critic.q1(state, action)
    ind    = q1.argmax(0)                  # 选 Q 值最大的
    return action[ind]
```

### Step 4：Critic 用加权双 Q 目标更新

TD 目标计算时同样对 $s'$ 采样 10 个候选动作，取最优 Q 值。与 TD3 不同，BCQ 的双 Q 目标不是直接取 min，而是**最小-最大加权**：

$$
Q^* = \lambda \min(Q_1, Q_2) + (1-\lambda) \max(Q_1, Q_2), \quad \lambda = 0.75
$$

对 10 个候选动作取最大 $Q^*$ 作为 TD 目标：

$$
y = r + \gamma \cdot \max_{a' \sim \text{VAE}(s')} Q^*(s', a')
$$

```python
target_Q = lmbda * min(Q1, Q2) + (1 - lmbda) * max(Q1, Q2)  # 加权双 Q
target_Q = target_Q.reshape(batch_size, 10).max(1)[0]        # 10 个动作取最优
target_Q = reward + not_done * discount * target_Q
```

---

## 网络结构总览

| 网络 | 输入 | 输出 | 作用 |
|------|------|------|------|
| `VAE` (编码器) | $(s, a)$ | $(\mu, \sigma)$ | 学习行为策略分布 |
| `VAE` (解码器) | $(s, z)$ | $\hat{a}$ | 从数据集分布采样动作 |
| `Actor` | $(s, a_{\text{VAE}})$ | $a_{\text{final}}$ | 在候选动作上施加小扰动 |
| `Critic` | $(s, a)$ | $(Q_1, Q_2)$ | 双 Q 估计动作价值 |

---

## 关键超参数

| 参数 | 值 | 含义 |
|------|----|------|
| `phi` (Φ) | 0.05 | Actor 扰动幅度上限（占 max_action 的比例） |
| `lmbda` (λ) | 0.75 | 双 Q 加权系数，偏向保守的 min |
| `discount` (γ) | 0.99 | 折扣因子 |
| `tau` (τ) | 0.005 | 目标网络软更新步长 |
| `latent_dim` | `action_dim × 2` | VAE 潜在空间维度 |
| 推理候选数 | 100 | select_action 时采样的动作数量 |
| Critic 候选数 | 10 | 计算 TD 目标时每个 s' 的候选动作数 |

---

## BCQ 与在线算法的对比

| | 在线算法（TD3/SAC） | BCQ（离线） |
|--|-------------------|------------|
| 数据来源 | 实时与环境交互 | 固定历史数据集 |
| OOD 动作 | 可探索，有反馈纠正 | 严格约束在数据集支撑集内 |
| Actor 输出 | 直接生成动作 | 在 VAE 候选动作上微调 |
| 双 Q 目标 | 取 min（TD3） | λ·min + (1-λ)·max 加权 |
| 适用场景 | 可交互环境 | 医疗/自动驾驶等高风险场景 |
