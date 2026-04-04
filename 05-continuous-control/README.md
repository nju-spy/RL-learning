# 05 - Continuous Control

连续动作空间的深度强化学习方法。与离散动作（DQN 系列）不同，连续控制的动作是实数向量，无法直接用 argmax 选择，需要专门设计的算法。

三个算法均在 **Pendulum-v1** 上训练（奖励归一化：`(r + 8.0) / 8.0`）。

---

## 算法列表

| 文件 | 算法 | Actor 类型 | Critic 数量 | 相对上一版本的改进 |
|------|------|-----------|------------|-------------------|
| `01_ddpg.py` | DDPG | 确定性策略 | 1 个 Q 网络 | 基线 |
| `02_td3.py` | TD3 | 确定性策略 | 2 个 Q 网络 | 双 Critic + 延迟更新 + 目标平滑 |
| `03_sac.py` | SAC | 随机策略（高斯） | 2 个 Q 网络 | 最大熵框架 + 自动调节 α |

---

## DDPG

### 理论

DDPG（Deep Deterministic Policy Gradient）将 DQN 的思路扩展到连续动作空间。核心是**确定性策略**：Actor 直接输出一个确定的动作值，而非概率分布。

$$
a = \mu_\theta(s)
$$

**Actor 目标**：最大化 Critic 给出的 Q 值：

$$
\mathcal{L}_{\text{actor}} = -\mathbb{E}\left[Q_\phi(s, \mu_\theta(s))\right]
$$

**Critic 目标**：标准 TD 学习（用目标网络稳定训练）：

$$
y = r + \gamma Q_{\phi^-}(s', \mu_{\theta^-}(s'))
$$

**探索**：确定性策略本身无探索，训练时给动作加高斯噪声：

$$
a_{\text{exec}} = \mu_\theta(s) + \mathcal{N}(0, \sigma^2)
$$

**软更新**（Soft Update）：目标网络以小步长 $\tau$ 缓慢跟随主网络，避免训练目标剧烈跳动：

$$
\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-
$$

### 代码

```python
# Actor：确定性输出，tanh 限制在 [-action_bound, action_bound]
class PolicyNet(nn.Module):
    def forward(self, x):
        return torch.tanh(self.fc2(F.relu(self.fc1(x)))) * self.action_bound

# Critic：输入 (s, a) 拼接，输出标量 Q(s,a)
class QValueNet(nn.Module):
    def forward(self, x, a):
        cat = torch.cat([x, a], dim=1)   # (batch, state_dim + action_dim)
        ...

# 训练时：给动作加噪声探索
action = self.actor(state) + sigma * np.random.randn(action_dim)

# Critic 更新：TD 目标用目标网络计算
next_q = target_critic(s', target_actor(s'))
q_target = r + gamma * next_q * (1 - done)
critic_loss = MSE(critic(s, a), q_target)

# Actor 更新：最大化 Q 值
actor_loss = -mean(critic(s, actor(s)))

# 软更新（每步都执行）
θ_target ← τ·θ + (1-τ)·θ_target   # tau=0.005
```

**超参数：** `actor_lr=3e-4`，`critic_lr=3e-3`，`sigma=0.01`，`tau=0.005`，`gamma=0.98`

---

## TD3

### 理论

TD3（Twin Delayed DDPG）针对 DDPG 的过估计问题提出三个改进：

**① 双 Critic（Twin Critics）**：同时训练两个独立的 Q 网络，TD 目标取**较小值**，抑制 Q 值过估计：

$$
y = r + \gamma \min(Q_{\phi_1^-}(s', a'), Q_{\phi_2^-}(s', a'))
$$

**② 延迟策略更新（Delayed Policy Update）**：Critic 每步都更新，Actor 和目标网络每 `policy_freq=2` 步才更新一次。让 Critic 先收敛稳定，再用它指导 Actor。

**③ 目标策略平滑（Target Policy Smoothing）**：计算 TD 目标时，对目标 Actor 的动作加截断噪声，防止 Critic 在某个动作上过拟合：

$$
a' = \text{clip}\left(\mu_{\theta^-}(s') + \text{clip}(\epsilon, -c, c),\ -a_{\max},\ a_{\max}\right), \quad \epsilon \sim \mathcal{N}(0, \sigma^2)
$$

### 代码

```python
# 双 Critic：一个类里两套网络，forward 同时返回 Q1, Q2
class Critic(nn.Module):
    def forward(self, state, action):
        ...
        return q1, q2
    def Q1(self, state, action):   # Actor 更新时只用 Q1
        ...

# ① 双 Critic 取 min 构造 TD 目标
noise = clamp(randn_like(action) * policy_noise, -noise_clip, noise_clip)
next_action = clamp(target_actor(s') + noise, -max_action, max_action)
target_Q = min(target_Q1, target_Q2)
target_Q = r + (1 - done) * gamma * target_Q

# critic loss：两个 Q 网络各自对 target_Q 回归
critic_loss = MSE(Q1, target_Q) + MSE(Q2, target_Q)

# ② 延迟更新：每 policy_freq 步才更新 Actor 和目标网络
if total_it % policy_freq == 0:
    actor_loss = -critic.Q1(s, actor(s)).mean()
    soft_update(actor, target_actor)
    soft_update(critic, target_critic)
```

**超参数：** `policy_noise=0.2`，`noise_clip=0.5`，`policy_freq=2`，`tau=0.005`，`gamma=0.99`

---

## SAC

### 理论

SAC（Soft Actor-Critic）引入**最大熵框架**，将策略熵 $\mathcal{H}$ 作为额外奖励加入目标：

$$
J(\pi) = \mathbb{E}\left[\sum_t \left(r_t + \alpha \mathcal{H}(\pi(\cdot|s_t))\right)\right]
$$

熵正则让策略在"好的动作上集中"的同时，也保持"尽量随机"，天然具备探索能力，不再需要手动加噪声。

**随机策略**：Actor 输出高斯分布的均值和标准差，用重参数化技巧采样：

$$
a = \tanh(\mu_\theta(s) + \sigma_\theta(s) \cdot \epsilon), \quad \epsilon \sim \mathcal{N}(0, I)
$$

**Soft TD 目标**（同样继承双 Critic 取 min）：

$$
y = r + \gamma\left(\min_i Q_{\phi_i^-}(s', a') - \alpha \log \pi_\theta(a'|s')\right)
$$

**自动调节温度系数 α**：α 控制熵的权重，SAC 将其作为可学习参数，对齐到目标熵 $\mathcal{H}_{\text{target}} = -|\mathcal{A}|$：

$$
\mathcal{L}(\alpha) = \mathbb{E}\left[\alpha \cdot (-\log \pi(a|s) - \mathcal{H}_{\text{target}})\right]
$$

### 代码

```python
# Actor：输出 (action, log_prob)，重参数化采样 + tanh 压缩
class PolicyNetContinuous(nn.Module):
    def forward(self, x):
        mu, std = fc_mu(x), softplus(fc_std(x))   # std > 0
        dist = Normal(mu, std)
        z = dist.rsample()                          # 重参数化
        action = tanh(z) * action_bound
        # tanh 变换修正 log_prob
        log_prob = dist.log_prob(z) - log(1 - tanh(z)^2 + 1e-7)
        return action, log_prob

# Soft TD 目标：min Q - alpha * log_prob
def calc_target(self, rewards, next_states, dones):
    next_a, log_prob = actor(next_states)
    next_v = min(target_Q1(s', a'), target_Q2(s', a')) - log_alpha.exp() * log_prob
    return r + gamma * next_v * (1 - done)

# Actor 损失：最大化 (Q - alpha * H)
actor_loss = mean(-log_alpha.exp() * entropy - min(Q1, Q2))

# α 自动更新：entropy 与目标熵的差距
alpha_loss = mean((entropy - target_entropy).detach() * log_alpha.exp())
```

**超参数：** `target_entropy = -action_dim = -1`，`tau=0.005`，`gamma=0.99`，`alpha` 自动学习

---

## 三者对比

```
DDPG
 ├─ Actor：确定性策略 μ(s)，探索靠外部加噪声
 ├─ Critic：1 个 Q 网络，存在过估计
 └─ 更新：Actor/Critic/目标网络每步同步更新

TD3（改进 DDPG 的过估计和更新稳定性）
 ├─ Actor：确定性策略（不变）
 ├─ Critic：2 个 Q 网络，TD 目标取 min             ← 改进①
 └─ 更新：目标动作加截断噪声                         ← 改进②
          Actor 每 2 步更新一次（延迟）               ← 改进③

SAC（最大熵框架，随机策略）
 ├─ Actor：随机策略 π(a|s)，输出高斯分布，内置探索
 ├─ Critic：2 个 Q 网络，TD 目标取 min + 减去熵项   ← 熵正则
 └─ 更新：温度系数 α 自动学习，对齐目标熵            ← 自适应
```

---

## 运行

```bash
cd 05-continuous-control

python 01_ddpg.py   # DDPG，Pendulum-v1
python 02_td3.py    # TD3，Pendulum-v1
python 03_sac.py    # SAC，Pendulum-v1
```
