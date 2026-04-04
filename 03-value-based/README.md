# 03 - Value-Based Methods

基于值函数的深度强化学习方法。核心思路是用神经网络近似 Q 函数，再通过贪婪策略派生出行为策略。

本节实现了三个递进改进的算法，运行环境均为 **CartPole-v1**。

---

## 算法列表

| 算法 | 相对上一版本的改进点 |
|------|----------------------|
| DQN | 基线 |
| Double DQN | 用**在线网络**选动作，用**目标网络**评估 Q 值 |
| Dueling DQN | 分解 V 和 A（改动：网络结构） |

> 三个算法共用一个文件，通过 `dqn_type` 参数切换。

---

## DQN

### 理论

DQN 将 Q-learning 的表格形式推广到高维状态空间，用神经网络 $Q_\theta(s, a)$ 近似 Q 函数。为了稳定训练，引入两个关键机制：

**经验回放（Replay Buffer）**：将 $(s, a, r, s')$ 存入缓冲区，训练时随机采样 batch，打破样本间的时序相关性。

**目标网络（Target Network）**：使用参数滞后的网络 $Q_{\theta^-}$ 计算 TD 目标，避免"追逐移动靶子"：

$$
y = r + \gamma \max_{a'} Q_{\theta^-}(s', a')
$$

损失函数：

$$
\mathcal{L}(\theta) = \mathbb{E}\left[(y - Q_\theta(s, a))^2\right]
$$

### 代码

```python
# 网络结构：全连接，输出每个动作的 Q 值
class Qnet(nn.Module):
    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)  # shape: (batch, action_dim)

# TD 目标：目标网络直接取最大 Q 值
max_next_q = self.target_q_net(next_states).max(1)[0].view(-1, 1)
q_target   = r + gamma * max_next_q * (1 - done)
```

---

## Double DQN

### 理论

DQN 的 TD 目标中，同一个目标网络既**选动作**又**评估 Q 值**，导致系统性高估（Overestimation）：

$$
y^{\text{DQN}} = r + \gamma \, Q_{\theta^-}\!\left(s',\, \arg\max_{a'} Q_{\theta^-}(s', a')\right)
$$

Double DQN 将两个步骤解耦：用**在线网络**选动作，用**目标网络**评估 Q 值：

$$
y^{\text{DDQN}} = r + \gamma \, Q_{\theta^-}\!\left(s',\, \arg\max_{a'} Q_{\theta}(s', a')\right)
$$

这样即使在线网络高估了某个动作，目标网络也能提供更保守的 Q 值估计，有效缓解过估计偏差。

### 代码

与 DQN 相比，仅 `update` 中的目标计算有差异：

```python
# DQN：目标网络选动作 + 评估
max_next_q = self.target_q_net(next_states).max(1)[0].view(-1, 1)

# Double DQN：在线网络选动作，目标网络评估
max_action = self.q_net(next_states).argmax(1).view(-1, 1)       # 在线网络选动作
max_next_q = self.target_q_net(next_states).gather(1, max_action) # 目标网络取值
```

**改动仅 2 行，其余逻辑完全相同。**

---

## Dueling DQN

### 理论

Dueling DQN 对网络架构进行改造，将 Q 值显式分解为**状态价值 V** 和**优势函数 A** 两部分：

$$
Q(s, a) = V(s) + A(s, a)
$$

其中 $V(s)$ 表示"处于状态 $s$ 有多好"，$A(s, a)$ 表示"在状态 $s$ 下选动作 $a$ 比平均水平好多少"。

这个分解不唯一（可以给 $V$ 和 $A$ 同时加/减常数），为了保证可识别性，对优势函数做去均值处理：

$$
Q(s, a) = V(s) + \left(A(s, a) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(s, a')\right)
$$

**好处**：许多状态下，动作选择对结果影响不大（如 CartPole 在杆接近竖直时）。Dueling 架构让 $V(s)$ 流可以在不区分具体动作的情况下学习状态价值，提高样本效率。

### 代码

与 DQN 相比，仅网络结构不同，训练逻辑完全一致：

```python
# DQN：单路输出 Q 值
class Qnet(nn.Module):
    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)              # (batch, action_dim)

# Dueling DQN：双路输出 V 和 A，最后合并
class VAnet(nn.Module):
    def forward(self, x):
        h = F.relu(self.fc1(x))         # 共享特征层
        V = self.fc_V(h)                # (batch, 1)
        A = self.fc_A(h)                # (batch, action_dim)
        Q = V + A - A.mean(1, keepdim=True)  # 去均值，保证可识别性
        return Q
```


---

## 运行

三个算法共用 `01_dqn.py`，通过底部实例化时的两个布尔参数切换：

| `use_dueling` | `use_double` | 算法 |
|:---:|:---:|------|
| `False` | `False` | DQN |
| `False` | `True`  | Double DQN |
| `True`  | `False` | Dueling DQN |
| `True`  | `True`  | Dueling Double DQN (D3QN) |

```python
# 修改 01_dqn.py 最后的实例化行
agent = DQN(..., use_dueling=False, use_double=False)  # 改这两个参数
```

```bash
cd 03-value-based
python 01_dqn.py
```
