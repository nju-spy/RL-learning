# 01 - Tabular RL

## SARSA

SARSA 是最基础的表格型强化学习算法，也是理解 TD 学习的起点。它不依赖神经网络，而是用一张 **Q 表**（字典）直接存储每个「状态-动作」对的价值估计。

---

## 算法原理

### Q 表

Q 表记录 $Q(s, a)$：在状态 $s$ 下执行动作 $a$ 的期望累积回报。SARSA 的目标是通过与环境的交互，不断修正这张表直到收敛。

### SARSA 更新公式

SARSA 是 **同策略(on-policy)** 的 TD 方法。每一步交互后立即用 TD 误差更新 Q 值：

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \left[\underbrace{r + \gamma Q(s', a')}_{\text{TD 目标}} - Q(s, a)\right]
$$

其中 $a'$ 是在 $s'$ 上**按照当前策略**（ε-greedy）选出的动作——这也是 SARSA 名称的由来：

$$
(S,\ A,\ R,\ S',\ A')
$$

> **与 Q-learning 的核心区别**：Q-learning 用 $\max_{a'} Q(s', a')$ 作为目标（off-policy），SARSA 用实际执行的 $Q(s', a')$（on-policy），更新更保守但更稳定。

### ε-greedy 探索

$$
a = \begin{cases} \text{随机动作} & \text{以概率 } \varepsilon \\ \arg\max_a Q(s, a) & \text{以概率 } 1-\varepsilon \end{cases}
$$

训练时 $\varepsilon = 0.2$，测试时 $\varepsilon = 0$（纯贪心）。

---

## 状态离散化

CartPole-v1 的状态是连续的 4 维向量，表格型方法无法直接使用，需要先**离散化**。

代码只使用其中两个维度：

| 维度 | 含义 | 范围 |
|------|------|------|
| `state[2]` | 杆的角度 θ | `[low[2], high[2]]` |
| `state[3]` | 杆的角速度 θ̇ | `[-1.0, 1.0]`（截断） |

> 小车位置和速度对杆的平衡影响较小，忽略后可大幅压缩状态空间，加快收敛。

每个维度均匀切成 `num_discrete=50` 个区间，二维组合共 $50 \times 50 = 2500$ 个状态格，加上 2 个动作，Q 表最多有 **5000 个条目**。

### 索引计算

(s,a) 离散化对应 Q 表的哪一格

```python
def get_index(self, state, action):
    state = state[2:]  # 只取 (θ, θ̇)
    for i in range(len(state)):
        index = (state[i] - low[i]) // ((high[i] - low[i]) / num_discrete)
        index_list.append(int(index))
    index_list.append(action)
    return tuple(index_list)   # e.g. (23, 31, 1)
```

---

## 代码结构

```
01_sarsa.py
├── class SARSA
│   ├── get / set          # 读写 Q 表
│   ├── get_index          # 连续状态 → 离散索引
│   ├── get_action         # 贪心动作选择
│   ├── save / load        # Q 表的 pickle 持久化
├── set_seed               # 固定随机种子
├── train                  # 训练循环 + 学习曲线保存
└── main                   # argparse 入口，train / play 模式切换
```

### 超参数

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `--gamma` | 0.95 | 折扣因子 |
| `--lr` | 0.2 | TD 学习率 α |
| `--max_steps` | 200,000 | 总训练步数 |
| `--seed` | 42 | 随机种子 |
| `num_discrete` | 50 | 每维状态离散化区间数 |
| `epsilon` | 0.2 | ε-greedy 探索率（固定） |

---

## 运行

### 训练

```bash
cd 01-tabular-rl
python 01_sarsa.py --mode train
```

训练完成后自动保存：
- `output/sarsa_q.pkl`：Q 表（pickle 格式）
- `output/episode_reward.png`：学习曲线

### 可视化测试

```bash
python 01_sarsa.py --mode play --checkpoint output/sarsa_q.pkl
```

加载已保存的 Q 表，以纯贪心策略（ε=0）运行 5 个回合并渲染动画。

### 自定义参数示例

```bash
python 01_sarsa.py --mode train --lr 0.1 --gamma 0.99 --max_steps 500000
```
