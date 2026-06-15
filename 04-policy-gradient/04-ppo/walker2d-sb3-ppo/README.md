# Walker2d-v5 PPO（stable-baselines3）

使用 [stable-baselines3](https://stable-baselines3.readthedocs.io/) 的 PPO 实现训练 MuJoCo Walker2d-v5 双足行走任务。

---

## 文件说明

| 文件 | 作用 |
|------|------|
| `train.py` | 训练 PPO 智能体，自动保存历史最优模型 |
| `test.py` | 加载已保存的模型，运行 10 个回合并统计奖励 |
| `best_walker2d_ppo.pth` | 训练过程中保存的最优模型参数 |

---

## 训练

```bash
python train.py
```

**训练逻辑：**

- 总训练步数：`500,000 steps`
- 每 `10,000 步` 评估一次（运行 10 个回合取平均奖励）
- 若当前平均奖励超过历史最优，则覆盖保存 `best_walker2d_ppo.pth`

**PPO 超参数：**

| 参数 | 值 | 说明 |
|------|----|------|
| `learning_rate` | 3e-4 | Adam 优化器学习率 |
| `n_steps` | 2048 | 每次更新前收集的步数 |
| `batch_size` | 64 | mini-batch 大小 |
| `n_epochs` | 10 | 每批数据重复更新次数 |
| `gamma` | 0.99 | 折扣因子 |
| `gae_lambda` | 0.95 | GAE 平滑系数 λ |
| `clip_range` | 0.2 | PPO clip 系数 ε |

**训练输出示例：**
```
状态空间维度: 18
动作空间维度: 6

===== 步数: 10000 =====
当前平均奖励: 312.45 ± 87.23
历史最优奖励: -inf
✅ 保存最优模型到: ./best_walker2d_ppo.pth (奖励: 312.45)
```

---

## 测试

```bash
python test.py
```

加载 `best_walker2d_ppo.pth`，使用**确定性策略**（`deterministic=True`）运行 10 个回合，并输出每回合奖励与汇总统计。

**测试输出示例：**
```
  回合 1/10：奖励 = 1842.31，步数 = 1000
  回合 2/10：奖励 = 1756.88，步数 = 1000
  ...

===== 测试结果统计 =====
平均奖励：1798.42 ± 63.17
最高奖励：1912.05
最低奖励：1687.33
```

---

## best_walker2d_ppo.pth

由 `train.py` 的 `EvalAndSaveBestCallback` 自动保存，保存时机：**每次评估平均奖励刷新历史最高时**覆盖写入。

文件格式为 stable-baselines3 专用格式（`.zip` 内含网络权重和超参数），通过以下方式加载：

```python
from stable_baselines3 import PPO
model = PPO.load("./best_walker2d_ppo.pth")
```

> ⚠️ 注意：加载时无需重新创建 `env`，`model.predict(obs)` 可直接使用。

---

## 依赖

```bash
pip install gymnasium[mujoco] stable-baselines3 numpy
```
