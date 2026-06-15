import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
import numpy as np

class EvalAndSaveBestCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq=10000, n_eval_episodes=10, best_model_path="./best_walker2d_ppo.pth"):
        super().__init__()
        self.eval_env = eval_env  # 评估用环境
        self.eval_freq = eval_freq  # 评估频率（每N步）
        self.n_eval_episodes = n_eval_episodes  # 每次评估的回合数
        self.best_model_path = best_model_path  # 最优模型保存路径
        self.best_mean_reward = -np.inf  # 初始化最优奖励为负无穷

    def _on_step(self) -> bool:
        # 每eval_freq步执行一次评估
        if self.n_calls % self.eval_freq == 0:
            # 评估模型：n_eval_episodes个回合，返回平均奖励和标准差
            mean_reward, std_reward = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                deterministic=True  # 评估时用确定性策略
            )

            # 打印评估结果
            print(f"\n===== 步数: {self.num_timesteps} =====")
            print(f"当前平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")
            print(f"历史最优奖励: {self.best_mean_reward:.2f}")

            # 如果当前奖励优于历史最优，保存模型
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                self.model.save(self.best_model_path)
                print(f"✅ 保存最优模型到: {self.best_model_path} (奖励: {mean_reward:.2f})")
            else:
                print("❌ 未刷新最优奖励，不保存模型")
        return True


env = gym.make(
    "Walker2d-v5",
    render_mode=None,
    exclude_current_positions_from_observation=False
)

# 验证环境
print("状态空间维度:", env.observation_space.shape[0]) # 18
print("动作空间维度:", env.action_space.shape[0]) # 6

# PPO模型 超参数配置
model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    verbose=1
)

eval_callback = EvalAndSaveBestCallback(
    eval_env=env,
    eval_freq=10000,
    n_eval_episodes=10,
    best_model_path="./best_walker2d_ppo.pth"
)

model.learn(
    total_timesteps=500000,
    callback=eval_callback,
    progress_bar=True  # 显示训练进度条
)

env.close()