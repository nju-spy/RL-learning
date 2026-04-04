import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np

BEST_MODEL_PATH = "./best_walker2d_ppo.pth"  # 最优模型参数路径
N_TEST_EPISODES = 10  # 测试回合数

# 创建测试环境（启用可视化）
env = gym.make(
    "Walker2d-v5",
    exclude_current_positions_from_observation=False
)

model = PPO.load(BEST_MODEL_PATH)

test_rewards = []

for episode in range(N_TEST_EPISODES):
    obs, info = env.reset()
    episode_reward = 0.0
    steps = 0

    while True:
        # 用确定性策略预测动作（测试时更稳定）
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        episode_reward += reward
        steps += 1

        # 回合结束
        if terminated or truncated:
            break

    test_rewards.append(episode_reward)
    print(f"  回合 {episode + 1}/{N_TEST_EPISODES}：奖励 = {episode_reward:.2f}，步数 = {steps}")

print("\n===== 测试结果统计 =====")
print(f"平均奖励：{np.mean(test_rewards):.2f} ± {np.std(test_rewards):.2f}")
print(f"最高奖励：{np.max(test_rewards):.2f}")
print(f"最低奖励：{np.min(test_rewards):.2f}")

# 关闭环境
env.close()