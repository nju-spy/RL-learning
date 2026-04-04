import gymnasium as gym
import numpy as np

def evaluation(env, W):
    """ 使用参数向量W为策略运行1个episode,返回该episode的奖励 """
    reward_sum = 0
    state, _ = env.reset()
    while True:
        action = int(np.dot(W, state) > 0)  # w*s 内积决定动作；由于动作空间是离散的0/1
        state, reward, terminated, truncated, info = env.step(action)
        reward_sum += reward
        if terminated or truncated:
            break
    return reward_sum


def init_params(mu, sigma, n):
    """ 使用均值向量mu和标准差向量sigma创建参数矩阵 """
    m = mu.shape[0]
    w_matrix = np.zeros((n, m))  # 行数为样本数 列数为w维度

    for p in range(m):  # 每列正态分布
        w_matrix[:, p] = np.random.normal(
            loc=mu[p],  # 均值
            scale=sigma[p] + 1e-17,  # 标准差
            size=(n,)
        )

    return w_matrix


def get_decay_noise(step):
    """随时间衰减的噪声"""
    return np.maximum(5 - step / 10.0, 0)


n = 40  # 每代种群大小
p = 8  # 精英集大小
n_iter = 30  # 训练迭代次数
env = gym.make('CartPole-v1', render_mode=None)  # 训练时

# 每个状态对应 参数向量的均值(mu)和标准差(sigma)
mu = np.random.uniform(size=env.observation_space.shape[0])
sigma = np.random.uniform(low=0.001, size=env.observation_space.shape[0])

for i in range(n_iter):
    # 根据当前均值方差 初始化参数向量数组
    w = init_params(mu, sigma, n)

    # 评估每个参数向量
    reward_sums = np.zeros(n)
    for k in range(n):
        reward_sums[k] = evaluation(env, w[k, :])

    # 选取奖励最高的p个向量（精英集）
    rankings = (np.argsort(reward_sums))[-p:]  # 根据奖励对参数向量排序
    top_vectors = w[rankings, :]

    # 用精英集更新 均值和方差
    for q in range(top_vectors.shape[1]):
        mu[q] = top_vectors[:, q].mean()
        sigma[q] = top_vectors[:, q].std() + get_decay_noise(i)  # 方差加噪声
    
    print("=" * 80)
    print(f"iteration: {i}, mean reward: {reward_sums.mean():.2f}")
    print(f"reward range: {reward_sums.min():.2f} to {reward_sums.max():.2f}\n")

    if reward_sums.mean() > 480:  # 算平均分+早停
        print("Solved!")
        break

env.close()



# 测试最终的权重w
env_test = gym.make('CartPole-v1', render_mode="human")  # 测试时human模式
print("\nTesting final policy...")
test_rewards, final_W = [], mu
print("parameters: ", final_W)

for test_ep in range(10):
    # 使用最终的均值作为策略参数
    reward = evaluation(env_test, final_W)
    test_rewards.append(reward)
    print(f"Test episode {test_ep + 1}: Reward = {reward}")

print(f"\nAverage test reward: {np.mean(test_rewards):.2f}")

env_test.close()