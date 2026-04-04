import argparse
import os
import random
import pickle
from collections import defaultdict

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np


class SARSA:
    def __init__(self, action_n: int, low_state: np.array, high_state: np.array,
                 num_discrete: int = 50):
        self.table = defaultdict(float)  # 使用 defaultdict 初始化Q表为 0
        # 状态空间 动作空间参数
        self.low_state = low_state
        self.high_state = high_state
        self.action_n = action_n          # 动作数量，从 env.action_space.n 传入
        self.num_discrete = num_discrete  # 离散化：把角度和角速度各分成 num_discrete 个区间

    def get(self, state: np.array, action: int):  # 调用 get_index 获取 Q 值
        index = self.get_index(state, action)
        return self.table[index]

    def set(self, state: np.array, action: int, value: float):  # 调用 get_index 修改 Q 值
        index = self.get_index(state, action)
        self.table[index] = value

    def get_index(self, state: np.array, action: int):
        index_list = []
        state = state[2:]  # 只用 (theta, theta_dot)，忽略小车位置和速度
        for i in range(len(state)):
            index = (state[i] - self.low_state[i]) // ((self.high_state[i] - self.low_state[i]) / self.num_discrete)
            index_list.append(int(index))
        index_list.append(action)
        return tuple(index_list)

    def get_action(self, state: np.array):
        # 贪心动作（训练时 ε-greedy 在外部控制）
        max_value = -float("inf")
        best_action = 0
        for a in range(self.action_n):
            value = self.get(state, a)
            if value > max_value:
                max_value = value
                best_action = a
        return best_action

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "table": dict(self.table),
                "low_state": self.low_state,
                "high_state": self.high_state,
                "action_n": self.action_n,
                "num_discrete": self.num_discrete,
            }, f)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        agent = SARSA(
            action_n=data["action_n"],
            low_state=data["low_state"],
            high_state=data["high_state"],
            num_discrete=data["num_discrete"],
        )
        agent.table = defaultdict(float, data["table"])
        return agent


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def train(args, env, agent: SARSA):
    epsilon = 0.2
    episode_reward = 0
    log = defaultdict(list)

    state, _ = env.reset(seed=args.seed)
    for step in range(args.max_steps): # 训练 200_000 步
        if np.random.rand() < epsilon:  # ε-greedy 选 a
            action = env.action_space.sample()
        else:
            action = agent.get_action(state)

        # 与环境交互，得到 s' 和 r
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        episode_reward += reward

        # SARSA：在 s' 上再 ε-greedy 选 a'
        if np.random.rand() < epsilon:
            new_action = env.action_space.sample()
        else:
            new_action = agent.get_action(next_state)

        # SARSA 核心更新公式：Q(s,a) <- Q(s,a) + lr * (r + γQ(s',a') - Q(s,a))
        target = reward + args.gamma * agent.get(next_state, new_action)
        td_delta = agent.get(state, action) - target
        value = agent.get(state, action) - args.lr * td_delta
        agent.set(state, action, value)

        state = next_state

        if done:  # 回合结束，记录episode_reward并重置
            log["episode_reward"].append(episode_reward)
            max_episode_reward = max(log["episode_reward"])
            print(f"step={step}, reward={episode_reward}, max_reward={max_episode_reward}")
            episode_reward = 0
            state, _ = env.reset()

    # 学习曲线
    os.makedirs(args.output_dir, exist_ok=True)
    plt.plot(log["episode_reward"])
    plt.xlabel("Cumulative steps")
    plt.ylabel("Episode return")
    plt.title("SARSA (Train)")
    out_png = f"{args.output_dir}/episode_reward.png"
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()
    print("学习曲线保存：", os.path.abspath(out_png))

    # 保存 Q 表
    agent.save(args.checkpoint)
    print("Q表保存：", os.path.abspath(args.checkpoint))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "play"], default="train",
                        help="train: 训练并保存; play: 读取Q表可视化")
    parser.add_argument("--checkpoint", default="output/sarsa_q.pkl", type=str,
                        help="Q表的保存/加载路径")
    parser.add_argument("--env",        default="CartPole-v1", type=str)
    parser.add_argument("--gamma",      default=0.95, type=float)
    parser.add_argument("--lr",         default=0.2, type=float)
    parser.add_argument("--max_steps",  default=200_000, type=int)
    parser.add_argument("--seed",       default=42, type=int)
    parser.add_argument("--output_dir", default="output", type=str)
    parser.add_argument("--play_episodes", default=5, type=int,
                        help="play 模式下运行的回合数")
    args = parser.parse_args()

    set_seed(args.seed)

    if args.mode == "train":
        env = gym.make(args.env)
        # 只离散化 (theta, theta_dot)，取角速度合理上下界
        low_state  = np.array([env.observation_space.low[2], -1.0])
        high_state = np.array([env.observation_space.high[2], 1.0])
        agent = SARSA(action_n=env.action_space.n, low_state=low_state, high_state=high_state)
        train(args, env, agent)
        env.close()

    else:  # play
        env = gym.make(args.env, render_mode="human")
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"未找到 Q 表：{args.checkpoint}，请先 --mode train 训练。")
        agent = SARSA.load(args.checkpoint)
        print("已加载 Q 表：", os.path.abspath(args.checkpoint))

        returns = []
        for ep in range(args.play_episodes):
            state, _ = env.reset(seed=args.seed + ep)
            done, ep_ret, steps = False, 0, 0
            while not done:
                action = agent.get_action(state)  # 纯贪心（ε=0）
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                ep_ret += reward
                steps += 1
            returns.append(ep_ret)
            print(f"[Play] Episode {ep + 1}/{args.play_episodes}  return={ep_ret:.1f}  steps={steps}")
        env.close()
        print(f"平均回报：{np.mean(returns):.2f} ± {np.std(returns):.2f} (n={args.play_episodes})")


if __name__ == "__main__":
    main()
