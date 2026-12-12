import random
import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym
import rl_utils
from torch.distributions import Normal

class PolicyNetContinuous(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound):
        super().__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        # 均值和标准差分别全连接层
        self.fc_mu = torch.nn.Linear(hidden_dim, action_dim)
        self.fc_std = torch.nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound

    def forward(self, x):
        x = F.relu(self.fc1(x))
        mu = self.fc_mu(x)
        std = F.softplus(self.fc_std(x))
        dist = Normal(mu, std)
        normal_sample = dist.rsample()            # 重参数化采样 u
        log_prob = dist.log_prob(normal_sample)
        tanh_action = torch.tanh(normal_sample)   # tanh(u) ∈ (-1, 1)
        # 雅可比修正：log π(a) = log μ(u) - log(1 - tanh(u)^2)
        log_prob = log_prob - torch.log(1 - tanh_action.pow(2) + 1e-7)
        action = tanh_action * self.action_bound
        return action, log_prob


class QValue(torch.nn.Module):
    # 动作价值 输入(s,a)
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x, a):
        cat = torch.cat([x, a], dim=1)
        x = F.relu(self.fc1(cat))
        x = F.relu(self.fc2(x))
        return self.fc_out(x)

class SACContinuous:
    ''' 处理连续动作的 SAC 算法 '''
    def __init__(self, state_dim = 3, hidden_dim = 256, action_dim = 1, action_bound = 2.0,
                 actor_lr = 3e-4, critic_lr = 3e-3, alpha_lr = 3e-4, target_entropy = -1, tau = 0.005, gamma = 0.99,
                 device = torch.device("cuda")):
        self.actor = PolicyNetContinuous(state_dim, hidden_dim, action_dim, action_bound).to(device)  # 策略网络
        self.critic_1 = QValue(state_dim, hidden_dim, action_dim).to(device)
        self.critic_2 = QValue(state_dim, hidden_dim, action_dim).to(device)

        # 令目标Q网络的初始参数和Q网络一样
        self.target_critic_1 = QValue(state_dim, hidden_dim, action_dim).to(device)
        self.target_critic_2 = QValue(state_dim, hidden_dim, action_dim).to(device)
        self.target_critic_1.load_state_dict(self.critic_1.state_dict())
        self.target_critic_2.load_state_dict(self.critic_2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=critic_lr)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=critic_lr)

        # 使用 alpha 的 log 值, 再exp, 目的保障 alpha 非负
        self.log_alpha = torch.tensor(np.log(0.01), dtype=torch.float)
        self.log_alpha.requires_grad = True  # 可以对 alpha 求梯度
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

        self.target_entropy = target_entropy  # 目标熵的大小
        self.gamma = gamma
        self.tau = tau
        self.device = device

    def take_action(self, state):
        state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
        action = self.actor(state)[0]
        return [action.item()]

    def soft_update(self, net, target_net):
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) +
                                    param.data * self.tau)

    def calc_target(self, rewards, next_states, dones):
        # TD = r + γ( min(Q) - alpha * 动作的对数概率)
        next_actions, log_prob = self.actor(next_states)
        q1_value = self.target_critic_1(next_states, next_actions)
        q2_value = self.target_critic_2(next_states, next_actions)
        next_value = torch.min(q1_value, q2_value) - self.log_alpha.exp() * log_prob
        td_target = rewards + self.gamma * next_value * (1 - dones)
        return td_target

    def update(self, transition_dict):
        states = torch.tensor(np.array(transition_dict['states']), dtype=torch.float).to(device)
        actions = torch.tensor(np.array(transition_dict['actions']), dtype=torch.float).to(device)
        rewards = torch.tensor(np.array(transition_dict['rewards']), dtype=torch.float).view(-1, 1).to(device)
        next_states = torch.tensor(np.array(transition_dict['next_states']), dtype=torch.float).to(device)
        dones = torch.tensor(np.array(transition_dict['dones']), dtype=torch.float).view(-1, 1).to(device)
        rewards = (rewards + 8.0) / 8.0 # 对倒立摆环境的奖励归一化到 [-1, 1] 区间

        # TD更新两个Q网络
        td_target = self.calc_target(rewards, next_states, dones) # 调用函数算TD
        critic_1_loss = torch.mean(
            F.mse_loss(self.critic_1(states, actions), td_target.detach()))
        critic_2_loss = torch.mean(
            F.mse_loss(self.critic_2(states, actions), td_target.detach()))
        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        self.critic_2_optimizer.step()

        # 更新策略网络
        new_actions, log_prob = self.actor(states)
        entropy = -log_prob
        q1_value = self.critic_1(states, new_actions)
        q2_value = self.critic_2(states, new_actions)
        actor_loss = torch.mean(-self.log_alpha.exp() * entropy -
                                torch.min(q1_value, q2_value))
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 更新alpha值
        alpha_loss = torch.mean(
            (entropy - self.target_entropy).detach() * self.log_alpha.exp())
        self.log_alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

        # 软更新两个目标Q网络
        self.soft_update(self.critic_1, self.target_critic_1)
        self.soft_update(self.critic_2, self.target_critic_2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
env = gym.make('Pendulum-v1')
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
num_episodes = 200
minimal_size = 1000
batch_size = 256

replay_buffer = rl_utils.ReplayBuffer(10000)
'''
3 1 2.0 -1
state_dim = env.observation_space.shape[0] # 3
action_dim = env.action_space.shape[0] # 1
action_bound = env.action_space.high[0] # 2.0
target_entropy = -env.action_space.shape[0] # -1
'''
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

target_entropy = -env.action_space.shape[0]
replay_buffer = rl_utils.ReplayBuffer(10000)
agent = SACContinuous()

return_list = rl_utils.train_off_policy_agent(env, agent, num_episodes, replay_buffer, minimal_size, batch_size)
