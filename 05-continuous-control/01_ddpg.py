import random
import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'utils'))
import rl_utils

class PolicyNet(torch.nn.Module): # 策略网络 s->π(a|s) 确定性动作输出
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound):
        super().__init__()
        self.state_bn = torch.nn.BatchNorm1d(state_dim)
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.hidden_bn = torch.nn.BatchNorm1d(hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound  # action_bound 动作范围

    def forward(self, x):
        x = F.relu(self.hidden_bn(self.fc1(self.state_bn(x))))
        return torch.tanh(self.fc2(x)) * self.action_bound # 确定性动作范围在 [-action_bound, action_bound] 之间


class QValueNet(torch.nn.Module): # 动作价值 输入(s,a) -> 输出 Q(s,a)
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.state_bn = torch.nn.BatchNorm1d(state_dim)
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.hidden_bn = torch.nn.BatchNorm1d(hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim + action_dim, hidden_dim)
        self.fc_out = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x, a):
        x = F.relu(self.hidden_bn(self.fc1(self.state_bn(x))))
        x = F.relu(self.fc2(torch.cat([x, a], dim=1))) # 拼接状态特征和动作
        return self.fc_out(x)

class DDPG:
    ''' DDPG算法 '''
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound, sigma, actor_lr, critic_lr, tau, gamma, device):
        # 2*2个网络：目标网络初始化为与原网络相同的参数
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim, action_bound).to(device)
        self.critic = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.target_actor = PolicyNet(state_dim, hidden_dim, action_dim, action_bound).to(device)
        self.target_critic = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_actor.eval()
        self.target_critic.eval()

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.gamma = gamma
        self.sigma = sigma  # 高斯噪声的标准差
        self.tau = tau  # 目标网络软更新参数
        self.action_dim = action_dim
        self.device = device

    def take_action(self, state):
        state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
        training = self.actor.training
        self.actor.eval()  # 单状态交互时，BatchNorm 使用训练中累计的统计量
        with torch.no_grad():
            action = self.actor(state).cpu().numpy().flatten()
        self.actor.train(training)
        action += self.sigma * np.random.randn(self.action_dim) # 给动作添加噪声，增加探索
        return np.clip(action, -self.actor.action_bound, self.actor.action_bound)

    @torch.no_grad()
    def soft_update(self, net, target_net): # 软更新目标网络
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.lerp_(param, self.tau)
        for target_buffer, buffer in zip(target_net.buffers(), net.buffers()):
            target_buffer.copy_(buffer)  # 同步 BatchNorm 的运行统计量

    def update(self, transition_dict):
        states = torch.tensor(np.array(transition_dict['states']), dtype=torch.float).to(self.device)
        actions = torch.tensor(np.array(transition_dict['actions']), dtype=torch.float).view(-1, 1).to(self.device) # view(-1, 1)转换为(batch, 1)维度方便后续计算
        rewards = torch.tensor(np.array(transition_dict['rewards']), dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(np.array(transition_dict['next_states']), dtype=torch.float).to(self.device)
        dones = torch.tensor(np.array(transition_dict['dones']), dtype=torch.float).view(-1, 1).to(self.device)
        rewards = (rewards + 8.0) / 8.0 # 奖励归一化
        with torch.no_grad():
            next_q_values = self.target_critic(next_states, self.target_actor(next_states))
            q_targets = rewards + self.gamma * next_q_values * (1 - dones)
        critic_loss = torch.mean(F.mse_loss(self.critic(states, actions), q_targets)) # TD
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = -torch.mean(self.critic(states, self.actor(states))) # 策略目标为最大化Q值
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.soft_update(self.actor, self.target_actor)  # 软更新策略网络
        self.soft_update(self.critic, self.target_critic)  # 软更新价值网络


actor_lr = 3e-4
critic_lr = 3e-3
num_episodes = 200
hidden_dim = 64
gamma = 0.98
tau = 0.005  # 软更新参数
buffer_size = 10000
minimal_size = 1000
batch_size = 64
sigma = 0.01  # 高斯噪声标准差
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env = gym.make('Pendulum-v1')
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

replay_buffer = rl_utils.ReplayBuffer(buffer_size)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
action_bound = env.action_space.high[0]  # 动作范围
agent = DDPG(state_dim, hidden_dim, action_dim, action_bound, sigma, actor_lr, critic_lr, tau, gamma, device)

return_list = rl_utils.train_off_policy_agent(env, agent, num_episodes, replay_buffer, minimal_size, batch_size)