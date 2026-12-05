import torch
import torch.nn as nn 
import random
from collections import deque
import numpy as np
import torch.nn.functional as F


class DQN(nn.Module):
    def __init__(self, state_dim=6, action_dim=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, action_dim),
        )

    def forward(self, state):
        return self.network(state)


def legal_action_mask(green_elapsed, min_green):
    return torch.tensor(
        [True, green_elapsed >= min_green],
        dtype=torch.bool,
    ) 
    
class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state,
             done, next_can_switch):
        self.buffer.append((
            np.array(state, dtype=np.float32).copy(),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32).copy(),
            bool(done),
            bool(next_can_switch),
        ))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, \
            dones, next_can_switch = zip(*batch)

        return (
            torch.tensor(np.array(states)),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states)),
            torch.tensor(dones, dtype=torch.float32),
            torch.tensor(next_can_switch, dtype=torch.bool),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        state_dim=6,
        action_dim=2,
        gamma=0.99,
        lr=1e-3,
        batch_size=64,
        target_update=500,
        device="cpu",
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.train_steps = 0

        self.policy_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim).to(self.device)

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters(), lr=lr
        )

        self.memory = ReplayBuffer()

    def select_action(self, state, can_switch, epsilon=0.0):
        legal_actions = [0, 1] if can_switch else [0]

        if random.random() < epsilon:
            return random.choice(legal_actions)

        state_tensor = torch.as_tensor(
            state, dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_net(state_tensor)[0]

            if not can_switch:
                q_values[1] = -float("inf")

            action = int(torch.argmax(q_values).item())

        return action

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, \
            dones, next_can_switch = self.memory.sample(
                self.batch_size
            )

        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        next_can_switch = next_can_switch.to(self.device)

        q_values = self.policy_net(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        with torch.no_grad():
            next_q = self.target_net(next_states)

            # Mask illegal switches in next states
            next_q[~next_can_switch, 1] = -float("inf")

            max_next_q = next_q.max(dim=1).values

            targets = (
                rewards
                + self.gamma * (1.0 - dones) * max_next_q
            )

        loss = F.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_net.parameters(), max_norm=10.0
        )

        self.optimizer.step()

        self.train_steps += 1

        if self.train_steps % self.target_update == 0:
            self.target_net.load_state_dict(
                self.policy_net.state_dict()
            )

        return float(loss.item())