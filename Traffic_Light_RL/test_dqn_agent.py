import random
import numpy as np
import torch

from traffic_env import TrafficEnv
from dqn_agent import DQNAgent


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

env = TrafficEnv(seed=42)

agent = DQNAgent(
    state_dim=6,
    action_dim=2,
    batch_size=16,
    target_update=10,
)

state = env.reset(seed=42)

losses = []

for step in range(100):
    can_switch = env.green_elapsed >= env.min_green

    action = agent.select_action(
        state,
        can_switch=can_switch,
        epsilon=0.5,
    )

    next_state, reward, done, info = env.step(action)

    next_can_switch = (
        env.green_elapsed >= env.min_green
    )

    agent.memory.push(
        state, action, reward, next_state,
        done, next_can_switch
    )

    loss = agent.train_step()

    if loss is not None:
        losses.append(loss)

    state = next_state

    if done:
        break

print("Replay buffer size:", len(agent.memory))
print("Training updates:", agent.train_steps)
print("Last training loss:", losses[-1] if losses else None)

assert len(agent.memory) == 100
assert agent.train_steps > 0
assert all(np.isfinite(loss) for loss in losses)

# Verify that illegal switches are never selected
state = env.reset(seed=42)

for _ in range(20):
    action = agent.select_action(
        state,
        can_switch=False,
        epsilon=1.0,
    )
    assert action == 0

print("PASS: Replay buffer and DQN training update work")
print("PASS: Illegal switch actions are masked")