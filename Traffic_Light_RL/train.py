
import argparse
import csv
import os
import random

import numpy as np
import torch

from traffic_env import TrafficEnv
from dqn_agent import DQNAgent


def make_scenario(name, steps=120):
    if name == "balanced":
        return np.array([2.0, 2.0])

    if name == "asymmetric_NS":
        return np.array([3.5, 1.0])

    if name == "asymmetric_EW":
        return np.array([1.0, 3.5])

    if name == "rush_hour":
        rates = np.zeros((steps, 2))
        a = steps // 3
        b = 2 * steps // 3
        rates[:a] = [2.0, 2.0]
        rates[a:b] = [3.5, 1.0]
        rates[b:] = [1.0, 3.5]
        return rates

    raise ValueError(f"Unknown scenario: {name}")


def train(num_episodes=300, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_num_threads(1)

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    env = TrafficEnv(seed=seed)

    agent = DQNAgent(
        state_dim=6,
        action_dim=2,
        gamma=0.99,
        lr=1e-3,
        batch_size=64,
        target_update=500,
        device="cpu",
    )

    scenarios = [
        "balanced",
        "asymmetric_NS",
        "asymmetric_EW",
        "rush_hour",
    ]

    history = []

    for episode in range(num_episodes):
        scenario = scenarios[episode % len(scenarios)]

        # Separate reproducible training streams
        episode_seed = seed * 100000 + episode

        rates = make_scenario(
            scenario, env.episode_steps
        )

        state = env.reset(
            seed=episode_seed,
            arrival_rates=rates,
        )

        # Epsilon decreases gradually
        epsilon = max(
            0.05,
            1.0 - 0.95 * episode / max(1, num_episodes - 1)
        )

        episode_loss = []

        for _ in range(env.episode_steps):
            can_switch = (
                env.green_elapsed >= env.min_green
            )

            action = agent.select_action(
                state,
                can_switch=can_switch,
                epsilon=epsilon,
            )

            next_state, reward, done, info = env.step(
                action
            )

            next_can_switch = (
                env.green_elapsed >= env.min_green
            )

            # Scale only the learning reward.
            # Keep original vehicle-seconds for evaluation.
            scaled_reward = reward / 100.0

            agent.memory.push(
                state,
                action,
                scaled_reward,
                next_state,
                done,
                next_can_switch,
            )

            loss = agent.train_step()

            if loss is not None:
                episode_loss.append(loss)

            state = next_state

            if done:
                break

        avg_loss = (
            float(np.mean(episode_loss))
            if episode_loss else float("nan")
        )

        history.append({
            "episode": episode + 1,
            "scenario": scenario,
            "epsilon": epsilon,
            "waiting": env.total_waiting,
            "served": env.total_served,
            "switches": env.switches,
            "loss": avg_loss,
        })

        if (episode + 1) % 10 == 0:
            print(
                f"Episode {episode+1:4d}/{num_episodes} | "
                f"Scenario={scenario:13s} | "
                f"Waiting={env.total_waiting:8.0f} | "
                f"Epsilon={epsilon:.3f} | "
                f"Loss={avg_loss:.4f}",
                flush=True,
            )

    checkpoint_path = (
        f"checkpoints/dqn_seed{seed}.pt"
    )

    torch.save({
        "policy_state_dict": agent.policy_net.state_dict(),
        "target_state_dict": agent.target_net.state_dict(),
        "seed": seed,
        "episodes": num_episodes,
        "state_dim": 6,
        "action_dim": 2,
    }, checkpoint_path)

    csv_path = f"results/train_seed{seed}.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)

    print("\nTraining completed.")
    print("Checkpoint:", checkpoint_path)
    print("Training log:", csv_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes", type=int, default=300
    )
    parser.add_argument(
        "--seed", type=int, default=42
    )

    args = parser.parse_args()

    train(
        num_episodes=args.episodes,
        seed=args.seed,
    )
