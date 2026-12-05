
import csv
import os
import random

import numpy as np
import torch

from traffic_env import TrafficEnv
from baselines import FixedTimeController, QueueBasedController
from dqn_agent import DQNAgent
from train import make_scenario


def run_episode(controller, scenario, seed, agent=None):
    env = TrafficEnv(seed=seed)

    state = env.reset(
        seed=seed,
        arrival_rates=make_scenario(
            scenario, env.episode_steps
        ),
    )

    for _ in range(env.episode_steps):
        if controller == "Fixed-Time":
            action = FixedTimeController(cycle_steps=6).act(env)

        elif controller == "Queue-Based":
            action = QueueBasedController(threshold=3).act(env)

        elif controller == "DQN":
            can_switch = env.green_elapsed >= env.min_green

            action = agent.select_action(
                state,
                can_switch=can_switch,
                epsilon=0.0,
            )
        else:
            raise ValueError(controller)

        state, reward, done, info = env.step(action)

        if done:
            break

    return {
        "waiting": env.total_waiting,
        "served": env.total_served,
        "switches": env.switches,
        "final_queue": int(env.queues.sum()),
    }


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)

    agent = DQNAgent(device="cpu")

    checkpoint = torch.load(
        "checkpoints/dqn_seed42.pt",
        map_location="cpu",
        weights_only=True,
    )

    agent.policy_net.load_state_dict(
        checkpoint["policy_state_dict"]
    )
    agent.policy_net.eval()

    scenarios = [
        "balanced",
        "asymmetric_NS",
        "asymmetric_EW",
        "rush_hour",
    ]

    controllers = [
        "Fixed-Time",
        "Queue-Based",
        "DQN",
    ]

    # Held-out seeds, separate from the training seeds.
    test_seeds = list(range(1000, 1050))

    rows = []

    for scenario in scenarios:
        print(f"\n=== {scenario} ===")

        for controller in controllers:
            results = []

            for seed in test_seeds:
                result = run_episode(
                    controller,
                    scenario,
                    seed,
                    agent=agent,
                )
                results.append(result)

                rows.append({
                    "scenario": scenario,
                    "controller": controller,
                    "seed": seed,
                    **result,
                })

            waiting = np.array(
                [r["waiting"] for r in results]
            )

            served = np.array(
                [r["served"] for r in results]
            )

            switches = np.array(
                [r["switches"] for r in results]
            )

            print(
                f"{controller:12s} | "
                f"Waiting={waiting.mean():10.1f} "
                f"+/- {waiting.std(ddof=1):8.1f} | "
                f"Served={served.mean():6.1f} | "
                f"Switches={switches.mean():5.1f}"
            )

    os.makedirs("results", exist_ok=True)

    with open("results/evaluation.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scenario",
                "controller",
                "seed",
                "waiting",
                "served",
                "switches",
                "final_queue",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nPASS: Held-out evaluation completed")
    print("Saved: results/evaluation.csv")


if __name__ == "__main__":
    main()
