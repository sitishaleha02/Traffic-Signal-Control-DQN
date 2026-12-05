
import csv
import os
import numpy as np
import torch

from dqn_agent import DQNAgent
from evaluate import run_episode


torch.set_num_threads(1)

scenarios = [
    "balanced",
    "asymmetric_NS",
    "asymmetric_EW",
    "rush_hour",
]

test_seeds = range(1000, 1050)
training_seeds = [42, 43, 44]

rows = []

for train_seed in training_seeds:
    agent = DQNAgent(device="cpu")

    checkpoint = torch.load(
        f"checkpoints/dqn_seed{train_seed}.pt",
        map_location="cpu",
        weights_only=True,
    )

    agent.policy_net.load_state_dict(
        checkpoint["policy_state_dict"]
    )
    agent.policy_net.eval()

    print(f"\n=== DQN Training Seed {train_seed} ===")

    for scenario in scenarios:
        dqn_waiting = []
        baseline_waiting = []
        wins = 0

        for test_seed in test_seeds:
            dqn_result = run_episode(
                "DQN", scenario, test_seed, agent
            )
            baseline_result = run_episode(
                "Queue-Based", scenario, test_seed
            )

            dqn_cost = dqn_result["waiting"]
            base_cost = baseline_result["waiting"]

            dqn_waiting.append(dqn_cost)
            baseline_waiting.append(base_cost)

            if dqn_cost < base_cost:
                wins += 1

            rows.append({
                "train_seed": train_seed,
                "scenario": scenario,
                "test_seed": test_seed,
                "dqn_waiting": dqn_cost,
                "baseline_waiting": base_cost,
            })

        dqn_mean = np.mean(dqn_waiting)
        base_mean = np.mean(baseline_waiting)

        improvement = (
            100 * (base_mean - dqn_mean) / base_mean
        )

        print(
            f"{scenario:15s} | "
            f"DQN={dqn_mean:9.1f} | "
            f"Improvement={improvement:7.2f}% | "
            f"Wins={wins}/50"
        )

os.makedirs("results", exist_ok=True)

with open(
    "results/multiseed_evaluation.csv", "w", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nPASS: Multi-seed evaluation completed")
print("Saved: results/multiseed_evaluation.csv")
