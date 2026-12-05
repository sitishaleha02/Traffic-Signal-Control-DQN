
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dqn_agent import DQNAgent
from traffic_env import TrafficEnv
from train import make_scenario

OUT = ROOT / "analysis_rl" / "results"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_SEEDS = [42, 43, 44]
TEST_SEEDS = range(1000, 1050)
SCENARIOS = [
    "balanced",
    "asymmetric_NS",
    "asymmetric_EW",
    "rush_hour",
]

torch.set_num_threads(1)
records = []
episode_records = []

for train_seed in TRAIN_SEEDS:
    agent = DQNAgent(device="cpu")

    checkpoint = torch.load(
        ROOT / "checkpoints" / f"dqn_seed{train_seed}.pt",
        map_location="cpu",
        weights_only=True,
    )
    agent.policy_net.load_state_dict(
        checkpoint["policy_state_dict"]
    )
    agent.policy_net.eval()

    print(f"Analyzing model seed {train_seed}...", flush=True)

    for scenario in SCENARIOS:
        for test_seed in TEST_SEEDS:
            env = TrafficEnv(seed=test_seed)

            state = env.reset(
                seed=test_seed,
                arrival_rates=make_scenario(
                    scenario, env.episode_steps
                ),
            )

            for step in range(env.episode_steps):
                # Current state BEFORE taking an action
                phase = int(env.phase)
                green_elapsed = int(env.green_elapsed)
                can_switch = green_elapsed >= env.min_green

                ns_queue = int(env.queues[0])
                ew_queue = int(env.queues[1])

                green_queue = (
                    ns_queue if phase == 0 else ew_queue
                )
                red_queue = (
                    ew_queue if phase == 0 else ns_queue
                )

                with torch.no_grad():
                    tensor = torch.as_tensor(
                        state, dtype=torch.float32
                    ).unsqueeze(0)

                    q_values = (
                        agent.policy_net(tensor)
                        .squeeze(0)
                        .numpy()
                    )

                q_stay = float(q_values[0])
                q_switch = float(q_values[1])
                q_difference = q_switch - q_stay

                # Network preference before applying legal mask
                preferred_action = int(
                    q_switch > q_stay
                )

                # Actual legal action, epsilon = 0
                action = (
                    preferred_action if can_switch else 0
                )

                records.append({
                    "train_seed": train_seed,
                    "scenario": scenario,
                    "test_seed": test_seed,
                    "step": step,
                    "phase": phase,
                    "green_elapsed": green_elapsed,
                    "ns_queue": ns_queue,
                    "ew_queue": ew_queue,
                    "red_minus_green": (
                        red_queue - green_queue
                    ),
                    "q_stay": q_stay,
                    "q_switch": q_switch,
                    "q_difference": q_difference,
                    "can_switch": can_switch,
                    "preferred_action": preferred_action,
                    "actual_action": action,
                })

                state, reward, done, info = env.step(
                    action
                )

                if done:
                    break

            episode_records.append({
                "train_seed": train_seed,
                "scenario": scenario,
                "test_seed": test_seed,
                "waiting": env.total_waiting,
                "switches": env.switches,
            })

# ----------------------------------------
# Save detailed observations
# ----------------------------------------
df = pd.DataFrame(records)
episodes = pd.DataFrame(episode_records)

df.to_csv(OUT / "q_value_steps.csv", index=False)
episodes.to_csv(
    OUT / "q_value_episode_metrics.csv",
    index=False,
)

# ----------------------------------------
# Verify evaluation consistency
# ----------------------------------------
old_results = pd.read_csv(
    ROOT / "results" / "multiseed_evaluation.csv"
)

check = episodes.merge(
    old_results,
    on=["train_seed", "scenario", "test_seed"],
    validate="one_to_one",
)

mismatches = (
    check["waiting"] != check["dqn_waiting"]
).sum()

print("\n=== Reproduction Check ===")
print("Episodes:", len(episodes))
print("Recorded steps:", len(df))
print("Waiting-time mismatches:", mismatches)

if mismatches:
    raise RuntimeError(
        "New evaluation differs from existing results. "
        "Check environment setup before interpreting graphs."
    )

# ----------------------------------------
# Summary: Only legal switching opportunities
# ----------------------------------------
legal = df[df["can_switch"]].copy()

summary = legal.groupby(
    ["train_seed", "scenario"]
).agg(
    decision_steps=("actual_action", "size"),
    switch_rate=("actual_action", "mean"),
    mean_q_difference=("q_difference", "mean"),
).reset_index()

summary["switch_rate_percent"] = (
    summary["switch_rate"] * 100
)

summary.to_csv(
    OUT / "q_value_summary.csv",
    index=False,
)

print("\n=== Q-Value Analysis Summary ===")
print(summary.round(3).to_string(index=False))

# ----------------------------------------
# Plot 1: Q-value difference vs queue imbalance
# Positive = neural network prefers Switch
# ----------------------------------------
legal["queue_bin"] = pd.cut(
    legal["red_minus_green"],
    bins=[-np.inf, -20, -10, -5, 0, 5, 10, 20, np.inf],
)

bin_summary = legal.groupby(
    "queue_bin", observed=True
).agg(
    mean_q_difference=("q_difference", "mean"),
    switch_rate=("actual_action", "mean"),
    count=("actual_action", "size"),
).reset_index()

bin_summary.to_csv(
    OUT / "q_values_by_queue_imbalance.csv",
    index=False,
)

plt.figure(figsize=(10, 5))
plt.plot(
    range(len(bin_summary)),
    bin_summary["mean_q_difference"],
    marker="o",
)
plt.axhline(0, linestyle="--")
plt.xticks(
    range(len(bin_summary)),
    bin_summary["queue_bin"].astype(str),
    rotation=35,
)
plt.xlabel("Imbalance = Red queue - green queue (vehicles)")
plt.ylabel("Mean (Q(Switch) - Q(Stay))")
plt.title("DQN Action Preference vs Queue Imbalance")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUT / "q_value_vs_queue_imbalance.png",
    dpi=200,
)
plt.close()

# ----------------------------------------
# Plot 2: Legal switch frequency by scenario
# ----------------------------------------
rates = (
    legal.groupby("scenario")["actual_action"]
    .mean()
    .reindex(SCENARIOS)
    * 100
)

plt.figure(figsize=(9, 5))
plt.bar(rates.index, rates.values)
plt.ylabel("Switch decisions (%)")
plt.xlabel("Traffic scenario")
plt.title("DQN Switching Decisions (Legal Steps Only)")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUT / "q_value_switch_rate.png",
    dpi=200,
)
plt.close()

print("\nExperiment 2 complete.")
print("Results saved to:", OUT)
