
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "analysis_rl" / "results"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
SCENARIOS = [
    "balanced",
    "asymmetric_NS",
    "asymmetric_EW",
    "rush_hour",
]

# ----------------------------------------
# 1. Load original training logs
# ----------------------------------------
training = []

for seed in SEEDS:
    path = ROOT / "results" / f"train_seed{seed}.csv"
    df = pd.read_csv(path)
    df["train_seed"] = seed
    training.append(df)

training = pd.concat(training, ignore_index=True)

# ----------------------------------------
# 2. Training waiting time by scenario
# ----------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, scenario in zip(axes.flat, SCENARIOS):
    for seed in SEEDS:
        df = training[
            (training["train_seed"] == seed)
            & (training["scenario"] == scenario)
        ].sort_values("episode")

        smooth = df["waiting"].rolling(
            window=10, min_periods=1
        ).mean()

        ax.plot(
            df["episode"],
            smooth,
            label=f"Seed {seed}",
        )

    ax.set_title(scenario)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Waiting (vehicle-seconds)")
    ax.grid(alpha=0.3)

axes[0, 0].legend()
fig.suptitle("DQN Training Waiting Time (10-Observation Average)")
fig.tight_layout()
fig.savefig(
    OUTPUT / "training_waiting.png",
    dpi=200,
)
plt.close(fig)

# ----------------------------------------
# 3. Training loss
# ----------------------------------------
plt.figure(figsize=(10, 5))

for seed in SEEDS:
    df = training[
        training["train_seed"] == seed
    ].sort_values("episode")

    smooth = df["loss"].rolling(
        window=20, min_periods=1
    ).mean()

    plt.plot(
        df["episode"],
        smooth,
        label=f"Seed {seed}",
    )

plt.xlabel("Training episode")
plt.ylabel("Average training loss")
plt.title("DQN Training Loss (20-Episode Moving Average)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUTPUT / "training_loss.png",
    dpi=200,
)
plt.close()

# ----------------------------------------
# 4. Load existing evaluation data
# ----------------------------------------
evaluation = pd.read_csv(
    ROOT / "results" / "multiseed_evaluation.csv"
)

expected = {
    "train_seed", "scenario", "test_seed", "dqn_waiting"
}
assert expected.issubset(evaluation.columns)

# Confirm all models use the same test conditions
keys = ["scenario", "test_seed"]
reference = set(
    map(tuple, evaluation[
        evaluation["train_seed"] == SEEDS[0]
    ][keys].to_numpy())
)

for seed in SEEDS:
    subset = evaluation[
        evaluation["train_seed"] == seed
    ]
    actual = set(map(tuple, subset[keys].to_numpy()))
    assert actual == reference
    assert len(subset) == 200
    assert not subset.duplicated(keys).any()

# ----------------------------------------
# 5. Model-level statistics
# ----------------------------------------
summary = evaluation.groupby(
    "train_seed"
)["dqn_waiting"].agg(
    ["count", "mean", "std", "min", "max"]
).reset_index()

summary.to_csv(
    OUTPUT / "training_stability_summary.csv",
    index=False,
)

print("\n=== Model Evaluation Summary ===")
print(summary.round(2).to_string(index=False))

model_means = summary["mean"].to_numpy()

print("\nGrand mean:", round(model_means.mean(), 2))
print(
    "SD across model means:",
    round(model_means.std(ddof=1), 2),
)
print(
    "Coefficient of variation (%):",
    round(
        100 * model_means.std(ddof=1)
        / model_means.mean(),
        2,
    ),
)

# ----------------------------------------
# 6. Model means plot
# ----------------------------------------
plt.figure(figsize=(8, 5))

plt.bar(
    summary["train_seed"].astype(str),
    summary["mean"],
)

plt.xlabel("DQN training seed")
plt.ylabel("Mean waiting (vehicle-seconds)")
plt.title("DQN Evaluation: Average Waiting by Model")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUTPUT / "evaluation_by_model.png",
    dpi=200,
)
plt.close()

# ----------------------------------------
# 7. Performance by traffic scenario
# ----------------------------------------
scenario_summary = evaluation.groupby(
    ["scenario", "train_seed"]
)["dqn_waiting"].agg(
    ["mean", "std", "count"]
).reset_index()

scenario_summary.to_csv(
    OUTPUT / "training_stability_by_scenario.csv",
    index=False,
)

pivot = scenario_summary.pivot(
    index="scenario",
    columns="train_seed",
    values="mean",
).reindex(SCENARIOS)

ax = pivot.plot.bar(figsize=(11, 5), rot=0)
ax.set_title("DQN Performance by Traffic Scenario")
ax.set_xlabel("Traffic scenario")
ax.set_ylabel("Mean waiting (vehicle-seconds)")
ax.legend(title="Training seed")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUTPUT / "evaluation_by_scenario.png",
    dpi=200,
)
plt.close()

print("\n=== Scenario-level Evaluation ===")
print(pivot.round(2).to_string())

print("\nResults saved in:", OUTPUT)
print("Experiment 1 complete.")
