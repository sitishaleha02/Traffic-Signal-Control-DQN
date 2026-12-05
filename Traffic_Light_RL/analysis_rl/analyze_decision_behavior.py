
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis_rl" / "results"

SCENARIOS = [
    "balanced",
    "asymmetric_NS",
    "asymmetric_EW",
    "rush_hour",
]

STEP_SECONDS = 5
MIN_GREEN_STEPS = 3
KEYS = ["train_seed", "scenario", "test_seed"]

# Read Experiment 2 data. No model execution.
trace = pd.read_csv(OUT / "q_value_steps.csv")
reference = pd.read_csv(
    OUT / "q_value_episode_metrics.csv"
)

records = []
green_periods = []

for key, group in trace.groupby(KEYS):
    seed, scenario, test_seed = key
    group = group.sort_values("step")

    assert len(group) == 120
    assert group["step"].tolist() == list(range(120))

    switches = 0
    lost_steps = 0
    ns_green_steps = 0
    ew_green_steps = 0
    legal_opportunities = 0
    green_length = 0

    for row in group.itertuples(index=False):
        phase = int(row.phase)
        action = int(row.actual_action)

        if bool(row.can_switch):
            legal_opportunities += 1

        if action == 1:
            assert bool(row.can_switch)
            assert green_length >= MIN_GREEN_STEPS

            switches += 1
            lost_steps += 1

            # Completed green period before switch.
            green_periods.append({
                "train_seed": seed,
                "scenario": scenario,
                "test_seed": test_seed,
                "phase": "NS" if phase == 0 else "EW",
                "duration_steps": green_length,
                "duration_seconds": (
                    green_length * STEP_SECONDS
                ),
            })

            green_length = 0

        else:
            green_length += 1

            if phase == 0:
                ns_green_steps += 1
            else:
                ew_green_steps += 1

    assert (
        ns_green_steps + ew_green_steps + lost_steps
        == 120
    )

    records.append({
        "train_seed": seed,
        "scenario": scenario,
        "test_seed": test_seed,
        "switches": switches,
        "switching_lost_seconds": (
            lost_steps * STEP_SECONDS
        ),
        "ns_green_seconds": (
            ns_green_steps * STEP_SECONDS
        ),
        "ew_green_seconds": (
            ew_green_steps * STEP_SECONDS
        ),
        "legal_opportunities": legal_opportunities,
        "legal_switch_rate": (
            switches / legal_opportunities
            if legal_opportunities else np.nan
        ),
    })

episodes = pd.DataFrame(records)
periods = pd.DataFrame(green_periods)

# ----------------------------------------
# 1. Validate against Experiment 2
# ----------------------------------------
check = episodes.merge(
    reference,
    on=KEYS,
    validate="one_to_one",
)

mismatches = (
    check["switches_x"] != check["switches_y"]
).sum()

assert len(episodes) == 600
assert mismatches == 0

print("=== Validation ===")
print("Episodes:", len(episodes))
print("Switch-count mismatches:", mismatches)
print("Completed green periods:", len(periods))

# ----------------------------------------
# 2. Episode-level and scenario summaries
# ----------------------------------------
episodes.to_csv(
    OUT / "decision_behavior_episodes.csv",
    index=False,
)

summary = episodes.groupby("scenario").agg(
    episodes=("switches", "count"),
    mean_switches=("switches", "mean"),
    mean_ns_green_seconds=(
        "ns_green_seconds", "mean"
    ),
    mean_ew_green_seconds=(
        "ew_green_seconds", "mean"
    ),
    mean_lost_seconds=(
        "switching_lost_seconds", "mean"
    ),
).reindex(SCENARIOS)

# Aggregate rate across legal opportunities.
summary["legal_switch_rate_percent"] = (
    episodes.groupby("scenario")["switches"].sum()
    / episodes.groupby("scenario")[
        "legal_opportunities"
    ].sum()
    * 100
)

summary.to_csv(
    OUT / "decision_behavior_summary.csv"
)

periods.to_csv(
    OUT / "decision_green_periods.csv",
    index=False,
)

period_summary = periods.groupby(
    ["scenario", "phase"]
)["duration_seconds"].agg(
    ["count", "mean", "median", "std"]
).reset_index()

period_summary.to_csv(
    OUT / "decision_green_duration_summary.csv",
    index=False,
)

print("\n=== Decision Behavior Summary ===")
print(summary.round(2).to_string())

print("\n=== Completed Green Durations ===")
print(period_summary.round(2).to_string(index=False))

# ----------------------------------------
# 3. Graph: Switching frequency
# ----------------------------------------
plt.figure(figsize=(9, 5))
plt.bar(
    summary.index,
    summary["mean_switches"]
)
plt.xlabel("Traffic scenario")
plt.ylabel("Mean switches per 10-minute episode")
plt.title("DQN Switching Frequency")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUT / "decision_switch_frequency.png",
    dpi=200,
)
plt.close()

# ----------------------------------------
# 4. Graph: Total green allocation
# ----------------------------------------
x = np.arange(len(summary))
width = 0.35

plt.figure(figsize=(10, 5))

plt.bar(
    x - width / 2,
    summary["mean_ns_green_seconds"],
    width,
    label="NS green"
)

plt.bar(
    x + width / 2,
    summary["mean_ew_green_seconds"],
    width,
    label="EW green"
)

plt.xticks(x, summary.index, rotation=15)
plt.xlabel("Traffic scenario")
plt.ylabel("Mean effective green seconds per episode")
plt.title("DQN Green-Time Allocation")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUT / "decision_green_allocation.png",
    dpi=200,
)
plt.close()

# ----------------------------------------
# 5. Graph: Completed green-period duration
# ----------------------------------------
pivot = period_summary.pivot(
    index="scenario",
    columns="phase",
    values="mean"
).reindex(SCENARIOS)

ax = pivot.plot.bar(
    figsize=(10, 5),
    rot=15
)

ax.set_xlabel("Traffic scenario")
ax.set_ylabel("Mean completed green period (seconds)")
ax.set_title("DQN Green-Period Duration")
ax.legend(title="Direction")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUT / "decision_green_duration.png",
    dpi=200,
)
plt.close()

# ----------------------------------------
# 6. Graph: Switching lost time
# ----------------------------------------
plt.figure(figsize=(9, 5))
plt.bar(
    summary.index,
    summary["mean_lost_seconds"]
)
plt.xlabel("Traffic scenario")
plt.ylabel("Mean switching lost time (seconds)")
plt.title("DQN Switching Overhead")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUT / "decision_switching_overhead.png",
    dpi=200,
)
plt.close()

print("\nExperiment 5 complete.")
print("Results saved in:", OUT)
