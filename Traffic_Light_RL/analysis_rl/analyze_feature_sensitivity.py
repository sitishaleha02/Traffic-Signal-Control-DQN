
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dqn_agent import DQN
from traffic_env import TrafficEnv
from train import make_scenario

OUT = ROOT / "analysis_rl" / "results"
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "NS queue",
    "EW queue",
    "Traffic phase",
    "Green elapsed",
    "Recent NS arrivals",
    "Recent EW arrivals",
]
CONTINUOUS = [0, 1, 3, 4, 5]
SEEDS = [42, 43, 44]

torch.set_num_threads(1)

# Read recorded decisions from Experiment 2.
trace = pd.read_csv(OUT / "q_value_steps.csv")
episodes = pd.read_csv(OUT / "q_value_episode_metrics.csv")

required = {
    "train_seed", "scenario", "test_seed",
    "step", "actual_action", "can_switch",
    "q_difference",
}
assert required.issubset(trace.columns)

# ----------------------------------------
# 1. Reconstruct exact observed states
#    using saved decisions.
# ----------------------------------------
states = []
metadata = []
waiting_checks = []

keys = ["train_seed", "scenario", "test_seed"]

for key, group in trace.groupby(keys, sort=False):
    seed, scenario, test_seed = key
    group = group.sort_values("step")

    env = TrafficEnv(seed=int(test_seed))
    state = env.reset(
        seed=int(test_seed),
        arrival_rates=make_scenario(
            scenario, env.episode_steps
        ),
    )

    for row in group.itertuples(index=False):
        assert int(row.step) == env.t

        legal = env.green_elapsed >= env.min_green
        assert legal == bool(row.can_switch)

        states.append(state.copy())
        metadata.append({
            "train_seed": int(seed),
            "scenario": scenario,
            "can_switch": legal,
            "reference_q_difference": float(
                row.q_difference
            ),
        })

        state, reward, done, info = env.step(
            int(row.actual_action)
        )

    assert done
    waiting_checks.append({
        "train_seed": int(seed),
        "scenario": scenario,
        "test_seed": int(test_seed),
        "waiting_replayed": int(env.total_waiting),
    })

X = np.asarray(states, dtype=np.float32)
meta = pd.DataFrame(metadata)

check = pd.DataFrame(waiting_checks).merge(
    episodes,
    on=keys,
    validate="one_to_one",
)

mismatches = (
    check["waiting_replayed"] != check["waiting"]
).sum()

print("=== Reproduction Check ===")
print("Episodes:", len(check))
print("State observations:", len(X))
print("Waiting mismatches:", mismatches)

assert mismatches == 0
assert len(check) == 600
assert len(X) == 72000

# Only examine states where switching is legal.
legal_mask = meta["can_switch"].to_numpy()
X_legal = X[legal_mask]
meta_legal = meta.loc[legal_mask].reset_index(
    drop=True
)

# Standardize sensitivity using observed
# variability of each normalized feature.
feature_sd = X_legal.std(axis=0)

print("\nFeature standard deviations:")
for name, sd in zip(FEATURES, feature_sd):
    print(f"{name:22s}: {sd:.6f}")

# ----------------------------------------
# 2. Load unchanged pretrained models
# ----------------------------------------
models = {}

for seed in SEEDS:
    net = DQN()
    checkpoint = torch.load(
        ROOT / "checkpoints" / f"dqn_seed{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )
    net.load_state_dict(
        checkpoint["policy_state_dict"]
    )
    net.eval()
    models[seed] = net

# ----------------------------------------
# 3. Gradient-based sensitivity
# ----------------------------------------
rows = []
phase_rows = []
max_q_error = 0.0
BATCH_SIZE = 2048

for seed in SEEDS:
    model = models[seed]

    for scenario in meta_legal[
        "scenario"
    ].unique():
        mask = (
            (meta_legal["train_seed"] == seed)
            & (meta_legal["scenario"] == scenario)
        ).to_numpy()

        indices = np.flatnonzero(mask)

        sensitivities = []
        phase_effects = []

        for start in range(0, len(indices), BATCH_SIZE):
            batch_idx = indices[
                start:start + BATCH_SIZE
            ]

            batch = torch.tensor(
                X_legal[batch_idx],
                dtype=torch.float32,
                requires_grad=True,
            )

            outputs = model(batch)
            delta = outputs[:, 1] - outputs[:, 0]

            # Ensure reconstructed input states
            # reproduce Experiment 2 Q-values.
            reference = meta_legal.iloc[
                batch_idx
            ]["reference_q_difference"].to_numpy()

            error = np.max(np.abs(
                delta.detach().numpy() - reference
            ))
            max_q_error = max(max_q_error, float(error))

            gradients = torch.autograd.grad(
                delta.sum(), batch
            )[0].detach().numpy()

            scaled = (
                np.abs(gradients)
                * feature_sd[None, :]
            )
            sensitivities.append(scaled)

            # Binary phase counterfactual.
            with torch.no_grad():
                flipped = batch.detach().clone()
                flipped[:, 2] = 1.0 - flipped[:, 2]
                flipped_out = model(flipped)
                flipped_delta = (
                    flipped_out[:, 1] -
                    flipped_out[:, 0]
                )

                effect = torch.abs(
                    flipped_delta - delta.detach()
                ).numpy()
                phase_effects.append(effect)

        values = np.vstack(sensitivities)
        phase_values = np.concatenate(phase_effects)

        for j in CONTINUOUS:
            rows.append({
                "train_seed": seed,
                "scenario": scenario,
                "feature": FEATURES[j],
                "observations": len(indices),
                "mean_scaled_abs_gradient": float(
                    values[:, j].mean()
                ),
            })

        phase_rows.append({
            "train_seed": seed,
            "scenario": scenario,
            "observations": len(indices),
            "mean_abs_q_change": float(
                phase_values.mean()
            ),
        })

print("\nMaximum Q-difference reproduction error:",
      max_q_error)
assert max_q_error < 1e-3

sensitivity = pd.DataFrame(rows)
phase = pd.DataFrame(phase_rows)

sensitivity.to_csv(
    OUT / "feature_sensitivity_by_model.csv",
    index=False,
)

phase.to_csv(
    OUT / "phase_flip_sensitivity.csv",
    index=False,
)

# ----------------------------------------
# 4. Overall continuous-feature ranking
# Weighted by observed legal states.
# ----------------------------------------
sensitivity["weighted_total"] = (
    sensitivity["mean_scaled_abs_gradient"]
    * sensitivity["observations"]
)

overall = sensitivity.groupby(
    "feature", as_index=False
).agg(
    weighted_total=("weighted_total", "sum"),
    observations=("observations", "sum"),
)

overall["mean_sensitivity"] = (
    overall["weighted_total"] /
    overall["observations"]
)

overall = overall.sort_values(
    "mean_sensitivity",
    ascending=False,
)

overall.to_csv(
    OUT / "feature_sensitivity_summary.csv",
    index=False,
)

print("\n=== Continuous Feature Sensitivity ===")
print(overall[
    ["feature", "mean_sensitivity"]
].round(4).to_string(index=False))

print("\n=== Binary Phase Flip Analysis ===")
weighted_phase = np.average(
    phase["mean_abs_q_change"],
    weights=phase["observations"],
)
print("Mean absolute Q-difference change:",
      round(weighted_phase, 4))

# ----------------------------------------
# 5. Plot continuous features
# ----------------------------------------
plt.figure(figsize=(10, 5))
plt.barh(
    overall["feature"][::-1],
    overall["mean_sensitivity"][::-1],
)
plt.xlabel(
    "Mean |gradient| x feature standard deviation"
)
plt.title("DQN Continuous-State Feature Sensitivity")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUT / "feature_sensitivity.png",
    dpi=200,
)
plt.close()

# ----------------------------------------
# 6. Plot by trained model
# ----------------------------------------
by_model = sensitivity.groupby(
    ["feature", "train_seed"]
).apply(
    lambda g: np.average(
        g["mean_scaled_abs_gradient"],
        weights=g["observations"],
    ),
    include_groups=False,
).unstack()

ax = by_model.reindex(
    [FEATURES[j] for j in CONTINUOUS]
).plot.bar(figsize=(11, 5), rot=20)

ax.set_ylabel("Mean scaled absolute gradient")
ax.set_title("State Sensitivity Across Trained DQN Models")
ax.legend(title="Training seed")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUT / "feature_sensitivity_by_model.png",
    dpi=200,
)
plt.close()

print("\nExperiment 3 complete.")
print("Results saved in:", OUT)
