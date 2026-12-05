from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from traffic_env import TrafficEnv
from train import make_scenario
from dqn_agent import DQNAgent

import bidirectional_estimator as bidir
import ew_sensor_estimator as ewmod

#use synthetic
bidir.NS_MODEL = "checkpoints/adaptive_arrival_ridge.npz"
ewmod.EW_MODEL = "checkpoints/synthetic_ew_arrival_ridge.npz"

OUT = Path("results/synthetic_failure_2026")
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_SEEDS = [42, 43, 44]
TEST_SEEDS = range(1000, 1050)
SCENARIOS = [
    "balanced",
    "asymmetric_NS",
    "asymmetric_EW",
    "rush_hour",
]

STEPS = 120

# Outages use half-open intervals [start, end).
CASES = {
    "normal": (None, None),
    "NS_failure": ((20, 100), None),
    "EW_failure": (None, (20, 100)),
    "both_failed": ((20, 100), (20, 100)),
    "sequential": ((20, 50), (50, 80)),
    "overlapping": ((20, 65), (45, 90)),
}


def missing(t, interval):
    return interval is not None and interval[0] <= t < interval[1]


def load_agent(seed):
    agent = DQNAgent(device="cpu")
    checkpoint = torch.load(
        f"checkpoints/dqn_seed{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )
    agent.policy_net.load_state_dict(
        checkpoint["policy_state_dict"]
    )
    agent.policy_net.eval()
    return agent


def run_episode(agent, scenario, seed, case, method="hybrid"):
    ns_out, ew_out = CASES[case]

    env = TrafficEnv(seed=seed)
    state = env.reset(
        seed=seed,
        arrival_rates=make_scenario(scenario, STEPS),
    )

    estimator = bidir.BidirectionalEstimator("adaptive")

    ns_errors = []
    ew_errors = []
    dqn_steps = 0
    fallback_steps = 0

    with torch.no_grad():
        for t in range(STEPS):
            ns_missing = missing(t, ns_out)
            ew_missing = missing(t, ew_out)

            observed = estimator.observe(
                state,
                t=t,
                ns_missing=ns_missing,
                ew_missing=ew_missing,
            )

            if not np.isfinite(observed).all():
                raise RuntimeError(
                    f"Invalid observation at t={t}, case={case}"
                )

            # Ground truth is used ONLY for offline evaluation.
            if ns_missing:
                ns_errors.append(
                    abs((float(observed[0]) -
                         float(state[0])) * 100.0)
                )
            if ew_missing:
                ew_errors.append(
                    abs((float(observed[1]) -
                         float(state[1])) * 100.0)
                )

            can_switch = env.green_elapsed >= env.min_green

            use_fixed = (
                method == "fixed_all"
                or (ns_missing and ew_missing)
            )

            if use_fixed:
                # Switch after at least 8 green steps.
                action = int(
                    can_switch and env.green_elapsed >= 8
                )
                fallback_steps += 1
            else:
                action = agent.select_action(
                    observed,
                    can_switch=can_switch,
                    epsilon=0.0,
                )
                dqn_steps += 1

            estimator.advance(
                action=action,
                phase=int(env.phase),
                can_switch=can_switch,
            )

            state, _, done, _ = env.step(action)
            if done:
                break

    return {
        "waiting": float(env.total_waiting),
        "served": int(env.total_served),
        "switches": int(env.switches),
        "ns_queue_mae": (
            float(np.mean(ns_errors)) if ns_errors else np.nan
        ),
        "ew_queue_mae": (
            float(np.mean(ew_errors)) if ew_errors else np.nan
        ),
        "dqn_steps": dqn_steps,
        "fallback_steps": fallback_steps,
    }


def main():
    torch.set_num_threads(1)

    rows = []

    for model_seed in TRAIN_SEEDS:
        print(f"\n=== Original DQN seed {model_seed} ===", flush=True)
        agent = load_agent(model_seed)

        for scenario in SCENARIOS:
            for case in CASES:
                for test_seed in TEST_SEEDS:
                    result = run_episode(
                        agent, scenario, test_seed, case
                    )
                    rows.append({
                        "model_seed": model_seed,
                        "scenario": scenario,
                        "test_seed": test_seed,
                        "case": case,
                        "method": "hybrid",
                        **result,
                    })

                print(
                    f"{scenario:15s} {case:15s} completed",
                    flush=True
                )

            # Always-fixed control reference on the
            # same traffic streams.
            for test_seed in TEST_SEEDS:
                result = run_episode(
                    agent, scenario, test_seed,
                    "normal", method="fixed_all"
                )
                rows.append({
                    "model_seed": model_seed,
                    "scenario": scenario,
                    "test_seed": test_seed,
                    "case": "fixed_all",
                    "method": "fixed_all",
                    **result,
                })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT / "synthetic_failure_results.csv",
        index=False
    )

    summary = df.groupby("case", as_index=False).agg(
        waiting=("waiting", "mean"),
        served=("served", "mean"),
        switches=("switches", "mean"),
        ns_queue_mae=("ns_queue_mae", "mean"),
        ew_queue_mae=("ew_queue_mae", "mean"),
        fallback_steps=("fallback_steps", "mean"),
    )

    summary.to_csv(
        OUT / "synthetic_failure_summary.csv",
        index=False
    )

    print("\n=== SYNTHETIC FAILURE SUMMARY ===")
    print(summary.round(2).to_string(index=False))

    order = [
        "normal", "NS_failure", "EW_failure",
        "both_failed", "sequential", "overlapping",
        "fixed_all",
    ]

    plot_df = summary.set_index("case").loc[order]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(
        plot_df.index,
        plot_df["waiting"],
    )
    ax.set_ylabel("Average cumulative waiting (vehicle-seconds)")
    ax.set_title("Synthetic Sensor-Failure Evaluation")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()

    fig.savefig(
        OUT / "synthetic_failure_waiting_comparison.png",
        dpi=200,
    )
    plt.close(fig)

    print("\nSaved all results to:", OUT)


if __name__ == "__main__":
    main()
