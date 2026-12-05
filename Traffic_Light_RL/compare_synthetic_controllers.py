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

# Synthetic-trained estimators only
bidir.NS_MODEL = "checkpoints/adaptive_arrival_ridge.npz"
ewmod.EW_MODEL = "checkpoints/synthetic_ew_arrival_ridge.npz"

OUT = Path(
    "results/synthetic_failure_2026/controller_comparison"
)
OUT.mkdir(parents=True, exist_ok=True)

MODEL_SEEDS = [42, 43, 44]
TEST_SEEDS = range(1000, 1050)
SCENARIOS = [
    "balanced", "asymmetric_NS",
    "asymmetric_EW", "rush_hour"
]
CONTROLLERS = ["Hybrid DQN", "Queue-Based", "Fixed-Time"]
STEPS = 120
FIXED_GREEN = 8
QUEUE_THRESHOLD = 2  # Vehicles; verify against original baseline

# Half-open intervals [start, end)
FAILURES = {
    "Normal": (None, None),
    "NS Failure": ((20, 100), None),
    "EW Failure": (None, (20, 100)),
    "Both Failed": ((20, 100), (20, 100)),
    "Sequential": ((20, 50), (50, 80)),
    "Overlapping": ((20, 65), (45, 90)),
}

def missing(t, interval):
    return (
        interval is not None
        and interval[0] <= t < interval[1]
    )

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

def queue_action(observed, phase, can_switch):
    # DQN observations normalize queues by 100.
    queues = np.maximum(
        np.asarray(observed[:2], dtype=float) * 100.0,
        0.0,
    )
    green_q = queues[phase]
    red_q = queues[1 - phase]

    return int(
        can_switch
        and red_q > green_q + QUEUE_THRESHOLD
    )

def fixed_action(env):
    return int(
        env.green_elapsed >= env.min_green
        and env.green_elapsed >= FIXED_GREEN
    )

def run_episode(agent, scenario, seed, case, controller):
    ns_interval, ew_interval = FAILURES[case]

    env = TrafficEnv(seed=seed)
    state = env.reset(
        seed=seed,
        arrival_rates=make_scenario(scenario, STEPS)
    )

    # One independent estimator per episode.
    estimator = (
        None if controller == "Fixed-Time"
        else bidir.BidirectionalEstimator("adaptive")
    )

    fallback_steps = 0

    with torch.no_grad():
        for t in range(STEPS):
            ns_missing = missing(t, ns_interval)
            ew_missing = missing(t, ew_interval)
            both_missing = ns_missing and ew_missing

            can_switch = (
                env.green_elapsed >= env.min_green
            )

            if controller == "Fixed-Time":
                action = fixed_action(env)

            else:
                # Estimator masks unavailable sensor
                # fields internally.
                observed = estimator.observe(
                    state.copy(),
                    t=t,
                    ns_missing=ns_missing,
                    ew_missing=ew_missing,
                )

                if not np.isfinite(observed).all():
                    raise RuntimeError(
                        f"Non-finite observation: {case}, t={t}"
                    )

                if both_missing:
                    action = fixed_action(env)
                    fallback_steps += 1

                elif controller == "Hybrid DQN":
                    action = agent.select_action(
                        observed,
                        can_switch=can_switch,
                        epsilon=0.0,
                    )

                else:
                    action = queue_action(
                        observed,
                        int(env.phase),
                        can_switch,
                    )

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
        "fallback_steps": fallback_steps,
    }

def main():
    torch.set_num_threads(1)
    rows = []

    for model_seed in MODEL_SEEDS:
        agent = load_agent(model_seed)
        print(f"\n=== DQN model {model_seed} ===", flush=True)

        for scenario in SCENARIOS:
            for case in FAILURES:
                for seed in TEST_SEEDS:
                    for controller in CONTROLLERS:
                        result = run_episode(
                            agent, scenario, seed,
                            case, controller,
                        )

                        rows.append({
                            "model_seed": model_seed,
                            "scenario": scenario,
                            "test_seed": seed,
                            "failure": case,
                            "controller": controller,
                            **result,
                        })

                print(
                    f"{scenario:15s} | {case:13s} completed",
                    flush=True,
                )

    df = pd.DataFrame(rows)

    df.to_csv(
        OUT / "controller_comparison_raw.csv",
        index=False,
    )

    summary = (
        df.groupby(
            ["failure", "controller"], as_index=False
        )
        .agg(
            waiting=("waiting", "mean"),
            served=("served", "mean"),
            switches=("switches", "mean"),
        )
    )

    summary.to_csv(
        OUT / "controller_comparison_summary.csv",
        index=False,
    )

    print("\n=== CONTROLLER COMPARISON ===")

    order = list(FAILURES)
    pivot = summary.pivot(
        index="failure",
        columns="controller",
        values="waiting",
    ).loc[order, CONTROLLERS]

    print(pivot.round(2).to_string())

    # Requested grouped bar chart:
    # Six failure conditions x three controllers.
    x = np.arange(len(order))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, controller in enumerate(CONTROLLERS):
        ax.bar(
            x + (i - 1) * width,
            pivot[controller].values,
            width,
            label=controller,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=15)
    ax.set_ylabel(
        "Average cumulative waiting time (vehicle-seconds)"
    )
    ax.set_title(
        "Synthetic Sensor-Failure Controller Comparison"
    )
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        OUT / "controller_comparison.png",
        dpi=250,
    )
    plt.close(fig)

    # Additional scenario-specific summaries.
    by_scenario = (
        df.groupby(
            ["scenario", "failure", "controller"],
            as_index=False,
        )["waiting"].mean()
    )
    by_scenario.to_csv(
        OUT / "controller_comparison_by_scenario.csv",
        index=False,
    )

    print("\nSaved results to:", OUT)

if __name__ == "__main__":
    main()
