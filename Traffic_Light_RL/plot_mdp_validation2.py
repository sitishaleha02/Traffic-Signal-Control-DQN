
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from traffic_env import TrafficEnv

# ==========================================
# MDP Validation Settings
# ==========================================
STEPS = 10
SEED = 42

controllers = ["Keep NS Green", "Switch to EW"]

output_dir = Path("results/mdp_validation")
output_dir.mkdir(parents=True, exist_ok=True)


def run_simulator(actions):
    env = TrafficEnv()
    env.reset(seed=SEED, arrival_rates=[2.0, 2.0])

    # Same initial conditions
    env.queues[:] = [10, 20]
    env.phase = 0  # NS green
    env.green_elapsed = 3  # Switching allowed

    initial_queue = int(sum(env.queues))
    total_waiting = 0

    for action in actions:
        env.step(action)

        ns = int(env.queues[0])
        ew = int(env.queues[1])

        total_waiting += 5 * (ns + ew)

    final_queue = int(sum(env.queues))

    return initial_queue, final_queue, total_waiting


# Simulator A: Always keep NS green
actions_A = [0] * STEPS

# Simulator B: Switch to EW, then stay
actions_B = [1] + [0] * (STEPS - 1)

initial_A, final_A, cost_A = run_simulator(actions_A)
initial_B, final_B, cost_B = run_simulator(actions_B)

initial_cars = [initial_A, initial_B]
final_cars = [final_A, final_B]
waiting_cost = [cost_A, cost_B]

print("=== MDP Validation (10 Steps) ===")
print("Keep NS Green:", cost_A, "vehicle-seconds")
print("Switch to EW:", cost_B, "vehicle-seconds")
print("Final queues:", final_cars)


# ==========================================
# Figure 1: Cumulative Waiting Cost
# ==========================================
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    controllers,
    waiting_cost,
    width=0.5,
    color=["#8E44AD", "#16A085"]
)

ax.bar_label(bars, fmt="%.0f", padding=5)
ax.set_ylabel("Cumulative Waiting Cost (vehicle-seconds)")
ax.set_title("MDP Validation: Cumulative Waiting Cost (10 Steps)")
ax.set_ylim(0, max(waiting_cost) * 1.2)
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(output_dir / "waiting_cost_10_steps.png", dpi=300)
plt.show()


# ==========================================
# Figure 2: Initial vs Final Waiting Cars
# ==========================================
x = np.arange(len(controllers))
width = 0.3

fig, ax = plt.subplots(figsize=(8, 5))

bars1 = ax.bar(
    x - width / 2,
    initial_cars,
    width,
    label="Initial Queue",
    color="#A569BD"
)

bars2 = ax.bar(
    x + width / 2,
    final_cars,
    width,
    label="Final Queue",
    color="#16A085"
)

ax.bar_label(bars1, padding=4)
ax.bar_label(bars2, padding=4)

ax.set_xticks(x)
ax.set_xticklabels(controllers)
ax.set_ylabel("Number of Waiting Cars (NS + EW)")
ax.set_title("MDP Validation: Initial vs Final Queues (10 Steps)")
ax.set_ylim(0, max(initial_cars + final_cars) * 1.2)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(output_dir / "queue_comparison_10_steps.png", dpi=300)
plt.show()

print("\nGraphs saved to:", output_dir)
