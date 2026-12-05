from traffic_env import TrafficEnv
from baselines import FixedTimeController, QueueBasedController


def evaluate(controller, seed=42):
    env = TrafficEnv(seed=seed)
    env.reset(seed=seed)

    for t in range(env.episode_steps):
        action = controller.act(env)
        state, reward, done, info = env.step(action)

        if done:
            break

    return {
        "waiting": env.total_waiting,
        "served": env.total_served,
        "switches": env.switches,
        "final_queues": env.queues.copy(),
    }


fixed = FixedTimeController(cycle_steps=6)
queue = QueueBasedController(threshold=3)

fixed_results = evaluate(fixed, seed=42)
queue_results = evaluate(queue, seed=42)

print("\n=== Baseline Comparison ===")

print("\nFixed-Time Controller")
for key, value in fixed_results.items():
    print(f"{key}: {value}")

print("\nQueue-Based Controller")
for key, value in queue_results.items():
    print(f"{key}: {value}")

assert fixed_results["switches"] > 0
assert queue_results["switches"] > 0

print("\nPASS: Both baseline controllers executed")