from traffic_env import TrafficEnv

env = TrafficEnv(seed=42)

state = env.reset(seed=42)

print("Initial state:", state)

for t in range(10):
    action = 1 if t == 5 else 0

    next_state, reward, done, info = env.step(action)

    print(
        f"Step {t + 1:2d} | "
        f"Action={action} | "
        f"Queues={info['queues']} | "
        f"Served={info['served']} | "
        f"Switch={info['switched']} | "
        f"Reward={reward:.1f}"
    )

print("\nTotal waiting:", env.total_waiting)
print("Total vehicles served:", env.total_served) 
print("\n=== Queue Conservation Test ===")

env = TrafficEnv(seed=42)
env.reset(seed=42)

passed = True

for t in range(120):
    old_queues = env.queues.copy()

    action = t % 7 == 0

    state, reward, done, info = env.step(int(action))

    expected = (
        old_queues
        - info["served"]
        + info["arrivals"]
    )

    if not (env.queues == expected).all():
        print(f"FAILED at step {t}")
        passed = False
        break

    if (env.queues < 0).any():
        print(f"Negative queue at step {t}")
        passed = False
        break

if passed:
    print("PASS: Queue conservation verified for 120 steps") 

print("\n=== Traffic Signal Timing Tests ===")

# TEST 1: Minimum green enforcement
env = TrafficEnv(seed=42)
env.reset(seed=42)

_, _, _, info = env.step(1)

assert info["switched"] is False
assert env.phase == 0

print("PASS: Cannot switch before minimum green")

# TEST 2: Switching after minimum green
env = TrafficEnv(seed=42)
env.reset(seed=42)

for _ in range(3):
    env.step(0)

_, _, _, info = env.step(1)

assert info["switched"] is True
assert env.phase == 1
assert env.switches == 1

print("PASS: Switching allowed after minimum green")

# TEST 3: No vehicles served during switching
assert (info["served"] == 0).all()

print("PASS: No vehicles served during lost time")

# TEST 4: Correct service direction after switching
_, _, _, info = env.step(0)

assert info["served"][0] == 0
assert info["served"][1] >= 0
assert env.phase == 1

print("PASS: Only active green direction can serve") 

import numpy as np

print("\n=== Reproducibility Test ===")

env1 = TrafficEnv(seed=42)
env2 = TrafficEnv(seed=42)

env1.reset(seed=42)
env2.reset(seed=42)

# Test 1: Identical arrival streams
assert np.array_equal(
    env1.arrival_stream,
    env2.arrival_stream
)

print("PASS: Identical seeds generate identical traffic")

# Test 2: Identical actions produce identical trajectories
for t in range(120):
    action = 1 if t % 10 == 0 else 0

    state1, reward1, done1, info1 = env1.step(action)
    state2, reward2, done2, info2 = env2.step(action)

    assert np.array_equal(state1, state2)
    assert reward1 == reward2
    assert np.array_equal(
        info1["queues"],
        info2["queues"]
    )

print("PASS: Identical actions produce identical trajectories")

# Test 3: Different seeds generate different traffic
env3 = TrafficEnv(seed=100)
env3.reset(seed=100)

assert not np.array_equal(
    env1.arrival_stream,
    env3.arrival_stream
)

print("PASS: Different seeds generate different traffic") 

print("\n=== Sequential Counterfactual Test ===")

# Same starting conditions and traffic arrivals
env_keep = TrafficEnv(seed=42)
env_switch = TrafficEnv(seed=42)

env_keep.reset(seed=42)
env_switch.reset(seed=42)

# Construct identical initial traffic conditions
for env in (env_keep, env_switch):
    env.queues = np.array([10, 20], dtype=int)
    env.phase = 0
    env.green_elapsed = 3

# Different first actions:
# A keeps NS green, B switches to EW green.
actions_keep = [0, 0, 0, 0, 0]
actions_switch = [1, 0, 0, 0, 0]

return_keep = 0.0
return_switch = 0.0

queue_history_keep = []
queue_history_switch = []

for t in range(5):
    _, reward_a, _, info_a = env_keep.step(
        actions_keep[t]
    )

    _, reward_b, _, info_b = env_switch.step(
        actions_switch[t]
    )

    return_keep += reward_a
    return_switch += reward_b

    queue_history_keep.append(info_a["queues"].copy())
    queue_history_switch.append(info_b["queues"].copy())

    print(
        f"Step {t+1} | "
        f"KEEP={info_a['queues']} | "
        f"SWITCH={info_b['queues']}"
    )

# Verify identical traffic arrival
assert np.array_equal(
    env_keep.arrival_stream,
    env_switch.arrival_stream
)

# Verify different actions lead to different trajectories
assert any(
    not np.array_equal(a, b)
    for a, b in zip(
        queue_history_keep,
        queue_history_switch
    )
)

print("\nKEEP cumulative reward:", return_keep)
print("SWITCH cumulative reward:", return_switch)

assert return_keep != return_switch

print("PASS: Different actions produce different trajectories")
print("PASS: Different actions produce different cumulative rewards")