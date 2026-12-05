from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from traffic_env import TrafficEnv
from train import make_scenario
from adaptive_queue_estimator import make_features, SCENARIOS

OUT = Path("results/synthetic_failure_2026")
OUT.mkdir(parents=True, exist_ok=True)

MODEL = Path("checkpoints/synthetic_ew_arrival_ridge.npz")


def generate_ew_examples(first_seed, episodes):
    rng = np.random.default_rng(first_seed)
    features, targets, ages = [], [], []

    for i in range(episodes):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        seed = first_seed + i

        start = int(rng.integers(10, 71))
        length = int(rng.choice([12, 30, 60, 100]))

        env = TrafficEnv(seed=seed)
        state = env.reset(
            seed=seed,
            arrival_rates=make_scenario(scenario, 120)
        )

        last_ew = 0.0
        last_ns = 0.0

        for t in range(120):
            if t < start:
                last_ew = max(0.0, float(state[5]) * 10.0)
                last_ns = max(0.0, float(state[4]) * 10.0)

            elif t < start + length:
                age = t - start + 1
                current_ns = max(0.0, float(state[4]) * 10.0)

                features.append(
                    make_features(
                        last_ew, last_ns, current_ns, age, t
                    )
                )
                targets.append(max(0.0, float(state[5]) * 10.0))
                ages.append(age)

            can_switch = env.green_elapsed >= env.min_green
            action = int(can_switch and t % 8 == 0)
            state, _, done, _ = env.step(action)

            if done:
                break

    return (
        np.asarray(features, dtype=np.float64),
        np.asarray(targets, dtype=np.float64),
        np.asarray(ages, dtype=np.int32)
    )


print("Generating EW training data...")
X, y, _ = generate_ew_examples(6000, 480)

print("Generating EW validation data...")
X_val, y_val, ages_val = generate_ew_examples(7000, 120)

mean = X.mean(axis=0)
std = X.std(axis=0)
std = np.where(std < 1e-8, 1.0, std)

design = np.column_stack([
    (X - mean) / std,
    np.ones(len(X))
])

alpha = 30.0
penalty = np.eye(design.shape[1])
penalty[-1, -1] = 0.0

weights = np.linalg.solve(
    design.T @ design + alpha * penalty,
    design.T @ y
)


def predict(data):
    return np.clip(
        ((data - mean) / std) @ weights[:-1] + weights[-1],
        0.0, 10.0
)


val_pred = predict(X_val)
age_rmse = []

for low, high in [(1, 12), (13, 60), (61, 100)]:
    mask = (ages_val >= low) & (ages_val <= high)
    rmse = np.sqrt(
        np.mean((val_pred[mask] - y_val[mask]) ** 2)
    )
    age_rmse.append(rmse)

np.savez_compressed(
    MODEL,
    mean=mean,
    std=std,
    weights=weights,
    validation_rmse=np.asarray(age_rmse)
)

# Independent synthetic test data
print("Generating unseen EW test data...")
X_test, actual, _ = generate_ew_examples(9000, 120)
predicted = predict(X_test)

mae = np.mean(np.abs(actual - predicted))
rmse = np.sqrt(np.mean((actual - predicted) ** 2))

print(f"EW arrival-rate MAE:  {mae:.4f}")
print(f"EW arrival-rate RMSE: {rmse:.4f}")
print("Unit: vehicles per 5-second step")

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(actual, predicted, alpha=0.15, s=9)
ax.plot([0, 10], [0, 10], "--", label="Perfect prediction")
ax.set(
    xlabel="Actual EW arrival rate",
    ylabel="Predicted EW arrival rate",
    title=f"Synthetic EW Ridge Regression\n"
          f"MAE={mae:.3f}, RMSE={rmse:.3f}"
)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "ridge_EW_actual_vs_predicted.png", dpi=200)
plt.close(fig)

n = min(60, len(actual))
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(actual[:n], label="Actual")
ax.plot(predicted[:n], label="Predicted")
ax.set(
    xlabel="Held-out outage sample",
    ylabel="Vehicles per 5-second step",
    title="EW Arrival-Rate Estimation"
)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "ridge_EW_prediction_series.png", dpi=200)
plt.close(fig)

np.savetxt(
    OUT / "ridge_EW_metrics.csv",
    [[mae, rmse]],
    delimiter=",",
    header="MAE,RMSE",
    comments=""
)

print("Saved model:", MODEL)
print("Saved graphs and metrics:", OUT)
