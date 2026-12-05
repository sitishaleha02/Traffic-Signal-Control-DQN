
from pathlib import Path
import numpy as np

from traffic_env import TrafficEnv
from train import make_scenario
from queue_estimator import QueueDynamicsEstimator


MODEL_PATH = Path(
    "checkpoints/adaptive_arrival_ridge.npz"
)

SCENARIOS = [
    "balanced",
    "asymmetric_NS",
    "asymmetric_EW",
    "rush_hour",
]


def make_features(last_ns, last_ew, current_ew, age, t):
    age_norm = min(age, 100) / 100.0
    time_norm = t / 120.0
    ew_change = current_ew - last_ew

    return np.array([
        last_ns,
        last_ew,
        current_ew,
        ew_change,
        age_norm,
        time_norm,
        time_norm ** 2,
        ew_change * age_norm,
        last_ns * age_norm,
    ], dtype=np.float64)


class AdaptiveQueueEstimator(QueueDynamicsEstimator):
    def __init__(self, model_path=MODEL_PATH):
        super().__init__(service_capacity=5)

        with np.load(model_path) as model:
            self.mean = model["mean"]
            self.std = model["std"]
            self.weights = model["weights"]
            self.validation_rmse = model["validation_rmse"]

        self.last_ns_rate = 0.0
        self.last_ew_rate = 0.0
        self.outage_age = 0

    def observe(self, observation, missing=False, t=None):
        state = np.asarray(
            observation, dtype=np.float32
        ).copy()

        if not missing:
            corrected = super().observe(
                state, missing=False
            )

            self.last_ns_rate = self.arrival_hat
            self.last_ew_rate = max(
                0.0, float(state[5]) * 10.0
            )
            self.outage_age = 0

            return corrected

        if not self.initialized:
            raise RuntimeError(
                "A valid observation is required first."
            )

        if t is None:
            raise ValueError(
                "Time step t is required during outages."
            )

        self.outage_age += 1

        # Mask unavailable NS fields before processing.
        state[[0, 4]] = np.nan

        current_ew_rate = max(
            0.0, float(state[5]) * 10.0
        )

        features = make_features(
            self.last_ns_rate,
            self.last_ew_rate,
            current_ew_rate,
            self.outage_age,
            t,
        )

        normalized = (
            features - self.mean
        ) / self.std

        predicted_arrivals = (
            normalized @ self.weights[:-1]
            + self.weights[-1]
        )

        self.arrival_hat = float(
            np.clip(predicted_arrivals, 0.0, 10.0)
        )

        return super().observe(
            state, missing=True
        )

    def estimated_uncertainty(self):
        if self.outage_age <= 12:
            index = 0
        elif self.outage_age <= 60:
            index = 1
        else:
            index = 2

        return float(self.validation_rmse[index])


def generate_examples(first_seed, episodes):
    rng = np.random.default_rng(first_seed)

    features = []
    targets = []
    ages = []

    for i in range(episodes):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        seed = first_seed + i

        start = int(rng.integers(10, 71))
        length = int(rng.choice([12, 30, 60, 100]))

        env = TrafficEnv(seed=seed)
        state = env.reset(
            seed=seed,
            arrival_rates=make_scenario(scenario, 120),
        )

        last_ns = 0.0
        last_ew = 0.0

        for t in range(120):
            if t < start:
                last_ns = max(
                    0.0, float(state[4]) * 10.0
                )
                last_ew = max(
                    0.0, float(state[5]) * 10.0
                )

            elif t < start + length:
                age = t - start + 1

                x = make_features(
                    last_ns,
                    last_ew,
                    max(0.0, float(state[5]) * 10.0),
                    age,
                    t,
                )

                # Supervised training label:
                # actual recent NS arrival-rate estimate
                # from the synthetic training simulator.
                y = max(
                    0.0, float(state[4]) * 10.0
                )

                features.append(x)
                targets.append(y)
                ages.append(age)

            can_switch = (
                env.green_elapsed >= env.min_green
            )

            # Simple fixed switching pattern for
            # collecting supervised training data.
            action = int(can_switch and t % 8 == 0)

            state, _, done, _ = env.step(action)

            if done:
                break

    return (
        np.asarray(features, dtype=np.float64),
        np.asarray(targets, dtype=np.float64),
        np.asarray(ages, dtype=np.int32),
    )


def train():
    print("Generating training samples...")

    X, y, _ = generate_examples(
        first_seed=6000,
        episodes=480,
    )

    print("Generating validation samples...")

    X_val, y_val, ages = generate_examples(
        first_seed=7000,
        episodes=120,
    )

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)

    X_norm = (X - mean) / std

    design = np.column_stack([
        X_norm,
        np.ones(len(X_norm)),
    ])

    # Ridge regression with unpenalized intercept.
    alpha = 30.0
    penalty = np.eye(design.shape[1])
    penalty[-1, -1] = 0.0

    weights = np.linalg.solve(
        design.T @ design + alpha * penalty,
        design.T @ y,
    )

    val_norm = (X_val - mean) / std

    prediction = np.clip(
        val_norm @ weights[:-1] + weights[-1],
        0.0,
        10.0,
    )

    # Existing estimator: last observed NS arrival rate.
    stale_prediction = X_val[:, 0]

    def metrics(pred, target):
        mae = np.mean(np.abs(pred - target))
        rmse = np.sqrt(np.mean((pred - target) ** 2))
        return mae, rmse

    stale_mae, stale_rmse = metrics(
        stale_prediction, y_val
    )
    model_mae, model_rmse = metrics(
        prediction, y_val
    )

    print("\n=== HELD-OUT ARRIVAL PREDICTION ===")
    print(
        f"Last-value: MAE={stale_mae:.4f}, "
        f"RMSE={stale_rmse:.4f}"
    )
    print(
        f"Adaptive:   MAE={model_mae:.4f}, "
        f"RMSE={model_rmse:.4f}"
    )

    age_rmse = []

    print("\n=== ERROR BY OUTAGE AGE ===")

    for low, high in [(1, 12), (13, 60), (61, 100)]:
        mask = (ages >= low) & (ages <= high)

        rmse = np.sqrt(
            np.mean(
                (prediction[mask] - y_val[mask]) ** 2
            )
        )

        age_rmse.append(rmse)

        print(
            f"Age {low:3d}-{high:3d}: "
            f"RMSE={rmse:.4f}"
        )

    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    np.savez_compressed(
        MODEL_PATH,
        mean=mean,
        std=std,
        weights=weights,
        validation_rmse=np.asarray(age_rmse),
    )

    print("\nPASS: Adaptive estimator trained")
    print("Saved:", MODEL_PATH)


if __name__ == "__main__":
    train()
