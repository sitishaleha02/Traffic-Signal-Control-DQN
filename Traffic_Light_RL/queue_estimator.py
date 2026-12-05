
import numpy as np


class QueueDynamicsEstimator:
    """
    Estimates missing NS queue measurements.

    Uses only:
    - previously observed queue and arrival estimates
    - previously selected signal actions
    - known signal phase and service capacity

    Never reads the simulator's hidden queue.
    """

    def __init__(self, service_capacity=5):
        self.service_capacity = service_capacity
        self.q_hat = 0.0
        self.arrival_hat = 0.0
        self.initialized = False

    def observe(self, observation, missing=False):
        observation = np.asarray(
            observation, dtype=np.float32
        ).copy()

        if not missing:
            # Original DQN observation normalization:
            # queue / 100, recent arrivals / 10
            self.q_hat = max(0.0, float(observation[0]) * 100)
            self.arrival_hat = max(
                0.0, float(observation[4]) * 10
            )
            self.initialized = True
        elif not self.initialized:
            raise RuntimeError(
                "Estimator needs one valid observation first."
            )

        observation[0] = self.q_hat / 100.0
        observation[4] = self.arrival_hat / 10.0

        return observation

    def predict_next(self, action, phase, can_switch):
        """
        Predict the NS queue for the next time step.

        An accepted switch consumes one lost-time step,
        so no vehicles are served during that step.
        """
        if not self.initialized:
            return

        switching = (action == 1 and can_switch)

        if switching or int(phase) != 0:
            departures = 0.0
        else:
            departures = min(
                self.q_hat, self.service_capacity
            )

        self.q_hat = (
            max(0.0, self.q_hat - departures)
            + self.arrival_hat
        )
