
import numpy as np

from queue_estimator import QueueDynamicsEstimator
from adaptive_queue_estimator import AdaptiveQueueEstimator


EW_MODEL = (
    "checkpoints/sathorn_ew_adaptive_arrival_ridge.npz"
)


class EWSensorEstimator:
    """
    Reuse the existing single-approach estimator
    to estimate missing EW sensor observations.

    Original observation:
      [queue_NS, queue_EW, phase, elapsed,
       arrival_NS, arrival_EW]

    Phase: 0 = NS, 1 = EW
    """

    def __init__(self, method="adaptive"):
        self.method = method

        if method == "adaptive":
            self.backend = AdaptiveQueueEstimator(
                model_path=EW_MODEL
            )
        elif method == "dynamics":
            self.backend = QueueDynamicsEstimator(
                service_capacity=5
            )
        else:
            raise ValueError(method)

    @staticmethod
    def swap(state):
        src = np.asarray(
            state, dtype=np.float32
        )
        out = src.copy()

        out[[0, 1]] = src[[1, 0]]
        out[[4, 5]] = src[[5, 4]]

        # Reverse the active phase as well.
        out[2] = 1.0 - src[2]

        return out

    def observe(self, state, missing=False, t=None):
        sensor_input = np.asarray(
            state, dtype=np.float32
        ).copy()

        if missing:
            # EW measurements are unavailable.
            sensor_input[[1, 5]] = np.nan

        swapped = self.swap(sensor_input)

        if self.method == "adaptive":
            estimated = self.backend.observe(
                swapped,
                missing=missing,
                t=t,
            )
        else:
            estimated = self.backend.observe(
                swapped,
                missing=missing,
            )

        # Restore the original NS/EW ordering
        # expected by the Sathorn DQN.
        return self.swap(estimated)

    def advance(self, action, phase, can_switch):
        self.backend.predict_next(
            action=action,
            phase=1 - int(phase),
            can_switch=can_switch,
        )
