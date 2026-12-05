
import numpy as np

from queue_estimator import QueueDynamicsEstimator
from adaptive_queue_estimator import AdaptiveQueueEstimator
from ew_sensor_estimator import EWSensorEstimator


NS_MODEL = (
    "checkpoints/sathorn_adaptive_arrival_ridge.npz"
)


class BidirectionalEstimator:
    """
    Unified estimator for NS and EW sensor failures.

    Observation:
    [q_NS, q_EW, phase, elapsed, arr_NS, arr_EW]

    method:
      "adaptive": learned estimator when one fails
      "dynamics": fixed queue dynamics for both

    Both-sensor failure:
      fixed dynamics until both sensors recover.
    """

    def __init__(self, method="adaptive"):
        if method not in ("adaptive", "dynamics"):
            raise ValueError(method)

        self.method = method

        self.fixed_ns = QueueDynamicsEstimator(
            service_capacity=5
        )
        self.fixed_ew = EWSensorEstimator("dynamics")

        if method == "adaptive":
            self.adaptive_ns = AdaptiveQueueEstimator(
                model_path=NS_MODEL
            )
            self.adaptive_ew = EWSensorEstimator(
                "adaptive"
            )
        else:
            self.adaptive_ns = None
            self.adaptive_ew = None

        self.last_output = None
        self.fallback_latched = False

    def observe(
        self,
        state,
        t,
        ns_missing=False,
        ew_missing=False,
    ):
        state = np.asarray(
            state, dtype=np.float32
        ).copy()

        if state.shape != (6,):
            raise ValueError("Expected six features")

        if (
            self.last_output is None
            and (ns_missing or ew_missing)
        ):
            raise RuntimeError(
                "Initial valid readings are required"
            )

        # Remove unavailable measurements BEFORE
        # passing anything to an estimator.
        if ns_missing:
            state[[0, 4]] = np.nan

        if ew_missing:
            state[[1, 5]] = np.nan

        # Use previous controller-available estimates
        # only as placeholders for masked channels.
        # These never contain current hidden values.
        safe = state.copy()

        if self.last_output is not None:
            if ns_missing:
                safe[[0, 4]] = self.last_output[[0, 4]]

            if ew_missing:
                safe[[1, 5]] = self.last_output[[1, 5]]

        if not np.isfinite(safe).all():
            raise RuntimeError(
                "Non-finite controller inputs"
            )

        # Maintain both fixed estimators continuously
        # for a consistent simultaneous-failure fallback.
        fixed_ns = self.fixed_ns.observe(
            safe, missing=ns_missing
        )

        fixed_ew = self.fixed_ew.observe(
            safe, missing=ew_missing, t=t
        )

        if ns_missing and ew_missing:
            self.fallback_latched = True

        if not ns_missing and not ew_missing:
            self.fallback_latched = False

        use_adaptive = (
            self.method == "adaptive"
            and not self.fallback_latched
        )

        if use_adaptive:
            estimated_ns = self.adaptive_ns.observe(
                safe, missing=ns_missing, t=t
            )

            estimated_ew = self.adaptive_ew.observe(
                safe, missing=ew_missing, t=t
            )
        else:
            estimated_ns = fixed_ns
            estimated_ew = fixed_ew

        result = safe.copy()

        if ns_missing:
            result[[0, 4]] = estimated_ns[[0, 4]]

        if ew_missing:
            result[[1, 5]] = estimated_ew[[1, 5]]

        if not np.isfinite(result).all():
            raise RuntimeError(
                "Invalid bidirectional estimate"
            )

        self.last_output = result.copy()

        return result

    def advance(self, action, phase, can_switch):
        self.fixed_ns.predict_next(
            action=action,
            phase=phase,
            can_switch=can_switch,
        )

        self.fixed_ew.advance(
            action=action,
            phase=phase,
            can_switch=can_switch,
        )

        if self.method == "adaptive":
            self.adaptive_ns.predict_next(
                action=action,
                phase=phase,
                can_switch=can_switch,
            )

            self.adaptive_ew.advance(
                action=action,
                phase=phase,
                can_switch=can_switch,
            )
