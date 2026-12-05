import numpy as np


class TrafficEnv:
    def __init__(
        self,
        episode_steps=120,
        step_seconds=5,
        service_capacity=5,
        min_green=3,
        seed=42,
    ):
        self.episode_steps = episode_steps
        self.step_seconds = step_seconds
        self.service_capacity = service_capacity
        self.min_green = min_green

        self.rng = np.random.default_rng(seed)

        self.arrival_rates = np.array([2.0, 2.0])
        self.arrival_stream = None

        self.reset()

    def reset(self, seed=None, arrival_rates=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if arrival_rates is not None:
            self.arrival_rates = np.array(
                arrival_rates, dtype=float
            )
        """
        self.arrival_stream = self.rng.poisson(
            lam=self.arrival_rates,
            size=(self.episode_steps, 2),
        )
        """ 
        rates = np.asarray(self.arrival_rates, dtype=float)
        if rates.shape not in (
            (2,),
            (self.episode_steps, 2),
        ):
            raise ValueError("Invalid arrival rate shape")

        if not np.isfinite(rates).all() or (rates < 0).any():
            raise ValueError("Arrival rates must be finite and nonnegative")

        self.arrival_stream = self.rng.poisson(
            lam=np.broadcast_to(
                rates,
                (self.episode_steps, 2)
            )
        )

        self.queues = np.array([0, 0], dtype=int)
        self.phase = 0  # 0 = NS, 1 = EW
        self.green_elapsed = 0
        self.t = 0

        self.total_waiting = 0
        self.total_served = 0
        self.switches = 0 
        
        self.recent_arrivals = np.zeros(2, dtype=np.float32)
        self.arrival_history = []

        return self._get_state()

    def _get_state(self):
        return np.array(
            [
                self.queues[0] / 100.0,
                self.queues[1] / 100.0,
                float(self.phase),
                min(self.green_elapsed, 20) / 20.0, 
                self.recent_arrivals[0]/10.0,
                self.recent_arrivals[1]/10.0,
                #self.green_elapsed / 20.0,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        if self.t >= self.episode_steps:
            raise RuntimeError("Episode already finished")

        if action not in (0, 1):
            raise ValueError("Action must be 0 or 1")

        switched = False

        if action == 1 and self.green_elapsed >= self.min_green:
            self.phase = 1 - self.phase
            self.green_elapsed = 0
            self.switches += 1
            switched = True

        served = np.array([0, 0], dtype=int)

        if not switched:
            served[self.phase] = min(
                self.queues[self.phase],
                self.service_capacity,
            )
            self.green_elapsed += 1

        arrivals = self.arrival_stream[self.t] 
        self.arrival_history.append(arrivals.copy())

        window = self.arrival_history[-5:]

        self.recent_arrivals = np.mean(
            window, axis=0
        ).astype(np.float32)

        self.queues = self.queues - served + arrivals

        waiting = int(self.queues.sum()) * self.step_seconds
        reward = -float(waiting)

        self.total_waiting += waiting
        self.total_served += int(served.sum())

        self.t += 1
        done = self.t >= self.episode_steps

        info = {
            "queues": self.queues.copy(),
            "served": served.copy(),
            "arrivals": arrivals.copy(),
            "switched": switched,
            "waiting": waiting,
            "total_waiting": self.total_waiting,
            "total_served": self.total_served,
            "switches": self.switches,
        }

        return self._get_state(), reward, done, info