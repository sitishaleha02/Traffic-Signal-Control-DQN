class FixedTimeController:
    def __init__(self, cycle_steps=6):
        self.cycle_steps = cycle_steps

    def act(self, env):
        # Switch after configured green duration
        if env.green_elapsed >= self.cycle_steps:
            return 1

        return 0


class QueueBasedController:
    def __init__(self, threshold=3):
        self.threshold = threshold

    def act(self, env):
        # Respect min green constraint
        if env.green_elapsed < env.min_green:
            return 0

        current = env.phase
        opposing = 1 - current

        current_queue = env.queues[current]
        opposing_queue = env.queues[opposing]

        # Switch if the opposing queue is larger
        if opposing_queue > current_queue + self.threshold:
            return 1

        return 0