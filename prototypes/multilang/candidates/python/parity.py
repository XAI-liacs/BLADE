class ParityES:
    """Deterministic (1+1)-ES used to check that the native path scores
    exactly like the Python path. Same arithmetic (+, -, * only) in every
    language: SplitMix64, uniform from the top 53 bits, Irwin-Hall normal."""

    def __init__(self, budget, dim):
        self.budget = budget
        self.dim = dim
        self.state = 42
        # In 5-D the algorithm returns early, to cover correct_aoc.
        self.limit = budget // 3 + 7 if dim == 5 else -1
        self.calls = 0

    def _next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def _uniform(self):
        return float(self._next() >> 11) * 1.1102230246251565e-16

    def _normal(self):
        acc = 0.0
        for _ in range(12):
            acc += self._uniform()
        return acc - 6.0

    def __call__(self, func):
        lb = [float(v) for v in func.bounds.lb]
        ub = [float(v) for v in func.bounds.ub]
        x = [lb[i] + self._uniform() * (ub[i] - lb[i]) for i in range(self.dim)]
        fx = func(x)
        self.calls += 1
        sigma = 0.2 * (ub[0] - lb[0])
        while True:
            y = []
            for i in range(self.dim):
                v = x[i] + sigma * self._normal()
                y.append(min(max(v, lb[i]), ub[i]))
            fy = func(y)
            self.calls += 1
            if self.calls == self.limit:
                return
            if fy <= fx:
                x, fx = y, fy
                sigma = sigma * 1.5
            else:
                sigma = sigma * 0.9036020036098448
            if sigma < 1e-10:
                sigma = 1e-10
