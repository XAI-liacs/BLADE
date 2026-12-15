import numpy as np


class CMAES:
    """Compact CMA-ES with restarts (numpy); the same algorithm as
    cmaes.cpp (Eigen), cmaes.rs (nalgebra) and cmaes.go (gonum)."""

    def __init__(self, budget, dim):
        self.budget = budget
        self.dim = dim
        self.rng = np.random.default_rng()

    def __call__(self, func):
        lb, ub = func.bounds.lb, func.bounds.ub
        while True:
            self._run(func, lb, ub)

    def _run(self, func, lb, ub):
        n = self.dim
        lam = 4 + int(3 * np.log(n))
        mu = lam // 2
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w /= w.sum()
        mueff = 1.0 / np.sum(w**2)
        cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        cs = (mueff + 2) / (n + mueff + 5)
        c1 = 2 / ((n + 1.3) ** 2 + mueff)
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
        damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
        chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))

        mean = lb + self.rng.random(n) * (ub - lb)
        sigma = 0.3 * float(np.max(ub - lb))
        pc, ps = np.zeros(n), np.zeros(n)
        B, D, C = np.eye(n), np.ones(n), np.eye(n)
        invsqrt = np.eye(n)
        evals, eigen_at = 0, 0
        while True:
            z = self.rng.standard_normal((lam, n))
            y = (z * D) @ B.T
            x = np.clip(mean + sigma * y, lb, ub)
            fit = np.array([func(xi) for xi in x])
            evals += lam
            order = np.argsort(fit)[:mu]
            old = mean
            mean = w @ x[order]
            yw = (mean - old) / sigma
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (invsqrt @ yw)
            hsig = np.linalg.norm(ps) / np.sqrt(
                1 - (1 - cs) ** (2 * evals / lam)
            ) / chin < 1.4 + 2 / (n + 1)
            pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
            art = (x[order] - old) / sigma
            C = (
                (1 - c1 - cmu) * C
                + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
                + cmu * (art.T * w) @ art
            )
            sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
            if evals - eigen_at > lam / (c1 + cmu) / n / 10:
                eigen_at = evals
                C = (C + C.T) / 2
                eig, B = np.linalg.eigh(C)
                D = np.sqrt(np.maximum(eig, 1e-20))
                invsqrt = B @ np.diag(1 / D) @ B.T
            if sigma * D.max() < 1e-12 or sigma * D.max() > 1e6:
                return
