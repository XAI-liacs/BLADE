"""A stand-in for an LLM, to produce demo results without a model or API key.

It writes differential evolution variants from a template: a random simple
one for a new algorithm, and a changed copy when the prompt contains an
algorithm it wrote before. The scores of the demo experiment are real
evaluations of this code, but they say nothing about LLMs or methods.
"""

import random

from iohblade.llm import LLM

TEMPLATE = '''import numpy as np

class {name}:
    def __init__(self, budget=10000, dim=10, pop_size={pop}, F={F}, CR={CR}):
        self.budget = budget
        self.dim = dim
        self.pop_size = pop_size
        self.F = F
        self.CR = CR

    def __call__(self, func):
        lb, ub = -5.0, 5.0
        pop = np.random.uniform(lb, ub, (self.pop_size, self.dim))
{opposition}        fit = np.array([func(x) for x in pop])
        evals = self.pop_size
{setup}        while evals < self.budget:
            for i in range(self.pop_size):
                if evals >= self.budget:
                    break
                a, b, c = pop[np.random.choice(self.pop_size, 3, replace=False)]
                best = pop[np.argmin(fit)]
{params}                mutant = {mutant}
{bounds}                mask = np.random.rand(self.dim) < CR
                mask[np.random.randint(self.dim)] = True
                trial = np.where(mask, mutant, pop[i])
                f = func(trial)
                evals += 1
                if f <= fit[i]:
                    pop[i], fit[i] = trial, f
{success}{local}{restart}        k = np.argmin(fit)
        self.f_opt, self.x_opt = fit[k], pop[k]
        return self.f_opt, self.x_opt
'''

BLOCKS = {
    "opposition": """        # opposition-based initialisation: keep the half closest to the centre
        both = np.vstack([pop, -pop])
        pop = both[np.argsort(np.linalg.norm(both, axis=1))[: self.pop_size]]
""",
    "adaptive_setup": """        mF, mCR = self.F, self.CR
""",
    "adaptive_params": """                F = np.clip(np.random.normal(mF, 0.1), 0.1, 1.0)
                CR = np.clip(np.random.normal(mCR, 0.1), 0.0, 1.0)
""",
    "fixed_params": """                F, CR = self.F, self.CR
""",
    "adaptive_success": """                    mF = 0.9 * mF + 0.1 * F
                    mCR = 0.9 * mCR + 0.1 * CR
""",
    "reflect": """                mutant = np.where(mutant < lb, 2 * lb - mutant, mutant)
                mutant = np.where(mutant > ub, 2 * ub - mutant, mutant)
                mutant = np.clip(mutant, lb, ub)
""",
    "clip": """                mutant = np.clip(mutant, lb, ub)
""",
    "local": """            # local search around the best solution
            k = np.argmin(fit)
            step = 0.5 * np.std(pop, axis=0) + 1e-12
            for _ in range(min(3, self.budget - evals)):
                x = np.clip(pop[k] + step * np.random.randn(self.dim), lb, ub)
                f = func(x)
                evals += 1
                if f < fit[k]:
                    pop[k], fit[k] = x, f
""",
    "restart": """            # restart all but the best when the population has converged
            if np.std(fit) < 1e-8 and evals + self.pop_size < self.budget:
                k = np.argmin(fit)
                keep, f_keep = pop[k].copy(), fit[k]
                pop = np.random.uniform(lb, ub, pop.shape)
                fit = np.array([func(x) for x in pop])
                evals += self.pop_size
                pop[0], fit[0] = keep, f_keep
""",
}
MUTANTS = {
    "Rand": "a + F * (b - c)",
    "Best": "best + F * (b - c)",
    "CurrentToBest": "pop[i] + F * (best - pop[i]) + F * (b - c)",
}
FEATURES = {
    "opposition": ("Opposition", "opposition-based initialisation"),
    "adaptive": ("Adaptive", "success-based adaptation of F and CR"),
    "reflect": ("Reflecting", "reflection at the bounds"),
    "local": ("Memetic", "a local search around the best solution"),
    "restart": ("Restart", "restarts after convergence"),
}


def render(g: dict) -> tuple[str, str]:
    """The code and the one-line description of a variant."""
    on = [k for k in FEATURES if g[k]]
    name = "".join(FEATURES[k][0] for k in on) + g["mutant"] + "DE"

    def block(feature, key=None):
        return BLOCKS[key or feature] if g[feature] else ""

    code = TEMPLATE.format(
        name=name,
        pop=g["pop"],
        F=round(g["F"], 2),
        CR=round(g["CR"], 2),
        mutant=MUTANTS[g["mutant"]],
        opposition=block("opposition"),
        setup=block("adaptive", "adaptive_setup"),
        params=BLOCKS["adaptive_params" if g["adaptive"] else "fixed_params"],
        success=block("adaptive", "adaptive_success"),
        bounds=BLOCKS["reflect" if g["reflect"] else "clip"],
        local=block("local"),
        restart=block("restart"),
    )
    if g["bug"]:  # LLMs make mistakes too
        code = code.replace("evals = self.pop_size", "evals = self.popsize", 1)
    extras = ", ".join(FEATURES[k][1] for k in on) or "fixed parameters"
    return code, f"Differential evolution ({g['mutant']} mutation) with {extras}."


class ScriptedLLM(LLM):
    """Answers every prompt with a differential evolution variant."""

    def __init__(self, model="scripted-demo", **kwargs):
        super().__init__("", model, None, **kwargs)
        self.known = {}

    def _new(self) -> dict:
        g = {k: random.random() < 0.15 for k in FEATURES}
        return g | {
            "pop": random.choice([20, 40, 60, 80, 100]),
            "F": random.uniform(0.3, 1.0),
            "CR": random.uniform(0.1, 0.95),
            "mutant": random.choice(["Rand", "Rand", "Best", "CurrentToBest"]),
        }

    def _change(self, g: dict) -> dict:
        g = dict(g)
        if random.random() < 0.45:
            k = random.choice(list(FEATURES))
            g[k] = not g[k] if random.random() < 0.3 else True
        if random.random() < 0.15:
            g["mutant"] = random.choice(list(MUTANTS))
        g["pop"] = max(8, int(g["pop"] * random.uniform(0.7, 1.25)))
        g["F"] = min(1.0, max(0.1, g["F"] + random.gauss(0, 0.1)))
        g["CR"] = min(1.0, max(0.05, g["CR"] + random.gauss(0, 0.12)))
        return g

    def _query(self, session, **kwargs):
        prompt = "\n".join(m["content"] for m in session)
        parents = [g for code, g in self.known.items() if code.strip() in prompt]
        g = self._change(parents[-1]) if parents else self._new()
        g["bug"] = random.random() < 0.08
        code, description = render(g)
        self.known[code] = g
        return f"# Description: {description}\n# Code:\n```python\n{code}```\n"

    def get_config(self):
        return [{"model": self.model, "config": {}}]
