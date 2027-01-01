"""A stand-in for an LLM that writes circle packing heuristics.

Like scripted_llm.py, but for the `circle_packing` problem of episode 1. A
new algorithm is a random, mostly simple variant; an algorithm in the prompt
is changed, and two are combined. The scores are real evaluations of this
code, but they say nothing about LLMs or methods.
"""

import random

from iohblade.llm import LLM

TEMPLATE = '''import numpy as np

class {name}:
    def __init__(self, container, candidate_radii, tolerance):
        self.cx, self.cy, self.R = container
        self.radii = sorted(set(candidate_radii), reverse=True)
        self.gap = tolerance + 1e-9
        self.rng = np.random.default_rng({seed})

    def order(self, radii):
        {order}

    def fits(self, points, r, placed):
        """Which centres keep a circle of radius r inside and apart."""
        ok = np.hypot(points[:, 0], points[:, 1]) <= self.R - r - self.gap
        for x, y, r2 in placed:
            d = np.hypot(points[:, 0] - x, points[:, 1] - y)
            ok &= d >= r + r2 + self.gap
        return ok

    def positions(self, r, placed):
{positions}

    def pack(self, placed):
        used = {{c[2] for c in placed}}
        for r in self.order([r for r in self.radii if r not in used]):
            points = self.positions(r, placed)
            points = points[self.fits(points, r, placed)]
            if len(points):
                k = {choose}
                placed = placed + [(points[k, 0], points[k, 1], r)]
        return placed

    def area(self, circles):
        return sum(np.pi * r**2 for _, _, r in circles)

    def __call__(self):
        best = self.pack([])
{restart}{repair}        return [[x + self.cx, y + self.cy, r] for x, y, r in best]
'''

ORDERS = {
    "random": "return list(self.rng.permutation(radii))",
    "greedy": "return sorted(radii, reverse=True)",
    "noisy": ("return sorted(radii, key=lambda r: -r * self.rng.uniform({noise}, 1))"),
}
SAMPLE = """        # random centres inside the container
        rho = (self.R - r) * np.sqrt(self.rng.random({trials}))
        phi = 2 * np.pi * self.rng.random({trials})
        return np.column_stack([rho * np.cos(phi), rho * np.sin(phi)])"""
TANGENT = """        # centres that touch two circles, or one circle and the container
        if not placed:
            phi = 2 * np.pi * self.rng.random()
            d = self.R - r - 2 * self.gap
            return np.array([[d * np.cos(phi), d * np.sin(phi)]])
        c = np.array([(0, 0, self.R - r - 2 * self.gap)]
                     + [(x, y, r2 + r + 2 * self.gap) for x, y, r2 in placed])
        i, j = np.triu_indices(len(c), 1)
        delta = c[j, :2] - c[i, :2]
        d = np.hypot(delta[:, 0], delta[:, 1]) + 1e-15
        a = (c[i, 2] ** 2 - c[j, 2] ** 2 + d**2) / (2 * d)
        h2 = c[i, 2] ** 2 - a**2
        keep = h2 >= 0
        i, a, d, h = i[keep], a[keep], d[keep], np.sqrt(h2[keep])
        u = delta[keep] / d[:, None]
        mid = c[i, :2] + a[:, None] * u
        side = h[:, None] * np.column_stack([-u[:, 1], u[:, 0]])
        return np.vstack([mid + side, mid - side])"""
CHOICES = {
    "first": "0",
    "edge": "np.argmax(np.hypot(points[:, 0], points[:, 1]))",
    "centre": "np.argmin(np.hypot(points[:, 0], points[:, 1]))",
}
RESTART = """        for _ in range({restarts}):  # keep the best of several packings
            best = max(best, self.pack([]), key=self.area)
"""
REPAIR = """        for _ in range({repairs}):  # remove some circles and refill
            keep = self.rng.random(len(best)) > {remove}
            trial = self.pack([c for c, k in zip(best, keep) if k])
            if self.area(trial) >= self.area(best):
                best = trial
"""


def render(g: dict) -> tuple[str, str]:
    """The code and the one-line description of a variant."""
    name = (
        ("MultiStart" if g["restart"] else "")
        + ("RuinRecreate" if g["repair"] else "")
        + {"random": "Random", "greedy": "Greedy", "noisy": "Noisy"}[g["order"]]
        + ("Tangent" if g["tangent"] else "Sampling")
        + "Packer"
    )
    code = TEMPLATE.format(
        name=name,
        seed=g["seed"],
        order=ORDERS[g["order"]].format(noise=round(g["noise"], 2)),
        positions=TANGENT if g["tangent"] else SAMPLE.format(trials=g["trials"]),
        choose=CHOICES[g["choose"]],
        restart=RESTART.format(restarts=g["restarts"]) if g["restart"] else "",
        repair=(
            REPAIR.format(repairs=g["repairs"], remove=round(g["remove"], 2))
            if g["repair"]
            else ""
        ),
    )
    if g["bug"] == "name":  # LLMs make mistakes too
        code = code.replace("best = self.pack([])", "best = self.packing([])", 1)
    elif g["bug"] == "overlap":
        code = code.replace("d >= r + r2 + self.gap", "d >= r + self.gap", 1)
    order = {
        "random": "in random order",
        "greedy": "from large to small",
        "noisy": "from large to small with some noise",
    }[g["order"]]
    where = "touching positions" if g["tangent"] else "random positions"
    extras = [
        text
        for key, text in (
            ("restart", "several restarts"),
            ("repair", "ruin and recreate"),
        )
        if g[key]
    ]
    text = f"Places the circles {order} at {where}"
    return code, text + (", with " + " and ".join(extras) if extras else "") + "."


class ScriptedPackingLLM(LLM):
    """Answers every prompt with a circle packing heuristic."""

    def __init__(self, model="scripted-demo", **kwargs):
        super().__init__("", model, None, **kwargs)
        self.known = {}

    def _new(self) -> dict:
        return {
            "order": random.choice(["random", "random", "greedy", "noisy"]),
            "noise": random.uniform(0.5, 0.95),
            "tangent": random.random() < 0.15,
            "trials": random.choice([50, 100, 200, 500]),
            "choose": random.choice(["first", "edge", "centre"]),
            "restart": random.random() < 0.15,
            "restarts": random.randint(5, 20),
            "repair": random.random() < 0.1,
            "repairs": random.randint(10, 40),
            "remove": random.uniform(0.15, 0.6),
        }

    def _change(self, g: dict) -> dict:
        g = dict(g)
        new = self._new()
        for key in ("noise", "choose", "order"):
            if random.random() < 0.3:
                g[key] = new[key]
        if random.random() < 0.4:
            g[random.choice(["tangent", "restart", "repair"])] = True
        for key, most in (("trials", 2000), ("restarts", 40), ("repairs", 120)):
            g[key] = min(most, int(g[key] * random.uniform(0.8, 1.8)))
        g["remove"] = min(0.8, max(0.1, g["remove"] + random.gauss(0, 0.1)))
        return g

    def _query(self, session, **kwargs):
        prompt = "\n".join(m["content"] for m in session)
        parents = [g for code, g in self.known.items() if code.strip() in prompt]
        if len(parents) > 1:
            a, b = parents[-2:]
            g = self._change({k: random.choice([a[k], b[k]]) for k in a})
        else:
            g = self._change(parents[0]) if parents else self._new()
        g["bug"] = random.choices(["", "name", "overlap"], [0.86, 0.06, 0.08])[0]
        g["seed"] = random.randrange(1000)
        code, description = render(g)
        self.known[code] = g
        return f"# Description: {description}\n# Code:\n```python\n{code}```\n"

    def get_config(self):
        return [{"model": self.model, "config": {}}]
