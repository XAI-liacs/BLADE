"""Read one Modular CMA-ES rule set from the experiment CSV."""

import csv
import math
from pathlib import Path

RULES_PATH = Path(__file__).resolve().parents[2] / "28102026_rules_all.csv"


def load_rules(
    dimension: int,
    feature_set: str,
    variant: str,
    path: Path = RULES_PATH,
) -> dict[str, str]:
    """Return unit names and literal rules in spreadsheet order."""
    selection = (f"{dimension}D", feature_set, variant)
    rules = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["dimension"], row["feature_set"], row["variant"]) != selection:
                continue
            unit = row["unit"].strip()
            rule = row["rule"].strip()
            if not unit or not rule or unit in rules:
                raise ValueError(f"Invalid or duplicate unit {unit!r} in {selection}")
            rules[unit] = rule
    if not rules:
        raise ValueError(f"No rules for {selection} in {path}")
    return rules


FEATURE_SETS = ("highlevel", "ela", "combined")
RULE_VARIANTS = ("main", "pairwise", "main_pairwise", "configuration")
BINARY_CONDITIONS = {
    "basins >= low": "score_Basins",
    "homog. >= high": "score_Homogeneous",
}


def _resolve(rule: str, scores: dict, ela: dict) -> str:
    if rule.startswith("always "):
        return rule.removeprefix("always ")
    condition, _, branches = rule.removeprefix("IF ").partition(" THEN ")
    yes, _, no = branches.partition(" ELSE ")
    if not rule.startswith("IF ") or not yes or not no:
        raise ValueError(f"Malformed rule: {rule}")
    if condition in BINARY_CONDITIONS:
        key = BINARY_CONDITIONS[condition]
        score = scores.get(key)
        if score not in (0, 1):
            raise ValueError(f"Expected a binary {key}, got {score!r}")
        return yes if score == 1 else no

    feature, operator, threshold = condition.partition(" > ")
    if not operator:
        raise ValueError(f"Unsupported condition: {condition}")
    if feature not in ela or not math.isfinite(ela[feature]):
        raise ValueError(f"Missing or invalid ELA feature {feature}")
    return yes if ela[feature] > float(threshold) else no


def rule_prompt(
    variant: str, scores: dict, feature_set: str = "highlevel", ela: dict | None = None
) -> str:
    """Resolve the 30D rules, preserving joint decisions and full configurations."""
    rules = load_rules(30, feature_set, variant)
    lines = []
    for unit, rule in rules.items():
        choice = _resolve(rule, scores, ela or {})
        if unit == "configuration":
            lines.append(f"- Use {choice}.")
            continue
        names = unit.split(" + ")
        values = choice.split(", ")
        settings = ", ".join(
            f"{name}={value}" for name, value in zip(names, values, strict=True)
        )
        lines.append(f"- Use {settings}.")
    return "\n".join(lines)


ELA_FEATURES = (
    "lin_w_interact.adj_r2",
    "kurtosis",
    "h.max",
    "m0",
    "eps.max",
    "skewness",
)


def load_ela(path: Path, fids: list[int]) -> dict[int, dict[str, float]]:
    """Read one 30D row per function, on the scale used to train the rules."""
    measurements = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {"fid", *ELA_FEATURES}.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing ELA columns: {sorted(missing)}")
        for row in reader:
            if row.get("dimension", "30D") not in ("30D", "30"):
                continue
            fid = int(row["fid"])
            if fid not in fids:
                continue
            if fid in measurements:
                raise ValueError(f"Duplicate 30D ELA measurements for f{fid}")
            values = {}
            for key in ELA_FEATURES:
                value = float(row[key] or "nan")
                if not math.isfinite(value):
                    raise ValueError(f"Invalid {key} for f{fid}")
                values[key] = value
            measurements[fid] = values
    missing_fids = set(fids).difference(measurements)
    if missing_fids:
        raise ValueError(f"Missing 30D ELA measurements for {sorted(missing_fids)}")
    return measurements
