"""Deterministic fitness engine (demo_architecture/03).

The ONLY place fitness math happens. Pure functions, no LLM, no I/O beyond the canonical inputs
passed in. Every output is an EngineResult carrying value_json + formula + source_txn_ids +
(engine_version, seed) so it is reproducible and auditable. Same inputs + same seed -> same
outputs, always.

Model: weight change follows energy balance — burning ~7700 kcal nets ~1 kg. Each logged day has a
deficit = TDEE + workout burn - food intake. The mean daily deficit, projected over the days left,
gives the weight you're heading for; the gap to the goal weight is the shortfall.
"""
from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from fdl.models import EngineResult, Goal, Profile, Transaction

ENGINE_VERSION = "1.0.0"
DEMO_TODAY = date(2026, 6, 5)  # the demo's "now"; the engine owns this constant.
DEFAULT_SEED = 42
MC_RUNS = 10_000

KCAL_PER_KG = 7700.0           # energy to lose ~1 kg of body mass
MOVE_CAP = 600                 # realistic ceiling on extra daily exercise burn (kcal/day)

# Mifflin-St Jeor activity multipliers (BMR -> TDEE).
ACTIVITY_FACTORS = {
    "sedentary": 1.2, "light": 1.375, "moderate": 1.55, "very": 1.725, "extra": 1.9,
}

MEAL = "meal"        # food intake (kcal in)
WORKOUT = "workout"  # exercise burn (kcal out, on top of TDEE)


@dataclass(frozen=True)
class Levers:
    """A what-if delta applied to the base scenario (a 'fix' is one of these)."""
    delta_daily_deficit: Decimal = Decimal("0")  # +eat less / +move more (extra kcal/day)
    delta_days: int = 0                           # +push the event date out


# --- helpers -----------------------------------------------------------------

def days_between(a: date, b: date) -> int:
    return (b - a).days


def _kg(x: float) -> float:
    return round(float(x), 1)


def _kcal(x: float) -> int:
    return int(round(float(x)))


def mifflin_bmr(sex: str, weight_kg: float, height_cm: float, age: int) -> float:
    """Mifflin-St Jeor resting burn. Male/female differ by a constant (+5 / -161)."""
    base = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age
    return base + (5.0 if sex.lower().startswith("m") else -161.0)


def tdee(profile: Profile, weight_kg: float) -> float:
    """Maintenance calories = BMR x activity factor. The baseline daily burn the deficit builds on."""
    bmr = mifflin_bmr(profile.sex, weight_kg, profile.height_cm, profile.age)
    return bmr * ACTIVITY_FACTORS.get(profile.activity_level, 1.2)


def _deficit_basis(txns: list[Transaction], tdee_kcal: float):
    """Mean daily energy deficit from the logged days.

    Each logged day: deficit = TDEE + sum(workout burn) - sum(meal intake). A positive deficit
    means weight loss. Returns (mean_daily_deficit, [per-day deficits], source log-entry ids).
    """
    intake: dict[date, Decimal] = defaultdict(lambda: Decimal("0"))
    burn: dict[date, Decimal] = defaultdict(lambda: Decimal("0"))
    src: list[str] = []
    for t in txns:
        if t.category == MEAL:
            intake[t.date] += t.amount
            src.append(t.id)
        elif t.category == WORKOUT:
            burn[t.date] += t.amount
            src.append(t.id)
    days = sorted(set(intake) | set(burn))
    deficits = [tdee_kcal + float(burn[d]) - float(intake[d]) for d in days]
    mean_def = (sum(deficits) / len(deficits)) if deficits else 0.0
    return mean_def, deficits, src


# --- shortfall (deterministic) ----------------------------------------------

def compute_shortfall(txns: list[Transaction], goal: Goal, tdee_kcal: float,
                      levers: Levers = Levers()) -> EngineResult:
    mean_def, _, src = _deficit_basis(txns, tdee_kcal)
    eff_def = mean_def + float(levers.delta_daily_deficit)
    days_left = days_between(DEMO_TODAY, goal.target_date) + levers.delta_days
    current = float(goal.current_weight)
    target = float(goal.target_weight)
    loss_kg = eff_def * days_left / KCAL_PER_KG
    projected = current - loss_kg
    shortfall = max(0.0, projected - target)  # still above goal weight = short

    return EngineResult(
        goal_id=goal.id,
        kind="shortfall",
        value_json={
            "shortfall_kg": _kg(shortfall),
            "daily_deficit": _kcal(eff_def),
            "days_left": days_left,
            "projected_weight": _kg(projected),
            "target_weight": _kg(target),
            "current_weight": _kg(current),
        },
        formula="loss = mean_daily_deficit * days_left / 7700; "
                "projected = current_weight - loss; shortfall = max(0, projected - target_weight)",
        source_txn_ids=src,
        engine_version=ENGINE_VERSION,
        seed=None,
    )


# --- Monte Carlo goal tracker ------------------------------------------------

def run_monte_carlo(txns: list[Transaction], goal: Goal, tdee_kcal: float,
                    levers: Levers = Levers(), seed: int = DEFAULT_SEED) -> EngineResult:
    mean_def, deficits, src = _deficit_basis(txns, tdee_kcal)
    eff_mean = mean_def + float(levers.delta_daily_deficit)
    # Adherence variance from history (how much your daily deficit swings); fall back to 10% of the
    # mean when history is thin.
    stdev = float(statistics.stdev(deficits)) if len(deficits) >= 2 else abs(eff_mean) * 0.10
    days_left = days_between(DEMO_TODAY, goal.target_date) + levers.delta_days
    current = float(goal.current_weight)
    target = float(goal.target_weight)

    # Model PACE uncertainty, not independent daily noise: each run draws a sustained mean daily
    # deficit ~ Normal(mean, stdev) and projects it over the whole horizon. Summing IID daily
    # deficits would average out (CLT) and collapse the band to a near-point over months; the real
    # uncertainty in a weight goal is whether you hold the pace, which this captures — and the band
    # widens with a longer horizon, as it should.
    rng = random.Random(seed)
    projections = sorted(
        current - rng.gauss(eff_mean, stdev) * days_left / KCAL_PER_KG for _ in range(MC_RUNS)
    )

    def pct(p: float) -> float:
        return _kg(projections[int(p * (MC_RUNS - 1))])

    p10, p50, p90 = pct(0.10), pct(0.50), pct(0.90)  # ascending kg; p10 = lightest landing
    prob_success = sum(1 for v in projections if v <= target) / MC_RUNS  # at/under goal weight
    shortfall_p50 = _kg(max(0.0, p50 - target))

    return EngineResult(
        goal_id=goal.id,
        kind="montecarlo",
        value_json={
            "p10": p10, "p50": p50, "p90": p90,
            "prob_success": round(prob_success, 4),
            "shortfall_p50_kg": shortfall_p50,
            "runs": MC_RUNS, "daily_deficit_mean": _kcal(eff_mean),
            "daily_deficit_stdev": _kcal(stdev), "days_left": days_left,
        },
        formula=f"{MC_RUNS} seeded runs; each run draws one sustained daily deficit from "
                "Normal(deficit_mean, deficit_stdev), projects it across days_left, then reports "
                "percentiles of projected_weight + P(projected <= target_weight)",
        source_txn_ids=src,
        engine_version=ENGINE_VERSION,
        seed=seed,
    )


# --- the 3 fixes -------------------------------------------------------------

def _fix(label: str, lever: Levers, txns, goal, tdee_kcal, seed, extra: dict) -> EngineResult:
    sf = compute_shortfall(txns, goal, tdee_kcal, lever)
    mc = run_monte_carlo(txns, goal, tdee_kcal, lever, seed)
    value = {
        "label": label,
        "shortfall_kg": sf.value_json["shortfall_kg"],
        "daily_deficit": sf.value_json["daily_deficit"],
        "days_left": sf.value_json["days_left"],
        "prob_success": mc.value_json["prob_success"],
        **extra,
    }
    return EngineResult(
        goal_id=goal.id, kind="fix_option", value_json=value,
        formula="apply lever to the base scenario, then recompute shortfall + prob_success",
        source_txn_ids=sf.source_txn_ids, engine_version=ENGINE_VERSION, seed=seed,
    )


def _needed_deficit(short_kg: float, days_left: int) -> int:
    """Extra kcal/day that closes the gap over the remaining days (rounded up)."""
    if days_left <= 0 or short_kg <= 0:
        return 0
    return math.ceil(short_kg * KCAL_PER_KG / days_left)


def build_fixes(txns: list[Transaction], goal: Goal, tdee_kcal: float,
                seed: int = DEFAULT_SEED) -> list[EngineResult]:
    """Three levers that each close (or substantially reduce) the gap. Numbers, not guesses."""
    base = compute_shortfall(txns, goal, tdee_kcal)
    short = base.value_json["shortfall_kg"]
    days = base.value_json["days_left"]
    deficit = base.value_json["daily_deficit"]

    need = _needed_deficit(short, days)

    # A) eat less: cut intake by the kcal/day that closes the gap.
    fix_a = _fix(f"Eat {need} kcal/day less", Levers(delta_daily_deficit=Decimal(need)),
                 txns, goal, tdee_kcal, seed, {"lever": "eat_less", "extra_deficit": need})

    # B) move more: add exercise burn, capped at a realistic daily ceiling.
    move = min(need, MOVE_CAP)
    fix_b = _fix(f"Burn {move} kcal/day more", Levers(delta_daily_deficit=Decimal(move)),
                 txns, goal, tdee_kcal, seed, {"lever": "move_more", "extra_deficit": move})

    # C) move the date: extra days so the current pace reaches the goal weight.
    add_d = math.ceil(short * KCAL_PER_KG / deficit) if deficit > 0 and short > 0 else 0
    fix_c = _fix(f"Give yourself {add_d} more days", Levers(delta_days=add_d),
                 txns, goal, tdee_kcal, seed, {"lever": "extend_date", "extra_days": add_d})

    return [fix_a, fix_b, fix_c]


# --- candidate menu (for the LLM advisor; Layer C ranks/coaches these) --------

def build_candidates(txns: list[Transaction], goal: Goal, tdee_kcal: float,
                     seed: int = DEFAULT_SEED) -> list[EngineResult]:
    """A grounded MENU of levers for the LLM advisor to rank/coach from. Every option is a real
    engine computation — same auditing as build_fixes. The 'move more' option may only partially
    close the gap (capped at a realistic exercise ceiling); that's intentional, so the advisor has
    real trade-offs to reason about. The LLM never invents these numbers; it picks among them.
    On-track scenarios return an empty menu."""
    base = compute_shortfall(txns, goal, tdee_kcal)
    short = base.value_json["shortfall_kg"]
    if short <= 0:
        return []
    days = base.value_json["days_left"]
    deficit = base.value_json["daily_deficit"]
    need = _needed_deficit(short, days)

    out: list[EngineResult] = []
    if need > 0:
        out.append(_fix(f"Eat {need} kcal/day less", Levers(delta_daily_deficit=Decimal(need)),
                        txns, goal, tdee_kcal, seed, {"lever": "eat_less", "extra_deficit": need}))
        move = min(need, MOVE_CAP)
        out.append(_fix(f"Burn {move} kcal/day more", Levers(delta_daily_deficit=Decimal(move)),
                        txns, goal, tdee_kcal, seed, {"lever": "move_more", "extra_deficit": move}))
    add_d = math.ceil(short * KCAL_PER_KG / deficit) if deficit > 0 else 0
    if add_d > 0:
        out.append(_fix(f"Give yourself {add_d} more days", Levers(delta_days=add_d),
                        txns, goal, tdee_kcal, seed, {"lever": "extend_date", "extra_days": add_d}))
    return out


# --- convenience -------------------------------------------------------------

def project(txns: list[Transaction], goal: Goal, tdee_kcal: float,
            levers: Levers = Levers(), seed: int = DEFAULT_SEED) -> dict:
    """Everything the card/recalc needs in one call."""
    return {
        "shortfall": compute_shortfall(txns, goal, tdee_kcal, levers),
        "montecarlo": run_monte_carlo(txns, goal, tdee_kcal, levers, seed),
        "fixes": build_fixes(txns, goal, tdee_kcal, seed),
    }
