"""Step-2 'done when': hero inputs -> 3.5 kg shortfall + stable bands + 3 fixes.

No DB: build the hero records in memory and run the engine directly.
"""
from engine import build_fixes, compute_shortfall, project, run_monte_carlo, tdee
from seed.hero_scenario import build_hero_records


def _hero():
    rec = build_hero_records()
    t = tdee(rec.profile, float(rec.goal.current_weight))
    return rec.transactions, rec.goal, t


def test_shortfall_is_exactly_3_5_kg():
    txns, goal, t = _hero()
    r = compute_shortfall(txns, goal, t)
    assert r.kind == "shortfall"
    assert r.value_json["shortfall_kg"] == 3.5
    assert r.value_json["daily_deficit"] == 189
    assert r.value_json["days_left"] == 183
    assert r.value_json["projected_weight"] == 75.5


def test_shortfall_links_to_source_log_entries():
    txns, goal, t = _hero()
    r = compute_shortfall(txns, goal, t)
    # every number must trace to logged meals/workouts
    assert r.source_txn_ids
    assert set(r.source_txn_ids).issubset({t.id for t in txns})
    # all logged entries (meals + workouts) feed the deficit
    assert len(r.source_txn_ids) == len(txns)


def test_montecarlo_is_deterministic_and_ordered():
    txns, goal, t = _hero()
    a = run_monte_carlo(txns, goal, t, seed=42)
    b = run_monte_carlo(txns, goal, t, seed=42)
    assert a.value_json == b.value_json  # same seed -> identical bands
    v = a.value_json
    assert v["p10"] < v["p50"] < v["p90"]
    assert 0.0 <= v["prob_success"] <= 1.0
    # the p50 projection should sit near the deterministic 75.5 kg
    assert abs(v["p50"] - 75.5) < 1.0
    assert abs(v["shortfall_p50_kg"] - 3.5) < 1.0


def test_three_fixes_each_close_the_gap():
    txns, goal, t = _hero()
    fixes = build_fixes(txns, goal, t)
    assert len(fixes) == 3
    levers = {f.value_json["lever"] for f in fixes}
    assert levers == {"eat_less", "move_more", "extend_date"}
    for f in fixes:
        assert f.kind == "fix_option"
        assert f.value_json["shortfall_kg"] <= 0.05  # gap is closed
    # eat-less needs ~148 kcal/day (3.5 kg over 183 days)
    eat = next(f for f in fixes if f.value_json["lever"] == "eat_less")
    assert eat.value_json["extra_deficit"] == 148


def test_project_returns_all_three():
    txns, goal, t = _hero()
    out = project(txns, goal, t)
    assert out["shortfall"].value_json["shortfall_kg"] == 3.5
    assert out["montecarlo"].kind == "montecarlo"
    assert len(out["fixes"]) == 3
