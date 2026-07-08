"""Graph nodes (demo_architecture/04 §1).

  load      read the goal/profile/log entries
  analyze   Layer A: deterministic state (weight shortfall at current pace)   — engine, no LLM
  project   Layer B: goal tracker (Monte Carlo bands + the 3 fixes)           — engine, no LLM
  synthesize Layer C: narrate the grounded numbers into the Momentum Card     — LLM (mock for now)

Only `synthesize` touches the model, and it is handed numbers it must not change.
"""
from __future__ import annotations

from datetime import date

from langchain_core.runnables import RunnableConfig

from engine import build_candidates, build_fixes, compute_shortfall, run_monte_carlo, tdee
from fdl.db import get_session
from llm import get_model
from repo import (annotate_weight_source, effective_goal_with_weight, goal_to_dict, load_dataset,
                  load_profile, min_source_confidence, persist_results, result_to_dict)


def _human_date(iso: str) -> str:
    return date.fromisoformat(iso).strftime("%b %Y")


def _tdee(s, goal) -> float:
    return tdee(load_profile(s), float(goal.current_weight))


def load_node(state: dict, config: RunnableConfig) -> dict:
    override = state.get("confidence_override")
    with get_session() as s:
        txns, _, goal = load_dataset(s)
        goal, weight_source = effective_goal_with_weight(s, goal)
        conf = override if override is not None else min_source_confidence(s, txns)
    return {"goal_id": goal.id, "goal": goal_to_dict(goal),
            "current_weight_source": weight_source,
            "retries": 0, "engine_results": {}, "data_confidence": conf,
            "thread_id": config["configurable"]["thread_id"]}


def analyze_node(state: dict) -> dict:
    with get_session() as s:
        txns, _, goal = load_dataset(s)
        goal, weight_source = effective_goal_with_weight(s, goal)
        sf = compute_shortfall(txns, goal, _tdee(s, goal))
        annotate_weight_source([sf], weight_source)
        persist_results(s, [sf])
        er = dict(state.get("engine_results", {}))
        er["shortfall"] = result_to_dict(sf)
        return {"engine_results": er}


def project_node(state: dict) -> dict:
    with get_session() as s:
        txns, _, goal = load_dataset(s)
        goal, weight_source = effective_goal_with_weight(s, goal)
        t = _tdee(s, goal)
        mc = run_monte_carlo(txns, goal, t)
        fixes = build_fixes(txns, goal, t)               # instant deterministic preview (Layer B)
        cands = build_candidates(txns, goal, t)          # the menu the LLM advisor ranks (Layer C)
        annotate_weight_source([mc, *fixes, *cands], weight_source)
        persist_results(s, [mc, *fixes, *cands])
        er = dict(state.get("engine_results", {}))
        er["montecarlo"] = result_to_dict(mc)
        er["fixes"] = [result_to_dict(f) for f in fixes]
        return {"engine_results": er, "candidates": [result_to_dict(c) for c in cands]}


def _menu(candidates: list) -> list:
    """Flatten the engine candidate menu into what the advisor needs to rank/coach — id (so a pick
    is traceable), label (carries its own numbers), the lever's impact, post-fix shortfall + odds."""
    menu = []
    for c in candidates:
        v = c["value_json"]
        impact = v.get("extra_deficit") or v.get("extra_days")
        menu.append({
            "id": c["id"], "label": v["label"], "lever": v["lever"],
            "impact": impact, "shortfall_after": v["shortfall_kg"],
            "prob_success": v["prob_success"],
        })
    return menu


def _context(goal: dict, er: dict, candidates: list,
             critic_feedback: list | None = None) -> dict:
    """The full grounded picture handed to Layer C. Every figure here is an engine output the
    critic already grounds (shortfall fields, MC bands/prob, per-candidate kg + prob) — so a richer
    narrative stays verifiable. The model RANKS/COACHES the candidate menu; it never computes or
    adds a number."""
    sf = er["shortfall"]["value_json"]
    mc = er["montecarlo"]["value_json"]
    return {
        "goal_label": goal["label"],
        "target_date_human": _human_date(goal["target_date"]),
        "shortfall": sf["shortfall_kg"],
        "daily_deficit": sf["daily_deficit"],       # current kcal/day pace
        "current_weight": sf["current_weight"],
        "target_weight": sf["target_weight"],
        "days_left": sf["days_left"],
        "prob_success": mc["prob_success"],
        "p10": mc["p10"], "p50": mc["p50"], "p90": mc["p90"],  # likely landing range (kg)
        # The grounded menu the advisor picks/ranks the top 3 from (Layer C job).
        "candidates": _menu(candidates),
        # On a retry the critic's reasons are fed back so a real model can correct itself.
        "critic_feedback": critic_feedback or [],
    }


def _claims(er: dict) -> list:
    """Every number the card states, linked to the EngineResult it came from (for the critic + the
    existing /provenance receipts endpoint) so each AI claim stays tappable."""
    sf, mc = er["shortfall"], er["montecarlo"]
    sfv, mcv = sf["value_json"], mc["value_json"]
    claims = [
        {"text_span": f"{sfv['shortfall_kg']:.1f} kg short",
         "numeric_value": sfv["shortfall_kg"], "engine_result_id": sf["id"]},
        {"text_span": f"{sfv['daily_deficit']} kcal/day deficit",
         "numeric_value": sfv["daily_deficit"], "engine_result_id": sf["id"]},
        {"text_span": f"likely landing {mcv['p10']:.1f}–{mcv['p90']:.1f} kg",
         "numeric_value": mcv["p50"], "engine_result_id": mc["id"]},
    ]
    for f in er["fixes"]:
        claims.append({
            "text_span": f["value_json"]["label"],
            "numeric_value": f["value_json"]["shortfall_kg"],
            "engine_result_id": f["id"],
        })
    return claims


def synthesize_node(state: dict) -> dict:
    # Produces a DRAFT only (card text + the advisor's ranked picks from the grounded menu).
    # Nothing is "published" until it clears the critic (publish) or a human approves it (hil_review).
    er = state["engine_results"]
    ctx = _context(state["goal"], er, state.get("candidates", []), state.get("critic_reasons"))
    out = get_model().advise(ctx)
    return {"draft_card": out["card_text"], "draft_actions": out.get("actions", []),
            "claims": _claims(er)}
