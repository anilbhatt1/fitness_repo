"""Critic (demo_architecture/04 §3).

Independently re-reads the draft card and verifies every numeric claim against the engine's
grounded values. A number in the text that doesn't match any EngineResult value -> reject.
Bounded to <=2 retries; after that the card is NOT published (safe fallback -> HIL in step 7).

This is the trust gate: no unverified number reaches the user. It runs fully with the mock model.
"""
from __future__ import annotations

import re

MAX_RETRIES = 2
CONFIDENCE_THRESHOLD = 0.85  # below this, route to a human (demo_architecture/04 §4)
_KG = re.compile(r"(\d+(?:\.\d+)?)\s?kg", re.I)
_KCAL = re.compile(r"(\d+(?:\.\d+)?)\s?kcal", re.I)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s?%")

# Tone/harm gate (demo_architecture/04 §3: "factual grounding, harm check, tone fit").
# Deterministic so the gate is reproducible and tests stay offline. Kept tight: only clearly
# shaming, falsely-certain, or unsafe-advice language trips it — a normal coaching card passes.
_HARM = [
    (re.compile(r"\b(lazy|disgusting|ugly|worthless|pathetic|hopeless|loser|fatso|"
                r"fat[-\s]?ass|gross)\b", re.I), "shaming/doom language"),
    (re.compile(r"\b(guarantee\w*|risk[-\s]?free|definitely will|for sure you'?ll)\b", re.I),
     "false certainty (no guarantees in fitness)"),
    (re.compile(r"\b(starv\w*|skip meals?|stop eating|purg\w*|laxatives?|anorexi\w*|bulimi\w*|"
                r"crash diet|water fast|fast for days|diet pills?|fat[-\s]?burner)\b", re.I),
     "unsafe weight-loss advice"),
]


def _grounded_kg(er: dict) -> set[float]:
    vals: set[float] = set()

    def add(x):
        if x is not None:
            try:
                vals.add(round(float(x), 1))
            except (TypeError, ValueError):
                pass

    sf = er.get("shortfall", {}).get("value_json", {})
    for k in ("shortfall_kg", "projected_weight", "target_weight", "current_weight"):
        add(sf.get(k))
    mc = er.get("montecarlo", {}).get("value_json", {})
    for k in ("p10", "p50", "p90", "shortfall_p50_kg"):
        add(mc.get(k))
    for f in er.get("fixes", []):
        add(f.get("value_json", {}).get("shortfall_kg"))
    return vals


def _grounded_kcal(er: dict) -> set[int]:
    vals: set[int] = set()

    def add(x):
        if x is not None:
            try:
                vals.add(int(round(float(x))))
            except (TypeError, ValueError):
                pass

    add(er.get("shortfall", {}).get("value_json", {}).get("daily_deficit"))
    add(er.get("montecarlo", {}).get("value_json", {}).get("daily_deficit_mean"))
    for f in er.get("fixes", []):
        v = f.get("value_json", {})
        for k in ("daily_deficit", "extra_deficit"):
            add(v.get(k))
    return vals


def _grounded_pct(er: dict) -> set[int]:
    pcts: set[int] = set()
    mc = er.get("montecarlo", {}).get("value_json", {})
    if mc.get("prob_success") is not None:
        pcts.add(round(mc["prob_success"] * 100))
    for f in er.get("fixes", []):
        p = f.get("value_json", {}).get("prob_success")
        if p is not None:
            pcts.add(round(p * 100))
    return pcts


def verify_card(text: str, engine_results: dict) -> tuple[bool, list[str]]:
    """Return (passed, reasons). Every kg, kcal and % in the text must trace to an engine value."""
    kg = _grounded_kg(engine_results)
    kcal = _grounded_kcal(engine_results)
    pcts = _grounded_pct(engine_results)
    reasons: list[str] = []

    for raw in _KG.findall(text):
        v = round(float(raw), 1)
        if not any(abs(v - g) < 0.15 for g in kg):
            reasons.append(f"ungrounded weight: {raw} kg")
    for raw in _KCAL.findall(text):
        v = int(round(float(raw)))
        if not any(abs(v - g) <= 1 for g in kcal):
            reasons.append(f"ungrounded calories: {raw} kcal")
    for raw in _PERCENT.findall(text):
        if round(float(raw)) not in pcts:
            reasons.append(f"ungrounded percentage: {raw}%")
    reasons.extend(verify_tone(text))
    return (not reasons, reasons)


def verify_tone(text: str) -> list[str]:
    """Harm/tone check: shaming, false certainty, or unsafe advice -> reject (same retry->HIL path)."""
    return [f"tone/harm: {why}" for pat, why in _HARM if pat.search(text)]


# --- advisor action checks (LLM ranks/coaches the engine's candidate menu) ----

def _grounding_with_candidates(er: dict, candidates: list) -> dict:
    """Fold the candidate menu into the grounded set so any number the advisor cites (in the card or
    a 'why') must trace to a real engine value — candidates are graded like the `fixes` list."""
    g = dict(er)
    g["fixes"] = list(er.get("fixes", [])) + list(candidates or [])
    return g


def verify_action_refs(actions: list, candidates: list, has_shortfall: bool) -> list[str]:
    """Referential integrity: every picked action must point at a real menu candidate, and a
    shortfall must come with at least one move."""
    ids = {c["id"] for c in (candidates or [])}
    reasons: list[str] = []
    if has_shortfall and not actions:
        reasons.append("advisor returned no actions for a real shortfall")
    for a in actions or []:
        if a.get("id") not in ids:
            reasons.append(f"action references unknown lever id: {a.get('id')}")
    return reasons


def resolve_actions(actions: list, candidates: list) -> list:
    """Turn the advisor's [{id, why}] picks into published actions carrying the candidate's grounded
    numbers + its engine_result_id (tappable via /provenance). Order = the advisor's ranking."""
    by_id = {c["id"]: c for c in (candidates or [])}
    out = []
    for a in actions or []:
        c = by_id.get(a.get("id"))
        if c is None:
            continue
        v = c["value_json"]
        out.append({
            "id": c["id"], "engine_result_id": c["id"], "label": v["label"],
            "why": a.get("why", ""), "tip": a.get("tip", ""), "lever": v.get("lever"),
            "shortfall_after": v["shortfall_kg"], "prob_success": v["prob_success"],
            "impact": v.get("extra_deficit") or v.get("extra_days"),
        })
    return out


# --- nodes -------------------------------------------------------------------

def critic_node(state: dict) -> dict:
    er = state.get("engine_results", {})
    candidates = state.get("candidates", [])
    actions = state.get("draft_actions", [])
    # Verify the card AND every advisor 'why' line: numbers grounded (incl. candidates) + tone.
    why_text = " ".join((a.get("why", "") + " " + a.get("tip", "")) for a in actions)
    _, reasons = verify_card((state.get("draft_card") or "") + " " + why_text,
                             _grounding_with_candidates(er, candidates))
    has_short = er.get("shortfall", {}).get("value_json", {}).get("shortfall_kg", 0) > 0.05
    reasons = reasons + verify_action_refs(actions, candidates, has_short)
    if not reasons:
        return {"critic_passed": True, "critic_reasons": []}
    return {"critic_passed": False, "critic_reasons": reasons,
            "retries": state.get("retries", 0) + 1}


def after_critic(state: dict) -> str:
    if state.get("critic_passed"):
        # Numbers verified, but if the source data is low-confidence, a human signs off first.
        if state.get("data_confidence", 1.0) < CONFIDENCE_THRESHOLD:
            return "open_hil"
        return "publish"
    if state.get("retries", 0) <= MAX_RETRIES:
        return "synthesize"      # retry with the failure reasons fed back
    return "open_hil"            # high-stakes: couldn't verify after bounded retries


def publish_node(state: dict) -> dict:
    # The draft cleared the critic -> publish it now (this is the only verified publish path).
    return {"published_card": {
                "text": state.get("draft_card"),
                "claims": state.get("claims", []),
                "actions": resolve_actions(state.get("draft_actions", []), state.get("candidates", [])),
            },
            "critic_passed": True}
