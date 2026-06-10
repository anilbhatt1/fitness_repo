"""Step-1 'done when': the Gemini provider is wired into the seam.

The prompt builder is verified offline (no key, no network). The live call is skipped unless
LLM_API_KEY / RUN_LIVE_GEMINI is set, and when it runs it must clear the same critic the pipeline
uses.
"""
import os

import pytest

from graph.critic import _grounding_with_candidates, verify_action_refs, verify_card
from llm.gemini import _build_advise_prompt, _build_prompt

_CTX = {
    "goal_label": "Reach 72 kg by the wedding",
    "target_date_human": "Dec 2026",
    "shortfall": 3.5,
    "daily_deficit": 189,
    "current_weight": 80.0,
    "target_weight": 72.0,
    "days_left": 183,
    "prob_success": 0.5,
    "p10": 73.9, "p50": 75.5, "p90": 77.2,
    "fixes": [{"label": "Eat 148 kcal/day less", "shortfall_kg": 0.0, "prob_success": 0.95}],
    "candidates": [
        {"id": "cand-eat", "label": "Eat 148 kcal/day less", "lever": "eat_less",
         "impact": 148, "shortfall_after": 0.0, "prob_success": 0.5},
        {"id": "cand-move", "label": "Burn 148 kcal/day more", "lever": "move_more",
         "impact": 148, "shortfall_after": 0.0, "prob_success": 0.5},
        {"id": "cand-date", "label": "Give yourself 143 more days", "lever": "extend_date",
         "impact": 143, "shortfall_after": 0.0, "prob_success": 0.5},
    ],
}


def _grounding_for_ctx():
    """The grounded set the critic checks the live advisor output against (base figures + the menu)."""
    er = {
        "shortfall": {"value_json": {"shortfall_kg": 3.5, "daily_deficit": 189,
                                     "current_weight": 80.0, "target_weight": 72.0}},
        "montecarlo": {"value_json": {"prob_success": 0.5, "p10": 73.9, "p50": 75.5,
                                      "p90": 77.2, "daily_deficit_mean": 189}},
        "fixes": [],
    }
    cand_results = []
    for c in _CTX["candidates"]:
        vj = {"label": c["label"], "shortfall_kg": c["shortfall_after"],
              "prob_success": c["prob_success"]}
        if c["lever"] in ("eat_less", "move_more"):
            vj["extra_deficit"] = c["impact"]
        cand_results.append({"value_json": vj})
    return _grounding_with_candidates(er, cand_results)


def test_prompt_hands_over_grounded_figures_only():
    p = _build_prompt(_CTX)
    assert "3.5 kg" in p              # shortfall, pre-formatted exactly as the critic expects
    assert "50%" in p                 # probability as a whole percent
    assert "Eat 148 kcal/day less" in p  # move label copied verbatim
    assert "Dec 2026" in p
    assert "73.9 to 77.2 kg" in p     # the P10-P90 landing range reached the prompt


def test_on_track_prompt_forbids_numbers():
    p = _build_prompt({**_CTX, "shortfall": 0.0})
    assert "ON TRACK" in p
    assert "3.5 kg" not in p


def test_retry_prompt_includes_critic_feedback():
    p = _build_prompt({**_CTX, "critic_feedback": ["ungrounded weight: 9.9 kg"]})
    assert "ungrounded weight: 9.9 kg" in p
    assert "rejected" in p.lower()


def test_advise_prompt_lists_the_menu_by_id():
    p = _build_advise_prompt(_CTX)
    assert "MENU" in p
    for cid in ("cand-eat", "cand-move", "cand-date"):  # ids the model must pick from
        assert cid in p
    assert "Eat 148 kcal/day less" in p                 # labels carry their own figures
    assert "3.5 kg" in p and "50%" in p                 # grounded ALLOWED figures
    assert "JSON" in p                                  # structured-output instruction


# Live call is opt-in: set RUN_LIVE_GEMINI=1 (Vertex via ADC) or LLM_API_KEY (aistudio backend).
_RUN_LIVE = os.getenv("RUN_LIVE_GEMINI") or os.getenv("LLM_API_KEY")


@pytest.mark.skipif(not _RUN_LIVE, reason="set RUN_LIVE_GEMINI=1 (Vertex/ADC) or LLM_API_KEY to run")
def test_live_gemini_advise_clears_the_critic():
    """The real advisor path: one JSON call returns card_text + ranked picks; the card's numbers
    must be grounded, and every pick must reference a real menu id."""
    os.environ["LLM_PROVIDER"] = "gemini"
    from google.genai import errors
    from llm import get_model

    try:
        out = get_model().advise(_CTX)
    except errors.ClientError as e:
        if e.code == 429:  # depleted/quota'd — an env/billing issue, not a code bug
            pytest.skip(f"Gemini quota/billing (429): {e.message}")
        raise
    assert out["card_text"]
    assert 1 <= len(out["actions"]) <= 3
    # every pick points at a real menu candidate
    assert verify_action_refs(out["actions"], _CTX["candidates"], has_shortfall=True) == []
    # numbers in the card + every 'why' trace to a grounded value
    why_text = " ".join(a["why"] for a in out["actions"])
    passed, reasons = verify_card(out["card_text"] + " " + why_text, _grounding_for_ctx())
    assert passed, reasons
