"""LLM-advised action list (Layer C): the engine builds a grounded MENU of levers, the model
ranks/coaches the top 3, the critic verifies each pick references a real lever, and the published
card carries tappable actions. The numbers stay engine-computed; the LLM only selects + explains.
"""
from fastapi.testclient import TestClient

from api.main import app
from engine import build_candidates, tdee
from graph.critic import resolve_actions, verify_action_refs
from seed.hero_scenario import build_hero_records

client = TestClient(app)


def _hero():
    r = build_hero_records()
    t = tdee(r.profile, float(r.goal.current_weight))
    return r.transactions, r.goal, t


def test_candidate_menu_is_grounded_and_varied():
    txns, goal, t = _hero()
    cands = build_candidates(txns, goal, t)
    levers = {c.value_json["lever"] for c in cands}
    assert {"eat_less", "move_more", "extend_date"} <= levers   # real choice, not one shape
    assert len(cands) >= 3
    for c in cands:                                             # each option is grounded
        assert c.kind == "fix_option"
        assert c.source_txn_ids
        assert "prob_success" in c.value_json and "shortfall_kg" in c.value_json


def test_candidates_are_reproducible():
    txns, goal, t = _hero()
    assert ([c.value_json for c in build_candidates(txns, goal, t)]
            == [c.value_json for c in build_candidates(txns, goal, t)])


def test_on_track_has_no_candidates():
    txns, goal, t = _hero()
    goal.current_weight = goal.target_weight           # already at goal weight → nothing to advise
    assert build_candidates(txns, goal, t) == []


def test_critic_rejects_action_with_unknown_lever():
    reasons = verify_action_refs([{"id": "ghost"}], [{"id": "real-1"}], has_shortfall=True)
    assert any("unknown lever" in r for r in reasons)


def test_critic_requires_an_action_when_short():
    assert any("no actions" in r for r in verify_action_refs([], [{"id": "x"}], has_shortfall=True))
    # ...but an on-track card with no actions is fine
    assert verify_action_refs([], [], has_shortfall=False) == []


def test_resolve_actions_attaches_grounded_numbers_and_provenance():
    cands = [{"id": "c1", "value_json": {"label": "Eat 148 kcal/day less", "lever": "eat_less",
                                         "extra_deficit": 148, "shortfall_kg": 0.0,
                                         "prob_success": 0.5}}]
    out = resolve_actions([{"id": "c1", "why": "most direct"}], cands)
    assert out[0]["engine_result_id"] == "c1"        # tappable via /provenance
    assert out[0]["label"] == "Eat 148 kcal/day less"
    assert out[0]["why"] == "most direct"
    assert out[0]["impact"] == 148


def test_pipeline_publishes_ranked_tappable_actions():
    card = client.post("/card/today", json={}).json()["card"]
    assert card is not None
    assert 1 <= len(card["actions"]) <= 3
    for a in card["actions"]:
        assert a["engine_result_id"]                 # each action links an engine candidate
        assert a["label"] and "why" in a
        # and the link actually resolves to a provenance chain
        assert client.get(f"/provenance/{a['engine_result_id']}").status_code == 200
