"""Step-3 'done when': a lever change returns new numbers; provenance returns the trace chain.

DB + seed are set up once in conftest.py.
"""
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_recalc_base_is_3_5_kg():
    r = client.post("/goal/recalc", json={})
    assert r.status_code == 200
    body = r.json()
    assert body["shortfall"]["value_json"]["shortfall_kg"] == 3.5
    assert len(body["fixes"]) == 3
    assert body["shortfall"]["value_json"]["current_weight_source"]["source"] == "weight_log"


def test_profile_goal_returns_seeded_profile_goal_and_latest_weight():
    client.post("/admin/reset")
    r = client.get("/profile-goal")
    assert r.status_code == 200
    body = r.json()
    assert body["profile"]["sex"] == "female"
    assert body["profile"]["height_cm"] == 168.0
    assert body["goal"]["current_weight"] == 80.0
    assert body["latest_weight"]["weight_kg"] == 80.0
    assert body["current_weight_source"]["source"] == "weight_log"


def test_daily_weight_checkin_changes_projection():
    client.post("/admin/reset")
    base = client.post("/goal/recalc", json={}).json()
    assert base["shortfall"]["value_json"]["current_weight"] == 80.0

    r = client.post("/weight", json={"date": "2026-06-06", "weight_kg": 79.0})
    assert r.status_code == 200
    assert r.json()["weight"]["weight_kg"] == 79.0

    moved = client.post("/goal/recalc", json={}).json()
    assert moved["goal"]["current_weight"] == 79.0
    assert moved["shortfall"]["value_json"]["current_weight"] == 79.0
    assert moved["shortfall"]["value_json"]["shortfall_kg"] == 2.8
    assert moved["shortfall"]["value_json"]["shortfall_kg"] < base["shortfall"]["value_json"]["shortfall_kg"]
    assert moved["shortfall"]["value_json"]["current_weight_source"]["date"] == "2026-06-06"
    client.post("/admin/reset")


def test_profile_goal_update_changes_tdee_inputs_and_goal():
    client.post("/admin/reset")
    r = client.post("/profile-goal", json={
        "sex": "male",
        "age": 31,
        "height_cm": 175,
        "activity_level": "light",
        "label": "Reach 76 kg by race day",
        "target_weight": 76,
        "target_date": "2026-12-05",
        "current_weight": 82,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["profile"]["sex"] == "male"
    assert body["goal"]["label"] == "Reach 76 kg by race day"
    assert body["latest_weight"]["weight_kg"] == 82.0

    recalc = client.post("/goal/recalc", json={}).json()
    assert recalc["goal"]["current_weight"] == 82.0
    assert recalc["goal"]["target_weight"] == 76.0
    client.post("/admin/reset")


def test_recalc_lever_changes_the_numbers():
    base = client.post("/goal/recalc", json={}).json()
    moved = client.post("/goal/recalc", json={"extra_deficit": 148}).json()
    # eating 148 kcal/day less closes the gap
    assert base["shortfall"]["value_json"]["shortfall_kg"] == 3.5
    assert moved["shortfall"]["value_json"]["shortfall_kg"] == 0.00
    assert moved["montecarlo"]["value_json"]["prob_success"] > base["montecarlo"]["value_json"]["prob_success"]


def test_provenance_returns_the_trace_chain():
    body = client.post("/goal/recalc", json={}).json()
    er_id = body["shortfall"]["id"]
    r = client.get(f"/provenance/{er_id}")
    assert r.status_code == 200
    chain = r.json()
    assert chain["engine_result"]["kind"] == "shortfall"
    assert "formula" in chain["engine_result"]
    assert len(chain["sources"]) > 0
    first = chain["sources"][0]
    assert "transaction" in first and "provenance" in first
    assert first["provenance"]["source_type"] == "seed"
    assert first["transaction"]["account"]["type"] == "log"
    assert first["transaction"]["category"] in {"meal", "workout"}


def test_provenance_404_on_unknown_id():
    assert client.get("/provenance/does-not-exist").status_code == 404
