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
