"""§6.2 'done when': a CSV batch appends versioned rows + a csv Provenance, the engine recomputes
on the next call, a low-confidence batch routes the card to HIL, and /admin/reset restores hero.

Mutates the shared DB, so each test resets back to the hero baseline at the end (this module sorts
last alphabetically, after the tests that assert the pristine 3.5 kg).
"""
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

# Three new high-deficit days on the existing Activity Log: a light eating day (1200 kcal) plus a
# long workout (700 kcal). The engine averages the daily deficit, and the seed mean is ~189 kcal/day,
# so these much-higher-deficit days raise the mean and shrink the shortfall. (Account matched by
# name = the seed Activity Log.)
_GOOD_CSV = (
    "date,amount,category,account,description\n"
    "2026-06-15,1200,meal,Activity Log,Light eating day\n"
    "2026-06-15,700,workout,Activity Log,Long run\n"
    "2026-06-16,1200,meal,Activity Log,Light eating day\n"
    "2026-06-16,700,workout,Activity Log,Long run\n"
    "2026-06-17,1200,meal,Activity Log,Light eating day\n"
    "2026-06-17,700,workout,Activity Log,Long run\n"
)


def _reset():
    assert client.post("/admin/reset").status_code == 200


def test_import_appends_batch_and_recomputes():
    _reset()
    base = client.post("/goal/recalc", json={}).json()["shortfall"]["value_json"]["shortfall_kg"]
    assert base == 3.5

    r = client.post("/import/csv", json={"csv_text": _GOOD_CSV, "confidence": 0.95})
    assert r.status_code == 200
    body = r.json()
    assert body["imported"] == 6
    assert body["provenance"]["source_type"] == "csv"
    assert body["accounts_created"] == []          # matched the existing account by name

    after = client.post("/goal/recalc", json={}).json()["shortfall"]["value_json"]["shortfall_kg"]
    assert after < base                            # the higher-deficit days lowered the shortfall
    _reset()


def test_import_creates_unknown_account_and_traces_provenance():
    _reset()
    csv = "date,amount,category,account\n2026-06-10,500,workout,Wearable\n"
    body = client.post("/import/csv", json={"csv_text": csv, "confidence": 0.9}).json()
    assert body["imported"] == 1
    assert body["accounts_created"] == ["Wearable"]
    _reset()


def test_bad_csv_is_rejected():
    _reset()
    r = client.post("/import/csv", json={"csv_text": "date,amount\n2026-06-10,500\n"})
    assert r.status_code == 400
    assert "missing column" in r.json()["detail"].lower()


def test_low_confidence_import_routes_card_to_hil():
    _reset()
    # A low-confidence batch drops the min source confidence below 0.85 → the next card (no
    # override) passes the critic but pauses for a human.
    client.post("/import/csv", json={"csv_text": _GOOD_CSV, "confidence": 0.5})
    card = client.post("/card/today", json={}).json()
    assert card["pending_hil"] is True
    assert card["hil_trigger"] == "low_doc_confidence"
    _reset()


def test_admin_reset_restores_hero():
    client.post("/import/csv", json={"csv_text": _GOOD_CSV, "confidence": 0.5})
    reset = client.post("/admin/reset").json()
    assert reset["reset"] is True
    assert reset["goal"]["label"] == "Reach 72 kg by the wedding"
    # back to the pristine baseline, and only the seed provenance feeds the card again
    base = client.post("/goal/recalc", json={}).json()["shortfall"]["value_json"]["shortfall_kg"]
    assert base == 3.5
    card = client.post("/card/today", json={}).json()
    assert card["pending_hil"] is False
