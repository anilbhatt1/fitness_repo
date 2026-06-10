"""Step-5 'done when': the pipeline returns a grounded card; checkpoints persist.

DB + checkpoint store are set up once in conftest.py.
"""
from graph import card_graph


def _run():
    tid = "test-thread-1"
    with card_graph() as g:
        final = g.invoke({}, config={"configurable": {"thread_id": tid}})
    return tid, final


def test_pipeline_returns_a_grounded_card():
    _, final = _run()
    card = final["published_card"]
    assert "3.5 kg" in card["text"]         # the grounded shortfall reached the narrative
    assert "%" in card["text"]              # the probability reached the narrative
    assert final["engine_results"]["shortfall"]["value_json"]["shortfall_kg"] == 3.5


def test_every_claim_links_to_an_engine_result():
    _, final = _run()
    claims = final["published_card"]["claims"]
    assert len(claims) == 6                  # shortfall + daily deficit + landing range + 3 fixes
    for c in claims:
        assert c["engine_result_id"]         # tappable via /provenance
        assert "numeric_value" in c


def test_checkpoints_persist_across_connections():
    tid, _ = _run()
    # a fresh graph/connection can still read the run's checkpoint from the sqlite file
    with card_graph() as g:
        snap = g.get_state({"configurable": {"thread_id": tid}})
    assert snap.values["published_card"] is not None
    assert snap.values["goal"]["label"] == "Reach 72 kg by the wedding"


def test_mock_model_only_narrates_provided_numbers():
    # the synthesized shortfall must equal the engine's, never an invented value
    _, final = _run()
    eng = final["engine_results"]["shortfall"]["value_json"]["shortfall_kg"]
    assert f"{eng:.1f} kg" in final["published_card"]["text"]
