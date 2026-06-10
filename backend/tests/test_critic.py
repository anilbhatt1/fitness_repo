"""Step-6 'done when': an ungrounded number is rejected; a valid card passes.

Covers verify_card directly and the full graph path (bounded retries -> HIL).
DB + checkpoint store are set up once in conftest.py.
"""
from graph import card_graph
from graph.critic import MAX_RETRIES, verify_card, verify_tone


def _run():
    with card_graph() as g:
        return g.invoke({}, config={"configurable": {"thread_id": "crit"}})


def test_valid_card_passes_the_critic():
    final = _run()
    assert final["critic_passed"] is True
    assert final["published_card"] is not None
    passed, reasons = verify_card(final["published_card"]["text"], final["engine_results"])
    assert passed and reasons == []


def test_ungrounded_number_is_rejected():
    final = _run()
    er = final["engine_results"]
    bad = "At your pace you'll be 9.9 kg short — about a 73% chance of making it."
    passed, reasons = verify_card(bad, er)
    assert not passed
    assert any("9.9" in r for r in reasons)
    assert any("73" in r for r in reasons)


def test_grounded_numbers_are_accepted():
    final = _run()
    er = final["engine_results"]
    # the exact engine figures, phrased differently, must pass
    passed, _ = verify_card("You're 3.5 kg short; eat 148 kcal/day less. Odds: 0%.", er)
    assert passed


def test_bad_model_exhausts_retries_then_blocks_publish(monkeypatch):
    """A model that always emits an ungrounded number must never get published."""
    class BadModel:
        name = "bad"
        def narrate(self, ctx):
            return "Actually you're only 9.9 kg short — a 99% chance."  # ungrounded
        def advise(self, ctx):  # same ungrounded number via the advisor path
            return {"card_text": "Actually you're only 9.9 kg short — a 99% chance.", "actions": []}

    monkeypatch.setattr("graph.nodes.get_model", lambda: BadModel())
    with card_graph() as g:
        final = g.invoke({}, config={"configurable": {"thread_id": "bad"}})

    assert final["critic_passed"] is False
    assert final.get("published_card") is None       # nothing unverified shipped (routed to HIL)
    assert final["retries"] == MAX_RETRIES + 1       # initial attempt + 2 retries, all failed


def test_tone_check_rejects_shaming_and_false_certainty():
    # numbers are fine; the tone/harm gate must still catch these
    assert verify_tone("You're 3.5 kg short, you lazy loser.") == ["tone/harm: shaming/doom language"]
    assert verify_tone("Do this and you're guaranteed to hit your goal weight.")
    assert verify_tone("Just starve yourself for a week.")


def test_tone_check_passes_a_normal_coaching_card():
    good = ("Heads up: you're 3.5 kg short at a 0% chance. Your quickest move is to eat 148 "
            "kcal/day less — small shift, big swing in your odds.")
    assert verify_tone(good) == []
