"""Step-7 'done when': a low-confidence input pauses at HIL; resolving resumes and publishes.

Drives the graph directly (pause via interrupt, resume via update_state + invoke(None)).
DB + checkpoint store are set up once in conftest.py.
"""
from sqlmodel import select

from fdl.db import get_session
from fdl.models import HILTask
from graph import card_graph


def _start(thread_id, confidence_override=None):
    init = {"confidence_override": confidence_override} if confidence_override is not None else {}
    config = {"configurable": {"thread_id": thread_id}}
    with card_graph() as g:
        final = g.invoke(init, config=config)
        paused = bool(g.get_state(config).next)
    return final, paused


def _resume(thread_id, decision):
    config = {"configurable": {"thread_id": thread_id}}
    with card_graph() as g:
        g.update_state(config, {"hil_decision": decision})
        return g.invoke(None, config=config)


def test_high_confidence_publishes_without_hil():
    final, paused = _start("ok")
    assert paused is False
    assert final["published_card"] is not None
    assert final.get("hil_task_id") is None


def test_low_confidence_pauses_then_resolves_and_publishes():
    tid = "lowconf"
    final, paused = _start(tid, confidence_override=0.5)
    # paused at HIL with an open task and nothing published yet
    assert paused is True
    assert final.get("published_card") is None
    assert final["hil_trigger"] == "low_doc_confidence"
    with get_session() as s:
        task = s.exec(select(HILTask).where(HILTask.checkpoint_id == tid,
                                            HILTask.status == "open")).first()
        assert task is not None and task.trigger == "low_doc_confidence"

    # reviewer approves -> resume from checkpoint -> publishes
    resumed = _resume(tid, "approve")
    assert resumed["published_card"] is not None
    assert resumed["published_card"]["human_reviewed"] is True
    assert "3.5 kg" in resumed["published_card"]["text"]


def test_reject_holds_publication():
    tid = "rej"
    _start(tid, confidence_override=0.5)
    resumed = _resume(tid, "reject")
    assert resumed["published_card"] is None
    assert resumed["critic_passed"] is False
