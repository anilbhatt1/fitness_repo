"""Human-in-the-loop (demo_architecture/04 §4).

When the critic can't verify after bounded retries, or the source data is low-confidence,
`open_hil` records a HILTask and the graph interrupts before `hil_review` (state persisted to the
checkpoint). A reviewer resolves the task via the API, which injects the decision and resumes the
run from the checkpoint. `hil_review` then publishes (approve) or holds (reject).
"""
from __future__ import annotations

from fdl.db import get_session
from fdl.models import HILTask
from graph.critic import resolve_actions


def open_hil_node(state: dict) -> dict:
    passed = state.get("critic_passed", False)
    low_conf = passed and state.get("data_confidence", 1.0) < 0.85
    trigger = "low_doc_confidence" if low_conf else "high_stakes_advice"

    with get_session() as s:
        task = HILTask(
            trigger=trigger,
            status="open",
            checkpoint_id=state.get("thread_id"),  # how the API resumes the right run
            payload_json={
                "goal": state.get("goal"),
                "draft_card": state.get("draft_card"),
                # the advisor's ranked picks (resolved to grounded numbers) so the reviewer can see
                # the advice they're approving, not just the card text
                "actions": resolve_actions(state.get("draft_actions", []), state.get("candidates", [])),
                "critic_passed": passed,
                "critic_reasons": state.get("critic_reasons", []),
                "data_confidence": state.get("data_confidence", 1.0),
            },
        )
        s.add(task)
        s.commit()
        s.refresh(task)
        task_id = task.id

    return {"hil_task_id": task_id, "hil_trigger": trigger}


def hil_review_node(state: dict) -> dict:
    """Runs only after a human resolves the task and the graph is resumed."""
    if state.get("hil_decision", "approve") != "approve":
        return {"published_card": None, "critic_passed": False}  # held back
    return {
        "published_card": {
            "text": state.get("draft_card"),
            "claims": state.get("claims", []),
            "actions": resolve_actions(state.get("draft_actions", []), state.get("candidates", [])),
            "human_reviewed": True,
        },
        "critic_passed": True,
    }
