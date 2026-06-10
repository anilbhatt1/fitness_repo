"""LangGraph state for the daily card (demo_architecture/04 §2).

Kept JSON-serializable (plain dicts/lists) so the checkpointer can persist every step.
"""
from __future__ import annotations

from typing import Optional, TypedDict


class CardState(TypedDict, total=False):
    goal_id: str
    goal: dict
    thread_id: str                # checkpoint thread (for the HIL task)
    confidence_override: Optional[float]  # demo lever to force the low-confidence path
    data_confidence: float        # min provenance confidence of the source data
    engine_results: dict          # {"shortfall": {...}, "montecarlo": {...}, "fixes": [...]}
    candidates: list              # grounded lever MENU the LLM advisor ranks/coaches (Layer C)
    draft_card: Optional[str]
    draft_actions: list           # LLM's ranked picks: [{id (candidate engine_result_id), why}]
    claims: list                  # [{text_span, numeric_value, engine_result_id}]
    critic_passed: bool           # set by the critic (step 6)
    critic_reasons: list          # why the critic rejected (fed back to synthesize)
    retries: int                  # bounded retry counter (step 6)
    hil_task_id: Optional[str]    # set when routed to a human (step 7)
    hil_trigger: Optional[str]    # low_doc_confidence | high_stakes_advice
    hil_decision: Optional[str]   # approve | reject (supplied on resume)
    published_card: Optional[dict]
