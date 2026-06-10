"""Shared data access + serialization, used by both the API and the LangGraph nodes."""
from __future__ import annotations

from sqlmodel import Session, select

from fdl.models import Account, EngineResult, Goal, Profile, Provenance, Transaction
from seed.hero_scenario import USER_ID


def load_dataset(s: Session):
    """The demo user's goal + accounts + log entries (transactions)."""
    goal = s.exec(select(Goal).where(Goal.user_id == USER_ID)).first()
    if goal is None:
        raise LookupError("demo goal not found")
    accounts = s.exec(select(Account).where(Account.user_id == USER_ID)).all()
    acc_ids = [a.id for a in accounts]
    txns = s.exec(select(Transaction).where(Transaction.account_id.in_(acc_ids))).all()
    return txns, accounts, goal


def load_profile(s: Session) -> Profile:
    """The demo user's biometrics (for the TDEE calculation)."""
    profile = s.exec(select(Profile).where(Profile.user_id == USER_ID)).first()
    if profile is None:
        raise LookupError("demo profile not found")
    return profile


def goal_to_dict(g: Goal) -> dict:
    return {
        "id": g.id, "label": g.label,
        "target_weight": float(g.target_weight),
        "target_date": g.target_date.isoformat(),
        "current_weight": float(g.current_weight),
    }


def result_to_dict(r: EngineResult) -> dict:
    return {
        "id": r.id, "kind": r.kind, "value_json": r.value_json, "formula": r.formula,
        "engine_version": r.engine_version, "seed": r.seed, "source_txn_ids": r.source_txn_ids,
    }


def persist_results(s: Session, results: list[EngineResult]) -> None:
    for r in results:
        s.add(r)
    s.commit()
    for r in results:
        s.refresh(r)


def min_source_confidence(s: Session, txns: list[Transaction]) -> float:
    """Lowest provenance confidence across the source log entries (the HIL data trigger)."""
    ids = {t.provenance_id for t in txns}
    if not ids:
        return 1.0
    provs = s.exec(select(Provenance).where(Provenance.id.in_(ids))).all()
    return min((p.confidence for p in provs), default=1.0)
