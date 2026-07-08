"""Demo API.

  POST /goal/recalc          (step 3) engine-only fast path for the live drag — NO LLM
  GET  /provenance/{id}       (step 3) receipts: EngineResult -> source log entries -> origin
  POST /card/today            (step 5) run the LangGraph pipeline; LLM narrates grounded numbers
  GET  /hil                   (step 7) open human-review tasks
  POST /hil/{id}/resolve      (step 7) resolve a task and resume the run from its checkpoint
"""
from __future__ import annotations

import csv
import io
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import delete
from sqlmodel import Session, select

from engine import Levers, project, tdee
from fdl.db import get_session, init_db
from fdl.models import (Account, CardClaim, EngineResult, Goal, HILTask, Profile, Provenance,
                        Transaction, WeightLog)
from graph import card_graph
from repo import (annotate_weight_source, effective_goal_with_weight, latest_weight_log,
                  load_dataset, load_profile, load_weight_logs, persist_results, profile_to_dict,
                  result_to_dict, weight_log_to_dict)
from seed.hero_scenario import USER_ID, seed


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    with get_session() as s:
        seed(s)  # idempotent
    yield


app = FastAPI(title="Fitness Buddy — Demo API", lifespan=lifespan)
app.add_middleware(  # permissive CORS for the Expo web demo (step 4)
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


def session_dep():
    with get_session() as s:
        yield s


class RecalcRequest(BaseModel):
    extra_deficit: float = 0.0  # the dragged "eat less / move more" lever (extra kcal/day)
    delta_days: int = 0         # push the event date out


class CardRequest(BaseModel):
    # Demo lever: force the low-confidence HIL path (seed data is confidence 1.0).
    confidence_override: Optional[float] = None


class ResolveRequest(BaseModel):
    decision: str = "approve"   # approve | reject
    reviewer: str = "demo-reviewer"


class ImportCsvRequest(BaseModel):
    csv_text: str               # fixed demo schema: date,amount,category,account[,description]
    source_ref: Optional[str] = "csv-upload"
    confidence: float = 0.9     # < 0.85 trips the HIL data path on the next card


class ProfileGoalRequest(BaseModel):
    sex: str
    age: int
    height_cm: float
    activity_level: str
    label: str
    target_weight: float
    target_date: date
    current_weight: Optional[float] = None


class WeightRequest(BaseModel):
    date: date
    weight_kg: float
    source_ref: Optional[str] = "manual-weight-checkin"
    confidence: float = 1.0


class ActivityUpdateRequest(BaseModel):
    date: date
    amount: float
    category: str
    account: str
    description: str = ""


# --- serializers (provenance-specific; shared ones live in repo) -------------

def _ser_txn(t: Transaction, acc: Account | None) -> dict:
    return {
        "id": t.id, "date": t.date.isoformat(), "amount": float(t.amount),
        "category": t.category, "description": t.description,
        "account": None if acc is None else {"id": acc.id, "name": acc.name, "type": acc.type},
    }


def _activity_row(t: Transaction, acc: Account | None, prov: Provenance | None) -> dict:
    row = _ser_txn(t, acc)
    row["provenance"] = None if prov is None else _ser_prov(prov)
    row["version"] = t.version
    return row


def _ser_prov(p: Provenance) -> dict:
    return {
        "id": p.id, "source_type": p.source_type, "source_ref": p.source_ref,
        "confidence": p.confidence, "ingested_at": p.ingested_at.isoformat(),
    }


def _goal_dict(g: Goal) -> dict:
    return {"id": g.id, "label": g.label, "target_weight": float(g.target_weight),
            "target_date": g.target_date.isoformat(), "current_weight": float(g.current_weight)}


def _validate_profile_goal(req: ProfileGoalRequest) -> None:
    if req.sex.lower() not in {"male", "female"}:
        raise HTTPException(400, "sex must be male or female")
    if req.age < 13 or req.age > 100:
        raise HTTPException(400, "age must be between 13 and 100")
    if req.height_cm < 100 or req.height_cm > 250:
        raise HTTPException(400, "height_cm must be between 100 and 250")
    if req.activity_level not in {"sedentary", "light", "moderate", "very", "extra"}:
        raise HTTPException(400, "activity_level must be sedentary, light, moderate, very, or extra")
    if req.target_weight < 30 or req.target_weight > 250:
        raise HTTPException(400, "target_weight must be between 30 and 250 kg")
    if req.current_weight is not None and (req.current_weight < 30 or req.current_weight > 250):
        raise HTTPException(400, "current_weight must be between 30 and 250 kg")


def _validate_weight(req: WeightRequest) -> None:
    if req.weight_kg < 30 or req.weight_kg > 250:
        raise HTTPException(400, "weight_kg must be between 30 and 250")
    if req.confidence < 0 or req.confidence > 1:
        raise HTTPException(400, "confidence must be between 0 and 1")


def _validate_activity(req: ActivityUpdateRequest) -> None:
    if req.category not in {"meal", "workout"}:
        raise HTTPException(400, "category must be meal or workout")
    if req.amount < 0 or req.amount > 5000:
        raise HTTPException(400, "amount must be between 0 and 5000 kcal")
    if not req.account.strip():
        raise HTTPException(400, "account is required")


def _account_by_name(s: Session, name: str, prov_id: str) -> Account:
    acc = s.exec(select(Account).where(Account.user_id == USER_ID, Account.name == name)).first()
    if acc is not None:
        return acc
    acc = Account(user_id=USER_ID, name=name, type="log", provenance_id=prov_id)
    s.add(acc)
    s.flush()
    return acc


_CSV_REQUIRED = {"date", "amount", "category", "account"}


def _parse_csv(text: str) -> list[dict]:
    """Fixed demo schema: date (ISO), amount (kcal), category (meal/workout), account (by name),
    optional description. Raises ValueError on a bad header or row (-> 400)."""
    reader = csv.DictReader(io.StringIO(text.strip()))
    if not reader.fieldnames:
        raise ValueError("CSV is empty.")
    header = {(h or "").strip().lower() for h in reader.fieldnames}
    missing = _CSV_REQUIRED - header
    if missing:
        raise ValueError(f"CSV missing column(s): {', '.join(sorted(missing))}. "
                         "Expected: date, amount, category, account[, description].")
    rows: list[dict] = []
    for n, raw in enumerate(reader, start=2):  # line 2 = first data row
        cell = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items()}
        try:
            rows.append({
                "date": date.fromisoformat(cell["date"]),
                "amount": Decimal(cell["amount"]),
                "category": cell["category"] or "meal",
                "account": cell["account"] or "Activity Log",
                "description": cell.get("description") or cell["category"] or "Imported entry",
            })
        except (InvalidOperation, ValueError) as e:
            raise ValueError(f"Row {n}: bad data ({e}).")
    return rows


# --- routes ------------------------------------------------------------------

@app.post("/goal/recalc")
def recalc(req: RecalcRequest, s: Session = Depends(session_dep)):
    try:
        txns, _, goal = load_dataset(s)
        profile = load_profile(s)
        goal, weight_source = effective_goal_with_weight(s, goal)
    except LookupError:
        raise HTTPException(404, "demo goal not found")
    t = tdee(profile, float(goal.current_weight))
    levers = Levers(delta_daily_deficit=Decimal(str(req.extra_deficit)),
                    delta_days=req.delta_days)
    out = project(txns, goal, t, levers)
    all_results = [out["shortfall"], out["montecarlo"], *out["fixes"]]
    annotate_weight_source(all_results, weight_source)

    persist_results(s, all_results)

    return {
        "goal": _goal_dict(goal),
        "lever": {"extra_deficit": req.extra_deficit, "delta_days": req.delta_days},
        "shortfall": result_to_dict(out["shortfall"]),
        "montecarlo": result_to_dict(out["montecarlo"]),
        "fixes": [result_to_dict(f) for f in out["fixes"]],
    }


@app.get("/profile-goal")
def profile_goal(s: Session = Depends(session_dep)):
    try:
        _, _, goal = load_dataset(s)
        profile = load_profile(s)
        effective_goal, weight_source = effective_goal_with_weight(s, goal)
    except LookupError:
        raise HTTPException(404, "demo profile/goal not found")
    return {
        "profile": profile_to_dict(profile),
        "goal": _goal_dict(effective_goal),
        "stored_goal": _goal_dict(goal),
        "latest_weight": None if latest_weight_log(s) is None else weight_log_to_dict(latest_weight_log(s)),
        "current_weight_source": weight_source,
    }


@app.post("/profile-goal")
def update_profile_goal(req: ProfileGoalRequest, s: Session = Depends(session_dep)):
    _validate_profile_goal(req)
    try:
        _, _, goal = load_dataset(s)
        profile = load_profile(s)
    except LookupError:
        raise HTTPException(404, "demo profile/goal not found")

    prov = Provenance(source_type="manual", source_ref="profile-goal-form", confidence=1.0)
    s.add(prov)
    s.flush()

    profile.sex = req.sex.lower()
    profile.age = req.age
    profile.height_cm = req.height_cm
    profile.activity_level = req.activity_level
    profile.provenance_id = prov.id
    profile.version += 1

    goal.label = req.label
    goal.target_weight = Decimal(str(req.target_weight))
    goal.target_date = req.target_date
    goal.provenance_id = prov.id
    goal.version += 1

    if req.current_weight is not None:
        w = WeightLog(user_id=USER_ID, date=date.today(), weight_kg=Decimal(str(req.current_weight)),
                      provenance_id=prov.id)
        s.add(w)

    s.add(profile)
    s.add(goal)
    s.commit()
    return profile_goal(s)


@app.get("/weight")
def weight_list(s: Session = Depends(session_dep)):
    return {"weights": [weight_log_to_dict(w) for w in load_weight_logs(s)]}


@app.post("/weight")
def weight_add(req: WeightRequest, s: Session = Depends(session_dep)):
    _validate_weight(req)
    prov = Provenance(source_type="manual", source_ref=req.source_ref, confidence=req.confidence)
    s.add(prov)
    s.flush()
    w = WeightLog(user_id=USER_ID, date=req.date, weight_kg=Decimal(str(req.weight_kg)),
                  provenance_id=prov.id)
    s.add(w)
    s.commit()
    s.refresh(w)
    return {"weight": weight_log_to_dict(w), "provenance": _ser_prov(prov)}


@app.get("/activity")
def activity_list(category: Optional[str] = None, account: Optional[str] = None,
                  q: Optional[str] = None, s: Session = Depends(session_dep)):
    accounts = {a.id: a for a in s.exec(select(Account).where(Account.user_id == USER_ID)).all()}
    acc_ids = list(accounts)
    stmt = select(Transaction).where(
        Transaction.account_id.in_(acc_ids),
        Transaction.superseded_by.is_(None),
        Transaction.category.in_(["meal", "workout"]),
    )
    if category in {"meal", "workout"}:
        stmt = stmt.where(Transaction.category == category)
    rows = s.exec(stmt.order_by(Transaction.date.desc(), Transaction.valid_from.desc())).all()
    if account:
        rows = [r for r in rows if accounts.get(r.account_id) and accounts[r.account_id].name == account]
    if q:
        needle = q.lower()
        rows = [r for r in rows if needle in (r.description or "").lower()]
    provs = {p.id: p for p in s.exec(select(Provenance)).all()}
    return {
        "activities": [_activity_row(r, accounts.get(r.account_id), provs.get(r.provenance_id))
                       for r in rows],
        "accounts": sorted({a.name for a in accounts.values()}),
    }


@app.put("/activity/{txn_id}")
def activity_update(txn_id: str, req: ActivityUpdateRequest, s: Session = Depends(session_dep)):
    _validate_activity(req)
    old = s.get(Transaction, txn_id)
    if old is None or old.superseded_by is not None or old.category not in {"meal", "workout"}:
        raise HTTPException(404, "activity row not found")

    prov = Provenance(source_type="manual", source_ref="activity-edit", confidence=1.0)
    s.add(prov)
    s.flush()
    acc = _account_by_name(s, req.account.strip(), prov.id)
    new = Transaction(account_id=acc.id, date=req.date, amount=Decimal(str(req.amount)),
                      category=req.category, description=req.description or req.category,
                      provenance_id=prov.id, version=old.version + 1)
    s.add(new)
    s.flush()
    old.superseded_by = new.id
    s.add(old)
    s.commit()
    s.refresh(new)
    return {"activity": _activity_row(new, acc, prov), "superseded": txn_id}


@app.delete("/activity/{txn_id}")
def activity_delete(txn_id: str, s: Session = Depends(session_dep)):
    old = s.get(Transaction, txn_id)
    if old is None or old.superseded_by is not None or old.category not in {"meal", "workout"}:
        raise HTTPException(404, "activity row not found")

    prov = Provenance(source_type="manual", source_ref="activity-delete", confidence=1.0)
    s.add(prov)
    s.flush()
    tombstone = Transaction(account_id=old.account_id, date=old.date, amount=old.amount,
                            category="deleted", description=f"Deleted: {old.description}",
                            provenance_id=prov.id, version=old.version + 1)
    s.add(tombstone)
    s.flush()
    old.superseded_by = tombstone.id
    s.add(old)
    s.commit()
    return {"deleted": True, "id": txn_id}


@app.post("/card/today")
def card_today(req: CardRequest = CardRequest()):
    """Run the LangGraph pipeline (load->analyze->project->synthesize->critic). The LLM (mock)
    narrates the engine's numbers; every claim links to an EngineResult, tappable via /provenance.
    If the run is routed to a human, it pauses and returns pending_hil=True."""
    thread_id = uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
    init_state = {}
    if req.confidence_override is not None:
        init_state["confidence_override"] = req.confidence_override
    with card_graph() as g:
        final = g.invoke(init_state, config=config)
        paused = bool(g.get_state(config).next)  # stopped before hil_review

    return {
        "thread_id": thread_id,
        "pending_hil": paused,
        "hil_task_id": final.get("hil_task_id"),
        "hil_trigger": final.get("hil_trigger"),
        "card": final.get("published_card"),          # None while pending or if blocked
        "critic_passed": final.get("critic_passed", False),
        "critic_reasons": final.get("critic_reasons", []),
        "retries": final.get("retries", 0),
        "data_confidence": final.get("data_confidence", 1.0),
        "engine_results": final["engine_results"],
    }


@app.get("/hil")
def hil_list(s: Session = Depends(session_dep)):
    tasks = s.exec(select(HILTask).where(HILTask.status == "open")).all()
    return [{"id": t.id, "trigger": t.trigger, "checkpoint_id": t.checkpoint_id,
             "payload": t.payload_json} for t in tasks]


@app.post("/hil/{task_id}/resolve")
def hil_resolve(task_id: str, req: ResolveRequest, s: Session = Depends(session_dep)):
    """Mark the task resolved, then resume the paused run from its checkpoint."""
    task = s.get(HILTask, task_id)
    if task is None:
        raise HTTPException(404, "HIL task not found")
    if task.status == "resolved":
        raise HTTPException(409, "task already resolved")

    task.status = "resolved"
    task.resolved_by = req.reviewer
    task.resolved_at = datetime.now(timezone.utc)
    s.add(task)
    s.commit()

    config = {"configurable": {"thread_id": task.checkpoint_id}}
    with card_graph() as g:
        g.update_state(config, {"hil_decision": req.decision})  # carry the human's call into state
        final = g.invoke(None, config=config)                   # resume from the checkpoint

    return {
        "resolved": True, "decision": req.decision,
        "card": final.get("published_card"),
        "critic_passed": final.get("critic_passed", False),
    }


@app.get("/provenance/{engine_result_id}")
def provenance(engine_result_id: str, s: Session = Depends(session_dep)):
    """Receipts trace: number -> formula -> source log entries -> their provenance."""
    er = s.get(EngineResult, engine_result_id)
    if er is None:
        raise HTTPException(404, "engine result not found")

    ids = er.source_txn_ids or []
    txns = {t.id: t for t in s.exec(select(Transaction).where(Transaction.id.in_(ids))).all()}
    accounts = {a.id: a for a in s.exec(select(Account)).all()}

    sources = []
    for tid in ids:
        t = txns.get(tid)
        if t is None:
            continue
        sources.append({
            "transaction": _ser_txn(t, accounts.get(t.account_id)),
            "provenance": _ser_prov(s.get(Provenance, t.provenance_id)),
        })

    return {
        "engine_result": {"id": er.id, "kind": er.kind, "value_json": er.value_json,
                          "formula": er.formula, "engine_version": er.engine_version,
                          "seed": er.seed},
        "current_weight_source": er.value_json.get("current_weight_source"),
        "sources": sources,
    }


@app.post("/import/csv")
def import_csv(req: ImportCsvRequest, s: Session = Depends(session_dep)):
    """Append a batch of log entries as new versioned rows under one csv Provenance — never an
    overwrite (immutable model). The engine picks them up on the next /goal/recalc or /card/today;
    a low-confidence batch (<0.85) routes that card to human review."""
    try:
        rows = _parse_csv(req.csv_text)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not rows:
        raise HTTPException(400, "CSV has a header but no data rows.")

    prov = Provenance(source_type="csv", source_ref=req.source_ref, confidence=req.confidence)
    s.add(prov)
    s.flush()  # FK order (Postgres): provenance + any new account before the entries referencing them

    by_name = {a.name: a for a in s.exec(select(Account).where(Account.user_id == USER_ID)).all()}
    created: list[str] = []
    txns: list[Transaction] = []
    for r in rows:
        acc = by_name.get(r["account"])
        if acc is None:  # unknown account name → create it (a log source) under this batch
            acc = Account(user_id=USER_ID, name=r["account"], type="log", provenance_id=prov.id)
            s.add(acc)
            s.flush()
            by_name[acc.name] = acc
            created.append(acc.name)
        txns.append(Transaction(account_id=acc.id, date=r["date"], amount=r["amount"],
                                category=r["category"], description=r["description"],
                                provenance_id=prov.id))
    for t in txns:
        s.add(t)
    s.commit()

    low = req.confidence < 0.85
    return {
        "imported": len(txns),
        "accounts_created": created,
        "provenance": {"id": prov.id, "source_type": "csv", "confidence": req.confidence},
        "note": ("Appended as new versioned rows — nothing overwritten. "
                 + ("Confidence < 0.85: the next AI card will route to human review."
                    if low else "Confidence ≥ 0.85: the next AI card can auto-publish.")),
    }


@app.post("/admin/reset")
def admin_reset(s: Session = Depends(session_dep)):
    """Demo-admin convenience: wipe all data and reseed the hero scenario. Distinct from the
    immutable correction model (which appends) — this is a hard reset for re-running the demo."""
    # Child → parent order so Postgres FK checks pass (SQLite tolerates either).
    for model in (CardClaim, EngineResult, Transaction, WeightLog, HILTask, Goal, Profile, Account,
                  Provenance):
        s.execute(delete(model))
    s.commit()
    goal = seed(s)
    return {"reset": True, "goal": {"label": goal.label,
            "target_weight": float(goal.target_weight),
            "target_date": goal.target_date.isoformat()}}


@app.get("/health")
def health():
    return {"status": "ok"}


# Serve the exported Expo web bundle (single-service deploy: one origin = API + web). Mounted
# last so the API routes above take precedence; only present in the deployed image (created by
# `expo export --output-dir backend/web`). Absent in local dev — there you use the Expo dev server.
_WEB_DIR = Path(__file__).resolve().parent.parent / "web"
if _WEB_DIR.is_dir():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="web")
