"""Activity Data Layer — canonical schema (see demo_architecture/02_data_model.md).

Three rules baked in:
  1. Provenance on every record (where it came from + confidence).
  2. Immutable + versioned: corrections INSERT a new version and set the prior row's
     `superseded_by` — never UPDATE/overwrite. (Helper for that lands when the first
     correction flow does; the columns are here from day one.)
  3. Numbers carry their source: EngineResult/CardClaim link to the exact log entries + formula.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Optional

from sqlalchemy import JSON, Column, Numeric
from sqlmodel import Field, SQLModel


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _dec(**kw) -> Column:
    return Column(Numeric(12, 2), **kw)


class Provenance(SQLModel, table=True):
    id: str = Field(default_factory=_uuid, primary_key=True)
    source_type: str  # seed | csv | manual | wearable
    source_ref: Optional[str] = None
    confidence: float = 1.0
    ingested_at: datetime = Field(default_factory=_now)


class Account(SQLModel, table=True):
    """A logging source. The demo uses a single "Activity Log"; imports may add others."""
    id: str = Field(default_factory=_uuid, primary_key=True)
    user_id: str
    name: str
    type: str  # log
    provenance_id: str = Field(foreign_key="provenance.id")
    version: int = 1
    valid_from: datetime = Field(default_factory=_now)
    superseded_by: Optional[str] = Field(default=None, foreign_key="account.id")


class Profile(SQLModel, table=True):
    """Biometrics for the TDEE calculation (Mifflin-St Jeor BMR x activity factor). The user's
    current weight lives on the Goal (it's the thing being tracked); this holds the rest."""
    id: str = Field(default_factory=_uuid, primary_key=True)
    user_id: str
    sex: str            # male | female (Mifflin-St Jeor constant)
    age: int
    height_cm: float
    activity_level: str  # sedentary | light | moderate | very | extra
    provenance_id: str = Field(foreign_key="provenance.id")
    version: int = 1
    valid_from: datetime = Field(default_factory=_now)


class WeightLog(SQLModel, table=True):
    """One daily weigh-in. Current weight is derived from the latest active row, not guessed."""
    id: str = Field(default_factory=_uuid, primary_key=True)
    user_id: str
    date: date
    weight_kg: Decimal = Field(sa_column=_dec())  # kg
    provenance_id: str = Field(foreign_key="provenance.id")
    version: int = 1
    valid_from: datetime = Field(default_factory=_now)
    superseded_by: Optional[str] = Field(default=None, foreign_key="weightlog.id")


class Transaction(SQLModel, table=True):
    """One activity log entry — a meal (intake kcal) or a workout (burn kcal). `amount` is the
    energy in kcal, stored positive; `category` says whether it adds intake or burn. This is the
    tappable "receipt" every engine number traces back to."""
    __tablename__ = "txn"  # avoid the reserved-ish word "transaction"

    id: str = Field(default_factory=_uuid, primary_key=True)
    account_id: str = Field(foreign_key="account.id")
    date: date
    amount: Decimal = Field(sa_column=_dec())  # kcal (positive)
    category: str  # meal | workout
    description: str
    provenance_id: str = Field(foreign_key="provenance.id")
    version: int = 1
    valid_from: datetime = Field(default_factory=_now)
    superseded_by: Optional[str] = Field(default=None, foreign_key="txn.id")


class Goal(SQLModel, table=True):
    id: str = Field(default_factory=_uuid, primary_key=True)
    user_id: str
    label: str
    target_weight: Decimal = Field(sa_column=_dec())   # kg
    target_date: date
    current_weight: Decimal = Field(sa_column=_dec())  # kg
    provenance_id: str = Field(foreign_key="provenance.id")
    version: int = 1


class EngineResult(SQLModel, table=True):
    """One row per deterministic computation run. Reproducible via (engine_version, seed)."""
    id: str = Field(default_factory=_uuid, primary_key=True)
    goal_id: str = Field(foreign_key="goal.id")
    kind: str  # shortfall | montecarlo | fix_option
    value_json: dict = Field(default_factory=dict, sa_column=Column(JSON))
    formula: str
    source_txn_ids: list = Field(default_factory=list, sa_column=Column(JSON))
    engine_version: str
    seed: Optional[int] = None
    created_at: datetime = Field(default_factory=_now)


class CardClaim(SQLModel, table=True):
    """One row per number shown in a card — links the on-screen span to its EngineResult."""
    id: str = Field(default_factory=_uuid, primary_key=True)
    card_id: str
    text_span: str
    numeric_value: Optional[Decimal] = Field(default=None, sa_column=_dec(nullable=True))
    engine_result_id: Optional[str] = Field(default=None, foreign_key="engineresult.id")
    verified_by_critic: bool = False
    confidence: float = 0.0


class HILTask(SQLModel, table=True):
    id: str = Field(default_factory=_uuid, primary_key=True)
    trigger: str  # low_doc_confidence | high_stakes_advice
    payload_json: dict = Field(default_factory=dict, sa_column=Column(JSON))
    status: str = "open"  # open | resolved
    checkpoint_id: Optional[str] = None
    resolved_by: Optional[str] = None
    resolved_at: Optional[datetime] = None
