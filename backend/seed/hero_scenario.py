"""Curated hero-scenario seed: "~3.5 kg short of your goal weight by the wedding".

The numbers are chosen so the deterministic engine lands ~3.5 kg short:
  Profile: female, 27, 168 cm, sedentary  ->  TDEE = Mifflin-St Jeor BMR x 1.2 = 1864.8 kcal/day
  Each logged day: breakfast 450 + lunch 650 + snack 150 + dinner (varies) = intake; workout 350.
  daily deficit = TDEE + workout - intake = 1864.8 + 350 - (1250 + dinner) = 964.8 - dinner.
  Mean dinner ~776  ->  mean deficit ~189 kcal/day.
  Over 183 days to 2026-12-05: loss = 189 * 183 / 7700 ~ 4.5 kg  ->  80 - 4.5 = 75.5 kg projected
  ->  3.5 kg short of the 72 kg goal.

`build_hero_records` builds the objects in memory (ids assigned at construction, no DB needed) so
the engine + tests can reuse them. `seed` persists them, idempotently.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from sqlmodel import Session, select

from fdl.models import Account, Goal, Profile, Provenance, Transaction, WeightLog

USER_ID = "demo-user"

# 14 logged days ending the day before "now" (DEMO_TODAY = 2026-06-05). Dinners vary around ~776
# kcal to give the Monte Carlo some real adherence spread (sum 10,860 / 14 = 775.7).
_START = date(2026, 5, 22)
_DINNERS = [700, 750, 800, 850, 720, 780, 830, 700, 750, 800, 850, 720, 780, 830]


def _d(v: str | int) -> Decimal:
    return Decimal(str(v))


@dataclass
class HeroRecords:
    provenance: Provenance
    accounts: list[Account]
    profile: Profile
    weight_logs: list[WeightLog]
    transactions: list[Transaction]
    goal: Goal


def build_hero_records() -> HeroRecords:
    prov = Provenance(source_type="seed", source_ref="hero_scenario", confidence=1.0)

    log = Account(user_id=USER_ID, name="Activity Log", type="log", provenance_id=prov.id)

    profile = Profile(user_id=USER_ID, sex="female", age=27, height_cm=168.0,
                      activity_level="sedentary", provenance_id=prov.id)
    weight_logs = [
        WeightLog(user_id=USER_ID, date=date(2026, 6, 5), weight_kg=_d(80),
                  provenance_id=prov.id)
    ]

    def day(d: date, dinner: int) -> list[Transaction]:
        def entry(kcal: int, category: str, desc: str) -> Transaction:
            return Transaction(account_id=log.id, date=d, amount=_d(kcal), category=category,
                               description=desc, provenance_id=prov.id)
        return [
            entry(450, "meal", "Breakfast"),
            entry(650, "meal", "Lunch"),
            entry(150, "meal", "Snack"),
            entry(350, "workout", "Workout"),
            entry(dinner, "meal", "Dinner"),
        ]

    txns: list[Transaction] = []
    for i, dinner in enumerate(_DINNERS):
        txns += day(_START + timedelta(days=i), dinner)

    goal = Goal(user_id=USER_ID, label="Reach 72 kg by the wedding", target_weight=_d(72),
                target_date=date(2026, 12, 5), current_weight=_d(80), provenance_id=prov.id)

    return HeroRecords(provenance=prov, accounts=[log], profile=profile, weight_logs=weight_logs,
                       transactions=txns, goal=goal)


def seed(session: Session) -> Goal:
    existing = session.exec(select(Goal).where(Goal.user_id == USER_ID)).first()
    if existing:
        latest_weight = session.exec(select(WeightLog).where(WeightLog.user_id == USER_ID)).first()
        if latest_weight is None:
            prov = session.exec(select(Provenance).where(Provenance.id == existing.provenance_id)).first()
            if prov is None:
                prov = Provenance(source_type="seed", source_ref="hero_scenario", confidence=1.0)
                session.add(prov)
                session.flush()
            session.add(WeightLog(user_id=USER_ID, date=date(2026, 6, 5),
                                  weight_kg=existing.current_weight, provenance_id=prov.id))
            session.commit()
        return existing

    rec = build_hero_records()
    # Flush in FK-dependency order. The models use bare FK columns (no ORM relationships), so
    # SQLAlchemy can't infer insert order on its own; SQLite tolerates it (FKs off) but Postgres
    # enforces FKs immediately. Flushing provenance, then account + profile, before the rows that
    # reference them keeps the seed valid on both.
    session.add(rec.provenance)
    session.flush()
    for a in rec.accounts:
        session.add(a)
    session.add(rec.profile)
    session.flush()
    for w in rec.weight_logs:
        session.add(w)
    session.flush()
    for t in rec.transactions:
        session.add(t)
    session.add(rec.goal)
    session.commit()
    session.refresh(rec.goal)
    return rec.goal
