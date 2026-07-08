"""Seed entry point: create tables, seed the hero scenario, and verify the log behind the goal.

    python seed_db.py

Prints the profile/goal/log entries and the engine's shortfall so you can confirm the seed lands
near the locked ~3.5 kg target.
"""
from __future__ import annotations

from sqlmodel import select

from engine import compute_shortfall, tdee
from fdl.db import get_session, init_db
from fdl.models import Account, Transaction
from repo import latest_weight_log, load_profile
from seed.hero_scenario import USER_ID, seed


def main() -> None:
    init_db()
    with get_session() as s:
        goal = seed(s)
        profile = load_profile(s)
        weight = latest_weight_log(s)

        accounts = {a.id: a for a in s.exec(select(Account).where(Account.user_id == USER_ID)).all()}
        txns = s.exec(select(Transaction)).all()
        t = tdee(profile, float(goal.current_weight))

        print(f"\nPROFILE: {profile.sex}, {profile.age}y, {profile.height_cm:.0f} cm, "
              f"{profile.activity_level}  ->  TDEE = {t:,.0f} kcal/day")
        print(f"GOAL: {goal.label} - {float(goal.current_weight):.1f} kg now, target "
              f"{float(goal.target_weight):.1f} kg by {goal.target_date:%b %Y}\n")
        if weight is not None:
            print(f"WEIGHT CHECK-IN: {weight.date} -> {float(weight.weight_kg):.1f} kg\n")
        print(f"{len(txns)} log entries across {len(accounts)} source(s):")
        for entry in sorted(txns, key=lambda x: (x.date, x.category)):
            print(f"  {entry.date}  {entry.category:8s} {float(entry.amount):>7,.0f} kcal  "
                  f"{entry.description}")

        sf = compute_shortfall(txns, goal, t).value_json
        print("\nENGINE:")
        print(f"  mean daily deficit = {sf['daily_deficit']} kcal/day")
        print(f"  days left = {sf['days_left']}")
        print(f"  projected weight = {sf['projected_weight']} kg")
        print(f"  SHORTFALL = {sf['shortfall_kg']} kg short of goal\n")


if __name__ == "__main__":
    main()
