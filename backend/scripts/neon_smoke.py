r"""Neon/Postgres smoke test — validates the deploy DB path end to end.

Run it with DATABASE_URL pointing at Neon (and LLM on mock or vertex). It exercises exactly what
Cloud Run will: FDL tables on Postgres, the seed, the full card pipeline, and the HIL
interrupt -> resume across fresh checkpointer connections (the durability the swap is for).

    cd C:\fitness_buddy\backend
    $env:DATABASE_URL='postgresql://neondb_owner:<pwd>@ep-...-pooler.../neondb?sslmode=require&channel_binding=require'
    $env:LLM_PROVIDER='mock'      # or 'gemini' with GEMINI_BACKEND='vertex'
    .\.venv\Scripts\python.exe scripts\neon_smoke.py
"""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

# Allow `python scripts\neon_smoke.py` from the backend dir: put the backend root on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

assert os.getenv("DATABASE_URL", "").startswith("postgres"), \
    "set DATABASE_URL to the Neon postgres string first"

from fdl.db import get_session, init_db          # noqa: E402  (import after env is set)
from graph import card_graph                       # noqa: E402
from seed.hero_scenario import seed                # noqa: E402


def _run(init_state):
    tid = uuid.uuid4().hex
    cfg = {"configurable": {"thread_id": tid}}
    with card_graph() as g:
        final = g.invoke(init_state, config=cfg)
        paused = bool(g.get_state(cfg).next)
    return tid, final, paused


def main() -> None:
    print("1) init_db + seed on Postgres ...", end=" ")
    init_db()
    with get_session() as s:
        seed(s)
    print("ok")

    print("2) full card run ...", end=" ")
    _, final, paused = _run({})
    card = final.get("published_card")
    assert card and "3.5 kg" in card["text"], f"unexpected card: {card}"
    assert not paused
    print(f"ok -> {card['text'][:70]}...")

    print("3) low-confidence -> HIL interrupt ...", end=" ")
    tid, final, paused = _run({"confidence_override": 0.5})
    assert paused, "expected the run to pause for HIL"
    print(f"ok (paused, task={final.get('hil_task_id')})")

    print("4) resume from checkpoint (fresh connection) -> publish ...", end=" ")
    cfg = {"configurable": {"thread_id": tid}}
    with card_graph() as g:                 # new connection: proves the checkpoint persisted
        g.update_state(cfg, {"hil_decision": "approve"})
        final = g.invoke(None, config=cfg)
    assert final.get("published_card"), "resume did not publish"
    print("ok")

    print("\nPASS — Postgres FDL + checkpointer + HIL resume all work on Neon.")


if __name__ == "__main__":
    main()
