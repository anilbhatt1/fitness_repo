# Fitness Buddy — Backend

The Activity Data Layer (ADL), the deterministic fitness engine, and the live-recalc + AI-card API.

## Setup

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

SQLite by default (`fitness_buddy.db`). Switch to Neon Postgres by setting `DATABASE_URL`
(see `.env.example`); no code change.

## Run

```powershell
# seed + verify the hero scenario lands near 3.5 kg short
.\.venv\Scripts\python.exe seed_db.py

# the API (steps the frontend will call) — seeds on startup
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

Endpoints:
- `POST /goal/recalc` — body `{"extra_deficit": 148, "delta_days": 0}` -> recomputed shortfall (kg),
  Monte Carlo bands, and 3 fixes. Engine-only, no LLM (the fast live-drag path).
- `GET /provenance/{engine_result_id}` — receipts: the number's formula + every source
  log entry (meal/workout) + where each came from.
- `POST /card/today` — runs the LangGraph pipeline (load->analyze->project->synthesize->critic);
  the LLM narrates the engine's numbers into a Momentum Card. Every claim links to an EngineResult
  (tappable via `/provenance`). The critic verifies every number (≤2 retries); unverifiable or
  low-confidence runs pause for a human (`pending_hil: true`). Body `{"confidence_override": 0.5}`
  forces the HIL path for the demo. Mock model default (`LLM_PROVIDER=mock`, no API key).
  Checkpoints persist to `CHECKPOINT_DB` (SQLite; Neon Postgres for deploy).
- `GET /hil` — open human-review tasks.
- `POST /hil/{id}/resolve` — body `{"decision": "approve"}`; resolves the task and resumes the
  paused run from its checkpoint, then publishes (approve) or holds (reject).

## Test

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

## Layout

```
fdl/models.py   canonical schema — Profile, Activity log, Goal, EngineResult (demo_architecture/02)
fdl/db.py       engine + session (SQLite default, Postgres via DATABASE_URL)
engine/core.py  deterministic TDEE + shortfall + Monte Carlo (demo_architecture/03); no LLM, no I/O
repo.py         shared data access + serialization (used by api + graph)
llm/            provider-flexible model seam; mock default (no API key needed)
graph/          LangGraph: state, nodes, critic, hil, build (SqliteSaver checkpointer + interrupt)
seed/           curated hero-scenario data (build_hero_records is reused by tests)
api/main.py     FastAPI: /goal/recalc, /provenance, /card/today, /hil, /hil/{id}/resolve
seed_db.py      init + seed + verify the seed lands near 3.5 kg short
tests/          conftest (one temp DB) + engine/API/graph/critic/hil/advisor/import tests
```

## Next

Deploy (Cloud Run + Neon + static web) and wire the real Gemini provider in place of the mock
(`llm/base.py` seam). The AI loop is complete and runs on the mock today.
