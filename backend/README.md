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
- `POST /import/csv` — append a batch of log entries (see **Ingesting demo data** below).
- `POST /admin/reset` — restore the curated hero baseline (undo any imports).

## Ingesting demo data

> **Demo mechanism only.** The CSV import is a deliberately minimal way to get records into the demo —
> **not** how a real product would do it. A real build would ingest from where the data already lives
> (Apple Health / Google Fit, wearable APIs, barcode/photo food logging, webhook syncs) and map each
> source into the same canonical log-entry record. The ingestion layer is meant to be swapped; nothing
> downstream (engine, receipts, critic, human-in-the-loop) changes when you do.

`POST /import/csv` takes a fixed schema — one row per log entry:

```
date,amount,category,account,description
2026-06-15,1800,meal,Activity Log,Normal eating day
2026-06-15,400,workout,Activity Log,Morning run
```

- `date` ISO (`YYYY-MM-DD`); `amount` in kcal; `category` is `meal` (intake) or `workout` (burn);
  `account` names the source (matched by name — an unknown name creates a new source); `description`
  optional.
- A batch is **appended as new versioned rows under one provenance record — never an overwrite.** The
  engine recomputes on the next `/goal/recalc` or `/card/today`.
- Each batch carries a **confidence**; below `0.85` the next AI card routes to human review instead of
  auto-publishing.

A ready-to-use template lives at [`data/sample_activity_log.csv`](../data/sample_activity_log.csv).
Import it against the running API:

```powershell
$csv = Get-Content ..\data\sample_activity_log.csv -Raw
$body = @{ csv_text = $csv; confidence = 0.95 } | ConvertTo-Json
Invoke-RestMethod -Method Post http://localhost:8000/import/csv -ContentType "application/json" -Body $body
# then re-run /goal/recalc to see the shortfall move; POST /admin/reset restores the baseline
```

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
