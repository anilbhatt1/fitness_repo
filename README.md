# Fitness Buddy — an AI coach that can't make up numbers

A mobile-first fitness demo built around one idea: **the language model never computes or invents a
number.** It only narrates figures a deterministic engine already produced, and every figure it
writes is verified against that engine before a user ever sees it. The result is an AI coaching card
where each kg, kcal, and percentage is **auditable back to the meal or workout that produced it.**

This repository is the worked example for the article series **"The Verified Agent"** —
< link to article >.

## Contents
1. [Why](#why)
2. [Architecture](#architecture)
3. [The hero scenario](#the-hero-scenario)
4. [Run it locally ($0, no API key)](#run-it-locally-0-no-api-key)
5. [Layout](#layout)
6. [Deploying](#deploying)
7. [License](#license)

## Why

LLMs are fluent and confidently wrong with numbers. For anything quantitative — money, health,
logistics — "the model said so" is not good enough. The pattern here is general: put the math in
deterministic code, let the model do only what it's good at (turning numbers into a warm, readable
narrative), and place a **critic** between the model and the user that re-checks every claim. When
the critic can't verify something, the run pauses for a human instead of publishing.

The engineering spine — deterministic engine, grounded-LLM narration, provenance on every record,
a verifying critic, a human-in-the-loop fallback, and a Monte Carlo projector — is intentionally
**domain-agnostic**. Fitness is the example it's demonstrated on, not the limit of the design.

## Architecture

```
Activity Data Layer (immutable, versioned log of meals + workouts, each with provenance)
        │
        ▼
Deterministic fitness engine   ← all math lives here, no LLM
  • TDEE (Mifflin-St Jeor) + calorie balance
  • weight trajectory (7700 kcal ≈ 1 kg)
  • Monte Carlo projection over adherence variance
        │  (grounded numbers + source log-entry IDs)
        ▼
LLM narrator (Gemini / mock)   ← narrates only; forbidden to compute or re-round
        │
        ▼
Critic   ← re-extracts every kg/kcal/% from the text, rejects anything it can't trace
        │   (≤2 retries with feedback)
        ▼
   pass → publish the "Momentum" card     fail / low-confidence → human-in-the-loop
```

The narrator is a thin seam (`backend/llm/`) with two implementations: a **mock** model (deterministic,
no API key — used for local dev and the full test suite) and a **Gemini** provider (via Vertex AI,
keyless, or an API key). The pipeline is identical either way; only the narrator swaps.

The whole orchestration is a LangGraph state machine with checkpointing, so the human-in-the-loop
pause is durable: the run stops before publishing, a reviewer resolves it through the API, and the
run resumes from its checkpoint.

## The hero scenario

A user wants to reach a goal weight by an event date. At their currently-logged pace the engine
projects they land **~3.5 kg short** — so it offers three grounded fixes (eat a little less, move a
little more, or extend the date), each recomputed live with its own probability of success from the
Monte Carlo run. Change any input and everything recalculates; tap any number to see the exact meals
and workouts behind it.

## Run it locally ($0, no API key)

Backend (SQLite + the mock model — no Postgres, no key, no spend):

```bash
cd backend
python -m venv .venv
# Windows:  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS/Linux:  .venv/bin/python -m pip install -r requirements.txt
python seed_db.py                         # seed + verify the hero scenario lands ~3.5 kg short
python -m uvicorn api.main:app --reload    # http://localhost:8000
```

Frontend (Expo — runs on web, iOS, and Android from one codebase):

```bash
cd app
npm install
npm run web
```

Tests (the critic, provenance, HIL resume, and the engine are all covered):

```bash
cd backend
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Layout

```
backend/
  fdl/        data layer — schema (Profile, Activity log, Goal, EngineResult) + DB session
  engine/     deterministic TDEE + shortfall + Monte Carlo; no LLM, no I/O
  llm/        narrator seam — mock (default) + Gemini provider
  graph/      LangGraph: state, nodes, critic, human-in-the-loop, build (checkpointer + interrupt)
  seed/       curated hero-scenario data
  api/        FastAPI: /goal/recalc, /provenance, /card/today, /hil
  tests/      engine / API / graph / critic / HIL / provenance tests
app/          Expo (React Native) client — Momentum card, live levers, tap-to-provenance
```

## Deploying

The app runs anywhere that hosts a container. The reference path is a single scale-to-zero service
(API + the exported web bundle, served same-origin) plus a serverless Postgres database, with the
LLM billed per token — so it costs ~nothing while idle. Configuration is entirely through
environment variables (`backend/.env.example` lists them); set your own project, region, database
URL, and `LLM_PROVIDER=gemini` to go live. No provider account details are baked into the code.

## License

MIT — see [LICENSE](LICENSE). Set the copyright holder before publishing.
