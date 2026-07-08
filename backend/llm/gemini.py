"""Gemini provider for the LLM seam (demo_architecture/04 §6).

Narration only: the model is handed numbers the engine already computed and must not invent,
recompute, or re-round any figure. The step-6 critic re-extracts every kg/kcal/% from the text and
rejects anything it can't trace to an EngineResult, retrying with feedback — so the prompt's job
is to keep the model on the rails the first time by handing it the figures pre-formatted and
forbidding any others.

Selected via LLM_PROVIDER=gemini. Two auth backends (GEMINI_BACKEND):
  vertex   (default) — keyless: authenticates as the runtime identity via ADC (the service
           account on Cloud Run, or `gcloud auth application-default login` locally). Billed
           through GCP, so it draws on GCP credits.
  aistudio            — uses an API key (LLM_API_KEY). Separate prepay billing, not GCP credits.

Reads: GEMINI_BACKEND, LLM_MODEL (default below), GCP_PROJECT, GCP_LOCATION (vertex),
LLM_API_KEY (aistudio only).
"""
from __future__ import annotations

import os

DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_PROJECT = "fitness-buddy-demo"
DEFAULT_LOCATION = "asia-south1"  # Gemini 2.5 Flash is available here

_SYSTEM = (
    "You write the daily 'Momentum' card for a Gen-Z fitness app — a short, warm, screenshot-worthy "
    "read on where someone stands against a body-weight goal and what to do next. "
    "Voice: confident, encouraging, motivating, never preachy, shaming, or alarmist about weight. "
    "3 to 5 short sentences. Structure: (1) where they stand today, (2) the likely range they're "
    "heading for, (3) the top move(s) and the WHY — coach them, don't just list. "
    "HARD RULES: every weight (kg), calorie (kcal) and percentage you use is pre-computed and listed "
    "under ALLOWED — use ONLY those, written exactly as shown. Never invent, recompute, re-round, or "
    "add any other number. The move labels under ALLOWED already include their numbers; copy them "
    "verbatim. No false certainty ('guaranteed'), no unsafe advice (starving, crash diets, pills)."
)


def _build_prompt(ctx: dict) -> str:
    """Hand the model the full grounded picture and a tight task. Pure function — unit tested
    without an API key. Every figure here is an engine output the step-6 critic grounds."""
    label = ctx["goal_label"]
    when = ctx["target_date_human"]
    short = ctx["shortfall"]

    if short <= 0.05:
        allowed = (f"- goal: {label}\n- target date: {when}\n"
                   "- status: ON TRACK (no shortfall, no percentage)")
        task = (f"Give an upbeat reading: the user is on track for their goal ({label}) by {when}. "
                f"Coach them to hold the pace. State no weight, calorie, or percentage.")
    else:
        pct = round(ctx["prob_success"] * 100)
        moves = ctx.get("fixes") or []
        # Each label already carries its kcal/days; the % is the post-move odds.
        move_lines = "\n".join(
            f"   {i}. {m['label']} — then about {round(m['prob_success'] * 100)}% chance"
            for i, m in enumerate(moves, 1)
        ) or "   1. a small change"
        allowed = (
            f"- goal: {label}\n"
            f"- target date: {when}\n"
            f"- current weight (write exactly): {ctx['current_weight']:.1f} kg\n"
            f"- goal weight (write exactly): {ctx['target_weight']:.1f} kg\n"
            f"- current pace (write exactly): {ctx['daily_deficit']} kcal/day deficit\n"
            f"- shortfall at this pace (write exactly): {short:.1f} kg\n"
            f"- chance of hitting the goal weight in time (write exactly): {pct}%\n"
            f"- likely landing range, where most outcomes fall (write exactly): "
            f"{ctx['p10']:.1f} to {ctx['p90']:.1f} kg\n"
            f"- your moves (copy each label verbatim; you MAY state its % chance):\n{move_lines}"
        )
        task = (f"Read the user their Momentum card for their goal ({label}) by {when}: where they "
                f"stand ({short:.1f} kg short, {pct}% chance, heading for the landing range), then "
                f"rank the moves above and explain WHY the top one helps most. Stay grounded in the "
                f"ALLOWED figures.")

    lines = ["ALLOWED:", allowed, "", f"TASK: {task}"]
    feedback = ctx.get("critic_feedback")
    if feedback:
        lines += ["", "Your previous draft was rejected for: " + "; ".join(feedback) +
                  ". Rewrite using ONLY the ALLOWED figures above, exactly as written, and fix "
                  "any tone problem flagged."]
    return "\n".join(lines)


_ADVISE_SYSTEM = (
    "You are the coach for a Gen-Z fitness app. Output STRICT JSON only — no prose outside the JSON. "
    "Write the daily 'Momentum' card as `card_text`: warm, confident, motivating, 3 to 5 short "
    "sentences, grounded ONLY in the ALLOWED figures (never invent, recompute, or re-round any "
    "weight, calorie, or percentage). Then SELECT and RANK the 3 best moves for THIS user from MENU — "
    "pick the ones that actually fit (a move that only partly closes the gap can still be worth "
    "ranking, with honest framing). Refer to each by its exact id. Give each a one-line `why` and "
    "one practical `tip`. Tips can suggest behaviors such as lighter meals, walking, swimming, "
    "cycling, or meal prep, but must not introduce new kg, kcal, distance, duration, or percentage "
    "numbers unless they are already in ALLOWED or MENU."
)


def _build_advise_prompt(ctx: dict) -> str:
    """Hand the model the grounded figures + the candidate MENU and ask for ranked picks as JSON.
    Pure function — unit tested without an API key."""
    label = ctx["goal_label"]
    when = ctx["target_date_human"]
    short = ctx["shortfall"]

    if short <= 0.05:
        allowed = (f"- goal: {label}\n- target date: {when}\n"
                   "- status: ON TRACK (no shortfall, no percentage)")
        body = ["ALLOWED:", allowed, "", "MENU: (no moves needed — on track)", "",
                'TASK: Upbeat on-track Momentum card for the goal by the date; no kg/kcal/%. '
                'Return JSON {"card_text": "...", "actions": []}.']
        return "\n".join(body)

    pct = round(ctx["prob_success"] * 100)
    allowed = (
        f"- goal: {label}\n"
        f"- target date: {when}\n"
        f"- current weight (write exactly): {ctx['current_weight']:.1f} kg\n"
        f"- goal weight (write exactly): {ctx['target_weight']:.1f} kg\n"
        f"- current pace (write exactly): {ctx['daily_deficit']} kcal/day deficit\n"
        f"- shortfall at this pace (write exactly): {short:.1f} kg\n"
        f"- chance of hitting the goal weight in time (write exactly): {pct}%\n"
        f"- likely landing range, where most outcomes fall (write exactly): "
        f"{ctx['p10']:.1f} to {ctx['p90']:.1f} kg"
    )
    menu = ctx.get("candidates") or []
    menu_lines = "\n".join(
        f"  [{c['id']}] {c['label']} — closes to {c['shortfall_after']:.1f} kg short, "
        f"then {round(c['prob_success'] * 100)}% odds (lever: {c['lever']})"
        for c in menu
    ) or "  (none)"
    task = ('Write card_text grounded ONLY in ALLOWED, then choose and RANK the 3 best moves from '
            'MENU for this user. Refer to each by its exact id. For each action, write one-line '
            '"why" and one practical "tip"; do not add new numbers in either field. Return JSON: '
            '{"card_text": "...", "actions": [{"id": "<menu id>", "why": "...", "tip": "..."}]}.')
    lines = ["ALLOWED:", allowed, "", "MENU (pick & rank the best 3 by id):", menu_lines, "",
             f"TASK: {task}"]
    feedback = ctx.get("critic_feedback")
    if feedback:
        lines += ["", "Your previous draft was rejected for: " + "; ".join(feedback) +
                  ". Fix it and re-output valid JSON using ONLY the ALLOWED figures and MENU ids."]
    return "\n".join(lines)


def _make_client():
    from google import genai  # lazy: only imported when this provider is actually selected

    backend = os.getenv("GEMINI_BACKEND", "vertex").lower()
    if backend == "vertex":
        # Keyless — authenticates as the runtime identity (Cloud Run SA, or local user ADC).
        return genai.Client(
            vertexai=True,
            project=os.getenv("GCP_PROJECT", DEFAULT_PROJECT),
            location=os.getenv("GCP_LOCATION", DEFAULT_LOCATION),
        )
    if backend == "aistudio":
        return genai.Client(api_key=os.environ["LLM_API_KEY"])
    raise ValueError(f"unknown GEMINI_BACKEND '{backend}' — use 'vertex' or 'aistudio'.")


class GeminiCardModel:
    name = "gemini"

    def __init__(self) -> None:
        self._model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
        self.name = self._model
        self._client = _make_client()

    def narrate(self, ctx: dict) -> str:
        from google.genai import types

        # 2.5 Flash is a thinking model. The richer synthesis (rank the moves, explain the why)
        # benefits from a little reasoning, so we give thinking a budget instead of disabling it.
        # Thinking shares the response budget, so max_output_tokens is raised well above the
        # ~5-sentence card to leave room for both. budget 0 restores the old no-think path.
        thinking_budget = int(os.getenv("GEMINI_THINKING_BUDGET", "512"))
        max_output = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "1024"))
        resp = self._client.models.generate_content(
            model=self._model,
            contents=_build_prompt(ctx),
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM,
                temperature=0.4,        # a touch of personality; the critic still locks the numbers
                max_output_tokens=max_output,
                thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
            ),
        )
        return (resp.text or "").strip()

    def advise(self, ctx: dict) -> dict:
        """One JSON-structured call: the Momentum card_text + the ranked picks from the menu."""
        import json

        from google.genai import types

        thinking_budget = int(os.getenv("GEMINI_THINKING_BUDGET", "512"))
        max_output = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "1024"))
        resp = self._client.models.generate_content(
            model=self._model,
            contents=_build_advise_prompt(ctx),
            config=types.GenerateContentConfig(
                system_instruction=_ADVISE_SYSTEM,
                temperature=0.4,
                max_output_tokens=max_output,
                thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
                response_mime_type="application/json",
            ),
        )
        raw = (resp.text or "").strip()
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            data = {"card_text": raw, "actions": []}  # critic will catch a malformed/empty draft
        actions = [{"id": a.get("id"), "why": (a.get("why") or "").strip(),
                    "tip": (a.get("tip") or "").strip()}
                   for a in (data.get("actions") or []) if a.get("id")][:3]
        return {"card_text": (data.get("card_text") or "").strip(), "actions": actions}
