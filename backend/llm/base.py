"""Provider-flexible LLM seam (demo_architecture/04 §6).

The model NEVER computes a number — it only narrates the grounded numbers it is handed. Swap
providers via LLM_PROVIDER; the demo defaults to a deterministic mock so it runs with no API key.
"""
from __future__ import annotations

import os
from typing import Protocol, runtime_checkable


@runtime_checkable
class CardModel(Protocol):
    name: str

    def narrate(self, ctx: dict) -> str:
        """Turn grounded numbers (ctx) into the Today Card narrative. No math here."""
        ...

    def advise(self, ctx: dict) -> dict:
        """Layer C: write the card AND rank/coach the top 3 from the grounded candidate menu.
        Returns {"card_text": str, "actions": [{"id": candidate_id, "why": str, "tip": str}, ...]}. The model
        only SELECTS from `ctx["candidates"]` and explains — it never invents a number or a lever."""
        ...


def get_model() -> CardModel:
    provider = os.getenv("LLM_PROVIDER", "mock").lower()
    if provider == "mock":
        from llm.mock import MockCardModel
        return MockCardModel()
    if provider == "gemini":
        from llm.gemini import GeminiCardModel
        return GeminiCardModel()
    # Other providers (claude / openai) wire in here once needed.
    raise NotImplementedError(
        f"LLM provider '{provider}' not wired yet — set LLM_PROVIDER=mock for the demo."
    )
