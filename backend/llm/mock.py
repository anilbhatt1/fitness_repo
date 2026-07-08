"""Deterministic stand-in for the real LLM. Formats the engine's numbers into a card and ranks the
grounded candidate menu; invents nothing. Lets the whole pipeline run with no API key, and gives the
critic something to verify (every number it emits comes straight from ctx)."""
from __future__ import annotations


def _why(c: dict) -> str:
    """Coaching line per lever — deliberately number-free (the figures live in the label, which the
    critic already grounds), so the mock can't drift off the rails."""
    lever = c.get("lever")
    if lever == "eat_less":
        return "The most direct path — trims intake to fully close the gap."
    if lever == "move_more":
        return "Add some activity without changing what you eat."
    if lever == "extend_date":
        return "Keep your current pace; just reach your goal a little later."
    return "A grounded way to lift your odds."


def _tip(c: dict) -> str:
    """Practical behavior examples without inventing new kcal/km numbers."""
    lever = c.get("lever")
    if lever == "eat_less":
        return "Try a lighter lunch and dinner, skip liquid calories, or swap a heavy snack for fruit or curd."
    if lever == "move_more":
        return "Pick an activity you can repeat: a brisk walk, swim, cycling session, or short jog."
    if lever == "extend_date":
        return "Keep the current routine steady and use weekly check-ins to avoid drifting backward."
    return "Choose the version you can repeat most consistently this week."


class MockCardModel:
    name = "mock"

    def narrate(self, ctx: dict) -> str:
        short = ctx["shortfall"]
        label = ctx["goal_label"]
        when = ctx["target_date_human"]
        if short <= 0.05:
            return (f"Good news — you're on track for your goal: {label}. "
                    f"Keep this pace and you'll get there by {when}.")
        p = round(ctx["prob_success"] * 100)
        cands = ctx.get("candidates") or []
        top = cands[0]["label"].lower() if cands else "a small change"
        return (f"Heads up: at your current pace you're tracking {short:.1f} kg short of your goal "
                f"({label}) by {when} — about a {p}% chance of hitting your goal weight in time. "
                f"Quickest fix: {top}, and you're back on track.")

    def advise(self, ctx: dict) -> dict:
        """Card text + a deterministic ranking of the menu: full closes first, then best odds."""
        cands = ctx.get("candidates") or []
        ranked = sorted(cands, key=lambda c: (c["shortfall_after"] > 0.05,
                                              -c["prob_success"], c["label"]))[:3]
        actions = [{"id": c["id"], "why": _why(c), "tip": _tip(c)} for c in ranked]
        return {"card_text": self.narrate(ctx), "actions": actions}
