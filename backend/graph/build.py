"""Graph assembly + checkpointer (demo_architecture/04 §1, §5).

Persists every step so the step-7 HIL pause/resume is resumable. Local/tests use a SqliteSaver
file ($0); deploy uses a PostgresSaver on the same Neon DB as the FDL data (selected by a
postgres DATABASE_URL). The graph itself is identical either way.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from graph.critic import after_critic, critic_node, publish_node
from graph.hil import hil_review_node, open_hil_node
from graph.nodes import analyze_node, load_node, project_node, synthesize_node
from graph.state import CardState


def _build(checkpointer) -> "CompiledStateGraph":
    b = StateGraph(CardState)
    b.add_node("load", load_node)
    b.add_node("analyze", analyze_node)
    b.add_node("project", project_node)
    b.add_node("synthesize", synthesize_node)
    b.add_node("critic", critic_node)
    b.add_node("publish", publish_node)
    b.add_node("open_hil", open_hil_node)
    b.add_node("hil_review", hil_review_node)
    b.add_edge(START, "load")
    b.add_edge("load", "analyze")
    b.add_edge("analyze", "project")
    b.add_edge("project", "synthesize")
    b.add_edge("synthesize", "critic")
    b.add_conditional_edges("critic", after_critic,
                            {"publish": "publish", "synthesize": "synthesize",
                             "open_hil": "open_hil"})
    b.add_edge("open_hil", "hil_review")
    b.add_edge("publish", END)
    b.add_edge("hil_review", END)
    # Pause before hil_review: the run stops with state persisted until a human resolves it.
    return b.compile(checkpointer=checkpointer, interrupt_before=["hil_review"])


_pg_setup_done = False


def _ensure_pg_setup(checkpointer) -> None:
    # Create the checkpoint tables once per process (CREATE ... IF NOT EXISTS, so idempotent).
    global _pg_setup_done
    if not _pg_setup_done:
        checkpointer.setup()
        _pg_setup_done = True


@contextmanager
def card_graph():
    """Compiled graph with a fresh checkpointer connection (one per request -> thread-safe)."""
    url = os.getenv("DATABASE_URL", "")
    if url.startswith("postgres"):
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg import Connection
        from psycopg.rows import dict_row

        # PostgresSaver needs autocommit + dict rows; prepare_threshold=None keeps it safe on
        # Neon's PgBouncer pooler. Shares the Neon DB with the FDL tables.
        with Connection.connect(url, autocommit=True, prepare_threshold=None,
                                row_factory=dict_row) as conn:
            checkpointer = PostgresSaver(conn)
            _ensure_pg_setup(checkpointer)
            yield _build(checkpointer)
    else:
        path = os.getenv("CHECKPOINT_DB", "checkpoints.sqlite")
        with SqliteSaver.from_conn_string(path) as checkpointer:
            yield _build(checkpointer)
