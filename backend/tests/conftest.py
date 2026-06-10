"""One hermetic temp DB + checkpoint store for the whole test session.

pytest imports conftest before any test module, so this runs before `fdl.db` is first imported
(it caches a single engine from DATABASE_URL). Keeping it here avoids per-file env races.
"""
import os
import tempfile

_TMP = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_TMP, 'test.db')}"
os.environ["CHECKPOINT_DB"] = os.path.join(_TMP, "ckpt.sqlite")
os.environ["LLM_PROVIDER"] = "mock"

from fdl.db import get_session, init_db  # noqa: E402
from seed.hero_scenario import seed  # noqa: E402

init_db()
with get_session() as _s:
    seed(_s)
