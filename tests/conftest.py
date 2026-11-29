import sys
import os
from pathlib import Path
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def isolate_arbitrust_db(tmp_path, monkeypatch):
    """
    Ensure every test in the suite uses a temporary database path
    so that tests never modify or create the real arbitrust_log.db.
    """
    test_db = str(tmp_path / "test_arbitrust_log.db")
    monkeypatch.setenv("ARBITRUST_DB", test_db)
    yield test_db
