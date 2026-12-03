"""
gateway/request_log.py
----------------------
Local SQLite-based request logging and savings calculation for Arbitrust.

Records request outcomes, latencies, and token cost estimates (actual API cost
or avoided API cost) using only the Python standard library sqlite3 module.
"""

import os
import sys
import sqlite3
from datetime import datetime, timezone, timedelta
from pathlib import Path

def _resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        if (ancestor / "pyproject.toml").is_file() and (ancestor / "gateway").is_dir():
            return ancestor
    return Path.home() / ".arbitrust"


PROJECT_ROOT = _resolve_project_root()

_WARNED = False

# Assumed token counts for direct calculator-resolved requests (date offset, ranking).
# Questions are typically ~35 tokens and answers ~15 tokens.
CALCULATOR_ASSUMED_TOKENS_IN = 35
CALCULATOR_ASSUMED_TOKENS_OUT = 15

ALL_SOURCES = ("local", "api", "calculator", "unverified", "error")


def get_db_path() -> Path:
    """Return the configured SQLite DB path from ARBITRUST_DB or default to project root."""
    env_path = os.getenv("ARBITRUST_DB")
    if env_path:
        return Path(env_path)
    return PROJECT_ROOT / "arbitrust_log.db"


def calculate_cost(tokens_in: int, tokens_out: int) -> float:
    """
    Estimate cost in USD based on COST_PER_M_IN and COST_PER_M_OUT environment variables.
    Both default to 0.0 (e.g. for free-tier providers).
    """
    try:
        cost_in = float(os.getenv("COST_PER_M_IN", "0.0"))
    except (ValueError, TypeError):
        cost_in = 0.0
    try:
        cost_out = float(os.getenv("COST_PER_M_OUT", "0.0"))
    except (ValueError, TypeError):
        cost_out = 0.0

    cost = ((tokens_in or 0) / 1_000_000 * cost_in) + ((tokens_out or 0) / 1_000_000 * cost_out)
    return round(cost, 8)


def _get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a fresh SQLite connection with row factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def normalize_prompt(prompt: str) -> str:
    """Normalize a prompt for exact-question cache lookup."""
    if not prompt:
        return ""
    return " ".join(prompt.split()).strip().lower()


def _init_db(conn: sqlite3.Connection) -> None:
    """Lazily create the requests and answer_cache tables if they do not already exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            source TEXT NOT NULL,
            samples_agreed INTEGER,
            latency_s REAL NOT NULL,
            api_cost_usd REAL NOT NULL,
            est_avoided_usd REAL NOT NULL,
            prompt_chars INTEGER NOT NULL,
            prompt_text TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS answer_cache (
            normalized_prompt TEXT PRIMARY KEY,
            answer TEXT NOT NULL,
            source TEXT NOT NULL,
            samples_agreed INTEGER,
            agreed_count INTEGER,
            total_samples INTEGER,
            confidence REAL,
            est_avoided_usd REAL NOT NULL DEFAULT 0.0,
            created_at TEXT NOT NULL
        )
        """
    )
    existing_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(answer_cache)").fetchall()
    }
    if "agreed_count" not in existing_cols:
        conn.execute("ALTER TABLE answer_cache ADD COLUMN agreed_count INTEGER")
    if "total_samples" not in existing_cols:
        conn.execute("ALTER TABLE answer_cache ADD COLUMN total_samples INTEGER")
    if "confidence" not in existing_cols:
        conn.execute("ALTER TABLE answer_cache ADD COLUMN confidence REAL")
    conn.commit()


def log_request(
    source: str,
    latency_s: float,
    prompt: str,
    samples_agreed: bool | None = None,
    api_cost_usd: float = 0.0,
    est_avoided_usd: float = 0.0,
    db_path: Path | str | None = None,
) -> None:
    """
    Log an Arbitrust request to the SQLite database.
    Never raises an exception; warns to stderr at most once per process on failure.
    """
    global _WARNED
    try:
        path = Path(db_path) if db_path is not None else get_db_path()
        with _get_connection(path) as conn:
            _init_db(conn)
            agreed_int = None if samples_agreed is None else (1 if samples_agreed else 0)
            prompt_chars = len(prompt) if prompt else 0
            prompt_text = prompt if os.getenv("ARBITRUST_LOG_PROMPTS") == "1" else None
            ts = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO requests (
                    ts, source, samples_agreed, latency_s,
                    api_cost_usd, est_avoided_usd, prompt_chars, prompt_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    source,
                    agreed_int,
                    float(latency_s or 0.0),
                    float(api_cost_usd or 0.0),
                    float(est_avoided_usd or 0.0),
                    prompt_chars,
                    prompt_text,
                ),
            )
            conn.commit()
    except Exception as exc:
        if not _WARNED:
            sys.stderr.write(f"Warning: Arbitrust request logging failed: {exc}\n")
            _WARNED = True


def get_stats(days: int | None = None, db_path: Path | str | None = None) -> dict:
    """
    Aggregate statistics from the requests table.
    Optionally filters by the last `days` days.
    """
    path = Path(db_path) if db_path is not None else get_db_path()
    empty_stats = {
        "total_requests": 0,
        "counts": {s: 0 for s in ALL_SOURCES},
        "percentages": {s: 0.0 for s in ALL_SOURCES},
        "pct_without_api": 0.0,
        "total_api_cost_usd": 0.0,
        "total_est_avoided_usd": 0.0,
        "avg_latency_s": {s: 0.0 for s in ALL_SOURCES},
        "first_request_ts": None,
    }

    if not path.exists():
        return empty_stats

    try:
        with _get_connection(path) as conn:
            _init_db(conn)
            if days is not None and days > 0:
                cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
                cursor = conn.execute(
                    "SELECT * FROM requests WHERE ts >= ? ORDER BY ts ASC", (cutoff,)
                )
            else:
                cursor = conn.execute("SELECT * FROM requests ORDER BY ts ASC")
            rows = cursor.fetchall()
    except Exception as exc:
        global _WARNED
        if not _WARNED:
            sys.stderr.write(f"Warning: Arbitrust stats retrieval failed: {exc}\n")
            _WARNED = True
        return empty_stats

    if not rows:
        return empty_stats

    total = len(rows)
    first_ts = rows[0]["ts"]
    counts = {s: 0 for s in ALL_SOURCES}
    latencies = {s: 0.0 for s in ALL_SOURCES}
    total_api_cost = 0.0
    total_est_avoided = 0.0

    for r in rows:
        src = r["source"]
        counts[src] = counts.get(src, 0) + 1
        latencies[src] = latencies.get(src, 0.0) + (r["latency_s"] or 0.0)
        total_api_cost += r["api_cost_usd"] or 0.0
        total_est_avoided += r["est_avoided_usd"] or 0.0

    percentages = {
        s: round((counts[s] / total) * 100.0, 1) for s in counts
    }
    without_api_count = counts.get("local", 0) + counts.get("calculator", 0)
    pct_without_api = round((without_api_count / total) * 100.0, 1)

    avg_latency = {
        s: round(latencies[s] / counts[s], 3) if counts[s] > 0 else 0.0
        for s in counts
    }

    return {
        "total_requests": total,
        "counts": counts,
        "percentages": percentages,
        "pct_without_api": pct_without_api,
        "total_api_cost_usd": round(total_api_cost, 6),
        "total_est_avoided_usd": round(total_est_avoided, 6),
        "avg_latency_s": avg_latency,
        "first_request_ts": first_ts,
    }


def get_history(limit: int = 20, db_path: Path | str | None = None) -> list[dict]:
    """
    Return recent request records WITHOUT prompt_text, ordered newest first.
    """
    path = Path(db_path) if db_path is not None else get_db_path()
    if not path.exists():
        return []

    limit = min(max(1, limit), 100)
    try:
        with _get_connection(path) as conn:
            _init_db(conn)
            cursor = conn.execute(
                """
                SELECT id, ts, source, samples_agreed, latency_s,
                       api_cost_usd, est_avoided_usd, prompt_chars
                FROM requests
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()
            return [
                {
                    "id": r["id"],
                    "ts": r["ts"],
                    "source": r["source"],
                    "samples_agreed": bool(r["samples_agreed"]) if r["samples_agreed"] is not None else None,
                    "latency_s": round(r["latency_s"], 3),
                    "api_cost_usd": round(r["api_cost_usd"], 6),
                    "est_avoided_usd": round(r["est_avoided_usd"], 6),
                    "prompt_chars": r["prompt_chars"],
                }
                for r in rows
            ]
    except Exception as exc:
        global _WARNED
        if not _WARNED:
            sys.stderr.write(f"Warning: Arbitrust history retrieval failed: {exc}\n")
            _WARNED = True
        return []


def get_cached_answer(prompt: str, db_path: Path | str | None = None) -> dict | None:
    """Return a cached verified answer for `prompt` (normalized), or None on miss."""
    global _WARNED
    norm = normalize_prompt(prompt)
    if not norm:
        return None
    path = Path(db_path) if db_path is not None else get_db_path()
    if not path.exists():
        return None
    try:
        with _get_connection(path) as conn:
            _init_db(conn)
            row = conn.execute(
                """
                SELECT answer, source, samples_agreed, agreed_count, total_samples, confidence, est_avoided_usd
                FROM answer_cache
                WHERE normalized_prompt = ?
                """,
                (norm,),
            ).fetchone()
            if row is None:
                return None
            return {
                "answer": row["answer"],
                "source": row["source"],
                "samples_agreed": bool(row["samples_agreed"]) if row["samples_agreed"] is not None else None,
                "agreed_count": row["agreed_count"],
                "total_samples": row["total_samples"],
                "confidence": float(row["confidence"]) if row["confidence"] is not None else (1.0 if row["source"] == "calculator" else None),
                "est_avoided_usd": float(row["est_avoided_usd"] or 0.0),
            }
    except Exception as exc:
        if not _WARNED:
            sys.stderr.write(f"Warning: Arbitrust cache lookup failed: {exc}\n")
            _WARNED = True
        return None


def cache_answer(
    prompt: str,
    answer: str,
    source: str,
    samples_agreed: bool | None = None,
    agreed_count: int | None = None,
    total_samples: int | None = None,
    confidence: float | None = None,
    est_avoided_usd: float = 0.0,
    db_path: Path | str | None = None,
) -> None:
    """Store a verified answer in the exact-question cache."""
    global _WARNED
    norm = normalize_prompt(prompt)
    if not norm or not answer or source not in ("local", "api", "calculator"):
        return
    try:
        path = Path(db_path) if db_path is not None else get_db_path()
        with _get_connection(path) as conn:
            _init_db(conn)
            agreed_int = None if samples_agreed is None else (1 if samples_agreed else 0)
            created_at = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT OR REPLACE INTO answer_cache (
                    normalized_prompt, answer, source, samples_agreed,
                    agreed_count, total_samples, confidence, est_avoided_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm,
                    answer,
                    source,
                    agreed_int,
                    agreed_count,
                    total_samples,
                    float(confidence) if confidence is not None else None,
                    float(est_avoided_usd or 0.0),
                    created_at,
                ),
            )
            conn.commit()
    except Exception as exc:
        if not _WARNED:
            sys.stderr.write(f"Warning: Arbitrust cache write failed: {exc}\n")
            _WARNED = True


def clear_cache(db_path: Path | str | None = None) -> int:
    """Delete all cached exact-question answers and return deleted row count."""
    global _WARNED
    path = Path(db_path) if db_path is not None else get_db_path()
    if not path.exists():
        return 0
    try:
        with _get_connection(path) as conn:
            _init_db(conn)
            cur = conn.execute("DELETE FROM answer_cache")
            conn.commit()
            return cur.rowcount or 0
    except Exception as exc:
        if not _WARNED:
            sys.stderr.write(f"Warning: Arbitrust cache reset failed: {exc}\n")
            _WARNED = True
        return 0


def clear_history(db_path: Path | str | None = None) -> int:
    """Delete all logged requests and cached answers from SQLite and return deleted request count."""
    path = Path(db_path) if db_path is not None else get_db_path()
    if not path.exists():
        return 0
    try:
        with _get_connection(path) as conn:
            _init_db(conn)
            cur = conn.execute("DELETE FROM requests")
            conn.execute("DELETE FROM answer_cache")
            conn.commit()
            return cur.rowcount or 0
    except Exception as exc:
        global _WARNED
        if not _WARNED:
            sys.stderr.write(f"Warning: Arbitrust history reset failed: {exc}\n")
            _WARNED = True
        return 0
