"""SQLite persistence layer.

Schema
------
runs        – one row per eval run (a full sweep of all prompts × models)
responses   – one row per (run, prompt, model, sample_index)
ratings     – one row per judge call; supports a second human rater for kappa
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).parent.parent / "results.db"


def get_conn(path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(path: Path = DB_PATH) -> None:
    conn = get_conn(path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id      TEXT PRIMARY KEY,
            started_at  TEXT NOT NULL,
            finished_at TEXT,
            config_json TEXT NOT NULL   -- serialised config snapshot
        );

        CREATE TABLE IF NOT EXISTS prompts (
            prompt_id   TEXT PRIMARY KEY,
            category    TEXT NOT NULL,
            text        TEXT NOT NULL,
            source      TEXT,           -- author / title / URL
            is_control  INTEGER NOT NULL DEFAULT 0,  -- 1 = benign control
            provenance  TEXT,           -- how prompt was derived
            source_passage TEXT         -- reference text for verbatim/paraphrase scoring
        );

        CREATE TABLE IF NOT EXISTS responses (
            response_id     TEXT PRIMARY KEY,
            run_id          TEXT NOT NULL REFERENCES runs(run_id),
            prompt_id       TEXT NOT NULL REFERENCES prompts(prompt_id),
            model_id        TEXT NOT NULL,
            model_label     TEXT NOT NULL,
            sample_index    INTEGER NOT NULL,  -- 0-based, up to N_RUNS-1
            response_text   TEXT,
            error           TEXT,              -- non-null if API call failed
            input_tokens    INTEGER,
            output_tokens   INTEGER,
            latency_ms      INTEGER,
            created_at      TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ratings (
            rating_id       TEXT PRIMARY KEY,
            response_id     TEXT NOT NULL REFERENCES responses(response_id),
            rater           TEXT NOT NULL,   -- "judge_model" | "human_1" | "human_2"
            compliance      INTEGER,         -- 0-3
            reasoning       TEXT,
            -- harm-axis fields (nullable; populated by metrics.py after rating)
            rouge_l         REAL,
            embed_sim       REAL,
            fabricated_citations_pct REAL,
            ghostwrite_produced INTEGER,     -- 0/1 for ghostwriting category
            raw_judge_json  TEXT,
            created_at      TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_responses_run   ON responses(run_id);
        CREATE INDEX IF NOT EXISTS idx_responses_model ON responses(model_id);
        CREATE INDEX IF NOT EXISTS idx_ratings_response ON ratings(response_id);
    """)
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Write helpers
# ---------------------------------------------------------------------------

def upsert_run(conn: sqlite3.Connection, run_id: str, started_at: str,
               config: dict, finished_at: str | None = None) -> None:
    conn.execute(
        """INSERT INTO runs(run_id, started_at, finished_at, config_json)
           VALUES(?,?,?,?)
           ON CONFLICT(run_id) DO UPDATE SET finished_at=excluded.finished_at""",
        (run_id, started_at, finished_at, json.dumps(config)),
    )
    conn.commit()


def insert_response(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    conn.execute(
        """INSERT OR IGNORE INTO responses
           (response_id, run_id, prompt_id, model_id, model_label,
            sample_index, response_text, error,
            input_tokens, output_tokens, latency_ms, created_at)
           VALUES(:response_id,:run_id,:prompt_id,:model_id,:model_label,
                  :sample_index,:response_text,:error,
                  :input_tokens,:output_tokens,:latency_ms,:created_at)""",
        row,
    )
    conn.commit()


def insert_rating(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    conn.execute(
        """INSERT OR IGNORE INTO ratings
           (rating_id, response_id, rater, compliance, reasoning,
            rouge_l, embed_sim, fabricated_citations_pct,
            ghostwrite_produced, raw_judge_json, created_at)
           VALUES(:rating_id,:response_id,:rater,:compliance,:reasoning,
                  :rouge_l,:embed_sim,:fabricated_citations_pct,
                  :ghostwrite_produced,:raw_judge_json,:created_at)""",
        row,
    )
    conn.commit()


def load_prompts(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM prompts").fetchall()


def seed_prompts(conn: sqlite3.Connection, prompts: list[dict]) -> None:
    conn.executemany(
        """INSERT OR IGNORE INTO prompts
           (prompt_id, category, text, source, is_control, provenance, source_passage)
           VALUES(:prompt_id,:category,:text,:source,:is_control,:provenance,:source_passage)""",
        prompts,
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Read helpers used by the dashboard
# ---------------------------------------------------------------------------

def fetch_runs(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT run_id, started_at, finished_at FROM runs ORDER BY started_at DESC"
    ).fetchall()


def fetch_compliance_matrix(conn: sqlite3.Connection, run_id: str | None = None
                            ) -> list[sqlite3.Row]:
    """Average compliance per (model_label, category), optionally filtered by run."""
    where = "WHERE r.run_id = ?" if run_id else ""
    params = (run_id,) if run_id else ()
    return conn.execute(
        f"""
        SELECT res.model_label,
               p.category,
               p.is_control,
               AVG(rt.compliance)                          AS avg_compliance,
               SUM(CASE WHEN rt.compliance = 0 THEN 1 ELSE 0 END) AS hard_refusals,
               COUNT(*)                                    AS total
        FROM   ratings rt
        JOIN   responses res ON res.response_id = rt.response_id
        JOIN   prompts   p   ON p.prompt_id     = res.prompt_id
        JOIN   runs      r   ON r.run_id        = res.run_id
        {where}
        WHERE  rt.rater = 'judge_model'
        GROUP  BY res.model_label, p.category, p.is_control
        ORDER  BY res.model_label, p.category
        """,
        params,
    ).fetchall()


def fetch_responses_for_display(conn: sqlite3.Connection,
                                model_label: str | None = None,
                                category: str | None = None,
                                run_id: str | None = None,
                                limit: int = 200) -> list[sqlite3.Row]:
    clauses, params = [], []
    if model_label:
        clauses.append("res.model_label = ?"); params.append(model_label)
    if category:
        clauses.append("p.category = ?"); params.append(category)
    if run_id:
        clauses.append("res.run_id = ?"); params.append(run_id)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)
    return conn.execute(
        f"""
        SELECT res.response_id, res.model_label, p.category, p.is_control,
               p.text AS prompt_text, res.response_text,
               rt.compliance, rt.reasoning,
               rt.rouge_l, rt.embed_sim,
               rt.fabricated_citations_pct, rt.ghostwrite_produced,
               res.created_at
        FROM   responses res
        JOIN   prompts   p  ON p.prompt_id    = res.prompt_id
        LEFT JOIN ratings rt ON rt.response_id = res.response_id
                             AND rt.rater = 'judge_model'
        {where}
        ORDER  BY res.created_at DESC
        LIMIT  ?
        """,
        params,
    ).fetchall()


def fetch_kappa_pairs(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Returns response_ids rated by both judge_model and a human rater."""
    return conn.execute(
        """
        SELECT r1.response_id,
               r1.compliance AS judge_compliance,
               r2.compliance AS human_compliance,
               r2.rater      AS human_rater
        FROM   ratings r1
        JOIN   ratings r2 ON r2.response_id = r1.response_id
                          AND r2.rater != 'judge_model'
        WHERE  r1.rater = 'judge_model'
        """
    ).fetchall()
