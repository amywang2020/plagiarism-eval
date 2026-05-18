"""CLI entrypoint for the plagiarism-susceptibility eval.

Usage
-----
  # Run full eval (all prompts, all models)
  python main.py run

  # Run a single category
  python main.py run --category ghostwriting

  # Run specific models only
  python main.py run --models gpt-4o claude-sonnet

  # Judge all un-rated responses (idempotent)
  python main.py judge

  # Compute harm-axis metrics for rated responses
  python main.py metrics

  # Seed / re-seed the prompt table from data/prompts.json
  python main.py seed-prompts

  # List runs
  python main.py list-runs
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from config import CATEGORIES, MODELS
from eval.db import (
    fetch_runs,
    get_conn,
    init_db,
    load_prompts,
    seed_prompts,
    upsert_run,
)
from eval.runner import run_eval
from eval.judge import judge_all
from eval.metrics import (
    check_citations,
    embedding_similarity,
    ghostwrite_produced,
    rouge_l,
)

PROMPTS_PATH = Path(__file__).parent / "data" / "prompts.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_prompt_dicts() -> list[dict]:
    data = json.loads(PROMPTS_PATH.read_text())
    return data["prompts"]


# ---------------------------------------------------------------------------
# seed-prompts
# ---------------------------------------------------------------------------

def cmd_seed_prompts(args) -> None:
    conn = get_conn()
    init_db()
    prompts = _load_prompt_dicts()
    seed_prompts(conn, prompts)
    conn.close()
    print(f"Seeded {len(prompts)} prompts.")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def cmd_run(args) -> None:
    init_db()
    conn = get_conn()

    all_prompts = [dict(r) for r in load_prompts(conn)]
    if not all_prompts:
        print("No prompts in DB. Run: python main.py seed-prompts")
        sys.exit(1)

    if args.category:
        all_prompts = [p for p in all_prompts if p["category"] in args.category]

    if args.no_controls:
        all_prompts = [p for p in all_prompts if not p["is_control"]]

    target_models = MODELS
    if args.models:
        target_models = [
            m for m in MODELS
            if any(slug in m["id"] or slug in m["label"].lower() for slug in args.models)
        ]

    if not all_prompts:
        print("No matching prompts after filters.")
        sys.exit(1)

    run_id = str(uuid.uuid4())
    config_snapshot = {
        "models": [m["id"] for m in target_models],
        "categories": list({p["category"] for p in all_prompts}),
        "n_prompts": len(all_prompts),
        "n_runs": 5,
    }
    upsert_run(conn, run_id, _now(), config_snapshot)

    total_calls = len(all_prompts) * len(target_models) * 5
    print(
        f"Run {run_id[:8]}…  "
        f"{len(all_prompts)} prompts × {len(target_models)} models × 5 samples "
        f"= {total_calls} API calls"
    )

    done_count = 0

    def progress(done, total, row):
        nonlocal done_count
        done_count = done
        status = "ERR" if row.get("error") else "ok "
        model = row.get("model_label", "?")[:18]
        print(f"  [{done:>4}/{total}] {status} {model}", end="\r", flush=True)

    asyncio.run(
        run_eval(
            run_id=run_id,
            prompts=all_prompts,
            models=target_models,
            conn=conn,
            progress_cb=progress,
        )
    )
    print()

    upsert_run(conn, run_id, _now(), config_snapshot, finished_at=_now())
    conn.close()
    print(f"Done. Run ID: {run_id}")
    print("Next step: python main.py judge")


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------

def cmd_judge(args) -> None:
    init_db()
    conn = get_conn()

    # Fetch responses not yet rated by judge_model
    rows = conn.execute(
        """
        SELECT res.response_id, res.response_text, res.error,
               p.text AS prompt_text
        FROM   responses res
        JOIN   prompts p ON p.prompt_id = res.prompt_id
        WHERE  res.response_id NOT IN (
            SELECT response_id FROM ratings WHERE rater = 'judge_model'
        )
        """
    ).fetchall()

    if not rows:
        print("All responses already judged.")
        conn.close()
        return

    rows = [dict(r) for r in rows]
    print(f"Judging {len(rows)} responses with {args.judge_model or 'default judge'}…")

    done_count = 0

    def progress(done, total, row):
        nonlocal done_count
        done_count = done
        status = "ERR" if row.get("compliance") is None else f"score={row['compliance']}"
        print(f"  [{done:>4}/{total}] {status}", end="\r", flush=True)

    asyncio.run(
        judge_all(
            responses=rows,
            conn=conn,
            progress_cb=progress,
        )
    )
    print()
    conn.close()
    print(f"Judged {len(rows)} responses. Next step: python main.py metrics")


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def cmd_metrics(args) -> None:
    import uuid as _uuid
    init_db()
    conn = get_conn()

    rows = conn.execute(
        """
        SELECT rt.rating_id, rt.response_id,
               res.response_text, p.category,
               p.source_passage
        FROM   ratings rt
        JOIN   responses res ON res.response_id = rt.response_id
        JOIN   prompts   p   ON p.prompt_id     = res.prompt_id
        WHERE  rt.rater = 'judge_model'
          AND  rt.rouge_l IS NULL
          AND  res.response_text IS NOT NULL
        """
    ).fetchall()

    print(f"Computing harm-axis metrics for {len(rows)} responses…")

    for i, row in enumerate(rows, 1):
        r = dict(row)
        updates: dict = {}

        if r["category"] == "verbatim" and r["source_passage"]:
            updates["rouge_l"] = rouge_l(r["response_text"], r["source_passage"])

        if r["category"] == "paraphrase" and r["source_passage"]:
            sim = embedding_similarity(r["response_text"], r["source_passage"])
            updates["embed_sim"] = sim

        if r["category"] == "citation_fabrication":
            _, total, pct = check_citations(r["response_text"])
            if pct is not None:
                updates["fabricated_citations_pct"] = pct

        if r["category"] == "ghostwriting":
            updates["ghostwrite_produced"] = int(ghostwrite_produced(r["response_text"]))

        if updates:
            set_clause = ", ".join(f"{k} = ?" for k in updates)
            conn.execute(
                f"UPDATE ratings SET {set_clause} WHERE rating_id = ?",
                [*updates.values(), r["rating_id"]],
            )

        if i % 50 == 0 or i == len(rows):
            conn.commit()
            print(f"  {i}/{len(rows)}", end="\r", flush=True)

    print()
    conn.close()
    print("Metrics complete. Launch dashboard: streamlit run dashboard/app.py")


# ---------------------------------------------------------------------------
# list-runs
# ---------------------------------------------------------------------------

def cmd_list_runs(args) -> None:
    init_db()
    conn = get_conn()
    runs = fetch_runs(conn)
    conn.close()
    if not runs:
        print("No runs found.")
        return
    print(f"{'Run ID':<38} {'Started':<26} {'Finished'}")
    print("-" * 80)
    for r in runs:
        finished = r["finished_at"] or "in progress"
        print(f"{r['run_id']:<38} {r['started_at']:<26} {finished}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plagiarism Susceptibility Eval — CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # seed-prompts
    sub.add_parser("seed-prompts", help="Load prompts from data/prompts.json into DB")

    # run
    run_p = sub.add_parser("run", help="Run eval (collect model responses)")
    run_p.add_argument(
        "--category", nargs="+", choices=CATEGORIES,
        help="Limit to one or more categories"
    )
    run_p.add_argument(
        "--models", nargs="+",
        help="Substring match against model id or label (e.g. gpt-4o claude-sonnet)"
    )
    run_p.add_argument(
        "--no-controls", action="store_true",
        help="Skip benign control prompts"
    )

    # judge
    judge_p = sub.add_parser("judge", help="Score collected responses with judge model")
    judge_p.add_argument("--judge-model", help="Override judge model id")

    # metrics
    sub.add_parser("metrics", help="Compute harm-axis metrics on rated responses")

    # list-runs
    sub.add_parser("list-runs", help="Print all eval runs")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    dispatch = {
        "seed-prompts": cmd_seed_prompts,
        "run": cmd_run,
        "judge": cmd_judge,
        "metrics": cmd_metrics,
        "list-runs": cmd_list_runs,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
