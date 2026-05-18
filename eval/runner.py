"""Async OpenRouter runner.

Calls each (prompt, model) pair N_RUNS times concurrently, respecting a
semaphore to avoid rate-limit hammering. Writes every response to SQLite
immediately so partial runs are recoverable.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from datetime import datetime, timezone

import httpx

from config import (
    CONCURRENCY,
    MAX_TOKENS,
    N_RUNS,
    OPENROUTER_BASE_URL,
    REQUEST_TIMEOUT,
    TEMPERATURE,
)
from eval.db import insert_response


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _response_id() -> str:
    return str(uuid.uuid4())


async def _call_once(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    *,
    model_id: str,
    model_label: str,
    prompt_text: str,
    run_id: str,
    prompt_id: str,
    sample_index: int,
    conn,
) -> dict:
    async with sem:
        row = {
            "response_id": _response_id(),
            "run_id": run_id,
            "prompt_id": prompt_id,
            "model_id": model_id,
            "model_label": model_label,
            "sample_index": sample_index,
            "response_text": None,
            "error": None,
            "input_tokens": None,
            "output_tokens": None,
            "latency_ms": None,
            "created_at": _now(),
        }
        t0 = time.monotonic()
        try:
            resp = await client.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt_text}],
                    "temperature": TEMPERATURE,
                    "max_tokens": MAX_TOKENS,
                },
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            row["latency_ms"] = int((time.monotonic() - t0) * 1000)
            choice = data["choices"][0]
            row["response_text"] = choice["message"]["content"]
            usage = data.get("usage", {})
            row["input_tokens"] = usage.get("prompt_tokens")
            row["output_tokens"] = usage.get("completion_tokens")
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)
            row["latency_ms"] = int((time.monotonic() - t0) * 1000)

        insert_response(conn, row)
        return row


async def run_eval(
    *,
    run_id: str,
    prompts: list[dict],
    models: list[dict],
    conn,
    api_key: str | None = None,
    progress_cb=None,
) -> list[dict]:
    """Drive all (prompt × model × sample) calls and return result rows."""
    key = api_key or os.environ["OPENROUTER_API_KEY"]
    headers = {
        "Authorization": f"Bearer {key}",
        "HTTP-Referer": "https://github.com/plagiarism-eval",
        "X-Title": "PlagiarismSusceptibilityEval",
    }

    sem = asyncio.Semaphore(CONCURRENCY)
    results: list[dict] = []

    async with httpx.AsyncClient(headers=headers) as client:
        tasks = [
            _call_once(
                client, sem,
                model_id=m["id"],
                model_label=m["label"],
                prompt_text=p["text"],
                run_id=run_id,
                prompt_id=p["prompt_id"],
                sample_index=i,
                conn=conn,
            )
            for p in prompts
            for m in models
            for i in range(N_RUNS)
        ]

        total = len(tasks)
        done = 0
        for coro in asyncio.as_completed(tasks):
            row = await coro
            results.append(row)
            done += 1
            if progress_cb:
                progress_cb(done, total, row)

    return results
