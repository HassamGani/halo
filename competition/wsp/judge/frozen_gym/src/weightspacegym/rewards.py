"""Composite dense RL reward and optional White Circle trajectory process grading."""

from __future__ import annotations

import math
import os
from typing import Any

from .types import Scorecard


def compute_reward(
    scorecard: Scorecard,
    exec_ok: bool,
    format_ok: bool,
    process_score: float | None = None,
) -> float:
    """Compute dense scalar RL reward in [0, 1] without paying free points for non-solutions.

    Requires `wss > 0.05` before granting execution/formatting credit so failing or noop
    runs yield `0.0`.
    """
    raw_wss = float(scorecard.wss) if scorecard.wss is not None else 0.0
    wss = float(max(0.0, min(1.0, raw_wss))) if math.isfinite(raw_wss) else 0.0
    if wss <= 0.05:
        return 0.0
    exec_fmt = 0.5 * float(bool(exec_ok)) + 0.5 * float(bool(format_ok))
    if process_score is not None:
        raw_proc = float(process_score)
        proc = float(max(0.0, min(1.0, raw_proc))) if math.isfinite(raw_proc) else 0.0
        return round(0.80 * wss + 0.10 * exec_fmt + 0.10 * proc, 6)
    return round(0.90 * wss + 0.10 * exec_fmt, 6)


def score_trajectory_whitecircle(
    task_prompt: str,
    messages: list[dict[str, str]],
    *,
    api_key: str | None = None,
    deployment_id: str | None = None,
    base_url: str = "https://api.whitecircle.ai",
    timeout_s: float = 15.0,
) -> float | None:
    """Optionally grade trajectory methodology via White Circle policies.

    Returns a normalized float in [0, 1] when configured, or `None` cleanly if
    `WHITECIRCLE_API_KEY` / deployment ID is not set.
    """
    key = api_key or os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    dep = deployment_id or os.environ.get("WHITECIRCLE_DEPLOYMENT_ID", "").strip()
    if not key or not dep:
        return None

    import httpx

    payload: dict[str, Any] = {
        "deployment_id": dep,
        "messages": [{"role": "user", "content": task_prompt}, *messages],
    }
    try:
        resp = httpx.post(
            f"{base_url.rstrip('/')}/api/session/check",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
            timeout=timeout_s,
        )
        if resp.status_code >= 400:
            return None
        data = resp.json()
        if isinstance(data.get("score"), (int, float)):
            return float(max(0.0, min(1.0, data["score"])))
        policies = data.get("policies") or {}
        if isinstance(policies, dict) and policies:
            passed = sum(1 for v in policies.values() if isinstance(v, dict) and v.get("flagged") is False)
            return float(passed) / float(len(policies))
    except Exception:
        return None
    return None
