#!/usr/bin/env python3
"""Build the Scaler 1 training set: 197 Inkling-2-Mini episodes plus 156 GPT-5.4 episodes on dynamics control and gauge forensics."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from weightspacegym import make_task
from weightspacegym.rollout import make_system_prompt


MAX_CONV_CHARS = 24000
TARGET_PER_DIFF = {
    "dynamics_control": 30,
    "gauge_forensics": 22,
}


def _validate_row(row: dict[str, Any]) -> None:
    assert int(row["seed"]) < 5000, f"Dev/test seed leaked: {row['seed']}"
    assert row["reasoning_effort"] == "none", f"Expected none, got {row['reasoning_effort']}"
    msgs = row["messages"]
    assert len(msgs) >= 3
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert msgs[-1]["role"] == "assistant"
    for i, m in enumerate(msgs):
        c = m.get("content")
        assert isinstance(c, str) and len(c.strip()) > 0, f"Empty content in {row['task_id']}"
        assert "<python>" not in c.lower(), f"Legacy <python> tag in {row['task_id']}"
        expected_role = "system" if i == 0 else ("user" if i % 2 == 1 else "assistant")
        assert m["role"] == expected_role, f"Role mismatch at {i}: {m['role']} != {expected_role}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", type=Path, required=True, help="Scaler 0 Inkling-2-Mini episodes (JSONL)")
    parser.add_argument("--teacher", type=Path, required=True, help="raw GPT-5.4 episodes (JSONL)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys_p5 = make_system_prompt(5)

    anchor_rows: list[dict[str, Any]] = []
    for line in args.anchors.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        assert int(r["seed"]) < 5000
        if r["family"] in TARGET_PER_DIFF:
            continue
        row = {
            "task_id": str(r["task_id"]),
            "family": str(r["family"]),
            "subtask": str(r["subtask"]),
            "seed": int(r["seed"]),
            "difficulty": int(r["difficulty"]),
            "max_turns": int(r.get("max_turns", 5)),
            "reasoning_effort": "none",
            "messages": [dict(m) for m in r["messages"]],
            "had_recovery": bool(r.get("had_recovery", False)),
            "source": "v5_0_base_onpolicy",
        }
        _validate_row(row)
        anchor_rows.append(row)

    candidates: dict[tuple[str, int], list[tuple[int, int, str, dict[str, Any]]]] = defaultdict(list)
    for line in args.teacher.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        fam = str(rec["family"])
        if fam not in TARGET_PER_DIFF:
            continue
        seed = int(rec["seed"])
        diff = int(rec["difficulty"])
        assert seed < 5000

        for ep in rec.get("episodes") or []:
            sc = ep.get("scorecard") or {}
            wss = float(sc.get("wss", ep.get("reward", 0.0)))
            if wss < 0.95 or not bool(ep.get("exec_ok")) or not bool(ep.get("format_ok")):
                continue
            ep_msgs = [dict(m) for m in (ep.get("messages") or [])]
            asst_msgs = [str(m["content"]) for m in ep_msgs if m.get("role") == "assistant"]
            user_msgs = [str(m["content"]) for m in ep_msgs if m.get("role") == "user"]
            if len(asst_msgs) != 3:
                continue
            if any("[exec_ok=False" in u for u in user_msgs):
                continue
            if any("<python>" in str(m.get("content", "")).lower() for m in ep_msgs):
                continue
            if not asst_msgs[0].lstrip().startswith("```python"):
                continue
            if not asst_msgs[1].lstrip().startswith("```python"):
                continue
            if not asst_msgs[2].lstrip().startswith('{"type"'):
                continue

            full_msgs = [
                {"role": "system", "content": sys_p5},
                {"role": "user", "content": str(ep["prompt_text"])},
                *ep_msgs,
            ]
            conv_chars = sum(len(str(m["content"])) for m in full_msgs)
            if conv_chars > MAX_CONV_CHARS:
                continue

            _, oracle = make_task(fam, seed=seed, difficulty=diff)
            tid = str(ep["task_id"])
            row = {
                "task_id": tid,
                "family": fam,
                "subtask": oracle.subtask,
                "seed": seed,
                "difficulty": diff,
                "max_turns": 5,
                "reasoning_effort": "none",
                "messages": full_msgs,
                "had_recovery": False,
                "source": "teacher_v4_3turn_graft",
            }
            _validate_row(row)
            candidates[(fam, diff)].append((seed, conv_chars, tid, row))

    graft_rows: list[dict[str, Any]] = []
    for fam, target_d in TARGET_PER_DIFF.items():
        for diff in (1, 2, 3):
            pool = sorted(candidates[(fam, diff)], key=lambda x: (x[0], x[1]))
            chosen: list[dict[str, Any]] = []
            seen_tid: set[str] = set()
            for seed, conv_chars, tid, row in pool:
                if tid in seen_tid:
                    continue
                seen_tid.add(tid)
                chosen.append(row)
                if len(chosen) >= target_d:
                    break
            assert len(chosen) == target_d, f"Only {len(chosen)}/{target_d} for {(fam, diff)}"
            graft_rows.extend(chosen)

    all_rows = anchor_rows + graft_rows
    for r in all_rows:
        _validate_row(r)

    max_seed = max(int(r["seed"]) for r in all_rows)
    assert max_seed < 5000
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")

    print(f"=== Scaler 1 training set ({len(all_rows)} rows, max_seed={max_seed}) ===")
    print("  by source:", dict(sorted(Counter(r["source"] for r in all_rows).items())))
    print("  by turns:", dict(sorted(Counter(sum(1 for m in r["messages"] if m["role"] == "assistant") for r in all_rows).items())))
    for fam in sorted({r["family"] for r in all_rows}):
        sub = [r for r in all_rows if r["family"] == fam]
        ac = sum(len(m["content"]) for r in sub for m in r["messages"] if m["role"] == "assistant")
        print(f"    {fam:22s}: rows={len(sub):3d}, asst_chars={ac:7d}")
    clens = sorted(sum(len(m["content"]) for m in r["messages"]) for r in all_rows)
    print(f"  conv_chars: median={statistics.median(clens):.0f}, max={max(clens)}")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "thinkingmachines/Inkling-2-Mini",
        revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
        trust_remote_code=True,
    )
    lens = sorted(len(tok.apply_chat_template(r["messages"], tokenize=True, reasoning_effort="none")) for r in all_rows)
    print(
        f"  tokens: p50={lens[len(lens)//2]}, p95={lens[int(0.95*len(lens))]}, "
        f"max={max(lens)}, >6144={sum(x > 6144 for x in lens)}, >8192={sum(x > 8192 for x in lens)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
