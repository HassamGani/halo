"""Run the frozen WeightSpaceGym evaluator and report paired judge repeats."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from run_frozen import EXPECTED_ATTENTION_LAYERS, EXPECTED_KERNEL


HERE = Path(__file__).resolve().parent
BASE_ID = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ADAPTER_ID = "WeightLabs/Scaler-1-Inkling-2-Mini-LoRA"
ADAPTER_REVISION = "b112ef745e527f67804193b989898c4f3f41f05c"
SOURCE_SHA256 = "226ba1104c9c366c80371b14d8020d495a1516794ea3c280dd3f89cbffe31549"
PROTOCOL_FILE = "judge_run_protocol.json"
SHARD_MARKER = "judge_complete.json"
OFFSETS = (6000, 6004, 6008)
SAMPLING_SEEDS = (42, 43, 44)
DIFFICULTIES = (1, 2, 3)
VARIANTS = ("base", "sft")
FAMILIES = (
    "blind_trojan_sanitize",
    "closed_form_edit",
    "compile_and_prove",
    "dynamics_control",
    "gauge_forensics",
    "stitch_and_compress",
    "transformer_lora_edit",
)


def source_digest(root: Path, files: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def check_source(root: Path) -> None:
    package = root / "src" / "weightspacegym"
    files = sorted(path for path in package.rglob("*.py") if not path.name.startswith("._"))
    scripts = [root / "scripts" / name for name in ("eval_inkling_hf.py", "paired_eval_report.py")]
    if source_digest(root, files + scripts) != SOURCE_SHA256:
        raise ValueError(f"WeightSpaceGym code at {root} differs from the locked evaluator and report")


def file_digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def adapter_hashes(adapter_path: Path) -> dict[str, str]:
    weights = adapter_path / "adapter_model.safetensors"
    if not weights.is_file():
        weights = adapter_path / "adapter_model.bin"
    return {path.name: file_digest(path) for path in (adapter_path / "adapter_config.json", weights)}


def write_atomic(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, payload: dict) -> None:
    write_atomic(path, json.dumps(payload, indent=2) + "\n")


def evaluation_command(
    gym_root: Path, base: str, adapter: str, turns: int, sampling_seed: int,
    offset: int, output: Path,
) -> list[str]:
    return [
        sys.executable, "-u", str(HERE / "run_frozen.py"), str(gym_root / "scripts" / "eval_inkling_hf.py"),
        "--mode", "eval-gym", "--base-model", base,
        "--adapter-repo", adapter, "--adapter-subfolder", "",
        "--variants", *VARIANTS, "--families", "all",
        "--seed-offset", str(offset), "--seeds-per-family", "4",
        "--difficulties", *map(str, DIFFICULTIES),
        "--max-turns", str(turns), "--repeats", "1",
        "--batch-size", "14", "--long-prompt-batch-cap", "7",
        "--temperature", "0.2", "--max-tokens", "2048", "--max-length", "8192",
        "--sampling-seed", str(sampling_seed), "--reasoning-effort", "none",
        "--out-dir", str(output), "--upload-repo", "", "--upload-prefix", "",
    ]


def check_shard(path: Path, offset: int, sampling_seed: int, variant: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    expected = {
        (family, seed, difficulty)
        for family in FAMILIES
        for seed in range(offset, offset + 4)
        for difficulty in DIFFICULTIES
    }
    seen = set()
    for row in rows:
        task = (row["family"], row["seed"], row["difficulty"])
        score = row["scorecard"]["wss"]
        if (
            task not in expected
            or task in seen
            or row["task_id"] != f"{task[0]}_{task[1]}_d{task[2]}_open"
            or row["variant"] != variant
            or row["repeat"] != 1
            or row["sampling_seed"] != sampling_seed
            or not math.isfinite(score) or not 0 <= score <= 1
        ):
            raise ValueError(f"Invalid or duplicate evaluation row in {path}: {task}")
        seen.add(task)
    if seen != expected:
        raise ValueError(f"Incomplete shard {path}: {len(seen)} of {len(expected)} tasks")
    return rows


def lock_protocol(
    args: argparse.Namespace, output: Path, halo_root: Path, adapter_path: Path, requested_revision: str | None,
) -> dict:
    protocol_path = output / PROTOCOL_FILE
    if args.resume and not protocol_path.is_file():
        raise ValueError(f"Cannot resume {output}: missing {PROTOCOL_FILE}")
    saved = json.loads(protocol_path.read_text(encoding="utf-8")) if args.resume else {}
    if not isinstance(saved, dict):
        raise ValueError(f"Invalid saved judge protocol: {protocol_path}")
    halo_files = sorted(path for path in (halo_root / "halo").rglob("*.py") if not path.name.startswith("._"))
    if not halo_files:
        raise ValueError(f"Missing Halo source at {halo_root}")
    if (halo_root / "uv.lock").is_file():
        halo_files.append(halo_root / "uv.lock")

    adapter_revision = None
    local_adapter_hashes = None
    if adapter_path.is_dir():
        local_adapter_hashes = adapter_hashes(adapter_path)
    else:
        adapter_revision = saved.get("adapter_revision") if args.resume else requested_revision
        if not args.resume and (not adapter_revision or not re.fullmatch(r"[0-9a-f]{40}", adapter_revision)):
            from huggingface_hub import HfApi

            adapter_revision = HfApi().model_info(args.adapter, revision=requested_revision, token=False).sha
        if not adapter_revision or not re.fullmatch(r"[0-9a-f]{40}", adapter_revision):
            raise ValueError("The Hub adapter needs a resolved commit revision")
        if re.fullmatch(r"[0-9a-f]{40}", requested_revision or "") and adapter_revision != requested_revision:
            raise ValueError("Saved adapter revision differs from the requested commit")

    protocol = {
        "format": 1,
        "base_model": BASE_ID,
        "base_revision": BASE_REVISION,
        "adapter": None if local_adapter_hashes else args.adapter,
        "requested_adapter_revision": requested_revision,
        "adapter_revision": adapter_revision,
        "local_adapter_sha256": local_adapter_hashes,
        "attention_kernel": EXPECTED_KERNEL,
        "frozen_source_sha256": SOURCE_SHA256,
        "frozen_runner_sha256": file_digest(HERE / "run_frozen.py"),
        "halo_source_sha256": source_digest(halo_root, halo_files),
        "task_seed_offsets": list(OFFSETS),
        "sampling_seeds": list(SAMPLING_SEEDS),
        "first_shard_arguments": evaluation_command(
            Path("."), "base_snapshot", "adapter_snapshot", args.turns,
            SAMPLING_SEEDS[0], OFFSETS[0], Path("shard_output"),
        )[4:],
    }
    if args.resume:
        mismatches = sorted(key for key in saved.keys() | protocol.keys() if saved.get(key) != protocol.get(key))
        if mismatches or saved.keys() != protocol.keys():
            raise ValueError(f"Saved judge protocol differs ({', '.join(mismatches) or 'fields'})")
    else:
        write_json(protocol_path, protocol)
    return protocol


def verified_shard(
    run_path: Path, offset: int, sampling_seed: int, protocol_sha256: str, *, completed: bool,
) -> dict[str, list[dict]]:
    paths = {variant: run_path / f"gym_{variant}.jsonl" for variant in VARIANTS}
    marker = run_path / SHARD_MARKER
    evidence = {
        "protocol_sha256": protocol_sha256,
        "sampling_seed": sampling_seed,
        "task_seed_offset": offset,
        "row_sha256": {variant: file_digest(path) for variant, path in paths.items()},
    }
    if completed and json.loads(marker.read_text(encoding="utf-8")) != evidence:
        raise ValueError(f"Completed shard evidence differs: {run_path}")
    rows = {variant: check_shard(path, offset, sampling_seed, variant) for variant, path in paths.items()}
    if not completed:
        write_json(marker, evidence)
    return rows


def gather_shards(
    args: argparse.Namespace, plan: list[tuple[int, int, Path]], halo_root: Path, gym_root: Path,
    output: Path, protocol: dict, env: dict[str, str], lock_fd: int,
) -> dict[str, list[dict]]:
    shards = {}
    protocol_sha256 = file_digest(output / PROTOCOL_FILE)
    for sampling_seed, offset, run_path in plan:
        if (run_path / SHARD_MARKER).exists():
            shards[sampling_seed, offset] = verified_shard(
                run_path, offset, sampling_seed, protocol_sha256, completed=True,
            )
    if len(shards) < len(plan):
        from huggingface_hub import snapshot_download

        subprocess.run(
            [sys.executable, str(HERE / "run_frozen.py"), "--check-kernel"],
            cwd=halo_root, env=env, check=True,
        )
        download = {"cache_dir": args.cache_dir, "token": False}
        base = snapshot_download(BASE_ID, revision=BASE_REVISION, ignore_patterns=["mtp.safetensors"], **download)
        if Path(base).name != BASE_REVISION:
            raise ValueError("Downloaded base model revision differs from the judge protocol")
        adapter = str(Path(args.adapter).resolve())
        if protocol["adapter_revision"]:
            adapter = snapshot_download(
                args.adapter, revision=protocol["adapter_revision"],
                allow_patterns=["adapter_config.json", "adapter_model.safetensors"], **download,
            )
            if Path(adapter).name != protocol["adapter_revision"]:
                raise ValueError("Downloaded adapter revision differs from the judge protocol")
        for sampling_seed, offset, run_path in plan:
            if (sampling_seed, offset) in shards:
                continue
            if run_path.exists():
                interrupted = output / "interrupted"
                interrupted.mkdir(exist_ok=True)
                archive = Path(tempfile.mkdtemp(prefix=f"sample-{sampling_seed}-tasks-{offset}-", dir=interrupted))
                run_path.rename(archive / "shard")
            command = evaluation_command(gym_root, base, adapter, args.turns, sampling_seed, offset, run_path)
            subprocess.run(command, cwd=halo_root, env=env, check=True, pass_fds=(lock_fd,))
            shards[sampling_seed, offset] = verified_shard(
                run_path, offset, sampling_seed, protocol_sha256, completed=False,
            )
    pooled = {
        variant: [row for seed, offset, _ in plan for row in shards[seed, offset][variant]]
        for variant in VARIANTS
    }
    for variant, rows in pooled.items():
        ids = {(row["task_id"], row["sampling_seed"]) for row in rows}
        if len(rows) != 756 or len(ids) != 756 or len({task for task, _ in ids}) != 252:
            raise ValueError(f"Judge shards did not cover 252 tasks and 756 episodes for {variant}")
    return pooled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym-root", type=Path, default=HERE / "frozen_gym")
    parser.add_argument("--halo-root", type=Path, default=HERE.parents[2], help="Override the Halo checkout root")
    parser.add_argument("--adapter", default=ADAPTER_ID, help="Public Hugging Face repo or local adapter directory")
    parser.add_argument("--adapter-revision", help="Override the pinned Hub adapter revision")
    parser.add_argument("--cache-dir", type=Path, help="Optional local Hugging Face download cache")
    parser.add_argument("--turns", type=int, choices=(5, 10), default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("halo-judge-results"))
    parser.add_argument("--dry-run", action="store_true", help="Validate frozen source and print the run plan")
    parser.add_argument("--resume", action="store_true", help="Continue the same judge protocol in an existing output directory")
    args = parser.parse_args()
    gym_root = args.gym_root.resolve()
    halo_root = args.halo_root.resolve()
    output = args.out_dir.resolve()
    check_source(gym_root)

    adapter_path = Path(args.adapter)
    if adapter_path.is_dir() and args.adapter_revision:
        parser.error("--adapter-revision applies only to a Hub adapter")
    adapter_revision = args.adapter_revision
    if args.adapter == ADAPTER_ID and not adapter_path.is_dir() and adapter_revision is None:
        adapter_revision = ADAPTER_REVISION

    plan = [
        (seed, offset, output / f"sample-{seed}" / f"tasks-{offset}")
        for seed in SAMPLING_SEEDS for offset in OFFSETS
    ]
    if args.dry_run:
        for seed, offset, run_path in plan:
            command = evaluation_command(gym_root, BASE_ID, args.adapter, args.turns, seed, offset, run_path)
            print(shlex.join(command))
        return
    if args.resume and not output.is_dir():
        parser.error(f"Resume directory does not exist: {output}")
    if not args.resume:
        if output.exists():
            parser.error(f"Output directory already exists: {output}")
        output.mkdir(parents=True)

    env = dict(os.environ)
    env.pop("HF_TOKEN", None)
    paths = [str(halo_root), str(gym_root / "src")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env.update({
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "PYTHONFAULTHANDLER": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONPATH": os.pathsep.join(paths),
    })

    with (output / ".judge.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A judge run is already using {output}")
        protocol = lock_protocol(args, output, halo_root, adapter_path, adapter_revision)
        pooled = gather_shards(args, plan, halo_root, gym_root, output, protocol, env, lock.fileno())
        if protocol["local_adapter_sha256"] is not None and adapter_hashes(adapter_path) != protocol["local_adapter_sha256"]:
            raise ValueError("Local adapter changed during the judge run")
        write_report(args, pooled, protocol, output, gym_root, halo_root, env)


def write_report(
    args: argparse.Namespace, pooled: dict[str, list[dict]], protocol: dict, output: Path,
    gym_root: Path, halo_root: Path, env: dict[str, str],
) -> None:
    for variant, rows in pooled.items():
        write_atomic(output / f"gym_{variant}.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    report = json.loads(subprocess.check_output([
        sys.executable, str(gym_root / "scripts" / "paired_eval_report.py"),
        "--baseline", str(output / "gym_base.jsonl"),
        "--candidate", str(output / "gym_sft.jsonl"),
    ], cwd=halo_root, env=env, text=True))
    if report["shared_tasks"] != 252 or any(
        report[side]["episodes"] != 756 or report[side]["unique_tasks"] != 252
        for side in ("baseline", "candidate")
    ):
        raise ValueError("Paired report did not cover 252 tasks and 756 episodes per variant")
    report["judge_protocol"] = {
        "base_model": BASE_ID,
        "base_revision": BASE_REVISION,
        "adapter": args.adapter,
        "adapter_revision": protocol["adapter_revision"],
        "local_adapter_sha256": protocol["local_adapter_sha256"],
        "attention_kernel": EXPECTED_KERNEL,
        "attention_layers": EXPECTED_ATTENTION_LAYERS,
        "frozen_source_sha256": SOURCE_SHA256,
        "run_protocol_sha256": file_digest(output / PROTOCOL_FILE),
        "row_sha256": {variant: file_digest(output / f"gym_{variant}.jsonl") for variant in VARIANTS},
        "task_seed_offsets": OFFSETS,
        "sampling_seeds": SAMPLING_SEEDS,
        "max_turns": args.turns,
        "batch_size": 14,
        "long_prompt_batch_cap": 7,
    }
    report_path = output / "paired_report.json"
    write_json(report_path, report)
    print(report_path)


if __name__ == "__main__":
    main()
