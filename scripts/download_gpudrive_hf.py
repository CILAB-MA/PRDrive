#!/usr/bin/env python3
"""Download EMERGE-lab/GPUDrive with resume + retries (safe to re-run after kills).

Skips local JSON files that already exist with size > 0.
Each file is retried with exponential backoff; the whole pass loops until
nothing remains (or --max-passes is hit).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def _list_remote_json(repo: str, prefixes: list[str] | None) -> list[str]:
    api = HfApi()
    print(f"Listing {repo} ...", flush=True)
    info = api.dataset_info(repo)
    files = [s.rfilename for s in info.siblings if s.rfilename.endswith(".json")]
    if prefixes:
        files = [f for f in files if any(f.startswith(p) for p in prefixes)]
    return sorted(files)


def _pending(local_dir: Path, files: list[str]) -> tuple[list[str], int]:
    todo, skipped = [], 0
    for rel in files:
        dest = local_dir / rel
        if dest.is_file() and dest.stat().st_size > 0:
            skipped += 1
        else:
            # Drop empty / partial leftovers so hub can rewrite cleanly.
            if dest.is_file() and dest.stat().st_size == 0:
                try:
                    dest.unlink()
                except OSError:
                    pass
            todo.append(rel)
    return todo, skipped


def _download_one(repo: str, rel: str, local_dir: Path, retries: int, base_sleep: float) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            hf_hub_download(
                repo_id=repo,
                filename=rel,
                repo_type="dataset",
                local_dir=str(local_dir),
            )
            dest = local_dir / rel
            if not dest.is_file() or dest.stat().st_size <= 0:
                raise RuntimeError(f"download returned empty file: {dest}")
            return
        except Exception as e:
            last_err = e
            # Clear empty partial so next attempt is clean.
            dest = local_dir / rel
            if dest.is_file() and dest.stat().st_size == 0:
                try:
                    dest.unlink()
                except OSError:
                    pass
            if attempt >= retries:
                break
            sleep = base_sleep * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            sleep = min(sleep, 60.0)
            time.sleep(sleep)
    raise RuntimeError(f"{rel}: {last_err}")


def _write_state(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def run_pass(
    repo: str,
    local_dir: Path,
    todo: list[str],
    workers: int,
    retries: int,
    base_sleep: float,
    state_path: Path,
) -> tuple[int, int]:
    ok = fail = 0
    failed_rels: list[str] = []
    t0 = time.time()
    last_log = t0

    def one(rel: str) -> str:
        _download_one(repo, rel, local_dir, retries=retries, base_sleep=base_sleep)
        return rel

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, rel): rel for rel in todo}
        for fut in as_completed(futs):
            rel = futs[fut]
            try:
                fut.result()
                ok += 1
            except Exception as e:
                fail += 1
                failed_rels.append(rel)
                print(f"FAIL {e}", flush=True)
            now = time.time()
            if now - last_log >= 5.0 or (ok + fail) == len(todo):
                done = ok + fail
                rate = done / max(now - t0, 1e-6)
                eta = (len(todo) - done) / max(rate, 1e-6)
                local_n = sum(1 for _ in local_dir.rglob("*.json"))
                print(
                    f"progress {done}/{len(todo)} ok={ok} fail={fail} "
                    f"{rate:.1f} files/s ETA={eta/3600:.1f}h local_json={local_n}",
                    flush=True,
                )
                _write_state(
                    state_path,
                    {
                        "repo": repo,
                        "local_dir": str(local_dir),
                        "pass_todo": len(todo),
                        "ok": ok,
                        "fail": fail,
                        "local_json": local_n,
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "recent_failures": failed_rels[-20:],
                    },
                )
                last_log = now
    return ok, fail


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="EMERGE-lab/GPUDrive")
    p.add_argument("--local-dir", default="/data/prdrive/GPUDrive")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--retries", type=int, default=5, help="Per-file retries inside one pass")
    p.add_argument("--retry-sleep", type=float, default=1.0, help="Base backoff seconds")
    p.add_argument(
        "--max-passes",
        type=int,
        default=0,
        help="Outer resume loops until done (0 = unlimited)",
    )
    p.add_argument(
        "--pass-sleep",
        type=float,
        default=10.0,
        help="Sleep between outer passes when failures remain",
    )
    p.add_argument(
        "--include-prefix",
        action="append",
        default=None,
        help="Only download paths with this prefix (repeatable)",
    )
    p.add_argument(
        "--state",
        default="",
        help="Progress JSON path (default: <local-dir>/.download_state.json)",
    )
    args = p.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    # Prefer resume / avoid killing long transfers when possible.
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "0"))

    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    state_path = Path(args.state) if args.state else local_dir / ".download_state.json"

    files = _list_remote_json(args.repo, args.include_prefix)
    print(f"Remote JSON files: {len(files)}", flush=True)

    pass_idx = 0
    while True:
        pass_idx += 1
        todo, skipped = _pending(local_dir, files)
        print(
            f"=== pass {pass_idx}: already={skipped} remaining={len(todo)} ===",
            flush=True,
        )
        _write_state(
            state_path,
            {
                "repo": args.repo,
                "local_dir": str(local_dir),
                "remote_json": len(files),
                "already": skipped,
                "remaining": len(todo),
                "pass": pass_idx,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        )
        if not todo:
            print(f"COMPLETE: {skipped}/{len(files)} JSON under {local_dir}", flush=True)
            return 0

        t0 = time.time()
        ok, fail = run_pass(
            repo=args.repo,
            local_dir=local_dir,
            todo=todo,
            workers=args.workers,
            retries=args.retries,
            base_sleep=args.retry_sleep,
            state_path=state_path,
        )
        print(
            f"pass {pass_idx} finished ok={ok} fail={fail} "
            f"elapsed={(time.time() - t0) / 60:.1f}m",
            flush=True,
        )

        if fail == 0:
            # Re-scan once more in case of races / empty files.
            todo2, skipped2 = _pending(local_dir, files)
            if not todo2:
                print(f"COMPLETE: {skipped2}/{len(files)} JSON under {local_dir}", flush=True)
                return 0

        if args.max_passes and pass_idx >= args.max_passes:
            print(f"Stopping after {pass_idx} passes with remaining failures.", flush=True)
            return 1

        print(f"Sleeping {args.pass_sleep}s before resume pass...", flush=True)
        time.sleep(args.pass_sleep)


if __name__ == "__main__":
    raise SystemExit(main())
