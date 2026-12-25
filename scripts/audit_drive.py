"""Index a contiguous Drive pool and cache native per-map audits in shards."""

import csv
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
POOL = Path("/data/prdrive/binaries/training_80000")
SRC = HERE / "drive_goal_scan.c"
DRIVE = ROOT / "pufferlib/ocean/drive"


def discover(pool, requested):
    ids = {
        int(m[1])
        for p in pool.iterdir()
        if (m := re.fullmatch(r"map_(\d+)\.bin", p.name)) and p.name == f"map_{int(m[1]):03d}.bin"
    }
    n = int(requested) if requested else max(ids, default=-1) + 1
    if n <= 0 or n > len(ids) or not all(i in ids for i in range(n)):
        raise ValueError(f"Expected contiguous map_000.bin through map_{n - 1:03d}.bin; found {len(ids)} maps")
    return n


def scan(pool, n, cache):
    cache.mkdir(parents=True, exist_ok=True)
    version = hashlib.sha256(SRC.read_bytes())
    for p in sorted(DRIVE.glob("*.h")):
        version.update(p.read_bytes())
    binary = cache / ("scan-" + version.hexdigest()[:16])
    if not binary.exists():
        tmp = binary.with_suffix(".tmp")
        subprocess.run(
            [
                "gcc",
                "-O2",
                "-ffunction-sections",
                "-Wl,--gc-sections",
                "-Wno-unused-result",
                f"-I{DRIVE}",
                f"-I{ROOT}/raylib-5.5_linux_amd64/include",
                str(SRC),
                "-lm",
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(binary)

    def shard(start):
        stop = min(start + 500, n)
        h = version.copy()
        for i in range(start, stop):
            st = (pool / f"map_{i:03d}.bin").stat()
            h.update(f"{i},{st.st_size},{st.st_mtime_ns};".encode())
        path = cache / f"{start}-{stop}-{h.hexdigest()[:20]}.csv"
        hit = path.exists() and os.getenv("FORCE_AUDIT") != "1"
        if not hit:
            tmp = path.with_suffix(".tmp")
            with tmp.open("w") as f:
                subprocess.run([binary, pool, str(start), str(stop)], check=True, stdout=f)
            tmp.replace(path)
        with path.open() as f:
            rows = list(csv.reader(f))
        if [int(r[1]) for r in rows if r[0] == "M"] != list(range(start, stop)):
            path.unlink()
            raise ValueError(f"Invalid cached audit at {start}; rerun to regenerate")
        return rows, hit

    counts = np.empty(n, np.int32)
    masks = {}
    active = {}
    goals = []
    hits = 0
    with ThreadPoolExecutor(8) as executor:
        for j, (rows, hit) in enumerate(executor.map(shard, range(0, n, 500))):
            hits += hit
            for r in rows:
                if r[0] == "M":
                    m, c, invalid, slots = map(int, r[1:])
                    counts[m] = c
                    if invalid:
                        masks[m] = invalid
                    active[m] = slots
                else:
                    goals.append(list(map(int, r)))
            if (j + 1) % 20 == 0:
                print("audited", min(n, (j + 1) * 500), flush=True)
    print("cache hits", hits, "of", j + 1, flush=True)
    return counts, masks, active, goals


def save_counts(pool, counts):
    path = pool / "controllable_counts.npy"
    old = None
    if path.exists():
        try:
            old = np.load(path, allow_pickle=False)
        except (ValueError, EOFError, OSError):
            pass
    if old is not None and old.ndim == 1 and len(old) >= len(counts) and np.array_equal(old[: len(counts)], counts):
        return
    if old is not None and old.ndim == 1 and len(old) > len(counts):
        counts = np.concatenate([counts, old[len(counts) :]])
    if path.exists():
        backup = pool / "controllable_counts.pre_auto.npy"
        if not backup.exists():
            import shutil

            shutil.copy2(path, backup)
    with tempfile.NamedTemporaryFile(dir=pool, delete=False) as f:
        np.save(f, counts)
    os.chmod(f.name, 0o644)
    os.replace(f.name, path)


def main(out):
    pool = Path(os.environ.get("MAP_DIR", POOL)).resolve()
    n = discover(pool, os.getenv("NUM_MAPS"))
    print("pool", pool, "maps", n, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    cache = pool / ".drive_audit"
    cache.mkdir(exist_ok=True)
    with (cache / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        counts, masks, active, goals = scan(pool, n, cache)
        save_counts(pool, counts)
        path = pool / "controllable_counts.npy"
        meta = path.with_suffix(".json")
        backup = pool / "controllable_counts.pre_auto.json"
        if meta.exists() and not backup.exists():
            import shutil

            shutil.copy2(meta, backup)
        info = dict(
            map_dir=str(pool),
            num_maps=len(np.load(path, mmap_mode="r")),
            counts=str(path),
            settings=dict(
                init_mode=0,
                control_mode=1,
                sdc_controller=1,
                non_sdc_controller=1,
                non_vehicle_controller=1,
                init_steps=0,
                max_controlled_agents=32,
            ),
            description="Raw Drive set_active_agents before early contacts, reachability and occupancy masks",
        )
        tmp = meta.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(info, indent=2) + "\n")
        tmp.replace(meta)
    if os.getenv("DRIVE_EXCLUSIONS"):
        custom = json.loads(Path(os.environ["DRIVE_EXCLUSIONS"]).read_text())
        if custom["num_maps"] != n or Path(custom["map_dir"]).resolve() != pool:
            raise ValueError("DRIVE_EXCLUSIONS must match the selected pool and NUM_MAPS")
        for key, mask in custom["masks"].items():
            m = int(key)
            if not 0 <= m < n or not 0 <= mask < 2**32:
                raise ValueError("Invalid exclusion mask")
            masks[m] = masks.get(m, 0) | mask
    valid = {m: slots & ~masks.get(m, 0) for m, slots in active.items()}
    for m, s, *_ in goals:
        valid[m] &= ~(1 << s)
    if not any(valid.values()):
        raise ValueError("No controllable vehicles remain")
    cfg = dict(map_dir=str(pool), num_maps=n, masks=masks, goal_occupancy=goals, active_slots=valid)
    (out / "exclusions.json").write_text(json.dumps(cfg))
    print(
        "raw", int(counts.sum()), "goal exclusions", len(goals), "remaining", sum(s.bit_count() for s in valid.values())
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
