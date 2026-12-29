'''Prepare a versioned training view without changing source Drive binaries.'''
import csv
import json
import math
import shlex
from pathlib import Path
import subprocess
import tempfile
from collections import Counter

import numpy as np

HERE = Path(__file__).resolve().parent
HEADER = ["scenario_id", "entity_id", "source_map", "original_slot", "train_map",
          "reason", "first_contact", "partner_id"]


def read_ids(path):
    if not path:
        return set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if not {"scenario_id", "entity_id"} <= set(rows.fieldnames or []):
            raise ValueError(f"{path}: expected scenario_id,entity_id")
        ids = {(row["scenario_id"].strip(), int(row["entity_id"])) for row in rows}
    if any(not s or s.startswith("map_") or len(s.encode()) > 16 for s, _ in ids):
        raise ValueError("Use stable scenario IDs (1-16 bytes), not generated map numbers")
    return ids


def scan(paths, tmp, settings):
    exe = tmp / "scanner"
    ray = HERE.parents[2] / "raylib-5.5_linux_amd64/include"
    subprocess.run(["cc", "-O2", "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
                    "-Wno-unused-result", "-I", str(ray), str(HERE / "dataset_scan.c"),
                    "-lm", "-o", str(exe)], check=True)
    params = [settings[k] for k in ("early_collision_end", "episode_length", "dt", "goal_radius")]
    params.append(int(settings["dynamics_model"] == "delta_local"))
    with (tmp / "scan.csv").open("w+") as stream:
        subprocess.run([str(exe), *map(str, params)], input="".join(str(p)+"\n" for p in paths),
                       stdout=stream, text=True, check=True)
        stream.seek(0)
        rows = csv.reader(stream)
        for path in paths:
            kind, count, raw = next(rows)
            if kind != "map":
                raise ValueError(f"Unexpected scanner output for {path}")
            scenario = bytes.fromhex(raw).rstrip(b"\0").decode()
            yield scenario, [next(rows) for _ in range(int(count))]


def filtering(source, output, cli, limit=None):
    source, output = Path(source).resolve(), Path(output).absolute()
    if output.exists():
        raise FileExistsError(f"Choose a new --clean-dir to preserve {output}")
    paths = sorted((p for p in source.glob("map_*.bin") if p.stem[4:].isdigit()),
                   key=lambda p: int(p.stem[4:]))[:limit]
    if not paths or len({int(p.stem[4:]) for p in paths}) != len(paths):
        raise ValueError(f"Missing maps or duplicate numeric IDs in {source}")
    settings = {k: getattr(cli, k) for k in ("early_collision_end", "episode_length", "dt",
                                            "goal_radius", "dynamics_model")}
    if (not -1 <= cli.early_collision_end <= 90 or cli.episode_length < 1 or
            not all(math.isfinite(x) and x > 0 for x in (cli.dt, cli.goal_radius))):
        raise ValueError("Invalid filter settings")
    failed, blocked = read_ids(cli.failed_csv), read_ids(cli.exclude_csv)
    wanted = failed | blocked
    seen, reasons = Counter(), Counter()
    masks, tracked, counts = {}, {}, []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        tmp = Path(td)
        dst = tmp / "filtered"
        dst.mkdir()
        with (dst/"excluded.csv").open("w", newline="") as ex, (dst/"tracked.csv").open("w", newline="") as tr, (dst/"maps.csv").open("w", newline="") as mf:
            excluded, tracking, maps = map(csv.writer, (ex, tr, mf))
            excluded.writerow(HEADER)
            tracking.writerow(HEADER)
            maps.writerow(["source_map", "scenario_id", "train_map", "candidates", "retained"])
            for path, (scenario, agents) in zip(paths, scan(paths, tmp, settings), strict=True):
                mask, slots, removed = 0, [], []
                for slot, eid, step, partner, reason in agents:
                    key = scenario, int(eid)
                    if key in wanted:
                        seen[key] += 1
                        if seen[key] > 1:
                            raise ValueError(f"Ambiguous scenario/entity identity: {key}")
                    reason = reason or ("manual" if key in blocked else "early_contact" if int(step)>=0 else "")
                    if reason:
                        mask |= 1 << int(slot)
                        reasons[reason] += 1
                        removed.append((eid, slot, reason, step, partner))
                    elif key in failed:
                        slots.append((eid, int(slot)))
                remaining = len(agents) - len(removed)
                idx = len(counts) if remaining else ""
                maps.writerow([path.name, scenario, idx, len(agents), remaining])
                for eid, slot, reason, step, partner in removed:
                    excluded.writerow([scenario, eid, path.name, slot, idx, reason,
                                       "" if step=="-1" else step, "" if step=="-1" else partner])
                if not remaining:
                    continue
                (dst/f"map_{idx:03d}.bin").symlink_to(path)
                counts.append(remaining)
                if mask:
                    masks[idx] = mask
                if slots:
                    tracked[idx] = [s for _, s in slots]
                    for eid, slot in slots:
                        tracking.writerow([scenario, eid, path.name, slot, idx, "metrics_only", "", ""])
        summary = dict(source=str(source), input_maps=len(paths), num_maps=len(counts),
                       retained_agents=sum(counts), excluded_agents=sum(reasons.values()),
                       by_reason=reasons, tracked_agents=sum(map(len, tracked.values())),
                       tracked_maps=len(tracked), unmatched=sorted(wanted-seen.keys()), settings=settings)
        np.save(dst/"controllable_counts.npy", np.asarray(counts, dtype=np.int32))
        (dst/"summary.json").write_text(json.dumps(summary, indent=2))
        (dst/"drive_manifest.json").write_text(json.dumps(dict(summary, masks=masks, tracked=tracked)))
        dst.rename(output)
    print(json.dumps(summary, ensure_ascii=False))
    print(f"Filtered: {output}")
    if not counts:
        raise ValueError("No trainable agents. See excluded.csv")
    flags = ["--env.map-dir", str(output), "--env.num-maps", str(len(counts)),
             "--env.init-steps", "0", "--env.control-mode", "control_agents",
             "--env.init-mode", "create_all_valid", "--env.goal-behavior", "0"]
    for key, value in settings.items():
        flags.extend(["--env." + key.replace("_", "-"), str(value)])
    flags.extend(["--eval.self-play-eval", "False", "--eval.human-replay-eval", "False",
                  "--eval.wosac-realism-eval", "False"])
    print(shlex.join([".venv/bin/puffer", "train", "puffer_drive", *flags]))

