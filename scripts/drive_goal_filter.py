"""Merge occupancy masks and select only active tracked original slots."""

import json
import sys
from pathlib import Path
import numpy as np


def prepare(base, targets, out, hard_fraction=0.0):
    cfg = json.loads(Path(base).read_text())
    n = cfg["num_maps"]
    exclusions = cfg["goal_occupancy"]
    active = cfg.pop("active_slots")
    for mid, slot, eid, blocker, why in exclusions:
        if not (0 <= mid < n and 0 <= slot < 32):
            raise ValueError("Invalid exclusion slot")
        masks = cfg["masks"]
        masks[str(mid)] = masks.get(str(mid), 0) | (1 << slot)
    cfg["goal_occupancy"] = exclusions
    if targets:
        with np.load(targets) as data:
            pairs = list(zip(data["original_map_id"], data["car_slot"]))
            keep = np.array(
                [
                    0 <= int(m) < n
                    and 0 <= int(s) < 32
                    and (active[str(m)] & (1 << int(s))) != 0
                    and not cfg["masks"].get(str(m), 0) & (1 << int(s))
                    for m, s in pairs
                ],
                dtype=bool,
            )
            selected = {k: data[k][keep] if data[k].ndim and len(data[k]) == len(keep) else data[k] for k in data.files}
    else:
        selected = dict(
            original_map_id=np.empty(0, np.int32),
            car_slot=np.empty(0, np.int32),
            local_copies=np.empty((0, 1), np.int32),
        )
    size = len(selected["original_map_id"])
    if hard_fraction > 0 and not size:
        raise ValueError("No eligible hard targets. Supply a matching hard-car list or use hard fraction 0")
    np.savez(out / "goal_targets.npz", **selected)
    (out / "goal_exclusions.json").write_text(json.dumps(cfg))
    print("maps", n, "goal exclusions", len(exclusions), "tracked targets retained", size)


if __name__ == "__main__":
    prepare(sys.argv[1], sys.argv[2], Path(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 0.0)
