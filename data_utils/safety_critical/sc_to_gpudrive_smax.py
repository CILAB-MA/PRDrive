"""Safety-critical .pt scenes -> GPUDrive JSON, with ROADS BUILT BY SCENARIOMAX from the nuPlan map.

Cars come from the .pt (generated `agents` or original `log_agents`); roads come from ScenarioMax's own
nuPlan map code (lanes, road lines, road edges, crosswalks, 250 m around the SDC), and the JSON is
written by ScenarioMax's own GPUDrive writer. So the roads and the format match the nuPlan scenes
converted with scenariomax-convert.

Two steps, because the .pt needs torch (PRDrive .venv) and the map needs ScenarioMax (smax env):

1) export (container, .venv on): .pt -> plain pickle with numpy arrays
    python newmaps/sc_to_gpudrive_smax.py export --src /workspace/newmaps/raw/nuplan_sc_v2 \
        --dst /workspace/newmaps/sc_export

2) build (host, conda activate smax): pickle + nuPlan map -> GPUDrive JSON
    python ~/PRDrive/newmaps/sc_to_gpudrive_smax.py build --src ~/PRDrive/newmaps/sc_export \
        --dst ~/PRDrive/newmaps/json_sc2/sc_gen --which agents --maps-root $NUPLAN_MAPS_ROOT
    (and --which log_agents --dst .../sc_log)

Cars: x, y, heading, vx, vy filled in from 0.5 s to 0.1 s (21 -> 101 steps), size = track_length/width.
SDC: --which agents -> the reactive vehicle; --which log_agents -> row 0 (nuPlan's logged ego).
Order: the original .pt row order (default). sdc_track_index points at the reactive car's position;
metadata has reactive_index/adversarial_index (position in the JSON) and reactive_row/adversarial_row
(row in the .pt and results.csv). They are equal when the used rows are 0..n-1 without gaps.
--reorder gives the old order (SDC at 0, adversarial at 1).
"""
import argparse
import csv
import glob
import json
import math
import os
import pickle

import numpy as np

DT_OUT = 0.1
HEIGHT = 1.5


# ---------------------------------------------------------------- step 1: export (needs torch)
def to_np(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    if isinstance(x, dict):
        return {k: to_np(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_np(v) for v in x]
    return x


def export(src, dst):
    import torch
    files = sorted(glob.glob(os.path.join(src, "**", "*.pt"), recursive=True))
    os.makedirs(dst, exist_ok=True)
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        keep = {k: to_np(d[k]) for k in ("scenario", "agents", "log_agents") if k in d}
        keep["file"] = os.path.relpath(f, src)
        with open(os.path.join(dst, os.path.basename(f)[:-3] + ".pkl"), "wb") as fh:
            pickle.dump(keep, fh)
    print(f"exported {len(files)} scenes -> {dst}")


# ---------------------------------------------------------------- step 2: build (needs scenariomax)
def fill_in(values, valid, t_in, t_out, angle=False):
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return np.zeros(len(t_out))
    v = values[idx].astype(np.float64)
    if angle:
        v = np.unwrap(v)
    out = np.interp(t_out, t_in[idx], v)
    if angle:
        out = (out + math.pi) % (2 * math.pi) - math.pi
    return out


def valid_out(valid, dt_in, t_out):
    ok = np.zeros(len(t_out), dtype=bool)
    for j, t in enumerate(t_out):
        lo = int(math.floor(t / dt_in + 1e-6))
        hi = min(int(math.ceil(t / dt_in - 1e-6)), len(valid) - 1)
        ok[j] = bool(valid[lo]) and bool(valid[hi])
    return ok


def build_one(s, which, maps_root, map_cache, keep_order=True):
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    from scenariomax.core import types
    from scenariomax.core.unified_scenario import UnifiedScenario
    from scenariomax.raw_to_unified.datasets.nuplan.extractor import extract_static_map_elements
    from scenariomax.unified_to_gpudrive.convert_to_json import convert

    sc, ag = s["scenario"], s[which]
    n_in = int(sc.get("num_steps", 21))
    dt_in = float(sc.get("time_step_s", 0.5))
    t_in = np.arange(n_in) * dt_in
    n_out = int(round((n_in - 1) * dt_in / DT_OUT)) + 1
    t_out = np.arange(n_out) * DT_OUT

    x, y, hd = np.asarray(ag["x"]), np.asarray(ag["y"]), np.asarray(ag["heading"])
    vx, vy = np.asarray(ag["vx"]), np.asarray(ag["vy"])
    valid = np.asarray(ag["valid"]).astype(bool)
    tl, tw = np.asarray(ag["track_length"]), np.asarray(ag["track_width"])
    used = [k for k in range(x.shape[0]) if valid[k].any()]
    A, R = int(sc["adversarial_agent"]), int(sc["reactive_agent"])
    sdc = R if which == "agents" else 0

    def start(k):
        i = int(np.argmax(valid[k]))
        return np.array([x[k, i], y[k, i]], dtype=np.float64)

    center = start(sdc)
    rest = sorted([k for k in used if k not in (sdc, A)],
                  key=lambda k: (not valid[k, 0], float(np.linalg.norm(start(k) - center))))
    if keep_order:
        order = used  # original .pt row order; the SDC is marked by sdc_track_index, not moved
    else:
        order = [sdc] + ([A] if which == "agents" and A != sdc and A in used else []) + rest

    u = UnifiedScenario(scenario_id=str(sc.get("scenario_token", sc.get("name"))), dataset_name="nuPlan",
                        dataset_version="sc_" + which)
    for k in order:
        ok = valid_out(valid[k], dt_in, t_out)
        px = fill_in(x[k], valid[k], t_in, t_out) - center[0]
        py = fill_in(y[k], valid[k], t_in, t_out) - center[1]
        L = float(tl[k]) if np.isfinite(tl[k]) and tl[k] > 0 else 4.5
        W = float(tw[k]) if np.isfinite(tw[k]) and tw[k] > 0 else 2.0
        u["dynamic_agents"]["ego" if k == sdc else f"row{k}"] = {
            "type": types.VEHICLE,
            "states": {
                "position": np.stack([px, py, np.zeros(n_out)], 1).astype(np.float32),
                "heading": fill_in(hd[k], valid[k], t_in, t_out, angle=True).astype(np.float32),
                "velocity": np.stack([fill_in(vx[k], valid[k], t_in, t_out),
                                      fill_in(vy[k], valid[k], t_in, t_out)], 1).astype(np.float32),
                "valid": ok.astype(np.float32),
                "length": np.full((n_out, 1), L, np.float32),
                "width": np.full((n_out, 1), W, np.float32),
                "height": np.full((n_out, 1), HEIGHT, np.float32),
            },
        }

    map_name = sc["map_name"]
    if map_name not in map_cache:
        map_cache[map_name] = get_maps_api(maps_root, sc.get("map_version", "nuplan-maps-v1.0"), map_name)
    u["static_map_elements"] = extract_static_map_elements(map_cache[map_name], list(center))
    u["dynamic_map_elements"] = {}
    u["metadata"].update({
        "scenario_id": u["id"], "source_file": sc.get("log_name", ""), "length": n_out, "ego_id": "ego",
        "timesteps": t_out.astype(np.float32), "map_name": map_name, "initial_lidar_timestamp": 0,
        "scenario_type": sc.get("interaction_type", ""),
    })
    out = convert(u)
    if out is None:
        return None
    a_idx = order.index(A) if which == "agents" and A in order else -1
    r_idx = order.index(R) if which == "agents" and R in order else -1
    if which == "agents" and out["metadata"]["sdc_track_index"] != r_idx:
        print(f"  WARNING {sc.get('name')}: sdc_track_index {out['metadata']['sdc_track_index']} != reactive {r_idx}")
    out["metadata"].update({
        "source": which, "interaction_type": sc.get("interaction_type"),
        "adversarial_index": a_idx, "reactive_index": r_idx,
        "reactive_row": R if which == "agents" else -1, "adversarial_row": A if which == "agents" else -1,
        "origin": {"x": float(center[0]), "y": float(center[1])},
        "onset_time_s": float(sc.get("onset_time_s", -1)), "ttc_group": sc.get("ttc_group"),
        "ttc_min_s": float(sc.get("ttc_min_s", -1)), "pt_rows": [int(k) for k in order],
    })
    return out


def build(src, dst, which, maps_root, keep_order=True):
    files = sorted(glob.glob(os.path.join(src, "*.pkl")))
    os.makedirs(dst, exist_ok=True)
    cache, rows = {}, []
    for i, f in enumerate(files):
        with open(f, "rb") as fh:
            s = pickle.load(fh)
        out = build_one(s, which, maps_root, cache, keep_order)
        name = os.path.basename(f)[:-4]
        if out is None:
            print(f"  skipped {name} (ScenarioMax returned nothing)")
            continue
        it = out["metadata"]["interaction_type"]
        jf = f"{i:03d}_{it}_{name}.json"
        with open(os.path.join(dst, jf), "w") as fh:
            json.dump(out, fh)
        kinds = {}
        for r in out["roads"]:
            kinds[r.get("type")] = kinds.get(r.get("type"), 0) + 1
        m = out["metadata"]
        rows.append({"json": jf, "pt": s["file"], "objects": len(out["objects"]),
                     "sdc_track_index": m["sdc_track_index"], "reactive_row": m["reactive_row"],
                     "adversarial_index": m["adversarial_index"], "adversarial_row": m["adversarial_row"],
                     "index_equals_row": int(m["sdc_track_index"] == m["reactive_row"]) if which == "agents" else "",
                     "valid_at_step0": sum(bool(o["valid"][0]) for o in out["objects"]),
                     "roads": len(out["roads"]), "road_types": json.dumps(kinds),
                     "experts_marked": sum(bool(o.get("mark_as_expert")) for o in out["objects"])})
        print(f"  {jf}: {rows[-1]['objects']} objects, sdc_track_index {m['sdc_track_index']} "
              f"(reactive row {m['reactive_row']}), adversarial index {m['adversarial_index']}, roads {kinds}")
    with open(os.path.join(dst, "index.csv"), "w", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(rows)}/{len(files)} scenes ({which}) -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--src", required=True)
    e.add_argument("--dst", required=True)
    b = sub.add_parser("build")
    b.add_argument("--src", required=True)
    b.add_argument("--dst", required=True)
    b.add_argument("--which", default="agents", choices=["agents", "log_agents"])
    b.add_argument("--maps-root", default=os.environ.get("NUPLAN_MAPS_ROOT"))
    b.add_argument("--reorder", action="store_true",
                   help="old behaviour: move the SDC to index 0 and the adversarial car to 1 (default: keep .pt order)")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.src, a.dst)
    else:
        if not a.maps_root:
            raise SystemExit("give --maps-root or set NUPLAN_MAPS_ROOT")
        build(a.src, a.dst, a.which, a.maps_root, keep_order=not a.reorder)


if __name__ == "__main__":
    main()
