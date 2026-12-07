"""Prepare GPUDrive JSON scenes (e.g. nuPlan converted with ScenarioMax) for PRDrive.

For every scene:
  1. renumber object and road ids to 0, 1, 2, ... (nuPlan ids can exceed 32-bit ints,
     which the map converter cannot write; PRDrive only uses ids as labels),
  2. cut agents to --length steps if they are longer (shorter ones are left as they are),
  3. set each agent's goal to its last valid position within those steps.

Use --length 91 for WOMD-length scenes (9.1 s at 10 Hz) or e.g. 201 for full-length nuPlan
scenes, and convert with the same value: drive.py --trajectory-length <length>.

Usage:
    python data_utils/nuplan/prepare_nuplan_json.py --src <scenariomax_json_dir> --dst <out_dir>/<name> --length 201
"""
import argparse
import glob
import json
import os

PER_STEP_KEYS = ("position", "heading", "velocity", "valid")


def prepare_scene(scene, length):
    for i, obj in enumerate(scene.get("objects", [])):
        obj["id"] = i
    for j, road in enumerate(scene.get("roads", [])):
        road["id"] = j
    moved = 0
    for obj in scene.get("objects", []):
        for key in PER_STEP_KEYS:
            if isinstance(obj.get(key), list):
                obj[key] = obj[key][:length]
        valid = obj.get("valid") or []
        last = max((i for i, v in enumerate(valid) if v), default=None)
        if last is None:
            continue  # never visible in the kept steps; PRDrive will not create it
        p = obj["position"][last]
        goal = {"x": p["x"], "y": p["y"], "z": p.get("z", 0.0)}
        if obj.get("goalPosition") != goal:
            moved += 1
        obj["goalPosition"] = goal
    return moved


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with JSON scenes (searched recursively)")
    ap.add_argument("--dst", required=True, help="output folder (flat); use <root>/<name> for drive.py --data-root")
    ap.add_argument("--length", type=int, default=91, help="max steps per agent (91 = WOMD, e.g. 201 = 20 s)")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(os.path.expanduser(a.src), "**", "*.json"), recursive=True))
    if not files:
        raise SystemExit(f"no .json under {a.src}")
    dst = os.path.expanduser(a.dst)
    os.makedirs(dst, exist_ok=True)

    lengths, moved, objs = [], 0, 0
    for f in files:
        with open(f) as fh:
            scene = json.load(fh)
        lens = [len(o.get("valid", [])) for o in scene.get("objects", [])]
        lengths.append(max(lens) if lens else 0)
        objs += len(scene.get("objects", []))
        moved += prepare_scene(scene, a.length)
        with open(os.path.join(dst, os.path.basename(f)), "w") as fh:
            json.dump(scene, fh)

    longer = sum(1 for n in lengths if n > a.length)
    print(f"scenes: {len(files)}  objects: {objs}")
    print(f"original length (steps): min {min(lengths)}  mean {sum(lengths) / len(lengths):.0f}  max {max(lengths)}")
    print(f"scenes longer than {a.length} steps (cut): {longer}; goals moved for {moved} objects; ids renumbered")
    print(f"wrote -> {dst}")


if __name__ == "__main__":
    main()
