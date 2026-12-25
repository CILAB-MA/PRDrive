"""Roll a checkpoint at init_steps=0 and histogram each car's first collision step."""
import argparse, configparser, ast
import numpy as np, torch
import pufferlib.pytorch
from pufferlib.ocean.drive.drive import Drive
from pufferlib.ocean import torch as otorch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--map_dir", default="/data/prdrive/binaries/training_80000")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--n_maps", type=int, default=2000)
ap.add_argument("--budget", type=int, default=8192)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--out", default=None)
args = ap.parse_args()

maps = np.arange(args.start, args.start + args.n_maps, dtype=np.int32)
dev = "cuda"
rows = []
pos = 0
policy = None
while pos < len(maps):
    env = Drive(num_agents=args.budget, map_dir=args.map_dir, num_maps=10000, map_id_queue=maps[pos:],
                control_mode="control_agents", init_steps=0, episode_length=110, dynamics_model="delta_local",
                action_type="discrete", reward_goal=1.0, reward_vehicle_collision=-1.0,
                reward_offroad_collision=-0.01, fix_rewards=True, goal_behavior=0, goal_radius=2.0,
                report_interval=10**9, resample_frequency=0, async_resets=False)
    if policy is None:
        base = otorch.Drive(env, input_size=64, hidden_size=256)
        policy = otorch.Recurrent(env, base, input_size=256, hidden_size=256).to(dev)
        sd = torch.load(args.ckpt, map_location=dev, weights_only=False)
        sd = sd.get("model_state_dict", sd)
        policy.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
        policy.eval()
    obs, _ = env.reset()
    n = env.num_agents
    st = dict(lstm_h=torch.zeros(n, 256, device=dev), lstm_c=torch.zeros(n, 256, device=dev))
    fc = np.zeros(n, np.int32); fo = np.zeros(n, np.int32); goal = np.zeros(n, bool)
    done = np.zeros(n, bool)
    for t in range(1, 110):
        with torch.no_grad():
            logits, _ = policy.forward_eval(torch.as_tensor(obs, device=dev), st)
            a, _, _ = pufferlib.pytorch.sample_logits(logits)
        obs, r, term, trunc, _ = env.step(a.cpu().numpy().reshape(env.actions.shape))
        r = np.asarray(r)
        live = ~done
        coll = (r <= -0.5) & live
        off = (np.isclose(r, -0.01) | np.isclose(r, 0.99) | np.isclose(r, -1.01)) & live
        fc[(fc == 0) & coll] = t
        fo[(fo == 0) & off] = t
        goal |= (r >= 0.5) & live
        done |= np.asarray(term).astype(bool)
    offs = np.asarray(env.agent_offsets); mids = [int(m) for m in env.map_ids]
    keep = len(mids) - 1 if pos + len(mids) < len(maps) else len(mids)
    for e in range(max(keep, 1)):
        for s in range(offs[e], offs[e + 1]):
            rows.append((mids[e], s - offs[e], fc[s], fo[s], int(goal[s])))
    env.close()
    pos += max(keep, 1)
    print(f"{pos}/{len(maps)}", flush=True)

arr = np.asarray(rows)
fc = arr[:, 2]
k = args.k
print(f"cars={len(arr)} maps={len(np.unique(arr[:,0]))} goal={arr[:,4].mean():.3f}")
print(f"collided cars={np.mean(fc>0):.3%}  first-coll<= {k}: {np.mean((fc>0)&(fc<=k)):.3%} "
      f"(share of collided={np.mean(fc[fc>0]<=k):.2%})")
h = np.bincount(fc[fc > 0], minlength=111)
print("first-coll step hist (1..20):", h[1:21].tolist())
em = np.unique(arr[(fc > 0) & (fc <= k), 0])
print(f"maps with a car colliding <= {k}: {len(em)} ({len(em)/len(np.unique(arr[:,0])):.2%})")
if args.out:
    np.savez(args.out, map_id=arr[:,0], car_slot=arr[:,1], first_coll=arr[:,2], first_off=arr[:,3], goal=arr[:,4])
