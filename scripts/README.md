# Commands

Run everything from the repository root inside the training container. `puffer` and `python` are the
ones in `.venv/bin`. Set these first:

```bash
GPU_ID=0
EXP_NAME=my_exp          # name of a new experiment
```

## 1. Data

```bash
# (once) download the raw JSON scenes to /data/prdrive/GPUDrive; safe to run again, it resumes
nohup ./scripts/download_gpudrive_hf.sh >> /tmp/hf_gpudrive_download.log 2>&1 &

# raw -> bin: every subfolder of --data-root becomes <output-root>/<subfolder>/map_XXX.bin
python pufferlib/ocean/drive/drive.py \
  --data-root /data/puffer/data \
  --output-root /data/prdrive/binaries \
  --convert-only
```

Without `--convert-only` it also writes a filtered pool to `<subfolder>/clean`, and stops if the
output folder already has maps. See [PREPARE.md](../pufferlib/ocean/drive/PREPARE.md).

```bash
# filtered pool from maps that are already converted
python pufferlib/ocean/drive/drive.py --binary-dir /data/my_bins --clean-dir /data/my_clean

# record the controllable agents per scene (<MAP_DIR>/controllable_counts.npy, needed by PLR and evals)
# and the cars whose goal is blocked (<folder>/exclusions.json). The training scripts do this themselves.
MAP_DIR=/data/prdrive/binaries/training_80000 NUM_MAPS=10000 python scripts/audit_drive.py /tmp/audit_10k
```

## 2. Training

```bash
# self-play, 2B steps, one seed, settings from drive.ini (maps not filtered)
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_ENTITY=cilab-ma puffer train puffer_drive \
  --wandb --wandb-project scp_drive --wandb-group pre --tag sp

# uniform self-play, 3 seeds (11 3 42) one after another, filtered maps
# checkpoints: /data/prdrive/experiments/${EXP_NAME}_uniform/
SUITE=$EXP_NAME METHODS=uniform GPUS=$GPU_ID JOBS_PER_GPU=1 ./scripts/train_plr_suite.sh

# uniform and 5 PLR methods x 3 seeds
# METHODS: uniform maxmc_mean learn_mean learn_cvar racgen_mean racgen_cvar
SUITE=$EXP_NAME GPUS="0 1" JOBS_PER_GPU=1 ./scripts/train_plr_suite.sh

# uniform with part of the maps drawn from the hard ones
NUM_MAPS=10000 HARD_FRACTION=0.1 GPU_ID=$GPU_ID OUT=/data/prdrive/experiments/$EXP_NAME ./scripts/train_drive.sh

# uniform on 100 / 1K / 20K / 40K / 80K maps x 3 seeds, with evals and a summary
GPUS=$GPU_ID JOBS_PER_GPU=1 ./scripts/train_uniform_scaling.sh

# sequential map order (0, 1, 2, ...), for debugging; same as map_sampling_strategy = "sequential" in drive.ini
puffer train puffer_drive --env.map-sampling-strategy sequential
```

The scripts log to W&B offline. Put `WANDB_MODE=online WANDB_ENTITY=cilab-ma` in front to upload.
`DRY_RUN=1` prints the training commands of `train_plr_suite.sh` and `train_uniform_scaling.sh`
without training.

## 3. Evaluation and analysis

Here `EXP_NAME` is the checkpoint folder under `/data/prdrive/experiments`, for example `my_exp_uniform`.

```bash
# localized / global failures after training: self-play on the training maps, human replay on validation
python analysis/eval_per_scenario.py \
  --exp-name $EXP_NAME \
  --mode both \
  --n-episodes 2 \
  --no-gif-failures \
  --result-dir /data/prdrive/results/$EXP_NAME

# scatter plot of the failed scenes; needs --n-episodes 2 or more above (with 1 it finds no failed scenes)
python analysis/plot_failure_scatter.py \
  --result-dir /data/prdrive/results/$EXP_NAME \
  --exp-name $EXP_NAME

# zero-shot self-play on the filtered validation maps (one checkpoint)
python analysis/eval_per_scenario.py --checkpoint <file>.pt --mode self_play \
  --map-dir /data/prdrive/binaries/validation_clean --num-maps 9955 --n-episodes 1 \
  --no-gif-failures --result-dir /data/prdrive/results/${EXP_NAME}_zs

# human replay on validation (one checkpoint)
python analysis/eval_per_scenario.py --checkpoint <file>.pt --mode human_replay \
  --map-dir /data/prdrive/binaries/validation --num-maps 10000 --n-episodes 1 \
  --no-gif-failures --result-dir /data/prdrive/results/${EXP_NAME}_hr
```

`train_drive.sh` keeps each seed in its own folder (`s11/`, `s3/`, `s42/`), so evaluate those with `--checkpoint`.

## Files in this folder

| file | what it does |
|---|---|
| `train_drive.sh` | uniform self-play on one map pool, optional hard-map share; details in `train_drive.md` |
| `train_plr_suite.sh` | uniform and PLR methods on one shared pool, several seeds and GPUs |
| `train_uniform_scaling.sh` | uniform self-play on pools of different sizes, with evals |
| `audit_drive.py`, `drive_goal_scan.c` | count controllable cars and find blocked goals (called by the training scripts) |
| `drive_goal_filter.py` | write the final exclusions and the tracked hard cars (called by the training scripts) |
| `check_goal_filter.py` | check in the simulator that the exclusions are applied: `OUT=<folder> python scripts/check_goal_filter.py` |
| `download_gpudrive_hf.sh`, `.py` | download the raw JSON scenes |
| `build_ocean.sh`, `minshell.html` | build the C demo / visualizer: `bash scripts/build_ocean.sh drive local` |
