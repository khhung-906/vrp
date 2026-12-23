#!/bin/bash
# BC (the imitation-learning baseline): a diffusion policy trained end to end on the task's demos, 300k steps.
#
#   bash scripts/robomimic/pretrain_bc.sh <lift|can|square> [seed] [trainer flags]
USAGE="bash scripts/robomimic/pretrain_bc.sh <lift|can|square> [seed] [trainer flags]"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_seed "${@:2}"
require_demos
run=$RUN_DIR/robomimic/$TASK/bc/s$SEED

python train_pixel_bc.py \
    --env_name="$TASK" --seed="$SEED" --config=configs/bc_pixel_config.py \
    --max_steps=300000 --ckpt_every=100000 \
    --dataset_path="$DEMOS" --ckpt_dir="$run/ckpt" \
    --project_name=$PROJECT --run_name="${TASK}_bc_s$SEED" \
    "${EXTRA[@]}"
