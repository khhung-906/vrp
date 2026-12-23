#!/bin/bash
# VRP: 300k offline updates on the task's demos (TD + action-contrastive loss, alpha 0.1).
#
#   bash scripts/robomimic/pretrain_vrp.sh <lift|can|square> [seed] [trainer flags]
USAGE="bash scripts/robomimic/pretrain_vrp.sh <lift|can|square> [seed] [trainer flags]"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_seed "${@:2}"
require_demos
run=$RUN_DIR/robomimic/$TASK/vrp/s$SEED

python train_pixel_robo.py \
    --env_name="$TASK" --seed="$SEED" --config=configs/vrp_pixel_config.py \
    --config.vrp_alpha=0.1 \
    --max_steps=0 --pretrain_steps=300000 --ckpt_every=100000 \
    --dataset_path="$DEMOS" --ckpt_dir="$run/ckpt" \
    --project_name=$PROJECT --run_name="${TASK}_vrp_s$SEED" \
    "${EXTRA[@]}"
