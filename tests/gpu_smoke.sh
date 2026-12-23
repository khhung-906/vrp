#!/bin/bash
# Every README step for one robomimic task, with tiny budgets, on this machine's GPU: demos (kept in
# DATA_DIR), VRP and BC pretraining, then online EXPO from scratch, VRP and BC (runs in a temporary
# RUN_DIR, wandb offline).
#
#   bash tests/gpu_smoke.sh [task]   (default lift)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
task=${1:-lift}
export WANDB_MODE=offline
RUN_DIR=$(mktemp -d)
export RUN_DIR
trap 'rm -rf "$RUN_DIR"' EXIT
tiny=(--eval_episodes=2 --eval_workers=2 --log_interval=10)

s=scripts/robomimic
bash $s/prepare_data.sh "$task"
bash $s/pretrain_vrp.sh "$task" 1 --pretrain_steps=40 --ckpt_every=20 --eval_interval=20 "${tiny[@]}"
bash $s/pretrain_bc.sh "$task" 1 --max_steps=40 --ckpt_every=20 --eval_interval=20 "${tiny[@]}"
# online EXPO loads the pretraining runs' 300k-step checkpoints: their 40-step ones stand in
for m in vrp bc; do
    cp -r "$RUN_DIR/robomimic/$task/$m/s1/ckpt/40" "$RUN_DIR/robomimic/$task/$m/s1/ckpt/300000"
done
for init in scratch vrp bc; do
    bash $s/online_expo.sh "$task" $init 1 --stop_at=60 --eval_interval=30 "${tiny[@]}"
done
echo "[smoke] robomimic $task: every step ran"
