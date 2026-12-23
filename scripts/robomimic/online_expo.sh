#!/bin/bash
# Online EXPO on the task, with the encoder initialized by
#   scratch  random init
#   vrp      the VRP run of the same seed: its encoder and the critic's first layer
#   bc       the BC run of the same seed: its encoder
#
#   bash scripts/robomimic/online_expo.sh <lift|can|square> <scratch|vrp|bc> [seed] [trainer flags]
USAGE="bash scripts/robomimic/online_expo.sh <lift|can|square> <scratch|vrp|bc> [seed] [trainer flags]"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
INIT=${2:-}
parse_seed "${@:3}"

donor=()
case $INIT in
    scratch) ;;
    vrp|bc)
        ckpt=$RUN_DIR/robomimic/$TASK/$INIT/s$SEED/ckpt
        require_donor "$ckpt" "scripts/robomimic/pretrain_$INIT.sh $TASK $SEED"
        parts=all; [ "$INIT" = vrp ] && parts=all_state_mlp1
        donor=(--init_encoder_ckpt_dir="$ckpt" --init_encoder_step=300000
               --init_encoder_parts=$parts --encoder_init="$INIT")
        ;;
    *) die "usage: $USAGE" ;;
esac
require_demos
run=$RUN_DIR/robomimic/$TASK/expo_$INIT/s$SEED

python train_pixel_robo.py \
    --env_name="$TASK" --seed="$SEED" --config=configs/drlpd_pixel_config.py \
    "${donor[@]}" \
    --max_steps=300000 --stop_at=$BUDGET --ckpt_every=100000 \
    --dataset_path="$DEMOS" --ckpt_dir="$run/ckpt" \
    --project_name=$PROJECT --run_name="${TASK}_expo_${INIT}_s$SEED" \
    "${EXTRA[@]}"
