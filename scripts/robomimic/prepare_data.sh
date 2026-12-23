#!/bin/bash
# Download a task's robomimic v1.4.1 demos and render the paper's fixed subset of them
# (scripts/robomimic/subsets/<task>.json; all of square's) at 84x84 with EGL on this GPU, from the
# agentview and wrist cameras.
#
#   bash scripts/robomimic/prepare_data.sh <lift|can|square>
USAGE="bash scripts/robomimic/prepare_data.sh <lift|can|square>"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

dir=$(dirname "$DEMOS")
mkdir -p "$dir"
if [ ! -f "$dir/demo_v141.hdf5" ]; then
    url=http://downloads.cs.stanford.edu/downloads/rt_benchmark/$TASK/$TYPE/demo_v141.hdf5
    echo "[data] downloading $url"
    curl -fL --retry 20 --retry-all-errors --retry-delay 15 -o "$dir/demo_v141.hdf5.part" "$url"
    mv "$dir/demo_v141.hdf5.part" "$dir/demo_v141.hdf5"
fi

if [ ! -f "$DEMOS" ]; then
    keys=()
    [ -f "scripts/robomimic/subsets/$TASK.json" ] && keys=(--keys "scripts/robomimic/subsets/$TASK.json")
    python scripts/data/dataset_states_to_obs.py --dataset "$dir/demo_v141.hdf5" \
        --output_name "$(basename "$DEMOS")" "${keys[@]}"
fi
echo "[data] $TASK: $DEMOS ($NDEMOS demos)"
