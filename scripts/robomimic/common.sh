# Sourced by the robomimic launchers: $1 is the task.
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

# Table 2 of the paper. Online runs share the 300k-step lr schedule and stop at the task's budget.
TASK=${1:-}
case $TASK in
    lift)   TYPE=ph NDEMOS=5   BUDGET=50000  DEMOS=lift/ph/image_v141_egl_5demos.hdf5 ;;
    can)    TYPE=mh NDEMOS=100 BUDGET=200000 DEMOS=can/mh/image_v141_egl_100demos.hdf5 ;;
    square) TYPE=ph NDEMOS=200 BUDGET=300000 DEMOS=square/ph/image_v141_egl.hdf5 ;;
    *) die "usage: $USAGE" ;;
esac
DEMOS=$DATA_DIR/robomimic/$DEMOS
PROJECT=vrp-robomimic

require_demos() {
    [ -f "$DEMOS" ] || die "no demos at $DEMOS: run scripts/robomimic/prepare_data.sh $TASK first"
}
