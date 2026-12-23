# Sourced by every launcher in scripts/robomimic.
#   DATA_DIR  demos root, default ./data
#   RUN_DIR   checkpoints root, default ./runs
set -euo pipefail
DATA_DIR=$(realpath -m "${DATA_DIR:-data}")
RUN_DIR=$(realpath -m "${RUN_DIR:-runs}")
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# The eval workers render on the same GPU, so jax must not take all of its memory.
export XLA_PYTHON_CLIENT_PREALLOCATE=false HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

die() { echo "[error] $*" >&2; exit 1; }

# parse_seed "$@": SEED from the first argument (default 1); EXTRA holds the rest (trainer flags).
parse_seed() {
    SEED=${1:-1}
    [[ $SEED =~ ^[0-9]+$ ]] || die "seed must be an integer, got '$SEED'"
    EXTRA=("${@:2}")
}

# require_donor <ckpt dir> <launcher>: the pretraining run must have saved its last step.
require_donor() {
    [ -d "$1/300000/default" ] || die "no 300k-step checkpoint in $1: run $2 first"
}
