#!/usr/bin/env bash
set -eo pipefail
FA_PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FA_CANN_DIR=${CANN_ROOT:-/usr/local/Ascend/cann}
: "${TASK_DEVICE:?Run through task-submit --device auto --device-num 1}"
if [[ ! "$TASK_DEVICE" =~ ^[0-9]+$ ]]; then
    echo "Expected one physical device in TASK_DEVICE, got: $TASK_DEVICE" >&2
    exit 2
fi
source "$FA_CANN_DIR/set_env.sh"
exec "$FA_PROJECT_DIR/build/fa_run" --device "$TASK_DEVICE" \
    --input "$FA_PROJECT_DIR/build/input/random" \
    --output "${1:-$FA_PROJECT_DIR/outputs/latest}" --warmup 5 --samples 20 --repeats 1
