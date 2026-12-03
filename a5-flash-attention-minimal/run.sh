#!/usr/bin/env bash
set -eo pipefail
FA_PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FA_CANN_DIR=${CANN_ROOT:-/usr/local/Ascend/cann}
if [[ $# -lt 1 || $# -gt 2 || ! "$1" =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 DEVICE_ID [OUTPUT_DIRECTORY]" >&2
    exit 2
fi
FA_DEVICE=$1
source "$FA_CANN_DIR/set_env.sh"
exec "$FA_PROJECT_DIR/build/fa_run" --device "$FA_DEVICE" \
    --input "$FA_PROJECT_DIR/build/input/random" \
    --output "${2:-$FA_PROJECT_DIR/outputs/latest}" --warmup 5 --samples 20 --repeats 1
