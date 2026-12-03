#!/usr/bin/env bash
set -eo pipefail
FA_PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
FA_CANN_DIR=${CANN_ROOT:-/usr/local/Ascend/cann}
FA_PYTHON_BIN=${FA_PYTHON:-python3}
source "$FA_CANN_DIR/set_env.sh"
cd "$FA_PROJECT_DIR"
"$FA_PYTHON_BIN" tools/check_vendor.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCANN_ROOT="$FA_CANN_DIR" -DFA_SOC="${FA_SOC:-Ascend950DT_9581}"
cmake --build build --parallel "${FA_BUILD_JOBS:-4}"
"$FA_PYTHON_BIN" tools/make_inputs.py --output build/input/random
