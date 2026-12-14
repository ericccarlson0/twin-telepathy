#!/usr/bin/env bash
# 1. fit (stats, LoRA adapters)
# 2. answer questions (with all three methods)
# usage: scripts/pipeline.sh CONFIG (--all | --target BOOK...)
set -euo pipefail
config=$(realpath "$1")
shift
cd "$(dirname "$0")/.."

run() {
    echo "[$(date +%FT%T)] start $1"
    uv run python "scripts/$1.py" --config "$config" "${@:2}"
    echo "[$(date +%FT%T)] end $1"
}

run fit_stats
run train_lora "$@"
run answer_weight "$@"
run answer_activation "$@"
run answer_lora "$@"
