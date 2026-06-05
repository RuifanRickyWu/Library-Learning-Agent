#!/usr/bin/env bash
set -euo pipefail

# Simple helper script that seeds OPENAI_API_KEY, prepares a virtual environment,
# installs requirements, and runs the 1-D ARC pipeline.

usage() {
  cat <<'USAGE'
Usage: ./run_arc.sh DATASET_ROOT TASK_PATH [CONFIG_PATH]

DATASET_ROOT  Path to the ARC dataset root (e.g. data/1D_ARC)
TASK_PATH     Relative path to the task JSON inside DATASET_ROOT
CONFIG_PATH   Optional YAML config overriding agent settings (default: ./config.yaml if present)
USAGE
}

if [[ $# -lt 2 ]]; then
  usage
  exit 1
fi

DATASET_ROOT="$1"
TASK_PATH="$2"
CONFIG_PATH="${3:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR=".venv"
if [[ ! -d "$VENV_DIR" ]]; then
  python3 -m venv "$VENV_DIR"
fi

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

pip install --upgrade pip >/dev/null
pip install -r requirements.txt >/dev/null

CONFIG_FLAG=()
if [[ -z "$CONFIG_PATH" && -f "config.yaml" ]]; then
  CONFIG_PATH="config.yaml"
fi
if [[ -n "$CONFIG_PATH" ]]; then
  CONFIG_FLAG=(--config "$CONFIG_PATH")
fi

python3 main.py --path "$DATASET_ROOT" --task "$TASK_PATH" "${CONFIG_FLAG[@]}" --validate
