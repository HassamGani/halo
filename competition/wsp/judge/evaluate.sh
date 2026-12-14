#!/usr/bin/env bash
set -euo pipefail
judge_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python}" "$judge_dir/evaluate.py" "$@"
