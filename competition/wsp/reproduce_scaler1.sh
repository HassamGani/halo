#!/usr/bin/env bash
set -euo pipefail

recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$recipe_dir/../.." && pwd)"
cd -- "$repo_root"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python - <<'PY'
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

dataset = Path(hf_hub_download(
    "WeightLabs/Scaler-1-Training-Episodes", "train.jsonl",
    repo_type="dataset", token=False,
))
data = dataset.read_bytes()
expected = "9b0d8f19fd24953bb43e283a758964159195faa36580522e756afcf21e79ca1a"
if hashlib.sha256(data).hexdigest() != expected:
    raise ValueError("Training dataset does not match the Scaler 1 snapshot")
row = json.loads(next(line for line in data.split(b"\n") if line.strip()))
tokenizer = AutoTokenizer.from_pretrained(
    "thinkingmachines/Inkling-2-Mini", revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    token=False, trust_remote_code=True,
)
rendered = tokenizer.apply_chat_template(
    row["messages"], tokenize=False, reasoning_effort=row["reasoning_effort"],
)
if "Thinking effort level: 0" not in rendered or "<|message_model|><|content_text|>" not in rendered:
    raise ValueError("Training template does not match the original Scaler 1 preflight")
print("Verified the Scaler 1 training snapshot and template")
PY

if [[ "${1-}" == "--preflight-only" ]]; then
  exit 0
fi

output_dir="$(mktemp -d /tmp/halo-scaler-1.XXXXXX)"
printf 'Scaler 1 checkpoints will be written to %s\n' "$output_dir"
exec python scripts/training/sft.py "$recipe_dir/scaler1_sft.yaml" \
  --output_dir="$output_dir" --report_to=none
