# Scaler 1 training recipe

In the public Halo image on one GPU with 96 GB, from the root of this checkout:

```bash
bash competition/wsp/reproduce_scaler1.sh
```

The script downloads `thinkingmachines/Inkling-2-Mini` (revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) and [`WeightLabs/Scaler-1-Training-Episodes`](https://huggingface.co/datasets/WeightLabs/Scaler-1-Training-Episodes), checks the dataset's SHA-256 (`9b0d8f19fd24953bb43e283a758964159195faa36580522e756afcf21e79ca1a`) and chat template, then trains with [`scaler1_sft.yaml`](scaler1_sft.yaml): an attention-only LoRA (rank 32, alpha 64, dropout 0.05) for 2.5 epochs on packed 8,192-token sequences. `--preflight-only` runs the checks without training.

Score the base model and the published adapter on the 252 held-out tasks with sampling seeds 42, 43 and 44:

```bash
bash competition/wsp/judge/evaluate.sh --out-dir halo-judge-t5
```

The training set has 353 episodes from seeds 0-42: 197 from Inkling-2-Mini and 156 from GPT-5.4 on dynamics control and gauge forensics. [`data/build_scaler1_dataset.py`](data/build_scaler1_dataset.py) builds it from the raw episode files.
