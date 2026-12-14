# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @HassamGani
- Team: @HassamGani, @naowalrahman
- Branch of the public fork that holds the final code: scaler-1

## What changed and why

Scaler 1 is an attention-only LoRA (rank 32, alpha 64) for Inkling-2-Mini, trained with Halo's SFT trainer to solve WeightSpaceGym tasks: the model inspects weight files, writes Python in a sandbox and submits an edited network. The base model often knows the method but does not reach a valid submission within five turns. Training on 197 of its own verified episodes teaches it to finish, and 156 verified GPT-5.4 episodes cover dynamics control and gauge forensics, where the base model produced almost no successful episodes of its own. The recipe is `competition/wsp/scaler1_sft.yaml`, the data builder `competition/wsp/data/build_scaler1_dataset.py`, and the data is `WeightLabs/Scaler-1-Training-Episodes`.

## Result

Mean Weight-Space Score on 252 held-out WeightSpaceGym tasks (seeds 6000-6011, 7 families, 3 difficulties) rises from 0.4427 to 0.6023 at 5 turns, temperature 0.2, 8192 context, `reasoning_effort=none`, sampling seed 42, 1 repeat, with Halo's `inkling2_relative_flex` attention on all 24 layers.

- Solve rate (WSS >= 0.85): 0.4444 to 0.5992
- Solve rate within 3 turns: 0.0079 to 0.1151
- Scaler 0, our earlier on-policy adapter, mean WSS: 0.4427 to 0.5711
- blind_trojan_sanitize: 0.6615 to 0.8831
- closed_form_edit: 0.5767 to 0.6606
- compile_and_prove: 0.7222 to 0.8805
- dynamics_control: 0.2778 to 0.1944
- gauge_forensics: 0.1389 to 0.3889
- stitch_and_compress: 0.4444 to 0.5977
- transformer_lora_edit: 0.2778 to 0.6111

## How to reproduce

```bash
bash competition/wsp/reproduce_scaler1.sh
```

One RTX 6000 PRO. The script checks the dataset hash and chat template before training. Score base and adapter with `bash competition/wsp/judge/evaluate.sh --out-dir halo-judge-t5`.

## What it builds on

- [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- [whitecircle/halo](https://github.com/whitecircle/halo)

## Limits

The internal comparison uses one sampling seed (42); the eval command runs seeds 42, 43 and 44.

## Acknowledgment

- Rules read and accepted by: @HassamGani, 2026-12-13
- Rules read and accepted by: @naowalrahman, 2026-12-13
