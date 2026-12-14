# Scaler 1 training data

[`WeightLabs/Scaler-1-Training-Episodes`](https://huggingface.co/datasets/WeightLabs/Scaler-1-Training-Episodes) holds the full training set (`train.jsonl`, 353 conversations, SHA-256 `9b0d8f19fd24953bb43e283a758964159195faa36580522e756afcf21e79ca1a`):

- 197 verified five-turn episodes from Inkling-2-Mini (seeds 0-25) on blind trojan sanitization (75), compile and prove (59), closed-form editing (23), stitch and compress (21) and transformer LoRA editing (19).
- 156 verified GPT-5.4 episodes of three turns (seeds 0-42) on dynamics control (90) and gauge forensics (66), each with WSS >= 0.95 and no execution errors.

Development seeds 5000-5003 and held-out seeds 6000-6011 are not used.

```bash
python competition/wsp/data/build_scaler1_dataset.py --anchors INKLING_EPISODES.jsonl --teacher GPT54_EPISODES.jsonl --out train.jsonl
```
