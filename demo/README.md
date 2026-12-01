# ft-rescue demo: a small model you own vs. an API model

A small open model (Qwen3.5-9B, Apache-2.0), LoRA-tuned on labelled data the customer already owns, is compared with the same model prompted zero-shot on a narrow classification job: banking77, 77 intents.

Three runs on the same 3,080-row test set:

| Run | Model | Training data |
|-----|-------|---------------|
| A | base, zero-shot, label list in the prompt | none |
| B | base + LoRA | 1,001 gold-labelled rows (`ft_train.jsonl`) |
| C | base + LoRA | those 1,001 + 8,771 capture-pool rows = 9,772 |

Every training label is a human gold label from banking77. No API-model output is used for training. The API-model baseline is measured separately by the CLI in `../src`.

Metrics per run: accuracy, macro-F1, invalid-label rate, expected calibration error (10 bins) of confidence against correctness, examples per second, wall time, GPU. Confidence is the product of the generated label tokens' probabilities. Training saves `train_log.json` (loss curve, wall time, GPU, peak memory). Training loss covers the assistant label only. Thinking mode is off in the chat template.

## Run

Target: one A100 40GB, Ubuntu 22.04, NVIDIA driver 580. The pinned torch wheel brings its own CUDA 13 runtime, so the VM's CUDA toolkit is not used.

```
cd demo
mkdir -p raw && for f in train test; do curl -sL -o raw/$f.jsonl https://huggingface.co/datasets/mteb/banking77/resolve/main/$f.jsonl; done
python3 -I prepare.py        # writes data/ from raw/
uv sync --python 3.12        # unsloth does not support Python 3.15
./run_all.sh                 # idempotent; delete a result to redo that step
```

Results land in `results/` (`*.summary.json`, per-example `*.jsonl`, train logs); adapters in `adapters/`. Both are gitignored.

Environment variables: `BASE` (default `Qwen/Qwen3.5-9B`; use `Qwen/Qwen3.5-4B` as the fallback), `EXTRA="--backend hf"` to use plain Transformers + PEFT instead of Unsloth.

`--constrain` on `eval.py` restricts decoding to the 77 labels; `run_all.sh` ends with constrained runs of all three models. `rescore.py results/*.jsonl` recomputes metrics from stored outputs without a GPU.

Unit tests for the pure-Python helpers: `python3 -m unittest demo/test_metrics.py`.

## Licences

- Dataset: PolyAI banking77, CC-BY-4.0. Attribute it when you publish numbers.
- Base model: Qwen3.5-9B, Apache-2.0. Unsloth core is Apache-2.0 (not Unsloth Studio, which is AGPL).
