#!/usr/bin/env bash
# Full experiment on the GPU VM. Re-running skips every step whose output exists.
set -euo pipefail
cd "$(dirname "$0")"

BASE=${BASE:-Qwen/Qwen3.5-9B}
EXTRA=${EXTRA:-}   # e.g. EXTRA="--backend hf"
R=results
mkdir -p "$R" adapters
RUN="uv run"

[ -f data/test.jsonl ] || python3 -I prepare.py

# A: base model, zero-shot with the label list in the prompt
[ -f $R/A_zeroshot.summary.json ] || $RUN python eval.py --base "$BASE" --test data/test.jsonl --out $R/A_zeroshot.jsonl $EXTRA

# B: LoRA on 1,001 gold-labelled rows
[ -f adapters/B/train_log.json ] || $RUN python train.py --base "$BASE" --train data/ft_train.jsonl --val data/ft_val.jsonl --out adapters/B $EXTRA
[ -f $R/B_ft1k.summary.json ] || $RUN python eval.py --base "$BASE" --adapter adapters/B --test data/test.jsonl --out $R/B_ft1k.jsonl $EXTRA

# C: LoRA on those rows plus the capture pool joined with its human gold labels (9,772 rows)
[ -f adapters/C/train_log.json ] || $RUN python train.py --base "$BASE" --train data/ft_train.jsonl data/capture_pool.jsonl --val data/ft_val.jsonl --out adapters/C $EXTRA
[ -f $R/C_ft_pool.summary.json ] || $RUN python eval.py --base "$BASE" --adapter adapters/C --test data/test.jsonl --out $R/C_ft_pool.jsonl $EXTRA

# The same three models with decoding restricted to the 77 labels
[ -f $R/A_zeroshot_c.summary.json ] || $RUN python eval.py --base "$BASE" --test data/test.jsonl --out $R/A_zeroshot_c.jsonl --constrain $EXTRA
[ -f $R/B_ft1k_c.summary.json ] || $RUN python eval.py --base "$BASE" --adapter adapters/B --test data/test.jsonl --out $R/B_ft1k_c.jsonl --constrain $EXTRA
[ -f $R/C_ft_pool_c.summary.json ] || $RUN python eval.py --base "$BASE" --adapter adapters/C --test data/test.jsonl --out $R/C_ft_pool_c.jsonl --constrain $EXTRA

cp adapters/B/train_log.json $R/B_train_log.json
cp adapters/C/train_log.json $R/C_train_log.json
echo "done: $R/*.summary.json"
