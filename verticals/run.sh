#!/usr/bin/env bash
# Per vertical: C = LoRA on the train split, then A = base model prompted with the schema and code lists.
# Usage: verticals/run.sh ntsb msha osha. Re-running skips every step whose output exists.
set -euo pipefail
cd "$(dirname "$0")/../demo"   # the GPU environment and the shared train/eval scripts live in demo/

BASE=${BASE:-Qwen/Qwen3.5-9B}
EXTRA=${EXTRA:-}
RUN="uv run"
setting() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["run"][sys.argv[2]])' "$1" "$2"; }

for v in "$@"; do
  V=../verticals/$v
  S=$V/data/schema.json
  R=$V/results
  # write_split writes schema.json last, so it marks a complete build.
  # msha masks names with spaCy, which this shell does not install: see verticals/README.md, step 1.
  [ -f $S ] || { [ $v != msha ] || { echo "run the msha prepare command from verticals/README.md first" >&2; exit 1; }
                 python3 -I $V/prepare.py; }
  SEQ=$(setting $S max_seq)
  NEW=$(setting $S max_new_tokens)
  mkdir -p $R

  [ -f $V/adapter/train_log.json ] || $RUN python train.py --base "$BASE" --train $V/data/train.jsonl \
    --val $V/data/val.jsonl --out $V/adapter --max-seq $SEQ --epochs $(setting $S epochs) \
    --batch-size $(setting $S batch_size) --grad-accum $(setting $S grad_accum) $EXTRA
  [ -f $R/C_lora.summary.json ] || $RUN python eval.py --base "$BASE" --adapter $V/adapter --schema $S \
    --test $V/data/test.jsonl --out $R/C_lora.jsonl --max-seq $SEQ --max-new-tokens $NEW \
    --max-batch-tokens 16000 $EXTRA
  cp $V/adapter/train_log.json $R/C_train_log.json
  # Last, so a failure here cannot stop training. The prompt carries every allowed code, so it needs a far
  # longer context than training.
  [ -f $R/A_base.summary.json ] || $RUN python eval.py --base "$BASE" --schema $S --test $V/data/test.jsonl \
    --out $R/A_base.jsonl --max-seq 16384 --max-new-tokens $(setting $S zero_shot_max_new_tokens) \
    --limit $(setting $S zero_shot_limit) --max-batch-tokens 12000 $EXTRA
done
echo "done: verticals/*/results/*.summary.json"
