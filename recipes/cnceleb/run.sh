#!/usr/bin/env bash
# End-to-end CN-Celeb1/2 recipe: multi-genre Chinese speaker verification with Hybrid-PFAS.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-./data/speaker_datasets}"
OUT_DIR="${OUT_DIR:-./outputs/cnceleb_eres2conformer}"
CONFIG="${CONFIG:-configs/cn_conformer_small_pfas.yml}"

python scripts/train.py \
  --config "$CONFIG" \
  --train_csv "$DATA_ROOT/splits/cnceleb2/train.csv" \
  --eval_csv "$DATA_ROOT/splits/cnceleb2/eval.csv" \
  --trials_file "$DATA_ROOT/splits/cnceleb2/trials_1utt.tsv" \
  --output_dir "$OUT_DIR"

python scripts/evaluate.py \
  --model_dir "$OUT_DIR" \
  --trials_file "$DATA_ROOT/splits/cnceleb2/trials_1utt.tsv" \
  --output_json "$OUT_DIR/cnceleb_eval.json"
