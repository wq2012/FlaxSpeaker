#!/usr/bin/env bash
# End-to-end VoxCeleb recipe: download -> shard -> multi-GPU/TPU train -> eval -> ONNX/TFLite export.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-./data/speaker_datasets}"
OUT_DIR="${OUT_DIR:-./outputs/voxceleb_eres2conformer_base}"
CONFIG="${CONFIG:-configs/univ_full_eres2conformer_base_diar.yml}"
STAGE="${STAGE:-1}"
STOP_STAGE="${STOP_STAGE:-5}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --stop_stage) STOP_STAGE="$2"; shift 2 ;;
    --data_root) DATA_ROOT="$2"; shift 2 ;;
    --output_dir) OUT_DIR="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [ "$STAGE" -le 1 ] && [ "$STOP_STAGE" -ge 1 ]; then
  echo "=== Stage 1: Download VoxCeleb2-dev, MUSAN, RIRS_NOISES ==="
  python scripts/download_full_corpora.py --data_root "$DATA_ROOT"
fi

if [ "$STAGE" -le 2 ] && [ "$STOP_STAGE" -ge 2 ]; then
  echo "=== Stage 2: Build float16 MUSAN+RIR+Speed Shards ==="
  python scripts/prepare_full_corpora_shards.py --data_root "$DATA_ROOT"
fi

if [ "$STAGE" -le 3 ] && [ "$STOP_STAGE" -ge 3 ]; then
  echo "=== Stage 3: Multi-Device Stage-1 + Clean-K3 LMFT + SWA Training ==="
  python scripts/train.py \
    --config "$CONFIG" \
    --sharded_cache_dir "$DATA_ROOT/sharded_caches/universal_full_v050" \
    --output_dir "$OUT_DIR" \
    --lmft_steps 10000 --swa_last_k 5 --recalibrate_bn_batches 160 --use_pmap
fi

if [ "$STAGE" -le 4 ] && [ "$STOP_STAGE" -ge 4 ]; then
  echo "=== Stage 4: Official VoxCeleb1-O / E / H Evaluation ==="
  python scripts/evaluate.py \
    --model_dir "$OUT_DIR" \
    --trials_file "$DATA_ROOT/voxceleb1/veri_test2.txt" \
    --output_json "$OUT_DIR/vox1_o_eval.json"
fi

if [ "$STAGE" -le 5 ] && [ "$STOP_STAGE" -ge 5 ]; then
  echo "=== Stage 5: Export Dynamic ONNX + INT8 TFLite ==="
  flaxspeaker export --model "$OUT_DIR" --output_dir "$OUT_DIR/exports" --onnx --tflite --quantize_int8
fi
