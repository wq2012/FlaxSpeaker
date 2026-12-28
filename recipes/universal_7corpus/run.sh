#!/usr/bin/env bash
# Universal 7-corpus (VoxCeleb + CN-Celeb + LibriSpeech + Fisher + AMI + ICSI + CallHome) recipe.
set -euo pipefail

SHARD_DIR="${SHARD_DIR:-./data/speaker_datasets/sharded_caches/universal_7corpus}"
OUT_DIR="${OUT_DIR:-./outputs/univ_full_eres2conformer_base_diar}"
CONFIG="${CONFIG:-configs/univ_full_eres2conformer_base_diar.yml}"
STAGE="${STAGE:-1}"
STOP_STAGE="${STOP_STAGE:-2}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --stop_stage) STOP_STAGE="$2"; shift 2 ;;
    --shard_dir) SHARD_DIR="$2"; shift 2 ;;
    --output_dir) OUT_DIR="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [ "$STAGE" -le 1 ] && [ "$STOP_STAGE" -ge 1 ]; then
  echo "=== Stage 1: Training 7-corpus FlaxSpeaker flagship via multi-device jax.pmap ==="
  python scripts/train.py \
    --config "$CONFIG" \
    --sharded_cache_dir "$SHARD_DIR" \
    --output_dir "$OUT_DIR" \
    --lmft_steps 10000 \
    --lmft_seq_len 560 \
    --swa_last_k 5 \
    --recalibrate_bn_batches 160 \
    --use_pmap
fi

if [ "$STAGE" -le 2 ] && [ "$STOP_STAGE" -ge 2 ]; then
  echo "=== Stage 2: Exporting dynamic-length ONNX + FP32/INT8 TFLite ==="
  flaxspeaker export \
    --model "$OUT_DIR" \
    --output_dir "$OUT_DIR/exports" \
    --onnx --tflite --quantize_int8
fi
