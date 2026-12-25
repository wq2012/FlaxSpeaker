#!/usr/bin/env bash
# Universal 7-corpus (VoxCeleb + CN-Celeb + LibriSpeech + Fisher + AMI + ICSI + CallHome) recipe.
set -euo pipefail

SHARD_DIR="${SHARD_DIR:-./data/speaker_datasets/sharded_caches/universal_7corpus}"
OUT_DIR="${OUT_DIR:-./outputs/univ_full_eres2conformer_base_diar}"
CONFIG="${CONFIG:-configs/univ_full_eres2conformer_base_diar.yml}"

echo "=== Training 7-corpus FlaxSpeaker flagship via multi-device jax.pmap ==="
python scripts/train.py \
  --config "$CONFIG" \
  --sharded_cache_dir "$SHARD_DIR" \
  --output_dir "$OUT_DIR" \
  --lmft_steps 10000 \
  --lmft_seq_len 560 \
  --swa_last_k 5 \
  --recalibrate_bn_batches 160 \
  --use_pmap

echo "=== Exporting dynamic-length ONNX + FP32/INT8 TFLite ==="
flaxspeaker export \
  --model "$OUT_DIR" \
  --output_dir "$OUT_DIR/exports" \
  --onnx --tflite --quantize_int8
