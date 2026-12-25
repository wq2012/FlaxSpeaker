#!/usr/bin/env bash
# End-to-end Diarization recipe: RTTM turn cropping -> SV training -> ONNX export -> RTTM diarization.
set -euo pipefail

MANIFEST_CSV="${MANIFEST_CSV:-}"
CORPUS="${CORPUS:-diar}"
OUT_DIR="${OUT_DIR:-./outputs/diarization_sv}"
MODEL_ID="${MODEL_ID:-wq2012/univ_full_eres2conformer_xl_diar_adapt}"

if [ -z "$MANIFEST_CSV" ]; then
  echo "=== Running self-contained synthetic multi-speaker diarization demo ==="
  python scripts/prepare_diarization_dataset.py \
    --generate_synthetic \
    --output_dir "$OUT_DIR/prepared"
else
  echo "=== Stage 1: Overlap-subtracted speaker cropping (0.10s collar) ==="
  python scripts/prepare_diarization_dataset.py \
    --manifest_csv "$MANIFEST_CSV" \
    --corpus "$CORPUS" \
    --output_dir "$OUT_DIR/prepared"
fi

echo "=== Stage 2: Evaluate pretrained or fine-tuned encoder on derived SV trials ==="
python scripts/evaluate.py \
  --model_dir "$MODEL_ID" \
  --trials_file "$OUT_DIR/prepared/trials_within_session.tsv" \
  --output_json "$OUT_DIR/within_session_eval.json"

echo "=== Stage 3: Example end-to-end speaker diarization -> RTTM ==="
SAMPLE_WAV="$(find "$OUT_DIR/prepared" -name '*.wav' | head -n 1 || true)"
if [ -n "$SAMPLE_WAV" ]; then
  flaxspeaker diarize --model "$MODEL_ID" "$SAMPLE_WAV" --output_rttm "$OUT_DIR/sample.rttm"
fi
