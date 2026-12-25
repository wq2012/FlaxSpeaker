#!/usr/bin/env python3
"""Evaluate end-to-end Speaker Diarization Error Rate (DER) on RTTM/manifest corpora.

Supports both FlaxSpeaker JAX/Flax models (`wq2012/<model_id>` or local dir) and
zero-JAX `.onnx` models (`--onnx_path`), reporting both oracle-VAD (isolating
speaker embedding + clustering quality, standard in WeSpeaker / pyannote papers)
and end-to-end auto-VAD NIST DER with collar and overlap options.

Usage:
    python scripts/eval_diarization_der.py \
        --manifest_csv /path/to/sessions.csv \
        --model_dir wq2012/univ_full_eres2conformer_xl_diar_adapt \
        --oracle_vad --collar_sec 0.25 --output_json /tmp/der_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from flaxspeaker import diarization  # noqa: E402
from flaxspeaker import diarization_prep  # noqa: E402
from flaxspeaker import export  # noqa: E402
from flaxspeaker import hf_compat  # noqa: E402


def _oracle_speech_regions(
    turns: list[diarization_prep.SpeakerTurn], max_gap: float = 0.20
) -> list[tuple[float, float]]:
    ivs = [(float(t.start_sec), float(t.end_sec)) for t in turns if t.end_sec > t.start_sec]
    if not ivs:
        return []
    ivs.sort()
    merged: list[tuple[float, float]] = [ivs[0]]
    for s, e in ivs[1:]:
        ps, pe = merged[-1]
        if s <= pe + max_gap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate end-to-end Speaker Diarization Error Rate (DER)."
    )
    parser.add_argument("--manifest_csv", type=str, required=True, help="CSV: session_id,audio_path,annotation_path")
    parser.add_argument("--model_dir", type=str, default="", help="HF model ID or local model directory.")
    parser.add_argument("--onnx_path", type=str, default="", help="Optional .onnx model path (zero-JAX).")
    parser.add_argument(
        "--oracle_vad",
        action="store_true",
        help="Use reference speech regions (isolates embedding+clustering).",
    )
    parser.add_argument("--oracle_num_speakers", action="store_true", help="Pass reference speaker count per session.")
    parser.add_argument("--window_sec", type=float, default=1.50, help="Sliding window duration (s).")
    parser.add_argument("--step_sec", type=float, default=0.75, help="Sliding window step (s).")
    parser.add_argument("--collar_sec", type=float, default=0.25, help="NIST DER boundary collar (s).")
    parser.add_argument("--ignore_overlap", action="store_true", help="Exclude multi-speaker overlap frames from DER.")
    parser.add_argument("--clustering", type=str, default="spectral", choices=["spectral", "agglomerative"])
    parser.add_argument("--output_json", type=str, default="", help="Optional output JSON path.")
    args = parser.parse_args()

    if not args.model_dir and not args.onnx_path:
        parser.error("Provide --model_dir or --onnx_path.")

    runner: Any = (
        export.ONNXSpeakerRunner(args.onnx_path)
        if args.onnx_path
        else hf_compat.load_pretrained(args.model_dir)
    )

    sessions: list[tuple[str, str, str]] = []
    with open(args.manifest_csv, "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].strip().lower() == "session_id":
                continue
            sessions.append((row[0].strip(), row[1].strip(), row[2].strip()))

    per_session: list[dict[str, Any]] = []
    total_ref_sec = 0.0
    weighted_miss = 0.0
    weighted_fa = 0.0
    weighted_conf = 0.0
    t0 = time.time()

    for sess_id, audio_p, ann_p in sessions:
        ref_turns = diarization_prep.parse_diarization_annotations(
            ann_p, default_session_id=sess_id
        )
        ref_segs = [(t.start_sec, t.end_sec, t.speaker) for t in ref_turns]
        n_ref_spks = len({t.speaker for t in ref_turns})
        cfg = diarization.DiarizationConfig(
            window_sec=args.window_sec,
            step_sec=args.step_sec,
            num_speakers=n_ref_spks if args.oracle_num_speakers else None,
            clustering_method=args.clustering,
        )
        regions = _oracle_speech_regions(ref_turns) if args.oracle_vad else None
        hyp_segs = diarization.diarize_audio(
            audio_p,
            runner,
            config=cfg,
            speech_regions=regions,
            session_id=sess_id,
        )
        m = diarization.compute_diarization_error_rate(
            ref_segs,
            hyp_segs,
            collar_sec=args.collar_sec,
            ignore_overlap=args.ignore_overlap,
        )
        r_sec = float(m["ref_speech_sec"])
        total_ref_sec += r_sec
        weighted_miss += r_sec * m["missed_speech"]
        weighted_fa += r_sec * m["false_alarm"]
        weighted_conf += r_sec * m["speaker_confusion"]
        per_session.append(
            {
                "session_id": sess_id,
                "num_ref_speakers": n_ref_spks,
                "num_hyp_speakers": len({s.speaker for s in hyp_segs}),
                **m,
            }
        )

    denom = max(total_ref_sec, 1e-8)
    overall_miss = weighted_miss / denom
    overall_fa = weighted_fa / denom
    overall_conf = weighted_conf / denom
    overall_der = overall_miss + overall_fa + overall_conf

    report = {
        "model": args.onnx_path or args.model_dir,
        "backend": "onnxruntime" if args.onnx_path else "jax_flax",
        "num_sessions": len(per_session),
        "oracle_vad": bool(args.oracle_vad),
        "oracle_num_speakers": bool(args.oracle_num_speakers),
        "collar_sec": float(args.collar_sec),
        "ignore_overlap": bool(args.ignore_overlap),
        "overall_der_percent": round(overall_der, 2),
        "overall_missed_speech_percent": round(overall_miss, 2),
        "overall_false_alarm_percent": round(overall_fa, 2),
        "overall_speaker_confusion_percent": round(overall_conf, 2),
        "total_ref_speech_sec": round(total_ref_sec, 2),
        "wall_time_sec": round(time.time() - t0, 2),
        "sessions": per_session,
    }
    if args.output_json:
        parent = os.path.dirname(os.path.abspath(args.output_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "sessions"}, indent=2))


if __name__ == "__main__":
    main()
