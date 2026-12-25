#!/usr/bin/env python3
"""Export a FlaxSpeaker model to HuggingFace SafeTensors, ONNX (FP32 / INT8), and TFLite.

All pretrained models are available in the Hugging Face FlaxSpeaker Collection:
https://huggingface.co/collections/wq2012/flaxspeaker

Usage:
    python scripts/export_model.py --model_dir wq2012/univ_full_eres2conformer_xl_diar_adapt \\
        --output_dir /tmp/exported_model --export_onnx --export_tflite --quantize_int8
"""

import argparse
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from flaxspeaker import export  # noqa: E402
from flaxspeaker import hf_compat  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a FlaxSpeaker model to HuggingFace format and/or TFLite."
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help=(
            "Hugging Face Hub model ID (e.g. wq2012/univ_conformer_small_ge2e) or local path "
            "to a pretrained FlaxSpeaker directory."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Optional output directory (defaults to --model_dir).",
    )
    parser.add_argument(
        "--export_onnx",
        action="store_true",
        help="Export dynamic-length FP32 .onnx graph (and INT8 with --quantize_int8).",
    )
    parser.add_argument(
        "--export_tflite",
        action="store_true",
        help="Export FP32 .tflite flatbuffer.",
    )
    parser.add_argument(
        "--quantize_int8",
        action="store_true",
        help="Also export dynamic-range INT8 quantized .tflite flatbuffer.",
    )
    parser.add_argument(
        "--allow_select_tf_ops",
        action="store_true",
        help="Allow SELECT_TF_OPS fallback if pure TFLITE_BUILTINS conversion fails.",
    )
    args = parser.parse_args()

    model = hf_compat.FlaxSpeakerModel.from_pretrained(args.model_dir)
    if args.output_dir:
        out_dir = args.output_dir
    elif os.path.isdir(args.model_dir):
        out_dir = args.model_dir
    else:
        short_id = os.path.basename(os.path.normpath(args.model_dir))
        local_pm = os.path.join("pretrained_models", short_id)
        out_dir = local_pm if os.path.isdir("pretrained_models") else short_id

    os.makedirs(out_dir, exist_ok=True)
    if (
        args.output_dir
        and os.path.abspath(out_dir) != os.path.abspath(args.model_dir)
    ) or not hf_compat.FlaxSpeakerModel._has_local_weights(out_dir):
        model.save_pretrained(out_dir)

    summary = {"model_dir": out_dir, "tflite_exports": {}, "onnx_exports": {}}
    if args.export_onnx:
        rng = np.random.default_rng(42)
        export_window = export._resolve_export_seq_len(model.exp_config)
        sample_feat = rng.standard_normal(
            (export_window, model.exp_config.frontend.feature_dim)
        ).astype(np.float32)
        flax_emb = np.asarray(model(sample_feat[None, :, :])[0])
        onnx_modes = [False, True] if args.quantize_int8 else [False]
        for q in onnx_modes:
            suffix = "int8" if q else "fp32"
            onnx_path = os.path.join(out_dir, f"model_{suffix}.onnx")
            info = export.export_to_onnx(
                model.state,
                model.exp_config,
                onnx_path,
                quantize_int8=q,
            )
            runner = export.ONNXSpeakerRunner(onnx_path)
            onnx_emb = runner(sample_feat)
            for _ in range(4):
                runner(sample_feat)
            t0 = time.perf_counter()
            for _ in range(25):
                runner(sample_feat)
            latency_ms = (time.perf_counter() - t0) * 1000.0 / 25.0
            cos_sim = float(
                np.dot(onnx_emb, flax_emb)
                / (np.linalg.norm(onnx_emb) * np.linalg.norm(flax_emb) + 1e-6)
            )
            info["latency_ms"] = round(latency_ms, 3)
            info["cosine_fidelity_vs_flax"] = round(cos_sim, 6)
            summary["onnx_exports"][suffix] = info

    if args.export_tflite or (args.quantize_int8 and not args.export_onnx):
        quant_modes = [False, True] if (args.export_tflite and args.quantize_int8) else [args.quantize_int8]
        rng = np.random.default_rng(42)
        # Fidelity is checked on the *export* window (export.sequence_length, 0 =
        # model.seq_len), i.e. the exact input the .tflite file was traced with.
        export_window = export._resolve_export_seq_len(model.exp_config)
        sample_feat = rng.standard_normal(
            (export_window, model.exp_config.frontend.feature_dim)
        ).astype(np.float32)
        flax_emb = np.asarray(model(sample_feat[None, :, :])[0])

        for q in quant_modes:
            suffix = "int8" if q else "fp32"
            tfl_path = os.path.join(out_dir, f"model_{suffix}.tflite")
            info = export.export_to_tflite(
                model.state,
                model.exp_config,
                tfl_path,
                quantize_int8=q,
                allow_select_tf_ops=args.allow_select_tf_ops,
            )
            runner = export.TFLiteSpeakerRunner(tfl_path)
            tfl_emb = runner(sample_feat)  # first call (interpreter warm-up)
            for _ in range(4):
                runner(sample_feat)
            t0 = time.perf_counter()
            for _ in range(50):
                runner(sample_feat)
            latency_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
            cos_sim = float(
                np.dot(tfl_emb, flax_emb)
                / (np.linalg.norm(tfl_emb) * np.linalg.norm(flax_emb) + 1e-6)
            )
            info["latency_ms"] = round(latency_ms, 3)
            info["latency_ms_source"] = "mean of 50 calls after 5 warm-up calls"
            info["export_window_frames"] = int(export_window)
            info["cosine_fidelity_vs_flax"] = round(cos_sim, 6)
            summary["tflite_exports"][suffix] = info

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
