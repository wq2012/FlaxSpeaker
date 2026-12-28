"""Command-line interface for FlaxSpeaker.

Supports modern subcommands (`verify`, `embed`, `diarize`, `models`, `export`)
as well as legacy `-m/--mode` (`train`, `eval`, `generate_csv`, `prepare_splits`,
`export_tflite`, `save_hf`) for 100% backwards compatibility.

All pretrained models are hosted on the Hugging Face Hub (`wq2012/<model_id>`):
https://huggingface.co/collections/wq2012/flaxspeaker
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Optional, Sequence

import numpy as np

from flaxspeaker import configs
from flaxspeaker import diarization
from flaxspeaker import evaluation
from flaxspeaker import export
from flaxspeaker import generate_csv
from flaxspeaker import hf_compat
from flaxspeaker import neural_net

_SUBCOMMANDS = frozenset({"verify", "embed", "diarize", "models", "export"})


def _build_legacy_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flaxspeaker",
        description=(
            "FlaxSpeaker: JAX/Flax Speaker Recognition, Verification & Diarization CLI "
            f"(Models: {hf_compat.HF_COLLECTION_URL}).\n"
            "Subcommands: verify | embed | diarize | models | export"
        ),
        add_help=True,
    )
    parser.add_argument(
        "-m",
        "--mode",
        default="train",
        choices=[
            "train",
            "eval",
            "generate_csv",
            "prepare_splits",
            "export_tflite",
            "save_hf",
        ],
        type=str,
        help="Legacy mode selector.",
    )
    parser.add_argument(
        "-c",
        "--config",
        default="myconfig.yml",
        type=str,
        help="Path of the config file in YAML format.",
    )
    parser.add_argument(
        "--path_to_dataset",
        type=str,
        help="Path to the directory containing the audio dataset.",
    )
    parser.add_argument(
        "--dataset_type",
        default="librispeech",
        type=str,
        help="Dataset type (librispeech, cnceleb, voxceleb, folder).",
    )
    parser.add_argument(
        "--audio_format",
        default=".flac",
        type=str,
        help="Extension name of the audio files (used by generate_csv).",
    )
    parser.add_argument(
        "--speaker_label_index",
        default=-2,
        type=int,
        help="Index of speaker label when splitting full audio path.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        help="Path to the output CSV file (used by generate_csv).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Output directory for splits, TFLite export, or HuggingFace model.",
    )
    parser.add_argument(
        "--quantize_int8",
        action="store_true",
        help="Apply 8-bit dynamic range quantization when exporting TFLite.",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return _build_legacy_parser().parse_args(argv)


def _run_verify(argv: Sequence[str]) -> None:
    p = argparse.ArgumentParser(
        prog="flaxspeaker verify",
        description="Verify whether enrollment and test audio share the same speaker.",
    )
    p.add_argument(
        "--model",
        type=str,
        default="wq2012/univ_full_eres2conformer_xl_diar_adapt",
        help="HF Hub model ID or local model directory.",
    )
    p.add_argument(
        "--enroll",
        nargs="+",
        default=None,
        help="One or more enrollment audio files.",
    )
    p.add_argument("--test", type=str, default=None, help="Test audio file.")
    p.add_argument(
        "audio",
        nargs="*",
        help="Optional positional audio files: <enroll1> [<enroll2> ...] <test>.",
    )
    p.add_argument("--threshold", type=float, default=None, help="Optional decision threshold.")
    p.add_argument(
        "--calibrate",
        action="store_true",
        help="Apply bundled cohort AS-Norm / QMF calibration if available.",
    )
    p.add_argument("--onnx", type=str, default="", help="Optional .onnx model path (zero-JAX).")
    p.add_argument("--tflite", type=str, default="", help="Optional .tflite model path.")
    p.add_argument(
        "--multi_window",
        action="store_true",
        help="Use multi-window sliding aggregation for fixed-window TFLite/ONNX models.",
    )
    args = p.parse_args(argv)

    enroll_paths: list[str]
    test_path: str
    if args.enroll and args.test:
        enroll_paths = list(args.enroll)
        test_path = str(args.test)
    elif len(args.audio) >= 2 and not args.enroll and not args.test:
        enroll_paths = list(args.audio[:-1])
        test_path = str(args.audio[-1])
    else:
        p.error(
            "Provide either positional audio files (<enroll> [<enroll2> ...] <test>) "
            "or both --enroll and --test."
        )

    if args.onnx:
        runner = export.ONNXSpeakerRunner(args.onnx, multi_window=True)
        enroll_in: Any = enroll_paths[0] if len(enroll_paths) == 1 else enroll_paths
        score = runner.verify(enroll_in, test_path)
        thr = 0.5 if args.threshold is None else float(args.threshold)
        out = {
            "backend": "onnxruntime",
            "onnx": args.onnx,
            "score": round(score, 4),
            "threshold": round(thr, 4),
            "same_speaker": bool(score >= thr),
        }
        print(json.dumps(out, indent=2))
        return

    model = hf_compat.load_pretrained(args.model)
    if args.tflite:
        tfl = export.TFLiteSpeakerRunner(args.tflite, multi_window=args.multi_window)
        fe = model.resolve_frontend()
        e_embs = [tfl(fe.extract_from_file(path)) for path in enroll_paths]
        t_emb = tfl(fe.extract_from_file(test_path))
        score = model.score_embeddings(
            e_embs[0] if len(e_embs) == 1 else e_embs, t_emb
        )
        thr = (
            float(args.threshold)
            if args.threshold is not None
            else (model.eer_threshold(num_enroll=len(enroll_paths)) or 0.5)
        )
        out = {
            "backend": "tflite",
            "tflite": args.tflite,
            "multi_window": bool(args.multi_window),
            "score": round(score, 4),
            "threshold": round(thr, 4),
            "same_speaker": bool(score >= thr),
        }
        print(json.dumps(out, indent=2))
        return

    enroll_arg: Any = enroll_paths[0] if len(enroll_paths) == 1 else enroll_paths
    res = model.verify_decision(
        enroll_arg,
        test_path,
        threshold=args.threshold,
        calibrate=args.calibrate,
    )
    res["model"] = args.model
    res["backend"] = "jax_flax"
    print(json.dumps(res, indent=2))


def _run_embed(argv: Sequence[str]) -> None:
    p = argparse.ArgumentParser(
        prog="flaxspeaker embed",
        description="Extract L2-normalized speaker embeddings for one or more audio files.",
    )
    p.add_argument(
        "--model",
        type=str,
        default="wq2012/univ_full_eres2conformer_xl_diar_adapt",
        help="HF Hub model ID or local model directory.",
    )
    p.add_argument("audio", nargs="+", help="Audio file path(s).")
    p.add_argument("--batch_size", type=int, default=32, help="Batch size.")
    p.add_argument("--onnx", type=str, default="", help="Optional .onnx model path.")
    p.add_argument("--output", type=str, default="", help="Optional .npy file to save embeddings.")
    args = p.parse_args(argv)

    if args.onnx:
        runner = export.ONNXSpeakerRunner(args.onnx)
        embs = runner.extract_embeddings_batch(args.audio)
    else:
        model = hf_compat.load_pretrained(args.model)
        embs = np.asarray(
            model.extract_embeddings_batch(args.audio, batch_size=args.batch_size),
            dtype=np.float32,
        )
    if args.output:
        parent = os.path.dirname(os.path.abspath(args.output))
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.save(args.output, embs)
    summary = {
        "num_files": len(args.audio),
        "shape": list(embs.shape),
        "output_npy": os.path.abspath(args.output) if args.output else None,
        "norms": [round(float(np.linalg.norm(e)), 6) for e in embs[:10]],
    }
    print(json.dumps(summary, indent=2))


def _run_diarize(argv: Sequence[str]) -> None:
    p = argparse.ArgumentParser(
        prog="flaxspeaker diarize",
        description="Run end-to-end speaker diarization and output NIST RTTM segments.",
    )
    p.add_argument(
        "--model",
        type=str,
        default="wq2012/univ_full_eres2conformer_xl_diar_adapt",
        help="HF Hub model ID or local model directory.",
    )
    p.add_argument("audio", type=str, help="Input multi-speaker audio file.")
    p.add_argument(
        "--output_rttm",
        "--rttm",
        dest="output_rttm",
        type=str,
        default="",
        help="Optional output RTTM path.",
    )
    p.add_argument("--num_speakers", type=int, default=None, help="Optional fixed speaker count.")
    p.add_argument("--min_speakers", type=int, default=1, help="Minimum speakers.")
    p.add_argument("--max_speakers", type=int, default=10, help="Maximum speakers.")
    p.add_argument("--window_sec", type=float, default=1.50, help="Sliding window duration (s).")
    p.add_argument("--step_sec", type=float, default=0.75, help="Sliding window step (s).")
    p.add_argument(
        "--clustering",
        type=str,
        default="spectral",
        choices=["spectral", "agglomerative"],
        help="Clustering backend.",
    )
    p.add_argument("--onnx", type=str, default="", help="Optional .onnx model path.")
    args = p.parse_args(argv)

    cfg = diarization.DiarizationConfig(
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        clustering_method=args.clustering,
    )
    runner: Any = (
        export.ONNXSpeakerRunner(args.onnx)
        if args.onnx
        else hf_compat.load_pretrained(args.model)
    )
    segs = diarization.diarize_audio(
        args.audio, runner, config=cfg, output_rttm=args.output_rttm or None
    )
    print(diarization.format_rttm(segs), end="")


def _run_models(argv: Sequence[str]) -> None:
    p = argparse.ArgumentParser(
        prog="flaxspeaker models",
        description="List pretrained FlaxSpeaker models on Hugging Face Hub.",
    )
    p.add_argument(
        "--core",
        action="store_true",
        help="List only the 6 core production flagships in the main HF collection.",
    )
    p.add_argument(
        "--flagships",
        action="store_true",
        help="List all 17 Tier-2 full-data flagships.",
    )
    args = p.parse_args(argv)
    if args.core:
        ids: Sequence[str] = hf_compat.CORE_PRODUCTION_FLAGSHIP_IDS
    elif args.flagships:
        ids = hf_compat.FULL_DATA_FLAGSHIP_IDS
    else:
        core_set = set(hf_compat.CORE_PRODUCTION_FLAGSHIP_IDS)
        ids = (
            hf_compat.CORE_PRODUCTION_FLAGSHIP_IDS
            + tuple(m for m in hf_compat.FULL_DATA_FLAGSHIP_IDS if m not in core_set)
            + hf_compat.CONTROLLED_ABLATION_MODEL_IDS
        )
    for mid in ids:
        print(f"{hf_compat.HF_DEFAULT_NAMESPACE}/{mid}")


def _run_export(argv: Sequence[str]) -> None:
    p = argparse.ArgumentParser(
        prog="flaxspeaker export",
        description="Export a pretrained FlaxSpeaker model to ONNX and/or TFLite.",
    )
    p.add_argument("--model", type=str, required=True, help="HF model ID or local dir.")
    p.add_argument("--output_dir", type=str, required=True, help="Output directory.")
    p.add_argument("--onnx", action="store_true", help="Export dynamic-length ONNX.")
    p.add_argument("--tflite", action="store_true", help="Export TFLite FlatBuffer.")
    p.add_argument(
        "--quantize_int8",
        "--int8",
        dest="quantize_int8",
        action="store_true",
        help="Also emit INT8 quantized model.",
    )
    p.add_argument("--seq_len", type=int, default=None, help="Optional fixed-window seq_len.")
    args = p.parse_args(argv)

    if not args.onnx and not args.tflite:
        args.onnx = True
    model = hf_compat.load_pretrained(args.model)
    os.makedirs(args.output_dir, exist_ok=True)
    results: dict[str, Any] = {}
    if args.onnx:
        results["onnx_fp32"] = export.export_to_onnx(
            model.state,
            model.exp_config,
            os.path.join(args.output_dir, "speaker_encoder.onnx"),
            seq_len=args.seq_len,
            quantize_int8=False,
        )
        if args.quantize_int8:
            results["onnx_int8"] = export.export_to_onnx(
                model.state,
                model.exp_config,
                os.path.join(args.output_dir, "speaker_encoder_int8.onnx"),
                seq_len=args.seq_len,
                quantize_int8=True,
            )
    if args.tflite:
        results["tflite_fp32"] = export.export_to_tflite(
            model.state,
            model.exp_config,
            os.path.join(args.output_dir, "speaker_encoder.tflite"),
            seq_len=args.seq_len,
            quantize_int8=False,
        )
        if args.quantize_int8:
            results["tflite_int8"] = export.export_to_tflite(
                model.state,
                model.exp_config,
                os.path.join(args.output_dir, "speaker_encoder_int8.tflite"),
                seq_len=args.seq_len,
                quantize_int8=True,
            )
    print(json.dumps(results, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in _SUBCOMMANDS:
        sub, rest = raw_argv[0], raw_argv[1:]
        if sub == "verify":
            _run_verify(rest)
        elif sub == "embed":
            _run_embed(rest)
        elif sub == "diarize":
            _run_diarize(rest)
        elif sub == "models":
            _run_models(rest)
        elif sub == "export":
            _run_export(rest)
        return

    args = parse_args(raw_argv)

    if args.mode == "generate_csv":
        generate_csv.generate_csv(
            args.path_to_dataset,
            args.audio_format,
            args.speaker_label_index,
            args.output_csv,
        )
        return

    if args.mode == "prepare_splits":
        paths = generate_csv.prepare_dataset_splits(
            dataset_type=args.dataset_type,
            data_dir=args.path_to_dataset,
            output_dir=args.output_dir,
        )
        print("Prepared dataset splits:", paths)
        return

    exp_cfg = configs.ExperimentConfig.from_yaml(args.config)

    if args.mode == "train":
        neural_net.run_training(exp_cfg)
    elif args.mode == "eval":
        evaluation.run_eval(exp_cfg)
    elif args.mode == "export_tflite":
        _, state = neural_net.get_speaker_encoder(
            exp_cfg, load_from=exp_cfg.model.saved_model_path
        )
        out_path = os.path.join(args.output_dir, "speaker_encoder.tflite")
        info = export.export_to_tflite(
            state, exp_cfg, out_path, quantize_int8=args.quantize_int8
        )
        print("Exported TFLite model:", info)
    elif args.mode == "save_hf":
        _, state = neural_net.get_speaker_encoder(
            exp_cfg, load_from=exp_cfg.model.saved_model_path
        )
        hf_cfg = hf_compat.FlaxSpeakerConfig.from_experiment_config(exp_cfg)
        hf_model = hf_compat.FlaxSpeakerModel(
            config=hf_cfg, params=state.params, batch_stats=state.batch_stats
        )
        hf_model.save_pretrained(args.output_dir)
        print("Saved HuggingFace model to:", args.output_dir)
    else:
        raise ValueError("Unsupported mode.")


if __name__ == "__main__":
    main()
