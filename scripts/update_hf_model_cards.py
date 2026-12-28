#!/usr/bin/env python3
"""Regenerate and (optionally) push model cards, metadata, and weights for all 61 HF repos.

For every `pretrained_models/<model_id>/`:
  1. regenerates `README.md` from `config.json` + `eval_results.json` via
     `flaxspeaker.model_card.build_model_card` (local weights are untouched);
  2. with `--push`, uploads `README.md`, `config.json`, `eval_results.json` (plus
     `model.safetensors`, `flax_model.msgpack`, `model_fp32.tflite`, `model_int8.tflite`
     when `--include_weights` is passed) to `wq2012/<model_id>` and deletes any stale
     `preprocessor_config.json` from the Hub. Pass `--public` to create / ensure
     repositories are public (`private=False`) and attach them to the
     `wq2012/flaxspeaker` collection.

Usage:
    python scripts/update_hf_model_cards.py                           # regenerate locally only
    python scripts/update_hf_model_cards.py --push --public           # push public cards + metadata
    python scripts/update_hf_model_cards.py --push --include_weights --public
"""

import argparse
import json
import os
import sys
import warnings

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from flaxspeaker import configs  # noqa: E402
from flaxspeaker import model_card  # noqa: E402

PM = os.path.join(REPO_ROOT, "pretrained_models")

METADATA_FILES = (
    "README.md",
    "config.json",
    "eval_results.json",
    "calibration.json",
    "vox1_oeh_eval_results.json",
)
WEIGHT_FILES = (
    "model.safetensors",
    "flax_model.msgpack",
    "model_fp32.tflite",
    "model_int8.tflite",
    "model_fp32.onnx",
    "model_int8.onnx",
    "cohort_centroids.npz",
)


def regenerate(model_dir: str) -> str:
    model_id = os.path.basename(os.path.normpath(model_dir))
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg_json = json.load(f)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)  # config.json must be clean
        exp_cfg = configs.ExperimentConfig.from_dict(cfg_json["experiment_dict"])
    metrics = None
    eval_path = os.path.join(model_dir, "eval_results.json")
    if os.path.exists(eval_path):
        with open(eval_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    num_params = int(metrics["num_parameters"]) if metrics and "num_parameters" in metrics else 0
    text = model_card.build_model_card(model_id, exp_cfg, num_params, metrics, model_dir)
    with open(os.path.join(model_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return model_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Ensure pushed Hugging Face repositories are public (private=False) and in the collection.",
    )
    parser.add_argument(
        "--collection_slug",
        default="wq2012/flaxspeaker",
        help="Hugging Face core flagship collection slug prefix when --public is passed.",
    )
    parser.add_argument(
        "--ablation_collection_slug",
        default="wq2012/flaxspeaker-ablation-zoo",
        help="Hugging Face ablation/baseline archive collection slug prefix when --public is passed.",
    )
    parser.add_argument(
        "--include_weights",
        action="store_true",
        help="Also upload model.safetensors, flax_model.msgpack, and *.tflite when present.",
    )
    parser.add_argument("--only", nargs="*", default=None, help="subset of model ids")
    parser.add_argument(
        "--commit_message",
        default=(
            "v0.9.0: zero-Vox1 flagships, dynamic ONNX, bundled calibration, "
            "4-corpus NIST DER, and updated model cards"
        ),
    )
    args = parser.parse_args()

    model_dirs = sorted(
        d for d in (os.path.join(PM, x) for x in os.listdir(PM))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "config.json"))
    )
    if args.only:
        model_dirs = [d for d in model_dirs if os.path.basename(d) in set(args.only)]
    ids = [regenerate(d) for d in model_dirs]
    print(f"Regenerated {len(ids)} model cards")

    if not args.push:
        return
    from huggingface_hub import (  # pytype: disable=import-error
        CommitOperationAdd,
        CommitOperationDelete,
        HfApi,
    )

    api = HfApi()
    resolved_core_slug = ""
    resolved_ablation_slug = ""
    if args.public and (args.collection_slug or args.ablation_collection_slug):
        try:
            colls = list(api.list_collections(owner="wq2012"))
            for c in colls:
                if args.ablation_collection_slug and c.slug.startswith(
                    args.ablation_collection_slug
                ):
                    resolved_ablation_slug = c.slug
                elif args.collection_slug and c.slug.startswith(
                    args.collection_slug + "-"
                ):
                    resolved_core_slug = c.slug
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: could not list collections: {exc}")

    newly_created_private: list[str] = []
    for idx, d in enumerate(model_dirs, 1):
        model_id = os.path.basename(d)
        repo_id = f"wq2012/{model_id}"
        repo_exists = True
        try:
            rinfo = api.repo_info(repo_id=repo_id, repo_type="model")
        except Exception:  # noqa: BLE001
            repo_exists = False
            rinfo = None
        if not repo_exists:
            want_private = not bool(args.public)
            api.create_repo(
                repo_id=repo_id, repo_type="model", private=want_private, exist_ok=True
            )
            if want_private:
                newly_created_private.append(repo_id)
        else:
            api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
            if args.public and rinfo is not None and bool(getattr(rinfo, "private", False)):
                api.update_repo_visibility(
                    repo_id=repo_id, repo_type="model", private=False
                )
        ops = []
        upload_candidates = list(METADATA_FILES)
        if args.include_weights:
            upload_candidates.extend(WEIGHT_FILES)
        uploaded_names = []
        for fname in upload_candidates:
            fpath = os.path.join(d, fname)
            if os.path.exists(fpath):
                ops.append(CommitOperationAdd(path_in_repo=fname, path_or_fileobj=fpath))
                uploaded_names.append(fname)
        existing = set(api.list_repo_files(repo_id))
        if "preprocessor_config.json" in existing:
            ops.append(CommitOperationDelete(path_in_repo="preprocessor_config.json"))
        commit_info = api.create_commit(
            repo_id=repo_id,
            operations=ops,
            commit_message=args.commit_message,
        )
        target_slug = (
            resolved_core_slug
            if model_id in model_card.CORE_FLAGSHIP_IDS
            else resolved_ablation_slug
        )
        if target_slug:
            try:
                api.add_collection_item(
                    collection_slug=target_slug,
                    item_id=repo_id,
                    item_type="model",
                    exists_ok=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"Warning: add_collection_item({repo_id}): {exc}")
        print(
            f"[{idx}/{len(model_dirs)}] pushed {repo_id} "
            f"({len(uploaded_names)} files: {', '.join(uploaded_names)}) -> {commit_info.oid[:8]}"
        )
    if newly_created_private:
        print(
            "Newly created PRIVATE HF repositories (switch to public when ready): "
            + ", ".join(newly_created_private)
        )


if __name__ == "__main__":
    main()
