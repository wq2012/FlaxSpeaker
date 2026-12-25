# `scripts/` Directory Guide

FlaxSpeaker separates **core end-user workflows** from **paper reproduction and repository maintenance utilities** so newcomers know immediately which scripts to run.

For the fastest end-user experience, prefer the installed CLI (`flaxspeaker verify | embed | diarize | models | export`) or the turnkey shell recipes in [`recipes/`](../recipes/README.md).

---

## Core User Workflows

| Script | Purpose | Typical Usage |
| :--- | :--- | :--- |
| `train.py` | Unified single- or multi-device (`jax.pmap`) trainer supporting `ShardedFeatureStore` & CSV manifests, checkpoint resume, Stage-2 Clean-K3 LMFT, SWA, and exact BatchNorm recalibration | `python scripts/train.py --config configs/univ_full_eres2conformer_base_diar.yml --sharded_cache_dir data/shards --output_dir runs/base_diar` |
| `inference.py` | Extract embeddings or verify two audio files from a local directory or Hugging Face repo ID | `python scripts/inference.py --model wq2012/univ_full_eres2conformer_xl_diar_adapt --audio1 a.wav --audio2 b.wav` |
| `evaluate.py` | Evaluate a model on speaker verification trial lists (EER, minDCF, Raw / AS-Norm / QMF) | `python scripts/evaluate.py --model pretrained_models/univ_full_eres2conformer_xl_diar_adapt --trials trials.txt` |
| `export_model.py` | Export a trained checkpoint to **dynamic-length ONNX** (FP32 / INT8) and/or **TFLite / SavedModel** (FP32 / FP16 / INT8) and verify cosine fidelity | `python scripts/export_model.py --model_dir pretrained_models/univ_full_eres2conformer_xl_diar_adapt --output_dir exports/xl --export_onnx` |
| `eval_diarization_der.py` | End-to-end Speaker Diarization NIST DER evaluator (JAX or zero-JAX ONNX, oracle-VAD or auto-VAD, RTTM output) | `python scripts/eval_diarization_der.py --manifest data/ami_test.json --model wq2012/univ_full_eres2conformer_xl_diar_adapt` |
| `prepare_data.py` | Scan raw audio folders into standard FlaxSpeaker CSV manifests | `python scripts/prepare_data.py --data_dir data/voxceleb2 --output_csv data/vox2.csv` |
| `prepare_diarization_dataset.py` | Extract speaker-pure, session-scoped SV crops from RTTM / manifest diarization corpora (AMI, ICSI, CallHome, Fisher, generic) | `python scripts/prepare_diarization_dataset.py --manifest_csv ami.csv --corpus ami --output_dir data/ami_crops` |
| `prepare_full_corpora_shards.py` | Build fast pre-extracted `ShardedFeatureStore` (`.npy` + `.json`) training shards with speed perturbation | `python scripts/prepare_full_corpora_shards.py --manifest data/train.csv --output_dir data/shards` |

---

## Dataset & Paper Reproduction Utilities

These scripts reproduce the controlled benchmarks, ablations, figures, tables, and Hugging Face / Space publishing artifacts reported in the accompanying paper and `RESEARCH_REPORT.md`:

- **Dataset preparation & controlled splits**: `download_full_corpora.py`, `prepare_datasets.py`, `prepare_controlled_shards.py`, `migrate_configs_r2.py`
- **Multi-architecture & full-data benchmark runners**: `train_full_data_flagships.py`, `run_research_benchmarks.py`, `run_r1_ablations.py`, `run_r2_controls.py`, `run_r3_fixed_crop_controls.py`, `run_pfas_hparam_sweep.py`, `run_phase1_convergence_pilot.py`
- **Edge & subset evaluations**: `eval_tflite_models.py`, `eval_vox1_o_subset.py`
- **Paper figures, tables, provenance & Hub sync**: `generate_figures.py`, `generate_paper_tables.py`, `generate_report_tables.py`, `fingerprint_released_checkpoints.py`, `write_training_provenance.py`, `update_hf_model_cards.py`, `deploy_hf_space.py`
