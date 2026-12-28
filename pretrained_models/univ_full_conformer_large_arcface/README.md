---
license: apache-2.0
library_name: flaxspeaker
pipeline_tag: feature-extraction
tags:
- audio
- speaker-verification
- speaker-recognition
- speaker-embeddings
- jax
- flax
- safetensors
- conformer
- arcface
- cosine
datasets:
- librispeech_asr
- cnceleb
- voxceleb
metrics:
- eer
- min_dcf
- roc_auc
---

# FlaxSpeaker: `univ_full_conformer_large_arcface` (`conformer` - `large`)

> **Legacy / Baseline Checkpoint (Ablation Zoo)**: This full-data checkpoint is archived in the [FlaxSpeaker Ablation Zoo](https://huggingface.co/collections/wq2012/flaxspeaker-ablation-zoo) for paper baseline comparisons and downstream compatibility. For new production deployments, use one of the 6 recommended flagships in the main [FlaxSpeaker Collection](https://huggingface.co/collections/wq2012/flaxspeaker) (e.g., [`wq2012/univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt), [`wq2012/univ_full_eres2conformer_xl_vox2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_vox2_diar), or [`wq2012/univ_full_eres2conformer_base_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_base_diar)).

## Disclaimer & Reproduction Notice

> **This is not an officially supported Google product.**
>
> This checkpoint and the accompanying `FlaxSpeaker` library are a from-scratch re-implementation in JAX/Flax, written using only the published papers (no proprietary code or data), of speaker recognition algorithms from:
> - **GE2E**: *Generalized End-to-End Loss for Speaker Verification* ([arXiv:1710.10467](https://arxiv.org/abs/1710.10467))
> - **Dr-Vectors**: *Decision Residual Networks and an Improved Loss for Speaker Recognition* ([arXiv:2104.01989](https://arxiv.org/abs/2104.01989))
> - **ATP** (pooling head repurposed from a *language identification* paper): *Attentive Temporal Pooling for Conformer-based Streaming Language Identification in Long-form Speech* ([arXiv:2202.12163](https://arxiv.org/abs/2202.12163))
> - **PFAS**: *Parameter-Free Attentive Scoring for Speaker Verification* ([arXiv:2203.05642](https://arxiv.org/abs/2203.05642))
>
> The original papers were run on Google-internal infrastructure and data; this checkpoint is a **full-data open-corpus universal flagship** trained on **12,193 speakers (464,557 clean utterances + MUSAN/RIR/speed augmentation)** across VoxCeleb2-dev, VoxCeleb1-dev, CN-Celeb 1+2, and LibriSpeech 960h with zero speaker overlap against held-out evaluation sets.

## Training Budget (read this first)

This flagship model was trained for **81,000 gradient steps** (warmup `3000` steps, batch size `512`) over the full multi-corpus universal training pool (VoxCeleb1/2 + CN-Celeb1/2 + LibriSpeech 960h) (12,193 base speakers, 464,557 clean utterances, expanded via 3-way speed perturbation + MUSAN/RIR).

**Training-crop provenance.** This checkpoint was trained with `U(140, 200)`-frame variable-length crops and an exact validity mask (the current pipeline default); the shipped `config.json` / YAML (`variable_length_training: true`) describes the released weights. Step-0 loss fingerprint at the released seed (`scripts/fingerprint_released_checkpoints.py`, `pretrained_models/step0_fingerprints.json`): archived `12.5414`; current code with fixed 200-frame crops `12.6062`, with `U(140, 200)` crops `12.5421` (match: `variable_approx`). The variable-crop CPU `float32` probe is within `0.0007` of the archived TPU `bfloat16` step-0 loss, whereas the fixed-crop arm is more than 5x farther away. Evaluating the released weights with the current code reproduces the archived metrics in `eval_results.json`. At the converged `S_safe` budget, the seed-to-seed standard deviation of pooled 1-utt EER across seeds 0-2 is 0.08-0.41 % absolute (`pretrained_models/r2_seed_and_control_results.json`), while the 8,000-trial 95 % bootstrap CI half-width is ~0.8 %.

## Model Summary

| Property | Value |
| :--- | :--- |
| **Model ID** | `univ_full_conformer_large_arcface` |
| **Hugging Face Repository** | [`wq2012/univ_full_conformer_large_arcface`](https://huggingface.co/wq2012/univ_full_conformer_large_arcface) |
| **Hugging Face Collection** | [FlaxSpeaker Ablation Zoo (55 models)](https://huggingface.co/collections/wq2012/flaxspeaker-ablation-zoo) |
| **GitHub Repository** | [`wq2012/FlaxSpeaker`](https://github.com/wq2012/FlaxSpeaker) |
| **PyPI Package** | [`flaxspeaker`](https://pypi.org/project/flaxspeaker/) |
| **Backbone Architecture** | `conformer` (`large`) |
| **Temporal Pooling** | `atp` |
| **Training Objective** | arcface (`arcface`) |
| **Verification Scorer** | Cosine similarity (`cosine`) |
| **Output Representation Dim** | `256` |
| **Inference Parameters (encoder + scoring head; excludes training-only classifier weights)** | `22,005,636` |
| **Training Data** | VoxCeleb2-dev + VoxCeleb1-dev + CN-Celeb1/2 + LibriSpeech 960h (full multi-domain SOTA flagship, 12,193 speakers, 464,557 utterances) |
| **Training Steps / Batch** | `81,000` steps x 512 utterances (~85.97 epochs), seed 42 |
| **Audio Frontend** | `80`-dim natural-log Mel @ `16000` Hz + frame-level energy VAD + CMVN (`flaxspeaker.AudioFrontend`; **not** a Hugging Face `AutoFeatureExtractor`) |

## Model Files Included

- `model.safetensors`: model weights (encoder + GE2E `w,b` / Dr-Vector / PFAS heads) in SafeTensors format
- `flax_model.msgpack`: native Flax Msgpack serialized parameters
- `config.json`: `FlaxSpeakerConfig` (full `ExperimentConfig`, incl. the frontend/VAD settings)
- `eval_results.json`: multi-domain evaluation metrics (1-utt & 3-utt EER, minDCF, ROC-AUC, 95% bootstrap CIs, VoxCeleb1-O 10-speaker subset)
- `model_fp32.tflite` / `model_int8.tflite`: `jax2tf` exports of the **encoder only** with a **fixed, unmasked 180-frame (1.8 s) input window** `[1, 180, 80]` -> `[1, 256]`. All EERs in the main tables below come from full-sequence masked JAX inference (up to 3000 frames / 30 s); the TFLite models see a centre crop and the reported cosine fidelity (>= 0.9999 vs. JAX) was measured on 180-frame inputs.
  - Measured 180-frame TFLite 1-utt EER (VoxCeleb1-O official (37,611 trials, 180-frame center crop)): FP32 **5.98%**, INT8 **6.01%**, mean `cos(FP32, INT8)` = `0.999580` (vs. full-sequence masked JAX: `2.66%`)
- `cohort_centroids.npz` / `calibration.json`: bundled strictly zero-VoxCeleb1 multi-domain AS-Norm impostor cohort centroids + pure-NumPy QMF score calibrator for out-of-the-box calibrated verification (`model.verify(..., calibrate=True)`).

## Quickstart Usage

### Python API (from Hugging Face Hub or Local Directory)

Requires `flaxspeaker >= 0.9.0` (`pip install -U flaxspeaker`).

```python
from flaxspeaker import load_pretrained

model = load_pretrained("wq2012/univ_full_conformer_large_arcface")
emb = model.extract_embedding("path/to/utterance.flac")
score = model.verify("path/to/enroll.flac", "path/to/test.flac", calibrate=True)
print(f"Embedding shape: {emb.shape}, Verification score: {score:.4f}")
```

### Command-Line Interface

```bash
flaxspeaker verify --model wq2012/univ_full_conformer_large_arcface enroll.wav test.wav
flaxspeaker diarize --model wq2012/univ_full_conformer_large_arcface meeting.wav --rttm out.rttm
```

## Official Zero-Shot Speaker Verification Benchmarks

| Benchmark | Trials | Raw EER (%) | AS-Norm EER (%) | AS-Norm + QMF EER (%) | minDCF@0.01 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **VoxCeleb1-O (`veri_test2.txt`, 40 spks)** | 37,611 | **2.66%** | **2.66%** | **2.46%** | 0.2893 | 0.9969 |
| **CN-Celeb-E (`eval/lists/trials.lst`, 200 spks)** | 3,484,292 | **11.78%** | **11.63%** | **11.04%** | 0.5801 | 0.9500 |
| **CN-Celeb-E Multi-Enroll (`enroll.map`)** | 3,484,292 | **10.74%** | **10.43%** | — | 0.5447 | 0.9580 |
| **LibriSpeech `test-clean` (40 spks)** | 10,000 | **2.19%** | **1.94%** | **1.80%** | 0.0834 | 0.9970 |
| **LibriSpeech `test-clean` (3-Utt)** | 3,000 | **0.67%** | **0.43%** | — | 0.0133 | 0.9996 |

## Multi-Domain Evaluation Results

### 1-Utterance Verification Across Evaluation Domains

Trial lists are 50/50 target/impostor over held-out speakers (LibriSpeech 40, CN-Celeb2 30, VoxCeleb1 10 speakers); minDCF@0.01 is close to its trivial ceiling of 1.0 for every model under this trial mix.

| Evaluation Split | Trials | Raw EER (%) | AS-Norm EER (%) | 95% Bootstrap CI (%) | minDCF@0.01 | minDCF@0.10 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LibriSpeech (English Read)** | 3,000 | **2.80%** | **2.23%** | [1.93, 3.27] | 0.0847 | 0.0693 | 0.9965 |
| **CN-Celeb2 (Chinese Multi-Genre)** | 3,000 | **11.10%** | **10.93%** | [9.82, 12.27] | 0.4427 | 0.3633 | 0.9565 |
| **VoxCeleb1 (In-the-Wild Celebrity)** | 2,000 | **2.70%** | **2.50%** | [1.87, 3.35] | 0.1460 | 0.0990 | 0.9972 |
| **Universal Pooled (All 3 Domains)** | 8,000 | **7.53%** | **6.94%** | [7.04, 8.12] | 0.3560 | 0.2520 | 0.9780 |
| **Universal Macro-Average (3 Domains)** | — | **5.53%** | **5.22%** | — | 0.2245 | 0.1772 | 0.9834 |

### 3-Utterance Multi-Enrollment Verification Across Evaluation Domains

| Evaluation Split | Trials | 3-Utt EER (%) | 95% Bootstrap CI (%) | minDCF@0.01 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LibriSpeech (3-Utt)** | 1,000 | **0.90%** | [0.40, 2.00] | 0.0240 | 0.9985 |
| **CN-Celeb2 (3-Utt)** | 1,000 | **6.00%** | [4.40, 7.40] | 0.2180 | 0.9836 |
| **VoxCeleb1 (3-Utt)** | 1,000 | **0.90%** | [0.20, 1.60] | 0.0200 | 0.9997 |
| **Universal Pooled (3-Utt)** | 3,000 | **3.97%** | [3.27, 4.70] | 0.2360 | 0.9924 |
| **Universal Macro-Average (3-Utt)** | — | **2.60%** | — | 0.0873 | 0.9939 |

Single seed; the 95% bootstrap CIs resample trials (not speakers). Differences below about 1% absolute EER between FlaxSpeaker checkpoints are within the seed-to-seed variation measured in `pretrained_models/r2_seed_and_control_results.json` (see the GitHub README) and should not be interpreted as rankings.

## Deviations from the Source Papers

- **Training regime**: 81,000 gradient steps x 512 utterances (~85.97 epochs) across 12,193 base speakers (464,557 clean utterances + 3x speed perturbation + MUSAN/RIR).
- **Augmentation**: corpus-backed MUSAN environmental noise, music, and multi-speaker babble + RIRS_NOISES room impulse responses + 3-way polyphase speed perturbation (`0.9x`, `1.0x`, `1.1x`) + SpecAugment.
- **Conformer**: parallel linear + Conv1D stem, no positional encoding, 6 blocks x 384-D, 8 heads, kernel 15, mask-aware GroupNorm(2), no dropout, multi-layer feature aggregation; the Google papers use 12 x 512 blocks, 4-8 heads, kernel 32, relative positional encoding and dropout.
- **ATP pooling**: 4 heads with a tanh bottleneck (128-D) and `subspace_heads = True`; the papers use a single head with a linear-sigmoid weight (`attention_dim = 0`). Note that arXiv:2202.12163 is a language-identification paper whose pooling head is repurposed here.
- **Frontend**: 80-D natural-log Mel + frame-level energy VAD (26 dB dynamic range) + CMVN; evaluation processes up to 3000 frames (30.0 s).

## Citation

```bibtex
@inproceedings{wan2018generalized,
  title={Generalized End-to-End Loss for Speaker Verification},
  author={Wan, Li and Wang, Quan and Papir, Alan and Moreno, Ignacio Lopez},
  booktitle={IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={4879--4883},
  year={2018}
}

@inproceedings{pelecanos2021dr,
  title={Dr-Vectors: Decision Residual Networks and an Improved Loss for Speaker Recognition},
  author={Pelecanos, Jason and Wang, Quan and Moreno, Ignacio Lopez},
  booktitle={Interspeech},
  pages={4603--4607},
  year={2021}
}

@inproceedings{wang2022attentive,
  title={Attentive Temporal Pooling for Conformer-based Streaming Language Identification in Long-form Speech},
  author={Wang, Quan and Yu, Yang and Pelecanos, Jason and Huang, Yiling and Moreno, Ignacio Lopez},
  booktitle={The Speaker and Language Recognition Workshop (Odyssey)},
  year={2022}
}

@inproceedings{pelecanos2022parameter,
  title={Parameter-Free Attentive Scoring for Speaker Verification},
  author={Pelecanos, Jason and Wang, Quan and Huang, Yiling and Moreno, Ignacio Lopez},
  booktitle={The Speaker and Language Recognition Workshop (Odyssey)},
  year={2022}
}
```
