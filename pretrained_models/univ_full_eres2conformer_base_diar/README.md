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
- eres2conformer
- subcenter_arcface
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

# FlaxSpeaker: `univ_full_eres2conformer_base_diar` (`eres2conformer` - `base`)

## Disclaimer & Reproduction Notice

> **This is not an officially supported Google product.**
>
> This checkpoint and the accompanying `FlaxSpeaker` library are a from-scratch re-implementation in JAX/Flax, written using only the published papers (no proprietary code or data), of speaker recognition algorithms from:
> - **GE2E**: *Generalized End-to-End Loss for Speaker Verification* ([arXiv:1710.10467](https://arxiv.org/abs/1710.10467))
> - **Dr-Vectors**: *Decision Residual Networks and an Improved Loss for Speaker Recognition* ([arXiv:2104.01989](https://arxiv.org/abs/2104.01989))
> - **ATP** (pooling head repurposed from a *language identification* paper): *Attentive Temporal Pooling for Conformer-based Streaming Language Identification in Long-form Speech* ([arXiv:2202.12163](https://arxiv.org/abs/2202.12163))
> - **PFAS**: *Parameter-Free Attentive Scoring for Speaker Verification* ([arXiv:2203.05642](https://arxiv.org/abs/2203.05642))
>
> The original papers were run on Google-internal infrastructure and data; this checkpoint is a **full-data open-corpus universal flagship** trained on **22,929 speakers (2,345,502 clean utterances + MUSAN/RIR/speed augmentation)** across VoxCeleb2-dev, CN-Celeb 1+2, LibriSpeech 960h, Fisher, AMI, ICSI, and CallHome (overlap-subtracted conversational turns; strictly excluding all VoxCeleb1 speakers for zero-shot VoxCeleb1-O / E / H evaluation) with zero speaker overlap against held-out evaluation sets.

## Training Budget (read this first)

This flagship model was trained for **140,000 gradient steps** (warmup `2500` steps, batch size `512`) over the 7-corpus strict zero-VoxCeleb1 universal + conversational diarization training pool (VoxCeleb2-dev + CN-Celeb1/2 + LibriSpeech 960h + Fisher + AMI + ICSI + CallHome; all VoxCeleb1 speakers excluded for zero-shot VoxCeleb1-O / E / H evaluation) (22,929 base speakers, 2,345,502 clean utterances, expanded via 3-way speed perturbation + MUSAN/RIR).

**Training-crop provenance.** This checkpoint was trained with `U(80, 220)`-frame variable-length crops and an exact validity mask (the current pipeline default); the shipped `config.json` / YAML (`variable_length_training: true`) describes the released weights. Step-0 loss fingerprint at the released seed (`scripts/fingerprint_released_checkpoints.py`, `pretrained_models/step0_fingerprints.json`): archived `12.3947`; current code with fixed 220-frame crops `12.442`, with `U(80, 220)` crops `12.3946` (match: `variable_approx`). The variable-crop CPU `float32` probe is within `0.0001` of the archived TPU `bfloat16` step-0 loss, whereas the fixed-crop arm is more than 5x farther away. Evaluating the released weights with the current code reproduces the archived metrics in `eval_results.json`. At the converged `S_safe` budget, the seed-to-seed standard deviation of pooled 1-utt EER across seeds 0-2 is 0.08-0.41 % absolute (`pretrained_models/r2_seed_and_control_results.json`), while the 8,000-trial 95 % bootstrap CI half-width is ~0.8 %.

## Model Summary

| Property | Value |
| :--- | :--- |
| **Model ID** | `univ_full_eres2conformer_base_diar` |
| **Hugging Face Repository** | [`wq2012/univ_full_eres2conformer_base_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_base_diar) |
| **Hugging Face Collection** | [FlaxSpeaker Core Flagships (6 models)](https://huggingface.co/collections/wq2012/flaxspeaker) |
| **GitHub Repository** | [`wq2012/FlaxSpeaker`](https://github.com/wq2012/FlaxSpeaker) |
| **PyPI Package** | [`flaxspeaker`](https://pypi.org/project/flaxspeaker/) |
| **Backbone Architecture** | `eres2conformer` (`base`) |
| **Temporal Pooling** | `catp` |
| **Training Objective** | Sub-Center ArcFace (Deng et al. 2020; K=3, scale=32, margin=0.32) (`subcenter_arcface`) |
| **Verification Scorer** | Cosine similarity (`cosine`) |
| **Output Representation Dim** | `256` |
| **Inference Parameters (encoder + scoring head; excludes training-only classifier weights)** | `7,249,162` |
| **Training Data** | VoxCeleb2-dev + CN-Celeb1/2 + LibriSpeech 960h + Fisher + AMI + ICSI + CallHome (strictly zero-VoxCeleb1 7-corpus flagship; zero-shot on VoxCeleb1-O / E / H, 22,929 speakers, 2,345,502 clean utterances) |
| **Training Steps / Batch** | `140,000` steps x 512 utterances (~29.47 epochs), seed 42 |
| **Audio Frontend** | `80`-dim natural-log Mel @ `16000` Hz + frame-level energy VAD + CMVN (`flaxspeaker.AudioFrontend`; **not** a Hugging Face `AutoFeatureExtractor`) |

## Model Files Included

- `model.safetensors`: model weights (encoder + GE2E `w,b` / Dr-Vector / PFAS heads) in SafeTensors format
- `flax_model.msgpack`: native Flax Msgpack serialized parameters
- `config.json`: `FlaxSpeakerConfig` (full `ExperimentConfig`, incl. the frontend/VAD settings)
- `eval_results.json`: multi-domain evaluation metrics (1-utt & 3-utt EER, minDCF, ROC-AUC, 95% bootstrap CIs, VoxCeleb1-O 10-speaker subset)
- `model_fp32.tflite` / `model_int8.tflite`: `jax2tf` exports of the **encoder only** with a **fixed, unmasked 180-frame (1.8 s) input window** `[1, 180, 80]` -> `[1, 256]`. All EERs in the main tables below come from full-sequence masked JAX inference (up to 3000 frames / 30 s); the TFLite models see a centre crop and the reported cosine fidelity (>= 0.9999 vs. JAX) was measured on 180-frame inputs.
  - Measured 180-frame TFLite 1-utt EER (VoxCeleb1-O official (37,611 trials, 180-frame center crop)): FP32 **2.73%**, INT8 **2.74%**, mean `cos(FP32, INT8)` = `0.999403` (vs. full-sequence masked JAX: `1.12%`)
- `model_fp32.onnx` / `model_int8.onnx`: true **dynamic-length `(B, T, 80)`** ONNX opset-17 exports of the encoder for zero-JAX deployment via `flaxspeaker.ONNXSpeakerRunner` (`pip install flaxspeaker[onnx]`).
- `cohort_centroids.npz` / `calibration.json`: bundled strictly zero-VoxCeleb1 multi-domain AS-Norm impostor cohort centroids + pure-NumPy QMF score calibrator for out-of-the-box calibrated verification (`model.verify(..., calibrate=True)`).

## Quickstart Usage

### Python API (from Hugging Face Hub or Local Directory)

Requires `flaxspeaker >= 0.9.0` (`pip install -U flaxspeaker`).

```python
from flaxspeaker import load_pretrained

model = load_pretrained("wq2012/univ_full_eres2conformer_base_diar")
emb = model.extract_embedding("path/to/utterance.flac")
score = model.verify("path/to/enroll.flac", "path/to/test.flac", calibrate=True)
print(f"Embedding shape: {emb.shape}, Verification score: {score:.4f}")
```

### Command-Line Interface

```bash
flaxspeaker verify --model wq2012/univ_full_eres2conformer_base_diar enroll.wav test.wav
flaxspeaker diarize --model wq2012/univ_full_eres2conformer_base_diar meeting.wav --rttm out.rttm
```

### Zero-JAX ONNX Runtime Deployment

```python
from flaxspeaker.onnx_runtime import ONNXSpeakerRunner

runner = ONNXSpeakerRunner("model_int8.onnx")  # or model_fp32.onnx
score = runner.verify("path/to/enroll.wav", "path/to/test.wav")
```

## Official Zero-Shot Speaker Verification Benchmarks

| Benchmark | Trials | Raw EER (%) | AS-Norm EER (%) | AS-Norm + QMF EER (%) | minDCF@0.01 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **VoxCeleb1-O (`veri_test2.txt`, 40 spks)** | 37,611 | **1.12%** | **1.06%** | **0.98%** | 0.1363 | 0.9994 |
| **VoxCeleb1-E (`list_test_all2.txt`, 1,251 spks)** | 579,818 | **1.31%** | **1.28%** | — | 0.1461 | 0.9988 |
| **VoxCeleb1-H (`list_test_hard2.txt`, 1,190 spks)** | 550,894 | **2.30%** | **2.30%** | — | 0.2144 | 0.9970 |
| **CN-Celeb-E (`eval/lists/trials.lst`, 200 spks)** | 3,484,292 | **7.69%** | **7.73%** | **7.24%** | 0.3881 | 0.9763 |
| **CN-Celeb-E Multi-Enroll (`enroll.map`)** | 3,484,292 | **6.96%** | **6.78%** | — | 0.3419 | 0.9802 |
| **LibriSpeech `test-clean` (40 spks)** | 10,000 | **0.79%** | **0.76%** | **0.64%** | 0.0172 | 0.9997 |
| **LibriSpeech `test-clean` (3-Utt)** | 3,000 | **0.27%** | **0.23%** | — | 0.0047 | 1.0000 |

## Conversational & Meeting Diarization SV Benchmarks

Evaluated on overlap-subtracted (`0.10 s` collar) speaker-disjoint test splits across Fisher (8 kHz -> 16 kHz telephone), CallHome English (telephone), AMI (`Mix-Headset` 4-speaker meetings), and ICSI (multi-party meetings):

| Benchmark Suite | Trials | Raw EER (%) | AS-Norm EER (%) | AS-Norm + QMF EER (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Fisher Test — Within-Session** | 10,000 | **2.19%** | **2.22%** | **1.76%** |
| **Fisher Test — Standard** | 10,000 | **1.99%** | **2.00%** | **1.46%** |
| **Fisher Test — Short-Turn (0.8-2.0s)** | 8,000 | **2.38%** | **2.46%** | **2.25%** |
| **AMI Test — Within-Session** | 8,000 | **7.42%** | **8.09%** | **6.12%** |
| **AMI Test — Standard** | 8,000 | **8.30%** | **8.19%** | **7.05%** |
| **AMI Test — Short-Turn (0.8-2.0s)** | 6,000 | **10.48%** | **10.23%** | **9.95%** |
| **ICSI Test — Within-Session** | 6,000 | **11.87%** | **11.37%** | **9.67%** |
| **ICSI Test — Standard** | 6,000 | **16.97%** | **15.88%** | **13.40%** |
| **ICSI Test — Short-Turn (0.8-2.0s)** | 4,000 | **15.90%** | **15.45%** | **13.95%** |
| **CallHome Test — Within-Session** | 6,000 | **4.22%** | **4.78%** | **3.38%** |
| **CallHome Test — Standard** | 6,000 | **3.83%** | **4.20%** | **3.50%** |
| **CallHome Test — Short-Turn (0.8-2.0s)** | 4,000 | **5.10%** | **5.22%** | **4.65%** |
| **4-Corpus Macro-Avg — Within-Session** | — | **6.42%** | **6.61%** | **5.23%** |
| **4-Corpus Macro-Avg — Standard** | — | **7.77%** | **7.57%** | **6.35%** |
| **4-Corpus Macro-Avg — Short-Turn** | — | **8.46%** | **8.34%** | **7.70%** |

## Multi-Domain Evaluation Results

### 1-Utterance Verification Across Evaluation Domains

Trial lists are 50/50 target/impostor over held-out speakers (LibriSpeech 40, CN-Celeb2 30, VoxCeleb1 10 speakers); minDCF@0.01 is close to its trivial ceiling of 1.0 for every model under this trial mix.

| Evaluation Split | Trials | Raw EER (%) | AS-Norm EER (%) | 95% Bootstrap CI (%) | minDCF@0.01 | minDCF@0.10 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LibriSpeech (English Read)** | 3,000 | **1.00%** | **0.83%** | [0.67, 1.37] | 0.0267 | 0.0267 | 0.9996 |
| **CN-Celeb2 (Chinese Multi-Genre)** | 3,000 | **7.07%** | **8.53%** | [6.27, 8.13] | 0.2373 | 0.2373 | 0.9801 |
| **VoxCeleb1 (In-the-Wild Celebrity)** | 2,000 | **0.90%** | **0.65%** | [0.40, 1.38] | 0.0340 | 0.0270 | 0.9995 |
| **Universal Pooled (All 3 Domains)** | 8,000 | **4.20%** | **4.92%** | [3.76, 4.64] | 0.1465 | 0.1177 | 0.9925 |
| **Universal Macro-Average (3 Domains)** | — | **2.99%** | **3.34%** | — | — | — | — |

### 3-Utterance Multi-Enrollment Verification Across Evaluation Domains

| Evaluation Split | Trials | 3-Utt EER (%) | 95% Bootstrap CI (%) | minDCF@0.01 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LibriSpeech (3-Utt)** | 1,000 | **0.20%** | [0.00, 1.15] | 0.0040 | 0.9999 |
| **CN-Celeb2 (3-Utt)** | 1,000 | **4.60%** | [3.20, 5.80] | 0.1440 | 0.9926 |
| **VoxCeleb1 (3-Utt)** | 1,000 | **0.20%** | [0.00, 0.60] | 0.0040 | 1.0000 |
| **Universal Pooled (3-Utt)** | 3,000 | **1.93%** | [1.45, 2.53] | 0.0547 | 0.9980 |
| **Universal Macro-Average (3-Utt)** | — | **1.67%** | — | — | — |

Single seed; the 95% bootstrap CIs resample trials (not speakers). Differences below about 1% absolute EER between FlaxSpeaker checkpoints are within the seed-to-seed variation measured in `pretrained_models/r2_seed_and_control_results.json` (see the GitHub README) and should not be interpreted as rankings.

## Deviations from the Source Papers

- **Training regime**: 140,000 gradient steps x 512 utterances (~29.47 epochs) across 22,929 base speakers (2,345,502 clean utterances + 3x speed perturbation + MUSAN/RIR).
- **Augmentation**: synthetic log-Mel-domain noise + one-tap smoothing (`specaug.apply_feature_mtr_augmentation`), not waveform MTR with recorded noise/RIR corpora.
- **SimAM-ERes2Conformer**: unified 2D multi-scale `SimAM-SERes2Net` (`base_channels=32`, `num_blocks=(2, 3, 4, 2)`, `scale=4`, `width_mult=1.5`, `SimAM+2D-fwSE+AFF`, `temporal_strides=(1, 1, 2, 2)`) + `3-Stage (2+3+4) MFA` + 2x `256`-D `RoPE+QK-Norm+BatchNorm` Conformer blocks + `catp` + `BN-Neck`.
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
