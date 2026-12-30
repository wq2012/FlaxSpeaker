---
title: FlaxSpeaker — Speaker Verification & Diarization Demo (JAX/Flax)
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Speaker verification & diarization in JAX/Flax (SimAM-ERes2Conformer-XL/Base, Hybrid-PFAS, GE2E) — 61 v0.9.0 models
---

# FlaxSpeaker (`v0.9.0`) — Interactive Speaker Verification & Diarization Demo

## Disclaimer & Reproduction Notice

> **This is not an officially supported Google product.**
>
> This demo and the `FlaxSpeaker` library are a from-scratch JAX/Flax re-implementation, written using only the published papers, of speaker recognition algorithms from:
> - **GE2E**: *Generalized End-to-End Loss for Speaker Verification* ([arXiv:1710.10467](https://arxiv.org/abs/1710.10467))
> - **Dr-Vectors**: *Decision Residual Networks and an Improved Loss for Speaker Recognition* ([arXiv:2104.01989](https://arxiv.org/abs/2104.01989))
> - **ATP** (pooling head repurposed from a *language identification* paper): *Attentive Temporal Pooling for Conformer-based Streaming Language Identification in Long-form Speech* ([arXiv:2202.12163](https://arxiv.org/abs/2202.12163))
> - **PFAS**: *Parameter-Free Attentive Scoring for Speaker Verification* ([arXiv:2203.05642](https://arxiv.org/abs/2203.05642))
>
> together with `SimAM-ERes2Conformer` (`Base-7.25M`, `Large`, `V2-Large`, `XL`) + `Context-ATP` (`catp`), `Hybrid-PFAS`, `Sub-Center ArcFace` (`K = 3`) + `Inter-TopK`, `SE-ResNet-34`, `ECAPA-TDNN`, `Conformer`, and `Mamba` encoders. The original papers were evaluated on Google-internal infrastructure and data, not with this library.

## Two-Tier `v0.9.0` Model Zoo (read first)

All **61 selectable checkpoints** (`v0.9.0`) are organized into two tiers:
1. **Tier-2 Full-Data Universal, Diarization & Strict Zero-Vox1 Flagships (`17` `univ_full_*` models, `7.25M–77.05M` parameters):** Trained across up to **24,110 base speakers** (`VoxCeleb1/2 + CN-Celeb1/2 + LibriSpeech-960h + Fisher + AMI + ICSI + CallHome`, up to `2,481,542` clean utterances / `7,435,874` MUSAN + RIR + speed-augmented items) with zero speaker overlap against any evaluation split (`VoxCeleb1-O / E / H`, `CN-Celeb-E`, `LibriSpeech test-clean`, 4-corpus diarization SV & 59-session NIST DER). Led by `SimAM-ERes2Conformer-XL-Diar-Adapt` (**`0.39%`** VoxCeleb1-O QMF, **`2.12%`** 4-corpus NIST DER), `SimAM-ERes2Conformer-XL-Vox2-Diar` (strict zero-Vox1: **`0.74% / 0.97% / 1.76%`** Vox1-O/E/H, **`6.26%`** CN-Celeb-E, **`2.72%`** NIST DER), `SimAM-ERes2Conformer-Base-Diar` (`7.25M` edge flagship: **`0.96% / 1.28% / 2.30%`** Vox1-O/E/H, **`3.22%`** NIST DER, `8.2 MB` ONNX INT8), `SimAM-ERes2Conformer-XL-Diar-PFAS` (**`3.93%`** 4-corpus diarization SV), and `SimAM-ERes2Conformer-V2-PFAS` (**`5.82%`** CN-Celeb-E Multi-Enroll).
2. **Tier-1 Controlled Benchmark Zoo (`44` `univ_*`, `ls_*`, `cn_*`, `vox_*` models, `0.63M–4.55M` parameters):** Trained to calibrated `S_safe = X + 2` epoch step budgets (`4,600` steps on Universal `381` spk / `9,447` utts) for controlled architectural, pooling, objective, and scorer comparisons.

## What the demo does

- **Real inference only.** Every verdict runs the selected checkpoint on the uploaded/recorded audio (energy VAD → 80-D log-Mel → JAX encoder → cosine / Dr-Vector / PFAS / Hybrid-PFAS scoring). Nothing is precomputed; curated examples are *not* cached.
- **Speaker Verification Tab (1-Utt & Multi-Enroll)**: Calibrated default operating points read from `eval_results.json`, multi-utterance enrollment (up to 3 clips), VAD sliders, and diagnostic waveform/spectrogram/embedding plots.
- **Speaker Diarization Tab (Timeline & NIST RTTM)**: Sliding-window speaker embedding extraction, adaptive spectral clustering (`EigenGapType.NormalizedDiff`, Auto-K or exact K), visual speaker timeline, and downloadable NIST RTTM output.

## Links & Pretrained Models

- **Technical Paper (arXiv)**: [`arXiv:2612.45261`](https://arxiv.org/abs/2612.45261)
- **Hugging Face Core Flagships (6 Models)**: [`wq2012/FlaxSpeaker`](https://huggingface.co/collections/wq2012/flaxspeaker)
- **Hugging Face Ablation & Baseline Zoo (55 Models)**: [`wq2012/FlaxSpeaker Ablation Zoo`](https://huggingface.co/collections/wq2012/flaxspeaker-ablation-zoo)
- **GitHub Repository**: [`wq2012/FlaxSpeaker`](https://github.com/wq2012/FlaxSpeaker)
- **PyPI Package**: [`flaxspeaker`](https://pypi.org/project/flaxspeaker/)

## Running locally

```bash
pip install -r requirements.txt   # installs flaxspeaker[diarization]>=0.9.0 + gradio
python app.py
```

Checkpoints are downloaded from the Hub on first use (or read from `../pretrained_models/` when running inside the repository).
