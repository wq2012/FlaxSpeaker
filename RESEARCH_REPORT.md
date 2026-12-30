# FlaxSpeaker v0.9.0: Universal Multi-Domain, Diarization & Production Edge Speaker Recognition Research Report

## Disclaimer & Open-Source Reproduction Notice

> **This is not an officially supported Google product.**
>
> `FlaxSpeaker` is a from-scratch re-implementation in JAX/Flax, written using only the published papers, of speaker recognition algorithms published in:
> 1. **GE2E**: Li Wan, Quan Wang, Alan Papir, and Ignacio Lopez Moreno, *"Generalized End-to-End Loss for Speaker Verification"*, IEEE ICASSP 2018 ([arXiv:1710.10467](https://arxiv.org/abs/1710.10467)).
> 2. **Dr-Vectors**: Jason Pelecanos, Quan Wang, and Ignacio Lopez Moreno, *"Dr-Vectors: Decision Residual Networks and an Improved Loss for Speaker Recognition"*, Interspeech 2021 ([arXiv:2104.01989](https://arxiv.org/abs/2104.01989)).
> 3. **ATP** (a *language identification* paper whose pooling head is repurposed here): Quan Wang, Yang Yu, Jason Pelecanos, Yiling Huang, and Ignacio Lopez Moreno, *"Attentive Temporal Pooling for Conformer-based Streaming Language Identification in Long-form Speech"*, Odyssey 2022 ([arXiv:2202.12163](https://arxiv.org/abs/2202.12163)).
> 4. **PFAS**: Jason Pelecanos, Quan Wang, Yiling Huang, and Ignacio Lopez Moreno, *"Parameter-Free Attentive Scoring for Speaker Verification"*, Odyssey 2022 ([arXiv:2203.05642v3](https://arxiv.org/abs/2203.05642v3)).
>
> The experiments reported in those original papers were conducted using large non-public datasets (`~8K–18K` speakers, `~500k` steps), not this open-source library. All benchmark numbers in this report are measured directly from our open-source JAX/Flax implementation on public datasets (`VoxCeleb2`, `VoxCeleb1`, `CN-Celeb1/2`, `LibriSpeech`, `Fisher`, `AMI`, `ICSI`, `CallHome`).
>
> **Two-Tier `v0.9.0` Scope & Corpus-Scale Notice.** `FlaxSpeaker v0.9.0` ships **61 pretrained checkpoints** organized into two tiers:
> 1. **Tier-2 Full-Data Universal, Diarization & Strict Zero-Vox1 Flagships (`17` `univ_full_*` models, `7.25M–77.05M` parameters):** Trained 100% from scratch via `jax.pmap` across TPU/GPU accelerators over **`12,193` to `24,110` physical speakers** (`22,929` speakers / `2,345,502` clean utterances in our `v0.9.0` strict zero-VoxCeleb1 7-corpus regime excluding all VoxCeleb1 speakers) and evaluated zero-shot across **VoxCeleb1-O (`37,611`)**, **VoxCeleb1-E (`579,818`)**, **VoxCeleb1-H (`550,894`)**, **CN-Celeb-E (`3,484,292`)**, **LibriSpeech `test-clean` (`10,000 / 3,000`)**, **4-Corpus Diarization SV (`82,000`)**, and **Real 4-Corpus End-to-End NIST DER (`59` sessions / `16.83 h`)**. Led by **`univ_full_eres2conformer_xl_diar_adapt`** (**`0.39%`** Vox1-O QMF, **`2.12%`** 4-corpus Macro Auto-K NIST DER), **`univ_full_eres2conformer_xl_vox2_diar`** (strict zero-Vox1: **`0.74% / 0.97% / 1.76%`** Vox1-O/E/H, **`6.26%`** CN-Celeb-E Multi-Enroll, **`2.72%`** NIST DER), **`univ_full_eres2conformer_base_diar`** (`7.25M` edge flagship: **`0.98%` / `0.96%` bundled QMF, `1.28%` Vox1-E, `2.30%` Vox1-H, `6.78%` CN-Celeb-E, `3.22%` NIST DER, `8.2 MB` Dynamic ONNX INT8 at `1.14%`**), **`univ_full_eres2conformer_xl_diar_pfas`** (**`3.93%`** 4-corpus diarization SV WS), and **`univ_full_eres2conformer_v2_pfas`** (**`5.82%`** CN-Celeb-E Multi-Enroll).
> 2. **Tier-1 Controlled Benchmark Zoo (`44` `univ_*`, `ls_*`, `cn_*`, `vox_*` models, `0.63M–4.55M` parameters):** Trained to calibrated `S_safe = X + 2` epoch step budgets (`4,600` steps on Universal `381` spk / `9,447` utts) with uniform variable-length masked crops `T ~ U(90, 180)` (`61 / 61` released checkpoints verified in `pretrained_models/step0_fingerprints.json`: `44` exact `variable`, `16` `variable_approx`, and `1` `both_approx`), `Sub-Center ArcFace (K=3)`, and `BatchNorm` after activation in `ECAPA-TDNN`. Several released zoo models use **FlaxSpeaker variants** of the cited algorithms; all four paper-faithful `pure_paper_mode=True` presets are also trained for `4,600` steps and benchmarked in Section 10.

---

## 1. Executive Summary & Verification Provenance

This report documents a **61-model two-tier empirical investigation** of **Universal Multi-Domain, Diarization & Edge Speaker Recognition** in `FlaxSpeaker v0.9.0` across 7 neural backbones, 10 temporal pooling heads, 7 released training objectives with 4 scoring heads, 5 parameter scales (`0.63M–77.05M`), end-to-end 4-corpus NIST DER (`v090_diarization_der_results.json`), zero-JAX dynamic ONNX & multi-window TFLite (`v090_onnx_and_tflite_mw_results.json`), zero-config bundled calibration (`v090_bundled_calibration_results.json`), strict zero-Vox1 `VoxCeleb1-O / E / H` (`1,168,323` trials), and full controlled ablations (§10).

- **Technical Paper (arXiv)**: [`arXiv:2612.45261`](https://arxiv.org/abs/2612.45261)
- **Hugging Face Core Production Flagships (`6` Models)**: [`wq2012/FlaxSpeaker`](https://huggingface.co/collections/wq2012/flaxspeaker)
- **Hugging Face Paper Ablation & Baseline Zoo (`55` Models)**: [`wq2012/FlaxSpeaker Ablation Zoo`](https://huggingface.co/collections/wq2012/flaxspeaker-ablation-zoo)
- **Machine-Readable Metrics Artifact (`61` models + `34` TFLite exports)**: [`pretrained_models/benchmark_results.json`](pretrained_models/benchmark_results.json)
- **Tier-2 Full-Data Flagships & Official Benchmarks (`17` flagships + fusions)**: [`pretrained_models/full_data_flagship_results.json`](pretrained_models/full_data_flagship_results.json)
- **`v0.9.0` Real 4-Corpus NIST DER (`11` flagships, `59` sessions / `16.83 h`), Dynamic ONNX / Multi-Window TFLite & Bundled Zero-Vox1 Calibration**: [`pretrained_models/v090_diarization_der_results.json`](pretrained_models/v090_diarization_der_results.json), [`pretrained_models/v090_onnx_and_tflite_mw_results.json`](pretrained_models/v090_onnx_and_tflite_mw_results.json), [`pretrained_models/v090_bundled_calibration_results.json`](pretrained_models/v090_bundled_calibration_results.json)
- **`v0.8.0` 7-Corpus Diarization SV Benchmarks & 7-Arm Adaptation Ablation**: [`pretrained_models/v080_diarization_ablation_results.json`](pretrained_models/v080_diarization_ablation_results.json), [`pretrained_models/v070_diar_zero_shot_summary.json`](pretrained_models/v070_diar_zero_shot_summary.json) (`scripts/prepare_diarization_dataset.py`)
- **Controlled `v0.7.0` 7-Arm Ablation & 4-Run Full-Corpus Horizon Crossover**: [`pretrained_models/v070_ablation_results.json`](pretrained_models/v070_ablation_results.json)
- **Controlled 3-Arm `SimAM-ERes2Conformer` Architecture & Optimizer Ablation (`27,500` steps)**: [`pretrained_models/eres2conformer_ablation_results.json`](pretrained_models/eres2conformer_ablation_results.json)
- **16-Candidate Wide `PFAS` Hyperparameter Sweep**: [`pretrained_models/pfas_hparam_sweep.json`](pretrained_models/pfas_hparam_sweep.json) (`scripts/run_pfas_hparam_sweep.py`)
- **Phase-1 Convergence Pilot & Schedule Calibration**: [`pretrained_models/phase1_convergence_pilot.json`](pretrained_models/phase1_convergence_pilot.json) (`scripts/run_phase1_convergence_pilot.py`)
- **Controlled Ablations & Paper-Faithful Presets**: [`pretrained_models/ablation_results.json`](pretrained_models/ablation_results.json) (`scripts/run_r1_ablations.py`)
- **Multi-Seed Stability, Own-Schedule Horizons & Matched-Data Controls**: [`pretrained_models/r2_seed_and_control_results.json`](pretrained_models/r2_seed_and_control_results.json) (`scripts/run_r2_controls.py`)
- **VoxCeleb1-O 10-Speaker Subset Evaluation (`61` models)**: [`pretrained_models/vox1_o_10spk_subset_results.json`](pretrained_models/vox1_o_10spk_subset_results.json) (`scripts/eval_vox1_o_subset.py`)
- **Step-0 Loss Fingerprint (`44` `variable` + `16` `variable_approx` + `1` `both_approx`)**: [`pretrained_models/step0_fingerprints.json`](pretrained_models/step0_fingerprints.json) (`scripts/fingerprint_released_checkpoints.py`)
- **Reproducible Table & Figure Generators**: `scripts/generate_report_tables.py`, `scripts/generate_paper_tables.py`, `scripts/generate_figures.py`

![FlaxSpeaker Architecture Diagram](resources/architecture_diagram.png)

![FlaxSpeaker Tier-2 Flagships & SimAM-ERes2Conformer Ablation](resources/flagship_comparison.png)

![FlaxSpeaker v0.8.0 Diarization SV Comparison](resources/diarization_sv_comparison.png)

![FlaxSpeaker v0.9.0 Production NIST DER & Dynamic ONNX](resources/v090_production_der.png)

![FlaxSpeaker Benchmark Summary](resources/benchmark_charts.png)

### Key Research Highlights (`v0.9`)

- **Strict Zero-VoxCeleb1 (`VoxCeleb1-O / E / H` = `1.17M` Trials), `7.25M` Edge Scaling, Real 4-Corpus NIST DER & Zero-JAX Dynamic ONNX (`v0.9.0`)**:
  - Excluding all VoxCeleb1 speakers (`22,929` speakers / `2,345,502` clean utterances across 7 corpora), **[`univ_full_eres2conformer_xl_vox2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_vox2_diar)** (`64.38M`) reaches **`0.74% / 0.97% / 1.76%`** zero-shot on VoxCeleb1-O/E/H, **`6.26%`** CN-Celeb-E Multi-Enroll (best pure-cosine encoder), and **`2.72%`** 4-corpus Macro Auto-K NIST DER; compact **[`univ_full_eres2conformer_base_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_base_diar)** (`7.25M`) reaches **`0.96%` bundled QMF (`0.98%` offline) / `1.28%` / `2.30%`** on Vox1-O/E/H, **`6.78%`** CN-Celeb-E (matching 7.2M single-corpus CAM++), **`3.22%`** NIST DER, and **`1.14%`** Vox1-O EER in an **`8.20 MB`** Dynamic ONNX INT8 binary.
  - Across `59` held-out real recordings (`16.83 h` across CallHome, Fisher, AMI, ICSI; Oracle-VAD Auto-K, `0.25 s` collar, no overlap), **[`univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt)** achieves **`2.12%`** 4-corpus Macro NIST DER (`0.49%` Fisher, `1.35%` CallHome, `1.48%` AMI, `5.14%` ICSI — **`4.2x` lower** than `ECAPA-c1024` at `8.94%`), closely followed by 36.3M `V2-Diar` at **`2.18%`**.
  - True dynamic-length `(B, T, 80)` zero-JAX ONNX (`ONNXSpeakerRunner`) matches full-sequence JAX to `cos = 1.000000` (`0.44%` FP32 / `0.46%` INT8 on `XL`), overlapping multi-window TFLite slashes TFLite EER by `2.2–2.8x` (`1.67% -> 0.59% / 0.60%` on `XL`), and bundled zero-Vox1 AS-Norm/QMF calibration improves all `11 / 11` cosine flagships out of the box.

0. **Overlap-Subtracted Diarization Training (`v0.8.0`) Cuts Conversational Telephone SV EER by `4.5–5.1x` and Reaches `0.39%` VoxCeleb1-O (`1.57%` INT8 TFLite)**:
   - Evaluating all `11` `v0.7.0` 3-corpus universal flagships zero-shot on `82,000` trials extracted from **Fisher**, **CallHome**, **AMI**, and **ICSI** reveals severe narrowband (`0–4 kHz`), reverberant, and short-turn (`0.8–2.0 s`) degradation (`5.90%` Fisher WS / `7.14%` 4-corpus macro WS QMF EER on `univ_full_eres2conformer_xl`).
   - Cropping `772,690` overlap-free speaker turns (`0.10 s` collar, `<= 0.30 s` pause merging across `11,917` speakers) and training across all `24,110` physical speakers (`72,330` classes, `212` shards = `2.48M` clean utterances / `7.44M` items) yields 4 new public flagships:
     - **[`univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt)** (`64.38M`, `78,000` steps = `3k` frozen-trunk prototype alignment + `65k` 5-domain SGD + `10k` bimodal `Clean-K3 LMFT`): **`0.39%` VoxCeleb1-O QMF EER** (`0.47%` raw, **`1.58%` FP32 / `1.57%` INT8 TFLite**), **`1.31% / 0.93% / 1.68%` Fisher WS / Std / Short QMF EER**, **`5.40%` AMI WS**, and **`4.51% / 5.49% / 6.54%` 4-Corpus Macro WS / Std / Short QMF EER** (outperforming `162k`-step from-scratch `univ_full_eres2conformer_xl_diar` at `0.52%` VoxCeleb1-O and `5.03%` 4-corpus macro WS).
     - **[`univ_full_eres2conformer_xl_diar_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_pfas)** (`77.05M`, `24,000` episodes on `100%` frozen `78k` `XL-Diar-Adapt` trunk, `alpha = 0.350`): **`3.93%` 4-Corpus Macro Within-Session QMF EER** (**`4.96%` Standard**, **`5.98%` Short-Turn** — `-35.4%` relative vs. best `v0.7.0` zero-shot `6.08%`), **`1.15% / 0.74% / 1.39%` Fisher WS / Std / Short**, **`2.32%` CallHome WS**, **`4.45%` AMI WS**, **`7.80%` ICSI WS**, **`0.48%` VoxCeleb1-O QMF**, and **`6.00%` CN-Celeb-E Multi-Enroll**.
     - **[`univ_full_eres2conformer_v2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_diar)** (`36.32M`, `78,000` steps): **`0.62%` VoxCeleb1-O QMF** (`1.91% / 1.96%` FP32/INT8 TFLite), **`1.38% / 0.97%` Fisher WS / Std**, **`4.79%` 4-Corpus Macro WS**, and **`6.57%` CN-Celeb-E Multi-Enroll**.
     - **[`univ_full_eres2conformer_xl_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar)** (`64.38M`, `162,000` steps from scratch): **`0.52%` VoxCeleb1-O QMF** (`1.61% / 1.62%` FP32/INT8 TFLite), **`1.24% / 0.92% / 1.30%` Fisher WS / Std / Short**, **`2.43%` CallHome WS**, and **`6.48%` CN-Celeb-E Multi-Enroll**.

1. **`SimAM-ERes2Conformer-XL` (`0.40%` VoxCeleb1-O) & `Hybrid-PFAS` (`5.82%` CN-Celeb-E) — Full-Corpus Scaling, Horizon-Regularization Crossover & Attentive Scoring**:
   - Expanding training across all `145` shuffled `float16` shards (`1,708,852` clean utterances / `4,345,181` `MUSAN + RIRS_NOISES + 3x speed`-augmented items across `12,193` speakers) with `2D-fwSE`, `3-Stage (2+3+4) MFA`, `Clean-K3 LMFT + SWA + Exact BN + QMF-v2`, `Inter-TopK` (`K=5, m=0.06`) + Narrowband/Tilt `SpecAugment`, and frozen-trunk `Hybrid-PFAS` yields 5 new public flagships that surpass `v0.6.0` across every benchmark:
     - **[`univ_full_eres2conformer_xl`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl)** (`64.38M` params, `145,000` steps): **`0.40%` VoxCeleb1-O QMF EER** (`[0.33, 0.47]`, **`0.44%` raw**, `0.47%` AS-Norm, `minDCF@0.01 = 0.0510`, `ROC-AUC = 0.9999`; **`1.67%` FP32 / `1.70%` INT8 TFLite**), **`0.34% / 0.13%` LibriSpeech `test-clean` 1-Utt QMF / 3-Utt AS-Norm EER** (`0.52% / 0.17%` raw), **`7.37% / 7.06%` CN-Celeb-E Single QMF / Multi-Enroll AS-Norm EER**, and **`4.20% / 2.30%` Controlled Pooled 1/3-Utt EER** (`3.03% / 1.80%` Macro).
     - **[`univ_full_eres2conformer_v2_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_pfas)** (`46.47M` params, `24,000` episodes on frozen `V2-Large`, `Hybrid-PFAS` `alpha = 0.4368`): **`5.82%` CN-Celeb-E Multi-Enroll AS-Norm EER** (`6.02%` raw) and **`6.25%` Single-Enroll QMF EER** (`6.82%` raw), **`0.66%` VoxCeleb1-O QMF EER**, and **`3.40% / 1.87%` Controlled Pooled 1/3-Utt EER** (`2.61% / 1.57%` Macro).
     - **[`univ_full_eres2conformer_xl_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_pfas)** (`77.05M` params, `Hybrid-PFAS` `alpha = 0.4066`): **`0.57%` VoxCeleb1-O QMF EER** (`0.63%` raw), **`6.41% / 6.04%` CN-Celeb-E Single QMF / Multi-Enroll EER**, and **`3.29% / 1.80%` Controlled Pooled 1/3-Utt EER** (`2.50%` Pooled 1-Utt QMF).
     - **[`univ_full_eres2conformer_v2_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_large)** (`36.32M` params, `162,000` steps): **`0.58%` VoxCeleb1-O QMF EER** (`0.66%` raw; `2.11%` FP32 / `2.14%` INT8 TFLite), **`6.92% / 6.68%` CN-Celeb-E Single QMF / Multi-Enroll EER**, and **`0.45% / 0.13%` LibriSpeech `test-clean` EER**.
     - **[`univ_full_eres2conformer_large_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_large_pfas)** (`41.98M` params, `Hybrid-PFAS` `alpha = 0.4018`): **`2.96% / 1.73%` Controlled Pooled 1/3-Utt raw EER** (**`2.48% / 1.27%` Macro 1/3-Utt** — best standalone raw controlled EER), **`6.50% / 5.97%` CN-Celeb-E**, and **`0.64%` VoxCeleb1-O QMF**.
     - **[`univ_full_eres2conformer_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_large)** (`31.83M` params, `93,000` steps, `v0.6.0` baseline): **`0.71%` VoxCeleb1-O QMF** (`0.84%` raw), **`7.45% / 6.72%` CN-Celeb-E**, **`0.65% / 0.27%` LibriSpeech `test-clean`**, and **`4.30% / 2.30%` Controlled Pooled 1/3-Utt** (`0.15%` on `vox1_o_10spk_subset`).
     - **6-Way Heterogeneous Score Fusion (`298.03M`)**: combining `ERes2Conformer` (`Large`, `V2-Large`, `XL`) Cosine + `Hybrid-PFAS` pushes **CN-Celeb-E** to **`5.67%` Single QMF EER** and **`5.60%` Multi-Enroll EER** (`AUC 0.9864`, `0.42%` VoxCeleb1-O QMF), while standalone `univ_full_eres2conformer_xl` (`0.40%`) beats even 6-way fusion on English.
2. **Schedule Calibration (`S_safe = X + 2` Epochs), `Sub-Center ArcFace (K=3)` & Linear Margin Warm-Up Lead the 44-Model Controlled Zoo**:
   - In the 44-model Tier-1 controlled zoo (`381` speakers, `9,447` utterances), angular-margin classifiers with `margin_warmup_steps = 500` and `Sub-Center ArcFace (K=3)` lead all 19 universal models:
     - **[`univ_conformer_small_cosface`](https://huggingface.co/wq2012/univ_conformer_small_cosface)** achieves **`13.94%` Pooled 1-Utt EER** (`[13.19, 14.82]`), **`13.82%` Macro 1-Utt EER** (`7.67%` LibriSpeech, `16.73%` CN-Celeb2, `17.05%` VoxCeleb1), **`9.67%` Pooled 3-Utt EER**, and **`9.17%` Macro 3-Utt EER** (`3.80%` LS, `11.90%` CN, `11.80%` VOX).
     - **[`univ_conformer_small_sphereface`](https://huggingface.co/wq2012/univ_conformer_small_sphereface)** achieves **`14.20%` Pooled 1-Utt EER** (`11.07%` Pooled 3-Utt EER, **`0.5100` Macro 3-Utt minDCF@0.01**), and **[`univ_conformer_small_arcface`](https://huggingface.co/wq2012/univ_conformer_small_arcface)** achieves **`14.80%` Pooled 1-Utt EER**, **`10.10%` Pooled 3-Utt EER**, and the best **`0.6943` Macro 1-Utt minDCF@0.01**.
3. **Universal Multi-Domain Training Beats Matched LibriSpeech Specialists Across All `19 / 19` Pairs — Including at Matched Utterances & Compute**:
   - At converged `S_safe` budgets, **`univ_*` improves over the matched `ls_*` specialist in `19 / 19` pairs** on Pooled 1-utt EER (`-0.92` to `-3.71 pp`), Macro 1-utt EER (`-0.89` to `-3.63 pp`), and Pooled 3-utt EER (`-0.93` to `-4.00 pp`).
   - Holding utterance count (`5,788` utterances) and compute (`2,400` steps) strictly equal to `ls_conformer_small_ge2e`, subsampling the 381-speaker Universal mix lowers Pooled 1-utt EER from **`20.20%` to `16.32%`** (**`-3.88 pp`**, non-overlapping 95% CIs `[15.61, 17.17]` vs. `[19.28, 21.09]`) and Pooled 3-utt EER from **`16.93%` to `11.93%`** (**`-5.00 pp`**).
4. **`BatchNorm` ECAPA-TDNN, Tight Multi-Seed Convergence & Strong Cross-Protocol Rank Agreement**:
   - Replacing `LayerNorm` before activation with mask-aware running-statistics `BatchNorm` after activation in `ECAPA-TDNN` (Study 6a) reduces Universal Pooled 1-utt EER from `18.32%` to **`17.62%`** (`-0.70 pp`) and Pooled 3-utt EER from `15.30%` to **`14.07%`** (`-1.23 pp`).
   - Across seeds `{0, 1, 2}` at `S_safe`, pooled 1-utt EER standard deviation is **`0.05 pp`** (`17.56 ± 0.05%` on `univ_conformer_small_ge2e`), **`0.29 pp`** (`17.64 ± 0.29%` on `univ_ecapa_tdnn_small_ge2e`), and **`0.41 pp`** (`19.81 ± 0.41%` on `ls_conformer_small_ge2e`).
   - Across all 61 models, pooled 1-utt EER correlates strongly with the held-out VoxCeleb1-O 10-speaker subset (**Spearman rho = 0.84**; controlled-split VoxCeleb1 1-utt EER **rho = 0.93**).

---

## 2. Original Published Paper Reference Results vs. Open-Source Reproduction Context

| Paper & Algorithm | Original Paper Training Corpus | Original Paper Reported Benchmark & Metric | FlaxSpeaker v0.9 Converged Open-Source Result (Public Corpora) |
| :--- | :--- | :--- | :--- |
| **GE2E-Softmax & GE2E-Contrast** ([Wan et al., ICASSP 2018](https://arxiv.org/abs/1710.10467)) | Voice Search corpus (`~18K` spk, `~36M` utts) | TI-SV (~6.3 enroll utts/spk, 1,000 test spk): **3.55% EER** (`3x768` LSTM + `256` proj) | [`univ_conformer_small_ge2e_contrast`](https://huggingface.co/wq2012/univ_conformer_small_ge2e_contrast): **`16.56% / 12.67%`** Pooled 1/3-Utt EER; [`univ_resnet_small_ge2e`](https://huggingface.co/wq2012/univ_resnet_small_ge2e): **`16.79% / 12.57%`**; `icassp2018_ge2e_config(pure_paper_mode=True)`: `30.52% / 29.13%` |
| **Dr-Vectors + Extended-Set Softmax** ([Pelecanos et al., Interspeech 2021](https://arxiv.org/abs/2104.01989)) | Multi-Condition corpus (`8K+` spk) | `~4%–11%` relative EER reduction over Cosine + GE2E | [`univ_full_conformer_large_dr_vectors`](https://huggingface.co/wq2012/univ_full_conformer_large_dr_vectors): **`2.36%` VoxCeleb1-O QMF EER**, **`11.12%` CN-Celeb-E Multi-Enroll**, **`1.84% / 0.70%` LS `test-clean` 1-Utt QMF / 3-Utt**, **`5.97% / 2.97%`** Controlled Pooled 1/3-Utt; `interspeech2021_dr_vectors_config(pure_paper_mode=True)`: **`18.30% / 14.07%`** |
| **Conformer with Attentive Temporal Pooling (ATP / Context-ATP)** ([Wang et al., Odyssey 2022](https://arxiv.org/abs/2202.12163)) | Multilingual Speech corpus (`65` languages) | Sigmoid Attentive Temporal Pooling (`mean + std`) stabilizes long-form Conformer pooling | [`univ_full_eres2conformer_xl`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl) (`SimAM-ERes2Conformer-XL + Context-ATP`): **`0.40%` VoxCeleb1-O QMF (`0.44%` raw) / `0.34%` LS `test-clean` 1-Utt QMF (`0.13%` 3-Utt)**; [`univ_full_eres2conformer_v2_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_large): **`0.58%` VoxCeleb1-O QMF / `6.68%` CN-Celeb-E Multi-Enroll** |
| **Parameter-Free Attentive Scoring (PFAS / Hybrid-PFAS)** ([Pelecanos et al., Odyssey 2022](https://arxiv.org/abs/2203.05642v3)) | Multi-Enrollment SV benchmark | `(K, V)` cross-attention improves multi-enrollment EER & minDCF without scoring parameters | [`univ_full_eres2conformer_v2_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_pfas) (`Hybrid-PFAS`): **`5.82%` CN-Celeb-E Multi-Enroll / `6.25%` Single QMF / `0.66%` VoxCeleb1-O QMF**; [`univ_full_eres2conformer_xl_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_pfas): **`0.57%` VoxCeleb1-O QMF / `6.04%` CN-Celeb-E Multi-Enroll** |

---

## 3. Multi-Domain Dataset, Step-Budget Calibration & Evaluation Protocol

All controlled datasets are stored under `./data/speaker_datasets` with strictly speaker-disjoint training and evaluation splits (`scripts/prepare_datasets.py`), while the Tier-2 full-data shards (`12,193` speakers, `36,579` speed-perturbed classes across `58` base `float16` `.npy` shards = `464,557` clean utterances / `1,857,149` augmented items, `93` shards = `972,254` clean utterances / `2,872,190` items on `v0.6.0` `Large`, and all `145` shuffled full-corpus shards = `1,708,852` clean utterances / `4,345,181` augmented items on `v0.7.0` `V2-Large`, `XL`, and `Hybrid-PFAS`) and official evaluation trials (`VoxCeleb1-O` `37,611` trials, `CN-Celeb-E` `3,484,292` trials, `LibriSpeech test-clean` `10,000` 1-utt / `3,000` 3-utt trials) are prepared by `scripts/prepare_full_corpora_shards.py`:

| Dataset Split | Domain & Language | Train Speakers | Train Utterances | Calibrated Budget (`Epochs`) | Eval Speakers (Unseen) | Eval Utterances | 1-Utt / 3-Utt Trials |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`librispeech`** (Tier-1) | English Read Audiobooks (`16 kHz`) | 232 | 5,788 | `2,400` (`13.27` ep) / `2,600` (`14.37` ep) | 40 | 1,000 | 3,000 / 1,000 |
| **`cnceleb2`** (Tier-1) | Chinese Multi-Genre Speech (`16 kHz`) | 119 | 2,909 | `1,600` (`17.60` ep) / `1,800` (`19.80` ep) | 30 | 739 | 3,000 / 1,000 |
| **`voxceleb1`** (Tier-1) | English Celebrity Interviews (`16 kHz`) | 30 (`seed=42`) | 750 | `1,000` (`42.67` ep) | 10 (`seed=42`, unseen) | 250 | 2,000 / 1,000 |
| **`vox1_o_10spk_subset`** | VoxCeleb1-O **10-speaker subset** of `veri_test2.txt` | — (Eval-Only) | — | — | 10 (`id10271..id10308`) | 937 | 2,500 / — |
| **`universal`** (Tier-1) | **Combined 3-Domain Controlled Mix (`LS + CN + VOX`)** | **381** | **9,447** | **`4,600` (`15.58` ep)** | **80** | **1,989** | **8,000 / 3,000** |
| **`universal_full`** (Tier-2, `v0.5–0.7`) | **Full 3-Domain Multi-Corpus (`Vox2 + Vox1-dev + CN1/2 + LS-960h`)** | **12,193** (`36,579` `3x` spk) | **464,557–1,708,852** (`1.86M–4.35M` aug) | **`145k–162k` (`V2/XL`) / `93k` (`L`) / `81k` / `24k, 16k`** | **40 (`Vox1-O`) / 200 (`CN-E`) / 40 (`LS-test`)** | **4,874 / 17,973 / 2,620** | **37,611 / 3,484,292 / 10,000 (3,000 3-utt)** |
| **`diar_full_v080`** (Tier-2, `v0.8.0`) | **7-Corpus + Diarization (`+ Fisher + AMI + ICSI + CallHome`, `0.10 s` collar)** | **24,110** (`72,330` `3x` spk) | **2,481,542** (`7.44M` aug across `212` shards) | **`162k` (`XL-Diar`) / `78k` (`Adapt, V2-Diar`) / `24k` (`PFAS`)** | **Unseen Fisher / AMI / ICSI / CallHome sessions** | **30,078** | **82,000 test (`11,000` val)** |

---

## 4. Core Architectural & Algorithmic Components (`v0.7.0`)

1. **`SimAM-ERes2Conformer` (`Large`, `V2-Large`, `XL`), 2D `SE-ResNet-34`, `Conformer-Large` & `ECAPA-TDNN-Large` (`flaxspeaker/backbones.py`)**:
   - `SimAM-ERes2Conformer` (`eres2conformer`) unifies a 4-stage 2D multi-scale **ERes2NetV2** stem with **Attentive Feature Fusion (`AFF`)**, parameter-free 3D **SimAM** energy-neuron attention, and optional **2D Frequency-Channel Coordinate SE (`use_fwse`)**, Stage-`3/4` or `2/3/4` **Multi-Resolution Feature Aggregation (`use_mfa_stage123`)**, and **RoPE + QK-Norm + LayerScale + BatchNorm** Macaron **Conformer** blocks (`31.83M` in `Large`, `36.32M` in `V2-Large`, and `64.38M` in `XL`: `base_channels = 80, (3, 4, 8, 3), 4 x 640-D` Conformer blocks).
   - `SE-ResNet-34` (`24.55M`), `Conformer-Large` (`22.01M–22.58M`), and mask-aware running-statistics `BatchNorm` `ECAPA-TDNN-Large` (`c = 1024`, `14.86M`) provide matched multi-backbone baselines.
2. **`Context-ATP`, `Hybrid-PFAS`, `Sub-Center ArcFace + Inter-TopK` & `Clean-K3 LMFT + SWA + Exact BN` (`flaxspeaker/pooling.py`, `flaxspeaker/losses.py`, `flaxspeaker/neural_net.py`)**:
   - `Context-ATP` (`catp`) conditions `16` channel-subspace sigmoid gates on `[h_t ; mu_valid ; sigma_valid]` + `BN-Neck`. `Hybrid-PFAS` (`hybrid_pfas`) concatenates the frozen `256-D` `catp` cosine slice (`emb[:256]`) with an episodic `8`-key `PFAS-SN` head (`emb[256:]`) scored via `(1 - alpha)*cos + alpha*PFAS`.
   - `Sub-Center ArcFace` (`K = 3`) + `Inter-TopK` (`K = 5, m = 0.06`) + `Nesterov SGD` (`decay_class_weights = True`) + narrowband/tilt `SpecAugment` trains Stage-1, followed by `Clean-K3 LMFT` (`prune_class_weights_for_clean_lmft` removing `@sp0.9/@sp1.1` self-impostors), `soup_checkpoints` (SWA), and `recompute_clean_batch_stats`.
3. **Top-300 `AS-Norm` & Cohort-Aware `QMF-v2` Score Calibration (`flaxspeaker/scoring.py`)**:
   - Vectorized Top-300 impostor cohort normalization (`as_norm_score_matrix`) and 9-feature cohort-aware `QualityMeasureCalibrator` fitted strictly on disjoint validation trials.

---

## 5. Study 5: Universal Multi-Domain Neural Backbones (`4,600` Steps on 3-Dataset Mix)

<!-- BEGIN STUDY_5_TABLES -->
### 5.1 Universal Backbones — 1-Utterance Verification Results

| Hugging Face Repository | Backbone (`Pooling`) | Params | LibriSpeech EER (%) [95% CI] | CN-Celeb2 EER (%) [95% CI] | VoxCeleb1 EER (%) [95% CI] | Universal Macro-Avg EER (%) | Universal Pooled EER (%) [95% CI] | Pooled ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`wq2012/univ_resnet_small_ge2e`](https://huggingface.co/wq2012/univ_resnet_small_ge2e)** | `resnet` (`asp`) | 2,239,922 | 11.03% [9.80, 12.05] | 18.47% [16.87, 19.72] | 21.45% [19.70, 23.50] | 16.98% | 16.79% [15.97, 17.49] | 0.9138 |
| **[`wq2012/univ_conformer_small_ge2e`](https://huggingface.co/wq2012/univ_conformer_small_ge2e)** | `conformer` (`atp`) | 2,029,894 | 13.47% [12.33, 14.87] | 19.40% [17.87, 20.77] | 20.85% [18.97, 22.40] | 17.91% | 17.54% [16.76, 18.42] | 0.9027 |
| **[`wq2012/univ_ecapa_tdnn_small_ge2e`](https://huggingface.co/wq2012/univ_ecapa_tdnn_small_ge2e)** | `ecapa_tdnn` (`asp`) | 1,684,418 | 12.60% [11.27, 13.78] | 19.93% [18.43, 21.37] | 21.10% [19.12, 22.70] | 17.88% | 17.62% [16.86, 18.52] | 0.9025 |
| **[`wq2012/univ_transformer_small_ge2e`](https://huggingface.co/wq2012/univ_transformer_small_ge2e)** | `transformer` (`atp`) | 1,239,622 | 13.63% [12.38, 14.95] | 21.43% [19.87, 22.92] | 21.55% [19.70, 23.35] | 18.87% | 18.73% [17.96, 19.75] | 0.8933 |
| **[`wq2012/univ_lstm_small_ge2e`](https://huggingface.co/wq2012/univ_lstm_small_ge2e)** | `lstm` (`asp`) | 1,710,914 | 14.17% [12.88, 15.40] | 21.73% [20.20, 23.18] | 21.10% [18.82, 22.61] | 19.00% | 19.14% [18.28, 20.01] | 0.8917 |
| **[`wq2012/univ_mamba_small_ge2e`](https://huggingface.co/wq2012/univ_mamba_small_ge2e)** | `mamba` (`asp`) | 1,028,674 | 16.23% [14.77, 17.64] | 21.37% [19.92, 22.75] | 20.95% [19.10, 22.95] | 19.52% | 19.57% [18.82, 20.46] | 0.8865 |

### 5.2 Universal Backbones — 3-Utterance Multi-Enrollment Verification Results

| Hugging Face Repository | Backbone (`Pooling`) | LibriSpeech 3-Utt EER (%) | CN-Celeb2 3-Utt EER (%) | VoxCeleb1 3-Utt EER (%) | Universal Macro-Avg 3-Utt EER (%) | Universal Pooled 3-Utt EER (%) [95% CI] | Macro 3-Utt minDCF@0.01 | Macro 3-Utt ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`wq2012/univ_resnet_small_ge2e`](https://huggingface.co/wq2012/univ_resnet_small_ge2e)** | `resnet` (`asp`) | 5.70% | 12.70% | 17.90% | 12.10% | 12.57% [11.13, 13.43] | 0.8053 | 0.9435 |
| **[`wq2012/univ_conformer_small_ge2e`](https://huggingface.co/wq2012/univ_conformer_small_ge2e)** | `conformer` (`atp`) | 9.20% | 16.30% | 16.40% | 13.97% | 13.87% [12.55, 15.20] | 0.8227 | 0.9364 |
| **[`wq2012/univ_ecapa_tdnn_small_ge2e`](https://huggingface.co/wq2012/univ_ecapa_tdnn_small_ge2e)** | `ecapa_tdnn` (`asp`) | 8.60% | 15.40% | 18.00% | 14.00% | 14.07% [12.77, 15.15] | 0.8473 | 0.9358 |
| **[`wq2012/univ_lstm_small_ge2e`](https://huggingface.co/wq2012/univ_lstm_small_ge2e)** | `lstm` (`asp`) | 9.60% | 16.20% | 17.30% | 14.37% | 14.87% [13.73, 16.20] | 0.9040 | 0.9275 |
| **[`wq2012/univ_transformer_small_ge2e`](https://huggingface.co/wq2012/univ_transformer_small_ge2e)** | `transformer` (`atp`) | 10.10% | 16.50% | 16.60% | 14.40% | 14.87% [13.43, 15.93] | 0.8613 | 0.9325 |
| **[`wq2012/univ_mamba_small_ge2e`](https://huggingface.co/wq2012/univ_mamba_small_ge2e)** | `mamba` (`asp`) | 12.20% | 18.00% | 17.40% | 15.87% | 16.57% [15.16, 17.73] | 0.9180 | 0.9182 |
<!-- END STUDY_5_TABLES -->

---

## 6. Study 6: Universal Multi-Domain Losses & Scoring (`Conformer-Small`, `4,600` Steps)

<!-- BEGIN STUDY_6_TABLES -->
### 6.1 Universal Losses & Scoring — 1-Utterance Verification

| Hugging Face Repository | Loss Function | Scoring | Pooling | LibriSpeech EER (%) | CN-Celeb2 EER (%) | VoxCeleb1 EER (%) | Macro-Avg 1-Utt EER (%) | Pooled 1-Utt EER (%) [95% CI] | Macro 1-Utt minDCF@0.01 | Pooled 1-Utt ROC-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`wq2012/univ_conformer_small_cosface`](https://huggingface.co/wq2012/univ_conformer_small_cosface)** | `cosface` | `cosine` | `atp` | 7.67% | 16.73% | 17.05% | 13.82% | 13.94% [13.19, 14.82] | 0.7159 | 0.9391 |
| **[`wq2012/univ_conformer_small_sphereface`](https://huggingface.co/wq2012/univ_conformer_small_sphereface)** | `sphereface` | `cosine` | `atp` | 8.00% | 17.00% | 18.40% | 14.47% | 14.20% [13.53, 15.03] | 0.7021 | 0.9359 |
| **[`wq2012/univ_conformer_small_arcface`](https://huggingface.co/wq2012/univ_conformer_small_arcface)** | `arcface` | `cosine` | `atp` | 8.27% | 16.93% | 18.05% | 14.42% | 14.80% [13.93, 15.47] | 0.6943 | 0.9381 |
| **[`wq2012/univ_conformer_small_ge2e_contrast`](https://huggingface.co/wq2012/univ_conformer_small_ge2e_contrast)** | `ge2e_contrast` | `cosine` | `atp` | 10.00% | 18.63% | 19.25% | 15.96% | 16.56% [15.84, 17.44] | 0.7788 | 0.9168 |
| **[`wq2012/univ_conformer_small_ge2e`](https://huggingface.co/wq2012/univ_conformer_small_ge2e)** | `ge2e_softmax` | `cosine` | `atp` | 13.47% | 19.40% | 20.85% | 17.91% | 17.54% [16.76, 18.42] | 0.9139 | 0.9027 |
| **[`wq2012/univ_conformer_small_pfas`](https://huggingface.co/wq2012/univ_conformer_small_pfas)** | `extended_set_softmax` | `pfas` | `pfas` | 11.73% | 20.93% | 19.45% | 17.37% | 17.60% [16.80, 18.50] | 0.8726 | 0.9066 |
| **[`wq2012/univ_conformer_small_pfas_ge2e`](https://huggingface.co/wq2012/univ_conformer_small_pfas_ge2e)** | `ge2e_softmax` | `pfas` | `pfas` | 12.57% | 20.60% | 20.40% | 17.86% | 18.31% [17.46, 19.18] | 0.8347 | 0.9053 |
| **[`wq2012/univ_conformer_small_ext_softmax`](https://huggingface.co/wq2012/univ_conformer_small_ext_softmax)** | `extended_set_softmax` | `cosine` | `atp` | 13.03% | 20.80% | 21.50% | 18.44% | 18.61% [17.79, 19.46] | 0.9206 | 0.8972 |
| **[`wq2012/univ_conformer_small_dr_vectors`](https://huggingface.co/wq2012/univ_conformer_small_dr_vectors)** | `extended_set_softmax` | `dr_vector` | `atp` | 13.43% | 21.93% | 20.60% | 18.66% | 19.43% [18.66, 20.35] | 0.9531 | 0.8937 |
| **[`wq2012/univ_conformer_small_triplet`](https://huggingface.co/wq2012/univ_conformer_small_triplet)** | `triplet` | `cosine` | `atp` | 20.70% | 24.87% | 22.30% | 22.62% | 23.23% [22.37, 24.20] | 0.9720 | 0.8556 |

### 6.2 Universal Losses & Scoring — 3-Utterance Multi-Enrollment Verification

| Hugging Face Repository | Loss Function | Scoring | LibriSpeech 3-Utt EER (%) | CN-Celeb2 3-Utt EER (%) | VoxCeleb1 3-Utt EER (%) | Macro-Avg 3-Utt EER (%) | Pooled 3-Utt EER (%) [95% CI] | Macro 3-Utt minDCF@0.01 | Pooled 3-Utt ROC-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`wq2012/univ_conformer_small_cosface`](https://huggingface.co/wq2012/univ_conformer_small_cosface)** | `cosface` | `cosine` | 3.80% | 11.90% | 11.80% | 9.17% | 9.67% [8.73, 10.85] | 0.5180 | 0.9690 |
| **[`wq2012/univ_conformer_small_arcface`](https://huggingface.co/wq2012/univ_conformer_small_arcface)** | `arcface` | `cosine` | 4.60% | 12.60% | 12.30% | 9.83% | 10.10% [8.96, 11.23] | 0.6440 | 0.9661 |
| **[`wq2012/univ_conformer_small_sphereface`](https://huggingface.co/wq2012/univ_conformer_small_sphereface)** | `sphereface` | `cosine` | 4.20% | 12.00% | 14.20% | 10.13% | 11.07% [9.85, 12.07] | 0.5100 | 0.9645 |
| **[`wq2012/univ_conformer_small_ge2e_contrast`](https://huggingface.co/wq2012/univ_conformer_small_ge2e_contrast)** | `ge2e_contrast` | `cosine` | 6.90% | 14.10% | 16.00% | 12.33% | 12.67% [11.26, 13.80] | 0.6440 | 0.9511 |
| **[`wq2012/univ_conformer_small_ge2e`](https://huggingface.co/wq2012/univ_conformer_small_ge2e)** | `ge2e_softmax` | `cosine` | 9.20% | 16.30% | 16.40% | 13.97% | 13.87% [12.55, 15.20] | 0.8227 | 0.9385 |
| **[`wq2012/univ_conformer_small_pfas`](https://huggingface.co/wq2012/univ_conformer_small_pfas)** | `extended_set_softmax` | `pfas` | 8.10% | 18.80% | 16.20% | 14.37% | 14.70% [13.42, 16.02] | 0.7607 | 0.9364 |
| **[`wq2012/univ_conformer_small_ext_softmax`](https://huggingface.co/wq2012/univ_conformer_small_ext_softmax)** | `extended_set_softmax` | `cosine` | 9.00% | 16.30% | 16.40% | 13.90% | 14.93% [13.60, 16.30] | 0.7707 | 0.9344 |
| **[`wq2012/univ_conformer_small_dr_vectors`](https://huggingface.co/wq2012/univ_conformer_small_dr_vectors)** | `extended_set_softmax` | `dr_vector` | 10.20% | 16.40% | 16.90% | 14.50% | 15.13% [13.75, 16.33] | 0.7827 | 0.9324 |
| **[`wq2012/univ_conformer_small_pfas_ge2e`](https://huggingface.co/wq2012/univ_conformer_small_pfas_ge2e)** | `ge2e_softmax` | `pfas` | 9.80% | 17.90% | 16.40% | 14.70% | 15.53% [14.18, 16.88] | 0.7593 | 0.9315 |
| **[`wq2012/univ_conformer_small_triplet`](https://huggingface.co/wq2012/univ_conformer_small_triplet)** | `triplet` | `cosine` | 17.20% | 20.00% | 17.80% | 18.33% | 19.57% [18.10, 21.00] | 0.9213 | 0.8934 |
<!-- END STUDY_6_TABLES -->

---

## 7. Study 7: Model Capacity Scaling (`Tiny` vs. `Small` vs. `Base` vs. `Large`)

<!-- BEGIN STUDY_7_TABLE -->
| Hugging Face Repository | Train (`Steps`) | Backbone & Size | Params | LibriSpeech 1-Utt EER (%) | CN-Celeb2 1-Utt EER (%) | VoxCeleb1 1-Utt EER (%) | Macro-Avg 1-Utt EER (%) | Pooled 1-Utt EER (%) [95% CI] | Macro-Avg 3-Utt EER (%) | Pooled 3-Utt EER (%) [95% CI] |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`wq2012/univ_conformer_tiny_ge2e`](https://huggingface.co/wq2012/univ_conformer_tiny_ge2e)** | `universal` (`4,600`) | `conformer-tiny` | 693,126 | 12.10% | 18.73% | 20.60% | 17.14% | 16.93% [16.20, 17.73] | 13.07% | 13.03% [11.93, 14.33] |
| **[`wq2012/univ_conformer_small_ge2e`](https://huggingface.co/wq2012/univ_conformer_small_ge2e)** | `universal` (`4,600`) | `conformer-small` | 2,029,894 | 13.47% | 19.40% | 20.85% | 17.91% | 17.54% [16.76, 18.42] | 13.97% | 13.87% [12.55, 15.20] |
| **[`wq2012/univ_conformer_base_ge2e`](https://huggingface.co/wq2012/univ_conformer_base_ge2e)** | `universal` (`4,600`) | `conformer-base` | 4,551,558 | 12.83% | 19.53% | 21.90% | 18.09% | 17.90% [17.18, 18.74] | 13.77% | 14.40% [13.10, 15.70] |
| **[`wq2012/univ_ecapa_tdnn_tiny_ge2e`](https://huggingface.co/wq2012/univ_ecapa_tdnn_tiny_ge2e)** | `universal` (`4,600`) | `ecapa_tdnn-tiny` | 626,722 | 13.00% | 20.17% | 20.10% | 17.76% | 17.80% [16.91, 18.61] | 13.60% | 14.20% [12.82, 15.25] |
| **[`wq2012/univ_ecapa_tdnn_small_ge2e`](https://huggingface.co/wq2012/univ_ecapa_tdnn_small_ge2e)** | `universal` (`4,600`) | `ecapa_tdnn-small` | 1,684,418 | 12.60% | 19.93% | 21.10% | 17.88% | 17.62% [16.86, 18.52] | 14.00% | 14.07% [12.77, 15.15] |
| **[`wq2012/univ_ecapa_tdnn_base_ge2e`](https://huggingface.co/wq2012/univ_ecapa_tdnn_base_ge2e)** | `universal` (`4,600`) | `ecapa_tdnn-base` | 3,190,626 | 11.73% | 20.10% | 20.20% | 17.34% | 17.25% [16.46, 18.06] | 13.60% | 14.00% [12.67, 15.08] |
| **[`wq2012/ls_conformer_tiny_ge2e`](https://huggingface.co/wq2012/ls_conformer_tiny_ge2e)** | `librispeech` (`2,400`) | `conformer-tiny` | 693,126 | 11.07% | 26.00% | 20.90% | 19.32% | 19.76% [18.88, 20.69] | 15.37% | 15.73% [14.40, 17.12] |
| **[`wq2012/ls_conformer_small_ge2e`](https://huggingface.co/wq2012/ls_conformer_small_ge2e)** | `librispeech` (`2,400`) | `conformer-small` | 2,029,894 | 12.07% | 26.20% | 21.25% | 19.84% | 20.20% [19.28, 21.09] | 16.40% | 16.93% [15.40, 18.13] |
| **[`wq2012/ls_conformer_base_ge2e`](https://huggingface.co/wq2012/ls_conformer_base_ge2e)** | `librispeech` (`2,600`) | `conformer-base` | 4,551,558 | 12.13% | 27.30% | 21.10% | 20.18% | 20.32% [19.46, 21.19] | 16.63% | 16.73% [15.27, 18.00] |
| **[`wq2012/ls_ecapa_tdnn_tiny_ge2e`](https://huggingface.co/wq2012/ls_ecapa_tdnn_tiny_ge2e)** | `librispeech` (`2,400`) | `ecapa_tdnn-tiny` | 626,722 | 11.63% | 27.80% | 20.95% | 20.13% | 20.55% [19.68, 21.47] | 16.00% | 16.13% [15.00, 17.60] |
| **[`wq2012/ls_ecapa_tdnn_small_ge2e`](https://huggingface.co/wq2012/ls_ecapa_tdnn_small_ge2e)** | `librispeech` (`2,400`) | `ecapa_tdnn-small` | 1,684,418 | 11.37% | 26.47% | 21.10% | 19.64% | 20.05% [19.24, 20.93] | 15.10% | 15.77% [14.27, 16.85] |
| **[`wq2012/ls_ecapa_tdnn_base_ge2e`](https://huggingface.co/wq2012/ls_ecapa_tdnn_base_ge2e)** | `librispeech` (`2,600`) | `ecapa_tdnn-base` | 3,190,626 | 10.60% | 26.87% | 22.10% | 19.86% | 20.12% [19.29, 20.91] | 15.37% | 16.47% [15.07, 17.77] |
<!-- END STUDY_7_TABLE -->

---

## 8. Tier-2 Full-Data Universal & Diarization Flagships (Up to `24,110` Speakers), `SimAM-ERes2Conformer` Ablation, 16-Config PFAS Sweep & Score Fusion

### 8.1 Full-Data Universal & Diarization Flagships & Heterogeneous Score Fusion on Official Benchmarks (`full_data_flagship_results.json`)

<!-- BEGIN README_FLAGSHIP_TABLE -->
| Hugging Face Repository | Backbone / Head / Objective | Params | Steps | VoxCeleb1-O Official (`37,611` trials) Raw / AS-Norm / QMF EER (%) | CN-Celeb-E Official (`3.48M` trials) Single Raw / QMF / Multi-Enroll EER (%) | LibriSpeech `test-clean` (`10,000` trials) 1-Utt Raw / QMF / 3-Utt EER (%) | Controlled 3-Domain Pooled 1-Utt / 3-Utt EER (%) | Controlled Macro-Avg 1-Utt / 3-Utt EER (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wq2012/univ_full_conformer_large_dr_vectors`](https://huggingface.co/wq2012/univ_full_conformer_large_dr_vectors) | `conformer` (`large`) / `atp` / `extended_set_softmax` (`dr_vector`) | `22,171,529` | `16,000` | 2.58% / 2.51% / 2.36% | 12.89% / 11.83% / 11.12% | 2.04% / 1.84% / 0.70% | 5.97% / 2.97% (raw 2.97%) | 5.58% / 3.10% |
| [`wq2012/univ_full_conformer_large_pfas`](https://huggingface.co/wq2012/univ_full_conformer_large_pfas) | `conformer` (`large`) / `pfas` / `extended_set_softmax` (`pfas`) | `22,582,159` | `24,000` | 2.79% / 2.78% / 2.57% | 12.36% / 11.18% / 10.43% | 2.05% / 1.99% / 0.77% | 6.36% / 3.87% (raw 3.87%) | 5.72% / 3.47% |
| [`wq2012/univ_full_ecapa_c1024_arcface`](https://huggingface.co/wq2012/univ_full_ecapa_c1024_arcface) | `ecapa_tdnn` (`large`) / `asp` / `arcface` (`cosine`) | `14,856,832` | `81,000` | 2.54% / 2.45% / 2.29% | 12.63% / 11.51% / 10.82% | 2.07% / 1.55% / 0.47% | 7.10% / 4.07% (raw 4.07%) | 5.48% / 3.13% |
| [`wq2012/univ_full_conformer_large_arcface`](https://huggingface.co/wq2012/univ_full_conformer_large_arcface) | `conformer` (`large`) / `atp` / `arcface` (`cosine`) | `22,005,636` | `81,000` | 2.66% / 2.66% / 2.46% | 11.78% / 11.04% / 10.43% | 2.19% / 1.80% / 0.43% | 7.53% / 3.47% (raw 3.97%) | 5.53% / 2.60% |
| [`wq2012/univ_full_resnet34_arcface`](https://huggingface.co/wq2012/univ_full_resnet34_arcface) | `resnet` (`large`) / `stats` / `arcface` (`cosine`) | `24,551,472` | `81,000` | 1.81% / 1.73% / 1.60% | 10.48% / 10.26% / 9.79% | 1.22% / 1.04% / 0.23% | 5.81% / 2.97% (raw 2.97%) | 4.56% / 2.33% |
| [`wq2012/univ_full_eres2conformer_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_large) | `eres2conformer` (`large`) / `catp` / `subcenter_arcface` (`cosine`) | `31,834,352` | `93,000` | 0.84% / 0.85% / 0.71% | 7.83% / 7.45% / 6.72% | 0.72% / 0.65% / 0.40% | 4.30% / 2.30% (raw 2.30%) | 3.21% / 1.83% |
| [`wq2012/univ_full_eres2conformer_large_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_large_pfas) | `eres2conformer` (`large`) / `hybrid_pfas` / `extended_set_softmax` (`hybrid_pfas`) | `41,979,244` | `24,000` | 0.70% / 0.78% / 0.64% | 7.16% / 6.50% / 5.97% | 0.69% / 0.57% / 0.33% | **2.96%** / 1.73% (raw 1.73%) | **2.48%** / **1.27%** |
| [`wq2012/univ_full_eres2conformer_v2_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_large) | `eres2conformer` (`large`) / `catp` / `subcenter_arcface` (`cosine`) | `36,324,302` | `162,000` | 0.66% / 0.66% / 0.58% | 7.58% / 6.92% / 6.68% | 0.52% / 0.45% / **0.13%** | 4.35% / 2.27% (raw 2.27%) | 3.20% / 1.87% |
| [`wq2012/univ_full_eres2conformer_v2_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_pfas) | `eres2conformer` (`large`) / `hybrid_pfas` / `extended_set_softmax` (`hybrid_pfas`) | `46,469,194` | `24,000` | 0.73% / 0.78% / 0.66% | 6.82% / **6.25%** / **5.82%** | 0.77% / 0.56% / 0.37% | 3.40% / 1.87% (raw 1.87%) | 2.61% / 1.57% |
| [`wq2012/univ_full_eres2conformer_xl_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_pfas) | `eres2conformer` (`xl`) / `hybrid_pfas` / `extended_set_softmax` (`hybrid_pfas`) | `77,049,960` | `24,000` | 0.63% / 0.66% / 0.57% | 7.13% / 6.41% / 6.04% | 0.71% / 0.69% / 0.27% | 3.29% / 1.80% (raw 1.80%) | 2.69% / 1.53% |
| [`wq2012/univ_full_eres2conformer_xl`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl) | `eres2conformer` (`xl`) / `catp` / `subcenter_arcface` (`cosine`) | `64,376,300` | `145,000` | 0.44% / 0.47% / 0.40% | 8.04% / 7.37% / 7.06% | 0.52% / **0.34%** / **0.13%** | 4.20% / 2.30% (raw 2.30%) | 3.03% / 1.80% |
| [`wq2012/univ_full_eres2conformer_v2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_diar) | `eres2conformer` (`large`) / `catp` / `subcenter_arcface` (`cosine`) | `36,324,302` | `78,000` | 0.64% / 0.66% / 0.62% | 7.57% / 7.10% / 6.57% | 0.48% / 0.38% / 0.20% | 4.04% / 1.90% (raw 1.90%) | 3.04% / 1.57% |
| [`wq2012/univ_full_eres2conformer_xl_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar) | `eres2conformer` (`xl`) / `catp` / `subcenter_arcface` (`cosine`) | `64,376,300` | `162,000` | 0.57% / 0.60% / 0.52% | 7.55% / 7.23% / 6.48% | 0.77% / 0.54% / 0.20% | 4.16% / 2.07% (raw 2.07%) | 3.22% / 1.93% |
| [`wq2012/univ_full_eres2conformer_xl_diar_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_pfas) | `eres2conformer` (`xl`) / `hybrid_pfas` / `extended_set_softmax` (`hybrid_pfas`) | `77,049,960` | `24,000` | 0.50% / 0.58% / 0.48% | 7.02% / 6.50% / 6.00% | 0.50% / 0.38% / 0.20% | 3.38% / 1.83% (raw 1.83%) | 2.58% / 1.47% |
| [`wq2012/univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt) | `eres2conformer` (`xl`) / `catp` / `subcenter_arcface` (`cosine`) | `64,376,300` | `78,000` | 0.47% / 0.48% / **0.39%** | 7.99% / 7.32% / 6.82% | 0.44% / 0.35% / 0.23% | 3.88% / 2.13% (raw 2.13%) | 2.73% / 1.47% |
| [`wq2012/univ_full_eres2conformer_base_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_base_diar) | `eres2conformer` (`base`) / `catp` / `subcenter_arcface` (`cosine`) | `7,249,162` | `140,000` | 1.12% / 1.06% / 0.98% | 7.69% / 7.24% / 6.78% | 0.79% / 0.64% / 0.23% | 4.20% / 1.93% (raw 1.93%) | 2.99% / 1.67% |
| [`wq2012/univ_full_eres2conformer_xl_vox2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_vox2_diar) | `eres2conformer` (`xl`) / `catp` / `subcenter_arcface` (`cosine`) | `64,376,300` | `162,000` | 0.87% / 0.87% / 0.74% | 7.28% / 6.67% / 6.26% | 0.64% / 0.50% / 0.20% | 3.86% / **1.57%** (raw 1.57%) | 3.04% / 1.37% |
| **2-Way Score Fusion (`0.3·Conformer-L + 0.7·ECAPA-c1024`)** | Heterogeneous Cosine + AS-Norm + QMF | `36,862,468` | — | — / 2.20% / 2.01% | — / 10.44% / — | — / 1.62% / — | — | — |
| **3-Way Backbone Fusion (`0.25·Conf-L + 0.2·ECAPA + 0.55·ResNet-34`)** | 3-Architecture Cosine + AS-Norm + QMF | `61,413,940` | — | — / 1.62% / 1.43% | — / 9.37% / — | — / 1.14% / — | — | — |
| **4-Way Backbone Fusion (`0.02·Conf-L + 0.1·ECAPA + 0.2·ResNet-34 + 0.68·ERes2Conf`)** | 4-Architecture Cosine + AS-Norm + QMF | `93,248,292` | — | — / 0.85% / 0.69% | — / 7.62% / — | — / 0.74% / — | — | — |
| **6-Way Cosine Backbone Fusion (`Conf-L + ECAPA + ResNet-34 + ERes2Conf-L + V2-Large + XL`)** | 6-Backbone Pure Cosine + AS-Norm + QMF | `193,948,894` | — | — / 0.51% / 0.44% | — / 6.43% / — | — / 0.44% / — | — | — |
| **6-Way Flagship Fusion (`ERes2Conf Large/V2/XL Cosine + Large/V2/XL Hybrid-PFAS`)** | Heterogeneous 6-Way AS-Norm + QMF | `298,033,352` | — | — / 0.53% / 0.42% | — / **5.67%** / — | — / 0.44% / — | — | — |
| **4-Way 7-Corpus Diarization Fusion (`V2-Diar + XL-Diar + XL-Diar-Adapt + XL-Diar-PFAS`)** | 7-Corpus Cosine + Hybrid-PFAS QMF | `242,126,862` | — | — / **0.47%** / **0.40%** | — / 6.40% / 6.09% | — / 0.39% / **0.10%** | — | — |
| **6-Way Multi-Enroll Fusion** | Cosine AS-Norm + Frame-Level PFAS | `298,033,352` | — | — | — / — / **5.60%** (`AUC 0.9864`) | — / — / 0.33% (`AUC 1.0000`) | — | — |
<!-- END README_FLAGSHIP_TABLE -->

### 8.2 Root-Cause Diagnosis & Controlled 3-Arm `SimAM-ERes2Conformer` Ablation (`eres2conformer_ablation_results.json`)

Why did pure 1D `Conformer-Large` (`2.46%` VoxCeleb1-O QMF), `PFAS-SN` (`2.57%`), and `Dr-Vectors` (`2.36%`) underperform 2D `SE-ResNet-34` (`1.60%`) in `v0.5.0` despite Conformer's strong results in large-scale `~500k`-step regimes?
1. **Missing 2D Time-Frequency Inductive Bias**: A 1D linear + conv stem collapses all `80` log-Mel bins into a flat channel vector at layer 0, discarding local 2D translation equivariance along frequency-time formant trajectories and harmonic spacing (`MFA-Conformer` and `ERes2NetV2` preserve 2D spectro-temporal locality first).
2. **Optimizer & Classifier-Prototype Geometry**: Angular-margin classification across `36,579` speed-perturbed speaker classes benefits substantially from `Nesterov SGD` (`momentum = 0.9`) with decoupled weight decay (`1e-4`) applied to the `(36,579 × 3)` sub-center class-weight matrix (`decay_class_weights = True`), whereas `AdamW` without class-weight decay converges to higher-EER solutions.
3. **Global Angular Margin vs. Batch-Local Metric Fine-Tuning**: `PFAS-SN` and `Dr-Vectors` optimize pairwise scores within a `512`-utterance batch (`Extended-Set Softmax`), which improves short/controlled multi-domain generalization (`5.97%` Pooled 1-utt on `Dr-Vectors` vs. `7.53%` on `Conformer-Large`) but lacks global `36,579`-class angular repulsion on `VoxCeleb1-O` and `CN-Celeb-E`.

Before launching the `93,000`-step full-shard run, we verified both architectural and optimization hypotheses in a controlled `27,500`-step (`25,000` Stage-1 + `2,500` `5.0 s` LMFT, batch `512`) 3-arm TPU ablation: adding the 2 Macaron Conformer blocks on top of the 2D `SimAM-ERes2NetV2 + AFF` stem improves VoxCeleb1-O QMF EER from `1.85%` to **`1.61%`** (`-0.24 pp`) and Controlled Pooled 1/3-Utt EER from `6.56% / 3.87%` to **`6.14% / 3.50%`**, while switching `AdamW` to `Nesterov SGD` improves VoxCeleb1-O QMF EER from `1.90%` to **`1.61%`** (`-0.29 pp`) and CN-Celeb-E Single QMF / Multi-Enroll EER from `9.87% / 9.55%` to **`8.94% / 8.83%`**:

<!-- BEGIN ERES2CONF_ABLATION_TABLE -->
| Ablation Arm (`27,500` steps = `25k` Stage-1 + `2.5k` `5.0 s` LMFT, batch `512`) | Conformer Blocks | Optimizer | Params | VoxCeleb1-O Raw / AS-Norm / QMF EER (%) | CN-Celeb-E Single Raw / QMF / Multi-Enroll EER (%) | LibriSpeech `test-clean` 1-Utt Raw / QMF / 3-Utt EER (%) | Controlled Pooled 1/3-Utt EER (%) | Controlled Macro 1/3-Utt EER (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`eres2conformer_catp_sgd`** | `2` | `sgd` | `31,834,352` | 1.83% / 1.69% / **1.61%** | 10.21% / **8.94%** / **8.83%** | 1.37% / **1.01%** / **0.23%** | **6.14%** / **3.50%** | **4.31%** / **2.77%** |
| `eres2net_noconf_catp_sgd` | `0` | `sgd` | `20,846,816` | 2.04% / 1.95% / 1.85% | 10.62% / 9.20% / 8.97% | 1.56% / 1.16% / 0.33% | 6.56% / 3.87% | 4.57% / 2.77% |
| `eres2conformer_catp_adamw` | `2` | `adamw` | `31,834,352` | 2.19% / 2.09% / 1.90% | 11.10% / 9.87% / 9.55% | 1.57% / 1.19% / 0.43% | 6.53% / 4.17% | 4.73% / 2.73% |
<!-- END ERES2CONF_ABLATION_TABLE -->

### 8.2b Controlled `v0.7.0` 7-Arm Ablation & Full-Corpus Horizon Crossover (`v070_ablation_results.json`)

To systematically improve upon `univ_full_eres2conformer_large` (`0.71%` VoxCeleb1-O QMF, `6.72%` CN-Celeb-E Multi-Enroll), we first ran a controlled 7-arm `33,000`-step TPU ablation (`113` shards / `1.26M` clean utterances) isolating `Clean-K3` vs. `Medoid K=1` Stage-2 LMFT, SWA + exact population `BatchNorm` + `QMF-v2`, `Inter-TopK` (`K=5, m=0.06`) + narrowband/spectral-tilt `SpecAugment`, `2D-fwSE + 3-Stage MFA` (`V2-Large`), `XL-64M`, and frozen-trunk `Hybrid-PFAS`. We then ran matched `145`-shard (`1,708,852` clean utterances / `4,345,181` augmented items) long-horizon comparisons (`162,000` steps on `V2-Large` and `145,000` steps on `XL-64M`), selecting between `Clean` (`0 / 0 / 0`) and `InterAug` strictly by held-out `universal_full_val` EER:

<!-- BEGIN V070_ABLATION_TABLE -->
| Controlled `v0.7.0` Arm (`113` Shards / `1.26M` Clean Utts, TPU, Batch `512`) | Params | Steps | VoxCeleb1-O Raw / AS-Norm / QMF EER (%) | CN-Celeb-E Single Raw / QMF / Multi-Enroll EER (%) | LibriSpeech `test-clean` 1-Utt Raw / QMF / 3-Utt EER (%) | Controlled Pooled 1/3-Utt EER (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Base `ERes2Conf-L` (`33k` = `30k` + `3k` unpruned LMFT) | `31,834,352` | `33,000` | 1.20% / 1.19% / 1.07% | 7.42% / 6.80% / 6.47% | 0.99% / 0.78% / 0.27% | 4.03% / 2.00% |
| 2. `+ Medoid K=1` collapse (`33k`, collapses intra-spk modes) | `31,834,352` | `33,000` | 1.47% / 1.34% / 1.25% | 9.88% / 8.96% / 8.49% | 1.19% / 0.72% / 0.17% | 5.14% / 2.90% |
| 3. `+ Clean-K3 LMFT + SWA + Exact BN + QMF-v2` (`33k`) | `31,834,352` | `33,000` | 1.07% / 1.07% / 0.99% | 7.55% / 6.86% / 6.56% | 0.90% / 0.57% / 0.23% | 4.78% / 2.70% |
| 4. `+ Inter-TopK (K=5, 0.06) + NB/Tilt` at short `33k` horizon | `31,834,352` | `33,000` | 1.17% / 1.14% / 1.07% | 7.62% / 7.18% / 6.72% | 0.82% / 0.69% / 0.30% | 4.15% / 2.00% |
| 5. `V2-Large` (`2D-fwSE + 3-Stage MFA + 3x Conf`, `33k` Clean) | `36,324,302` | `33,000` | 1.17% / 1.18% / 1.04% | 7.59% / 7.00% / 6.79% | 0.99% / 0.65% / 0.17% | 4.60% / 2.50% |
| 6. `XL-64M` (`C=80, (3,4,8,3), 4x640D Conf`, `28k` Clean) | `64,376,300` | `33,000` | 1.18% / 1.16% / 1.08% | 7.37% / 7.04% / 6.52% | 0.93% / 0.78% / 0.13% | 4.04% / 2.17% |
| 7. `+ Hybrid-PFAS` (`20k` episodes on frozen `Large` trunk) | `41,979,244` | `12,000` | 0.78% / 0.84% / 0.67% | 7.31% / 7.11% / 6.58% | 0.74% / 0.60% / 0.43% | 3.74% / 2.17% |
<!-- END V070_ABLATION_TABLE -->

<!-- BEGIN V070_HORIZON_TABLE -->
| Full-Corpus Long-Horizon Run (`145` Shards / `1.71M` Clean Utts / `4.35M` Items) | Steps | Final Train Loss | Held-Out Val 1-Utt / Composite EER (%) | VoxCeleb1-O Raw / AS-Norm / QMF EER (%) | CN-Celeb-E Single QMF / Multi-Enroll EER (%) | LibriSpeech 1-Utt QMF / 3-Utt EER (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2-Large` (`36.32M`) — Clean Recipe (`0 / 0 / 0`) | `162,000` | `2.2003` | 3.33% / 3.07% | 0.63% / 0.63% / 0.55% | 6.78% / 6.42% | 0.47% / 0.30% |
| **`V2-Large` (`36.32M`) — `InterAug` (`K=5, m=0.06, NB 0.20, Tilt 0.25`) [Val Winner]** | `162,000` | `1.4795` | **3.27% / 2.87%** | **0.66% / 0.66% / 0.58%** | 6.92% / 6.68% | 0.45% / 0.13% |
| `XL-64M` (`64.38M`) — Clean Recipe (`0 / 0 / 0`) | `145,000` | `1.0094` | 4.83% / 4.02% | 0.59% / 0.48% / 0.47% | 7.63% / 7.15% | 0.36% / 0.27% |
| **`XL-64M` (`64.38M`) — `InterAug` (`K=5, m=0.06, NB 0.20, Tilt 0.25`) [Val Winner]** | `145,000` | `1.6188` | **3.40% / 3.23%** | **0.44% / 0.47% / 0.40%** | 7.37% / 7.06% | 0.34% / 0.13% |
<!-- END V070_HORIZON_TABLE -->

### 8.3 Wide 16-Candidate `PFAS` Hyperparameter Sweep (`pfas_hparam_sweep.json`)

<!-- BEGIN PFAS_SWEEP_TABLE -->
| Rank | PFAS Candidate | Attention (`K × (d_k, d_v)`) | Output Dim | Anchor (`λ_loc`) | Loss (`Pure`) | Params | Val 1-Utt EER (%) [95% CI] | Val 3-Utt EER (%) [95% CI] | Composite Val EER (%) |
| :---: | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | `pfas_paper_atpffn_k16_d32_v64_ln` | `atp_ffn` (`16×(32,64)`) | `1536` | `False` | `extended_set_softmax` (`False`) | `7,312,327` | **13.33%** [12.16, 14.77] | **11.00%** [9.60, 12.60] | **12.17%** |
| 2 | `pfas_paper_atpffn_k8_d32_v128_ln` | `atp_ffn` (`8×(32,128)`) | `1280` | `False` | `extended_set_softmax` (`False`) | `7,246,535` | 13.93% [12.85, 15.40] | 11.53% [9.96, 13.07] | 12.73% |
| 3 | `pfas_paper_atpffn_k32_d16_v48_pure` | `atp_ffn` (`32×(16,48)`) | `2048` | `False` | `extended_set_softmax` (`True`) | `7,443,911` | 14.00% [12.78, 15.43] | 11.67% [10.00, 13.17] | 12.83% |
| 4 | `pfas_sn_k8_d32_v128_anchor025` | `shared_nonlinear` (`8×(32,128)`) | `1280` | `True` (`0.25`) | `extended_set_softmax` (`False`) | `7,403,471` | 14.07% [12.85, 15.42] | 12.27% [10.60, 13.77] | 13.17% |
| 5 | `pfas_local050_k8_d32_v96_pureext` | `shared_nonlinear` (`8×(32,96)`) | `1024` | `True` (`0.50`) | `extended_set_softmax` (`True`) | `7,313,071` | 13.77% [12.60, 15.13] | 12.67% [11.07, 14.27] | 13.22% |
| 6 | `pfas_unshared_k8_d32_v96_anchor035` | `unshared_nonlinear` (`8×(32,96)`) | `1024` | `True` (`0.35`) | `extended_set_softmax` (`False`) | `7,355,191` | 14.00% [12.82, 15.23] | 12.93% [11.20, 14.53] | 13.47% |
| 7 | `pfas_sn_k8_d32_v96_anchor025` | `shared_nonlinear` (`8×(32,96)`) | `1024` | `True` (`0.25`) | `extended_set_softmax` (`False`) | `7,313,071` | 14.27% [13.05, 15.47] | 12.67% [10.96, 14.34] | 13.47% |
| 8 | `pfas_pertestkey_k8_d32_v96_anchor025` | `shared_nonlinear` (`8×(32,96)`) | `1024` | `True` (`0.25`) | `extended_set_softmax` (`False`) | `7,313,071` | 14.70% [13.62, 16.13] | 12.27% [10.67, 13.60] | 13.48% |
| 9 | `pfas_sn_k32_d16_v48_anchor025` | `shared_nonlinear` (`32×(16,48)`) | `2048` | `True` (`0.25`) | `extended_set_softmax` (`False`) | `7,632,535` | 14.40% [13.13, 15.80] | 12.60% [11.13, 14.44] | 13.50% |
| 10 | `pfas_scale24_k8_d64_v96_anchor015` | `shared_nonlinear` (`8×(64,96)`) | `1280` | `True` (`0.15`) | `extended_set_softmax` (`False`) | `7,395,247` | 14.13% [12.87, 15.48] | 12.93% [11.33, 14.53] | 13.53% |
| 11 | `pfas_noanchor_k8_d32_v96_normkv` | `shared_nonlinear` (`8×(32,96)`) | `1024` | `False` | `extended_set_softmax` (`False`) | `7,080,907` | 14.60% [13.40, 16.10] | 12.67% [10.93, 14.40] | 13.63% |
| 12 | `pfas_ge2esoftmax_k8_d32_v96_anchor025` | `shared_nonlinear` (`8×(32,96)`) | `1024` | `True` (`0.25`) | `ge2e_softmax` (`False`) | `7,313,071` | 14.33% [13.16, 15.73] | 13.00% [11.43, 14.90] | 13.67% |
| 13 | `pfas_sn_k16_d16_v64_anchor025` | `shared_nonlinear` (`16×(16,64)`) | `1280` | `True` (`0.25`) | `extended_set_softmax` (`False`) | `7,388,055` | 14.57% [13.20, 15.78] | 12.87% [11.10, 14.27] | 13.72% |
| 14 | `pfas_outer_k8_d32_v96_anchor025` | `shared_nonlinear` (`8×(32,96)`) | `1024` | `True` (`0.25`) | `extended_set_softmax` (`False`) | `7,313,071` | 14.47% [13.37, 15.87] | 13.07% [11.27, 14.57] | 13.77% |
| 15 | `pfas_sn_k16_d32_v64_anchor035` | `shared_nonlinear` (`16×(32,64)`) | `1536` | `True` (`0.35`) | `extended_set_softmax` (`False`) | `7,470,231` | 14.53% [13.40, 15.93] | 13.60% [11.73, 14.97] | 14.07% |
| 16 | `pfas_sn_k4_d32_v128_anchor025` | `shared_nonlinear` (`4×(32,128)`) | `640` | `True` (`0.25`) | `extended_set_softmax` (`False`) | `7,197,515` | 14.80% [13.57, 16.13] | 13.87% [12.20, 15.77] | 14.33% |
<!-- END PFAS_SWEEP_TABLE -->

### 8.4 Overlap-Subtracted Diarization Speaker Verification & 7-Arm `v0.8.0` Adaptation Ablation (`v080_diarization_ablation_results.json`)

To bridge standard wideband speaker verification and real-world conversational/meeting diarization, [`flaxspeaker/diarization_prep.py`](flaxspeaker/diarization_prep.py) (`scripts/prepare_diarization_dataset.py`) subtracts multi-speaker overlap regions expanded by a `0.10 s` collar, merges intra-turn pauses `<= 0.30 s`, resamples `8 kHz -> 16 kHz`, and enforces strict recording- and speaker-disjoint splits across **Fisher** (`8 kHz` telephone), **CallHome** (`8 kHz` telephone), **AMI** (`16 kHz` meeting microphones), and **ICSI** (`16 kHz` tabletop meetings). Across `82,000` held-out test trials (`Within-Session`, `Standard`, and `0.8–2.0 s` `Short-Turn`), two-phase Classifier-Aligned Continual Adaptation (`XL-Diar-Adapt`, `3k` frozen-trunk prototype warm-up + `65k` 5-domain SGD + `10k` bimodal `Clean-K3 LMFT`) preserves wideband angular margins (`0.39%` vs. `0.52%` VoxCeleb1-O QMF on `162k`-step from-scratch `XL-Diar`), while keeping the `78k` `XL-Diar-Adapt` trunk `100%` frozen during episodic `Hybrid-PFAS` training (`XL-Diar-PFAS`, Arm 7 vs. unfrozen Arms 4–5) achieves **`3.93% / 4.96% / 5.98%`** 4-corpus macro within-session / standard / short-turn QMF EER while retaining **`0.48%`** VoxCeleb1-O QMF and **`6.00%`** CN-Celeb-E Multi-Enroll:

<!-- BEGIN DIARIZATION_SV_TABLE -->
| Model / Regime | Train Corpora (`Spks`) | VoxCeleb1-O QMF (%) | Fisher (Tel.) WS / Std / Short QMF (%) | CallHome (Tel.) WS / Std / Short QMF (%) | AMI (Meeting) WS / Std / Short QMF (%) | ICSI (Meeting) WS / Std / Short QMF (%) | 4-Corpus Macro WS / Std / Short QMF (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wq2012/univ_full_ecapa_c1024_arcface`](https://huggingface.co/wq2012/univ_full_ecapa_c1024_arcface) (Zero-Shot) | 3-Corpus (`12,193`) | 2.29% | 11.63% / 11.30% / 16.90% | 13.55% / 14.17% / 16.20% | 12.12% / 13.20% / 18.23% | 14.35% / 17.53% / 20.70% | 12.91% / 14.05% / 18.01% |
| [`wq2012/univ_full_resnet34_arcface`](https://huggingface.co/wq2012/univ_full_resnet34_arcface) (Zero-Shot) | 3-Corpus (`12,193`) | 1.60% | 9.89% / 8.70% / 14.29% | 10.97% / 12.42% / 14.78% | 8.91% / 11.11% / 13.43% | 11.47% / 14.07% / 16.02% | 10.31% / 11.57% / 14.63% |
| [`wq2012/univ_full_eres2conformer_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_large) (Zero-Shot) | 3-Corpus (`12,193`) | 0.71% | 8.41% / 7.41% / 13.29% | 8.53% / 9.52% / 12.90% | 7.25% / 8.30% / 10.23% | 9.65% / 11.80% / 13.82% | 8.46% / 9.26% / 12.56% |
| [`wq2012/univ_full_eres2conformer_v2_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_large) (Zero-Shot) | 3-Corpus (`12,193`) | 0.58% | 5.98% / 5.40% / 9.07% | 7.93% / 8.60% / 9.97% | 6.88% / 7.75% / 10.10% | 8.83% / 12.80% / 14.95% | 7.41% / 8.64% / 11.03% |
| [`wq2012/univ_full_eres2conformer_v2_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_pfas) (Zero-Shot) | 3-Corpus (`12,193`) | 0.66% | 5.25% / 4.61% / 7.58% | 6.68% / 7.13% / 8.18% | 5.33% / 6.80% / 8.60% | 7.05% / 9.78% / 11.38% | 6.08% / 7.08% / 8.93% |
| [`wq2012/univ_full_eres2conformer_xl_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_pfas) (Zero-Shot) | 3-Corpus (`12,193`) | 0.57% | 5.52% / 5.07% / 8.34% | 7.12% / 6.78% / 9.38% | 6.33% / 7.64% / 8.78% | 7.30% / 9.43% / 10.97% | 6.57% / 7.23% / 9.37% |
| [`wq2012/univ_full_eres2conformer_xl`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl) (Zero-Shot) | 3-Corpus (`12,193`) | 0.40% | 5.90% / 5.46% / 9.28% | 7.75% / 7.97% / 9.88% | 6.10% / 8.40% / 9.40% | 8.80% / 12.48% / 15.05% | 7.14% / 8.58% / 10.90% |
| **[`wq2012/univ_full_eres2conformer_v2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_diar)** (`v0.8.0`) | 7-Corpus (`24,110`) | 0.62% | 1.38% / 0.97% / 1.88% | 3.17% / 3.08% / 3.50% | 5.51% / 5.75% / 7.75% | 9.08% / 12.87% / 14.57% | 4.79% / 5.67% / 6.92% |
| **[`wq2012/univ_full_eres2conformer_xl_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar)** (`v0.8.0`) | 7-Corpus (`24,110`) | 0.52% | 1.24% / 0.92% / 1.30% | 2.43% / 2.47% / 3.20% | 6.36% / 6.89% / 8.85% | 10.07% / 14.03% / 15.10% | 5.03% / 6.08% / 7.11% |
| **[`wq2012/univ_full_eres2conformer_xl_diar_pfas`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_pfas)** (`v0.8.0`) | 7-Corpus (`24,110`) | 0.48% | 1.15% / 0.74% / 1.39% | 2.32% / 2.50% / 3.50% | 4.45% / 5.12% / 7.37% | 7.80% / 11.47% / 11.65% | **3.93%** / **4.96%** / **5.98%** |
| **[`wq2012/univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt)** (`v0.8.0`) | 7-Corpus (`24,110`) | **0.39%** | 1.31% / 0.93% / 1.68% | 2.88% / 2.85% / 3.55% | 5.40% / 5.90% / 8.20% | 8.47% / 12.28% / 12.75% | 4.51% / 5.49% / 6.54% |
| **[`wq2012/univ_full_eres2conformer_base_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_base_diar)** (`v0.9.0`, 0-Vox1) | 7-Corpus (`22,929`, 0-Vox1) | 0.98% | 1.76% / 1.46% / 2.25% | 3.38% / 3.50% / 4.65% | 6.12% / 7.05% / 9.95% | 9.67% / 13.40% / 13.95% | 5.23% / 6.35% / 7.70% |
| **[`wq2012/univ_full_eres2conformer_xl_vox2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_vox2_diar)** (`v0.9.0`, 0-Vox1) | 7-Corpus (`22,929`, 0-Vox1) | 0.74% | 1.15% / 0.91% / 1.44% | 3.07% / 2.70% / 3.62% | 5.91% / 6.35% / 8.73% | 9.63% / 12.90% / 15.30% | 4.94% / 5.71% / 7.27% |
| **4-Way 7-Corpus Score Fusion** | 7-Corpus (`24,110`) | 0.40% | 1.13% / 0.82% / 1.31% | 2.10% / 2.30% / 2.90% | 4.85% / 5.56% / 7.27% | 8.05% / 12.23% / 12.68% | 4.03% / 5.23% / 6.04% |
<!-- END DIARIZATION_SV_TABLE -->

<!-- BEGIN V080_ABLATION_TABLE -->
| `v0.8.0` 7-Corpus Adaptation / Hybrid-PFAS Arm | Steps | Trunk Regime | VoxCeleb1-O Raw / QMF (%) | CN-Celeb-E Multi-Enroll (%) | Fisher WS Raw / QMF (%) | AMI WS Raw / QMF (%) | 4-Corpus Macro WS / Std / Short QMF (%) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1. `XL-Diar-Adapt` (Gentle `lr=0.012`, `41k` steps) | `41,000` | Unfrozen SGD (`lr=0.012`) | 0.52% / 0.45% | 6.80% | 2.43% / 1.80% | 5.65% / 5.16% | 4.72% / 5.86% / 6.67% |
| **2. `XL-Diar-Adapt` (`lr=0.045`, `78k` = `3k + 65k + 10k` Bimodal LMFT) [Released]** | `78,000` | 3k Head Align + Unfrozen SGD (`0.045`) | 0.47% / 0.39% | 6.82% | 1.77% / 1.31% | 6.75% / 5.40% | 4.51% / 5.49% / 6.54% |
| 3. `XL-Diar` (`162k` = `150k + 12k` 100% From-Scratch) [Released] | `162,000` | 100% From-Scratch SGD (`lr=0.10`) | 0.57% / 0.52% | 6.48% | 1.60% / 1.24% | 8.69% / 6.36% | 5.03% / 6.08% / 7.11% |
| 4. `XL-Diar-PFAS` (`trunk_lr_mult=0.02`, `20k` ep.) | `20,000` | Jointly Unfrozen AdamW (`0.02×`) | 1.00% / 0.85% | 6.33% | 2.87% / 2.22% | 4.19% / 4.19% | 4.07% / 5.14% / 6.20% |
| 5. `XL-Diar-PFAS` (`trunk_lr_mult=0.004`, `15k` ep.) | `20,000` | Micro-Unfrozen AdamW (`0.004×`) | 0.92% / 0.83% | 6.90% | 3.54% / 2.38% | 4.97% / 4.42% | 4.09% / 5.14% / 6.24% |
| 6. `XL-Diar-PFAS` (`100%` Frozen on Gentle `41k` trunk, `20k` ep.) | `20,000` | 100% Frozen Trunk (`trunk_lr=0`) | 0.70% / 0.71% | 5.98% | 1.48% / 1.34% | 5.67% / 4.88% | 4.13% / 5.30% / 5.49% |
| **7. `XL-Diar-PFAS` (`100%` Frozen on `78k` `XL-Diar-Adapt` trunk) [Released]** | `24,000` | 100% Frozen Trunk (`trunk_lr=0`) | 0.50% / 0.48% | 6.00% | 1.21% / 1.15% | 5.51% / 4.45% | 3.93% / 4.96% / 5.98% |
<!-- END V080_ABLATION_TABLE -->

### 8.5 `v0.9.0` Strict Zero-Vox1 `VoxCeleb1-O / E / H`, End-to-End 4-Corpus NIST DER & Zero-JAX Dynamic ONNX

<!-- BEGIN V090_VOX1_OEH_TABLE -->
| Strict Zero-Vox1 Model (`22,929` Spks, `0` VoxCeleb1 Speakers) | VoxCeleb1-O (`37,611`) Raw / AS-Norm / QMF (`DCF@0.01`) | VoxCeleb1-E (`579,818`) Raw / AS-Norm (`DCF@0.01`) | VoxCeleb1-H (`550,894`) Raw / AS-Norm (`DCF@0.01`) |
| :--- | :---: | :---: | :---: |
| **[`wq2012/univ_full_eres2conformer_base_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_base_diar)** (`ERes2Conf-Base-Diar` (`7.25M`, 0-Vox1)) | 1.12% / 1.08% / **0.98%** QMF (`0.1364`) | 1.31% / **1.28%** (`0.1463`) | **2.30%** / 2.30% (`0.2144`) |
| **[`wq2012/univ_full_eres2conformer_xl_vox2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_vox2_diar)** (`ERes2Conf-XL-Vox2-Diar` (`64.38M`, 0-Vox1)) | 0.87% / 0.86% / **0.74%** QMF (`0.0910`) | 0.99% / **0.97%** (`0.1166`) | **1.76%** / 1.79% (`0.1728`) |
<!-- END V090_VOX1_OEH_TABLE -->

<!-- BEGIN V090_DER_TABLE -->
| Speaker Encoder (`flaxspeaker.diarization`, `59` sessions / `16.83 h`) | Training Regime | CallHome (`20`) | Fisher (`20`) | AMI (`16`) | ICSI (`3`) | 4-Corpus Macro Auto-K DER (%) | Macro Oracle-K DER (%) | Strict `0.00s` w/ Overlap (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wq2012/univ_full_conformer_large_arcface`](https://huggingface.co/wq2012/univ_full_conformer_large_arcface) | 3-Corpus (`12,193`) | 15.61% | 15.56% | 16.15% | 17.02% | 16.09% | 8.62% | 32.23% |
| [`wq2012/univ_full_ecapa_c1024_arcface`](https://huggingface.co/wq2012/univ_full_ecapa_c1024_arcface) | 3-Corpus (`12,193`) | 8.49% | 8.26% | 9.15% | 9.86% | 8.94% | 5.87% | 27.02% |
| [`wq2012/univ_full_resnet34_arcface`](https://huggingface.co/wq2012/univ_full_resnet34_arcface) | 3-Corpus (`12,193`) | 12.33% | 8.37% | 6.61% | 8.33% | 8.91% | 4.79% | 26.34% |
| [`wq2012/univ_full_eres2conformer_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_large) | 3-Corpus (`12,193`) | 12.16% | 3.11% | 4.65% | 9.93% | 7.46% | 4.33% | 25.18% |
| [`wq2012/univ_full_eres2conformer_v2_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_large) | 3-Corpus (`12,193`) | 5.86% | 1.18% | 3.55% | 8.20% | 4.70% | 3.70% | 22.25% |
| [`wq2012/univ_full_eres2conformer_xl`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl) | 3-Corpus (`12,193`) | 7.92% | 3.19% | 3.58% | 7.97% | 5.67% | 3.45% | 23.53% |
| [`wq2012/univ_full_eres2conformer_base_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_base_diar) | 7-Corpus (`22,929`, `7.25M`, 0-Vox1) | 1.44% | 0.48% | 4.50% | 6.47% | 3.22% | 3.75% | 20.59% |
| [`wq2012/univ_full_eres2conformer_v2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_diar) | 7-Corpus (`24,110`) | 1.27% | 0.50% | 1.54% | 5.41% | 2.18% | **3.36%** | 19.70% |
| [`wq2012/univ_full_eres2conformer_xl_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar) | 7-Corpus (`24,110`) | **1.20%** | **0.44%** | 3.30% | 18.81% | 5.94% | 4.35% | 22.59% |
| [`wq2012/univ_full_eres2conformer_xl_vox2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_vox2_diar) | 7-Corpus (`22,929`, 0-Vox1) | 1.29% | **0.44%** | 2.59% | 6.57% | 2.72% | 3.69% | 20.05% |
| [`wq2012/univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt) | 7-Corpus (`24,110`) | 1.35% | 0.49% | **1.48%** | **5.14%** | **2.12%** | 3.45% | 19.62% |
<!-- END V090_DER_TABLE -->

<!-- BEGIN V090_EDGE_TABLE -->
| Flagship Model (`VoxCeleb1-O`, `37,611` trials) | JAX Raw | TFLite 1-Win FP32 | TFLite Multi-Win FP32 / INT8 | Dynamic ONNX FP32 / INT8 | `cos(JAX, ONNX)` FP32 / INT8 | ONNX Size FP32 / INT8 | Bundled Zero-Vox1 QMF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wq2012/univ_full_ecapa_c1024_arcface`](https://huggingface.co/wq2012/univ_full_ecapa_c1024_arcface) | 2.54% | 5.84% | **2.95%** / 3.02% | **2.54%** / **2.56%** | `1.000000` / `0.9961` | 56.9 / **14.7 MB** | **2.27%** |
| [`wq2012/univ_full_resnet34_arcface`](https://huggingface.co/wq2012/univ_full_resnet34_arcface) | 1.81% | 4.26% | **2.07%** / 2.09% | **1.81%** / **1.78%** | `1.000000` / `0.9985` | 94.0 / **24.0 MB** | **1.57%** |
| [`wq2012/univ_full_eres2conformer_base_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_base_diar) | 1.12% | 2.73% | **1.41%** / 1.42% | **1.12%** / **1.14%** | `1.000000` / `0.9976` | 28.3 / **8.2 MB** | **0.96%** |
| [`wq2012/univ_full_eres2conformer_v2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_diar) | 0.64% | 1.91% | **0.87%** / 0.89% | **0.63%** / **0.65%** | `1.000000` / `0.9980` | 139.6 / **36.7 MB** | **0.61%** |
| [`wq2012/univ_full_eres2conformer_xl`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl) | 0.44% | 1.67% | **0.59%** / 0.60% | **0.44%** / **0.46%** | `1.000000` / `0.9975` | 246.8 / **63.9 MB** | **0.39%** |
| [`wq2012/univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt) | 0.47% | 1.58% | **0.69%** / 0.68% | **0.47%** / **0.49%** | `1.000000` / `0.9977` | 246.8 / **63.9 MB** | **0.39%** |
<!-- END V090_EDGE_TABLE -->

---

## 9. Studies 1–4: Complete Single-Domain Baselines Evaluated Across All 3 Domains

<!-- BEGIN README_SINGLE_TABLE -->
| Hugging Face Repository | Train Domain (`Steps`) | Backbone / Size | Pooling / Loss / Scoring | Params | LS 1-Utt / 3-Utt EER (%) | CN 1-Utt / 3-Utt EER (%) | VOX 1-Utt / 3-Utt EER (%) | Macro-Avg 1-Utt / 3-Utt EER (%) | Pooled 1-Utt / 3-Utt EER (%) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wq2012/ls_conformer_small_cosface`](https://huggingface.co/wq2012/ls_conformer_small_cosface) | `librispeech` (`2,400`) | `conformer` (`small`) | `atp` / `cosface` / `cosine` | `2,029,892` | **8.03%** / **4.10%** | 24.30% / 19.40% | 19.00% / 13.60% | 17.11% / 12.37% | 17.62% / 13.67% |
| [`wq2012/ls_conformer_small_arcface`](https://huggingface.co/wq2012/ls_conformer_small_arcface) | `librispeech` (`2,400`) | `conformer` (`small`) | `atp` / `arcface` / `cosine` | `2,029,892` | 8.13% / 4.20% | 21.80% / 18.20% | 17.65% / 13.60% | **15.86%** / 12.00% | **16.23%** / 12.40% |
| [`wq2012/ls_conformer_small_sphereface`](https://huggingface.co/wq2012/ls_conformer_small_sphereface) | `librispeech` (`2,400`) | `conformer` (`small`) | `atp` / `sphereface` / `cosine` | `2,029,892` | 8.40% / **4.10%** | 23.17% / 18.60% | **16.40%** / **12.80%** | 15.99% / **11.83%** | 16.60% / **12.13%** |
| [`wq2012/ls_conformer_small_ge2e_contrast`](https://huggingface.co/wq2012/ls_conformer_small_ge2e_contrast) | `librispeech` (`2,400`) | `conformer` (`small`) | `atp` / `ge2e_contrast` / `cosine` | `2,029,894` | 9.47% / 5.60% | 26.27% / 22.00% | 20.50% / 15.60% | 18.74% / 14.40% | 18.65% / 14.27% |
| [`wq2012/ls_resnet_small_ge2e`](https://huggingface.co/wq2012/ls_resnet_small_ge2e) | `librispeech` (`2,600`) | `resnet` (`small`) | `asp` / `ge2e_softmax` / `cosine` | `2,239,922` | 9.53% / 6.00% | 26.90% / 20.20% | 22.60% / 19.10% | 19.68% / 15.10% | 20.12% / 15.87% |
| [`wq2012/ls_ecapa_tdnn_base_ge2e`](https://huggingface.co/wq2012/ls_ecapa_tdnn_base_ge2e) | `librispeech` (`2,600`) | `ecapa_tdnn` (`base`) | `asp` / `ge2e_softmax` / `cosine` | `3,190,626` | 10.60% / 6.20% | 26.87% / 22.10% | 22.10% / 17.80% | 19.86% / 15.37% | 20.12% / 16.47% |
| [`wq2012/ls_conformer_tiny_ge2e`](https://huggingface.co/wq2012/ls_conformer_tiny_ge2e) | `librispeech` (`2,400`) | `conformer` (`tiny`) | `atp` / `ge2e_softmax` / `cosine` | `693,126` | 11.07% / 6.30% | 26.00% / 22.10% | 20.90% / 17.70% | 19.32% / 15.37% | 19.76% / 15.73% |
| [`wq2012/ls_conformer_small_pfas`](https://huggingface.co/wq2012/ls_conformer_small_pfas) | `librispeech` (`2,400`) | `conformer` (`small`) | `pfas` / `extended_set_softmax` / `pfas` | `2,162,187` | 11.20% / 7.80% | 26.87% / 23.80% | 22.05% / 18.00% | 20.04% / 16.53% | 20.43% / 16.67% |
| [`wq2012/ls_ecapa_tdnn_small_ge2e`](https://huggingface.co/wq2012/ls_ecapa_tdnn_small_ge2e) | `librispeech` (`2,400`) | `ecapa_tdnn` (`small`) | `asp` / `ge2e_softmax` / `cosine` | `1,684,418` | 11.37% / 6.10% | 26.47% / 21.10% | 21.10% / 18.10% | 19.64% / 15.10% | 20.05% / 15.77% |
| [`wq2012/ls_conformer_small_pfas_ge2e`](https://huggingface.co/wq2012/ls_conformer_small_pfas_ge2e) | `librispeech` (`2,400`) | `conformer` (`small`) | `pfas` / `ge2e_softmax` / `pfas` | `2,162,187` | 11.60% / 9.20% | 27.53% / 26.20% | 20.90% / 17.00% | 20.01% / 17.47% | 20.57% / 17.70% |
| [`wq2012/ls_ecapa_tdnn_tiny_ge2e`](https://huggingface.co/wq2012/ls_ecapa_tdnn_tiny_ge2e) | `librispeech` (`2,400`) | `ecapa_tdnn` (`tiny`) | `asp` / `ge2e_softmax` / `cosine` | `626,722` | 11.63% / 6.60% | 27.80% / 22.50% | 20.95% / 18.90% | 20.13% / 16.00% | 20.55% / 16.13% |
| [`wq2012/ls_conformer_small_ge2e`](https://huggingface.co/wq2012/ls_conformer_small_ge2e) | `librispeech` (`2,400`) | `conformer` (`small`) | `atp` / `ge2e_softmax` / `cosine` | `2,029,894` | 12.07% / 7.50% | 26.20% / 23.20% | 21.25% / 18.50% | 19.84% / 16.40% | 20.20% / 16.93% |
| [`wq2012/ls_conformer_base_ge2e`](https://huggingface.co/wq2012/ls_conformer_base_ge2e) | `librispeech` (`2,600`) | `conformer` (`base`) | `atp` / `ge2e_softmax` / `cosine` | `4,551,558` | 12.13% / 8.90% | 27.30% / 22.50% | 21.10% / 18.50% | 20.18% / 16.63% | 20.32% / 16.73% |
| [`wq2012/ls_conformer_small_dr_vectors`](https://huggingface.co/wq2012/ls_conformer_small_dr_vectors) | `librispeech` (`2,400`) | `conformer` (`small`) | `atp` / `extended_set_softmax` / `dr_vector` | `2,088,007` | 13.20% / 8.90% | 27.93% / 22.60% | 21.80% / 17.90% | 20.98% / 16.47% | 21.40% / 16.93% |
| [`wq2012/ls_transformer_small_ge2e`](https://huggingface.co/wq2012/ls_transformer_small_ge2e) | `librispeech` (`2,400`) | `transformer` (`small`) | `atp` / `ge2e_softmax` / `cosine` | `1,239,622` | 13.53% / 8.10% | 28.20% / 24.20% | 21.50% / 17.70% | 21.08% / 16.67% | 21.35% / 17.00% |
| [`wq2012/ls_lstm_small_ge2e`](https://huggingface.co/wq2012/ls_lstm_small_ge2e) | `librispeech` (`2,400`) | `lstm` (`small`) | `asp` / `ge2e_softmax` / `cosine` | `1,710,914` | 14.00% / 10.20% | 29.07% / 25.20% | 22.20% / 19.00% | 21.76% / 18.13% | 21.73% / 18.27% |
| [`wq2012/ls_conformer_small_ext_softmax`](https://huggingface.co/wq2012/ls_conformer_small_ext_softmax) | `librispeech` (`2,400`) | `conformer` (`small`) | `atp` / `extended_set_softmax` / `cosine` | `2,029,894` | 14.00% / 9.20% | 29.40% / 25.80% | 22.80% / 20.40% | 22.07% / 18.47% | 22.32% / 18.23% |
| [`wq2012/ls_mamba_small_ge2e`](https://huggingface.co/wq2012/ls_mamba_small_ge2e) | `librispeech` (`2,400`) | `mamba` (`small`) | `asp` / `ge2e_softmax` / `cosine` | `1,028,674` | 14.43% / 10.40% | 27.60% / 23.80% | 21.15% / 18.20% | 21.06% / 17.47% | 21.38% / 17.63% |
| [`wq2012/ls_conformer_small_triplet`](https://huggingface.co/wq2012/ls_conformer_small_triplet) | `librispeech` (`2,400`) | `conformer` (`small`) | `atp` / `triplet` / `cosine` | `2,029,892` | 17.87% / 14.20% | 32.10% / 28.70% | 20.55% / 17.60% | 23.51% / 20.17% | 24.15% / 20.50% |
| [`wq2012/cn_ecapa_tdnn_small_arcface`](https://huggingface.co/wq2012/cn_ecapa_tdnn_small_arcface) | `cnceleb2` (`1,800`) | `ecapa_tdnn` (`small`) | `asp` / `arcface` / `cosine` | `1,684,416` | 14.13% / 8.80% | **17.63%** / **13.00%** | 18.10% / 15.00% | 16.62% / 12.27% | 17.32% / 12.83% |
| [`wq2012/cn_conformer_small_ge2e`](https://huggingface.co/wq2012/cn_conformer_small_ge2e) | `cnceleb2` (`1,600`) | `conformer` (`small`) | `atp` / `ge2e_softmax` / `cosine` | `2,029,894` | 25.63% / 20.70% | 21.93% / 17.50% | 27.75% / 24.70% | 25.11% / 20.97% | 25.68% / 21.23% |
| [`wq2012/cn_conformer_small_pfas`](https://huggingface.co/wq2012/cn_conformer_small_pfas) | `cnceleb2` (`1,600`) | `conformer` (`small`) | `pfas` / `extended_set_softmax` / `pfas` | `2,162,187` | 25.57% / 22.40% | 22.20% / 20.70% | 28.45% / 26.80% | 25.41% / 23.30% | 27.65% / 25.47% |
| [`wq2012/cn_conformer_small_dr_vectors`](https://huggingface.co/wq2012/cn_conformer_small_dr_vectors) | `cnceleb2` (`1,600`) | `conformer` (`small`) | `atp` / `extended_set_softmax` / `dr_vector` | `2,088,007` | 29.47% / 23.40% | 24.53% / 20.80% | 28.00% / 26.10% | 27.33% / 23.43% | 28.91% / 25.57% |
| [`wq2012/vox_conformer_small_ge2e`](https://huggingface.co/wq2012/vox_conformer_small_ge2e) | `voxceleb1` (`1,000`) | `conformer` (`small`) | `atp` / `ge2e_softmax` / `cosine` | `2,029,894` | 20.00% / 15.20% | 29.83% / 29.60% | 20.50% / 16.00% | 23.44% / 20.27% | 23.64% / 20.70% |
| [`wq2012/vox_ecapa_tdnn_small_ext_softmax`](https://huggingface.co/wq2012/vox_ecapa_tdnn_small_ext_softmax) | `voxceleb1` (`1,000`) | `ecapa_tdnn` (`small`) | `asp` / `extended_set_softmax` / `cosine` | `1,684,418` | 19.83% / 16.80% | 30.97% / 30.00% | 22.40% / 16.80% | 24.40% / 21.20% | 25.10% / 21.73% |
<!-- END README_SINGLE_TABLE -->

---

## 10. Controlled Ablations, VoxCeleb1-O 10-Speaker Subset, Multi-Seed Stability, Matched-Data Controls & Step-0 Provenance

All tables in this section are generated directly from the JSON archives by `scripts/generate_report_tables.py`.

### VoxCeleb1-O 10-speaker subset (all 61 models)

Protocol: `veri_test2_10spk_subset_2500trials` — 2,500 trials (1,789 target / 711 impostor, 71.6% target), 937 utterances from 10 held-out speakers (`id10271`, `id10275`, `id10276`, `id10277`, `id10278`, `id10284`, `id10285`, `id10287`, `id10297`, `id10308`), VAD 26 dB (matched to training). **Not comparable to published VoxCeleb1-O numbers (see Section 8 for Official 37,611-trial VoxCeleb1-O).**

| Model | Subset EER (%) [95% CI] | minDCF@0.01 | ROC-AUC | Pooled 1-utt EER (%) |
| :--- | :---: | :---: | :---: | :---: |
| `univ_full_eres2conformer_large` | 0.15 [0.03, 0.42] | 0.0050 | 1.0000 | 4.30 |
| `univ_full_eres2conformer_xl_diar_adapt` | 0.25 [0.03, 0.45] | 0.0050 | 1.0000 | 3.88 |
| `univ_full_eres2conformer_xl` | 0.31 [0.15, 0.73] | 0.0123 | 0.9999 | 4.20 |
| `univ_full_eres2conformer_v2_diar` | 0.31 [0.15, 0.81] | 0.0101 | 1.0000 | 4.04 |
| `univ_full_eres2conformer_xl_vox2_diar` | 0.31 [0.15, 0.74] | 0.0184 | 0.9999 | 3.86 |
| `univ_full_eres2conformer_xl_diar_pfas` | 0.34 [0.15, 0.74] | 0.0089 | 0.9999 | 3.38 |
| `univ_full_eres2conformer_large_pfas` | 0.41 [0.14, 0.69] | 0.0106 | 0.9999 | 2.96 |
| `univ_full_eres2conformer_v2_large` | 0.41 [0.15, 0.98] | 0.0179 | 0.9999 | 4.35 |
| `univ_full_eres2conformer_xl_diar` | 0.43 [0.15, 0.74] | 0.0073 | 1.0000 | 4.16 |
| `univ_full_eres2conformer_v2_pfas` | 0.56 [0.32, 0.85] | 0.0162 | 0.9999 | 3.40 |
| `univ_full_eres2conformer_xl_pfas` | 0.84 [0.42, 1.21] | 0.0235 | 0.9998 | 3.29 |
| `univ_full_eres2conformer_base_diar` | 0.90 [0.45, 1.28] | 0.0447 | 0.9998 | 4.20 |
| `univ_full_resnet34_arcface` | 1.07 [0.78, 1.69] | 0.0721 | 0.9995 | 5.81 |
| `univ_full_ecapa_c1024_arcface` | 1.53 [1.08, 2.20] | 0.0576 | 0.9989 | 7.10 |
| `univ_full_conformer_large_dr_vectors` | 2.27 [1.77, 2.99] | 0.2544 | 0.9974 | 5.97 |
| `univ_full_conformer_large_arcface` | 2.37 [1.64, 2.89] | 0.1917 | 0.9979 | 7.53 |
| `univ_full_conformer_large_pfas` | 2.37 [1.65, 2.99] | 0.1213 | 0.9981 | 6.36 |
| `vox_conformer_small_ge2e` | 18.41 [16.71, 20.12] | 0.9676 | 0.8868 | 23.64 |
| `univ_conformer_small_cosface` | 18.69 [17.00, 20.23] | 0.7949 | 0.9087 | 13.94 |
| `univ_conformer_small_arcface` | 19.53 [17.83, 21.14] | 0.7390 | 0.9010 | 14.80 |
| `cn_ecapa_tdnn_small_arcface` | 19.81 [18.27, 21.81] | 0.8776 | 0.8851 | 17.32 |
| `univ_conformer_small_ge2e_contrast` | 20.19 [18.08, 21.90] | 0.9094 | 0.8822 | 16.56 |
| `univ_conformer_small_sphereface` | 20.55 [18.81, 22.29] | 0.8211 | 0.8944 | 14.20 |
| `ls_conformer_small_sphereface` | 20.80 [18.86, 22.67] | 0.9335 | 0.8900 | 16.60 |
| `ls_conformer_small_cosface` | 20.88 [19.09, 22.70] | 0.8759 | 0.8822 | 17.62 |
| `ls_conformer_small_arcface` | 21.11 [18.91, 22.85] | 0.8513 | 0.8873 | 16.23 |
| `vox_ecapa_tdnn_small_ext_softmax` | 21.58 [19.28, 23.36] | 0.9793 | 0.8804 | 25.10 |
| `univ_ecapa_tdnn_tiny_ge2e` | 22.46 [20.45, 24.17] | 0.8541 | 0.8667 | 17.80 |
| `ls_conformer_small_ge2e_contrast` | 22.52 [20.59, 24.22] | 0.8742 | 0.8610 | 18.65 |
| `univ_conformer_small_pfas` | 22.52 [20.73, 24.71] | 0.9542 | 0.8682 | 17.60 |
| `ls_conformer_small_triplet` | 22.64 [20.66, 24.67] | 0.9799 | 0.8527 | 24.15 |
| `univ_ecapa_tdnn_base_ge2e` | 22.64 [20.76, 24.38] | 0.9217 | 0.8690 | 17.25 |
| `univ_conformer_small_pfas_ge2e` | 23.36 [21.04, 25.23] | 0.9212 | 0.8638 | 18.31 |
| `ls_conformer_base_ge2e` | 23.45 [21.87, 25.73] | 0.9877 | 0.8449 | 20.32 |
| `univ_lstm_small_ge2e` | 23.45 [21.48, 25.52] | 0.9843 | 0.8569 | 19.14 |
| `univ_ecapa_tdnn_small_ge2e` | 23.85 [21.70, 25.63] | 0.9290 | 0.8584 | 17.62 |
| `univ_conformer_small_ge2e` | 23.86 [21.43, 25.75] | 0.9486 | 0.8513 | 17.54 |
| `ls_ecapa_tdnn_tiny_ge2e` | 23.96 [22.14, 25.78] | 0.9407 | 0.8489 | 20.55 |
| `univ_conformer_tiny_ge2e` | 23.96 [21.62, 25.74] | 0.9614 | 0.8547 | 16.93 |
| `ls_conformer_small_pfas_ge2e` | 23.97 [21.69, 26.11] | 0.9279 | 0.8487 | 20.57 |
| `univ_conformer_small_triplet` | 23.99 [22.09, 25.82] | 0.9916 | 0.8491 | 23.23 |
| `ls_conformer_small_pfas` | 24.02 [21.94, 25.73] | 0.8910 | 0.8450 | 20.43 |
| `ls_conformer_tiny_ge2e` | 24.02 [22.01, 25.91] | 0.9614 | 0.8433 | 19.76 |
| `univ_conformer_small_ext_softmax` | 24.04 [22.04, 25.78] | 0.9609 | 0.8543 | 18.61 |
| `univ_conformer_small_dr_vectors` | 24.11 [21.98, 26.24] | 0.9687 | 0.8627 | 19.43 |
| `univ_resnet_small_ge2e` | 24.23 [22.30, 26.60] | 0.8273 | 0.8524 | 16.79 |
| `ls_conformer_small_dr_vectors` | 24.30 [22.72, 26.14] | 0.9737 | 0.8431 | 21.40 |
| `ls_conformer_small_ge2e` | 24.32 [22.40, 26.70] | 0.9821 | 0.8393 | 20.20 |
| `ls_resnet_small_ge2e` | 24.38 [22.34, 26.12] | 0.9229 | 0.8405 | 20.12 |
| `univ_transformer_small_ge2e` | 24.45 [21.96, 26.22] | 0.9726 | 0.8473 | 18.73 |
| `univ_conformer_base_ge2e` | 24.48 [22.40, 26.54] | 0.9899 | 0.8523 | 17.90 |
| `ls_conformer_small_ext_softmax` | 24.52 [22.21, 26.09] | 0.9799 | 0.8389 | 22.32 |
| `univ_mamba_small_ge2e` | 24.63 [22.70, 26.85] | 0.9978 | 0.8425 | 19.57 |
| `ls_lstm_small_ge2e` | 24.91 [22.90, 27.03] | 0.9860 | 0.8341 | 21.73 |
| `ls_ecapa_tdnn_base_ge2e` | 25.00 [22.60, 26.74] | 0.9637 | 0.8442 | 20.12 |
| `ls_ecapa_tdnn_small_ge2e` | 25.09 [22.92, 27.08] | 0.9620 | 0.8393 | 20.05 |
| `ls_mamba_small_ge2e` | 25.22 [22.91, 27.08] | 0.9855 | 0.8419 | 21.38 |
| `ls_transformer_small_ge2e` | 26.44 [24.14, 28.73] | 0.9894 | 0.8301 | 21.35 |
| `cn_conformer_small_pfas` | 27.98 [25.87, 29.71] | 0.9726 | 0.8026 | 27.65 |
| `cn_conformer_small_ge2e` | 29.43 [27.51, 31.07] | 0.9687 | 0.7975 | 25.68 |
| `cn_conformer_small_dr_vectors` | 30.46 [28.49, 32.44] | 0.9748 | 0.7757 | 28.91 |

### Controlled ablations (`ablation_results.json`, `r2_seed_and_control_results.json`; § = matched converged v0.5.0 checkpoint in `benchmark_results.json`, 4,600 steps on Universal / 2,400 steps on LibriSpeech, seed 42, variable-length crops `T ~ U(90, 180)`)

| Variant | LS 1/3-utt | CN 1/3-utt | VOX 1/3-utt | Macro 1/3-utt | Pooled 1-utt [95% CI] / 3-utt |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Stratified batching: `within_domain_prob = 0.00` (pure cross-domain, 4,600 steps) | 14.33 / 8.20 | 19.77 / 16.90 | 22.10 / 17.60 | 18.73 / 14.23 | 18.98 [18.14, 19.90] / 15.27 |
| 1. Stratified batching: `within_domain_prob = 0.75` (default hybrid, 4,600 steps) § | 13.47 / 9.20 | 19.40 / 16.30 | 20.85 / 16.40 | 17.91 / 13.97 | 17.54 [16.76, 18.42] / 13.87 |
| 1. Stratified batching: `within_domain_prob = 1.00` (pure within-domain, 4,600 steps) | 11.47 / 7.20 | 20.00 / 15.50 | 20.90 / 16.00 | 17.46 / 12.90 | 17.44 [16.66, 18.32] / 13.27 |
| 2. Pure extended-set softmax (paper Eq. 2), cosine (4,600 steps) | 12.47 / 8.20 | 20.60 / 16.00 | 21.90 / 15.70 | 18.32 / 13.30 | 18.80 [17.99, 19.71] / 14.30 |
| 2. Blended extended-set softmax (FlaxSpeaker BXS variant), cosine (4,600 steps) § | 13.03 / 9.00 | 20.80 / 16.30 | 21.50 / 16.40 | 18.44 / 13.90 | 18.61 [17.79, 19.46] / 14.93 |
| 2. 3-term Dr-Vector variant (`[c, c^2, sqrt(max(c,0))]`) + pure extended-set (4,600 steps) | 13.40 / 8.10 | 21.77 / 16.60 | 21.75 / 16.70 | 18.97 / 13.80 | 19.32 [18.52, 20.24] / 14.80 |
| 2. 1-term down-scaled Dr-Vector variant + blended extended-set (4,600 steps) § | 13.43 / 10.20 | 21.93 / 16.40 | 20.60 / 16.90 | 18.66 / 14.50 | 19.43 [18.66, 20.35] / 15.13 |
| 2. 3-term Dr-Vector symmetric skip + blended extended-set (4,600 steps) | 12.90 / 9.10 | 20.73 / 16.40 | 22.55 / 16.80 | 18.73 / 14.10 | 18.80 [18.00, 19.74] / 14.50 |
| 2. Hybrid `ge2e_contrast` surrogate (4,600 steps) § | 10.00 / 6.90 | 18.63 / 14.10 | 19.25 / 16.00 | 15.96 / 12.33 | 16.56 [15.84, 17.44] / 12.67 |
| 2b. PFAS-SN `shared_nonlinear` + global ATP anchor (4,600 steps) § | 11.73 / 8.10 | 20.93 / 18.80 | 19.45 / 16.20 | 17.37 / 14.37 | 17.60 [16.80, 18.50] / 14.70 |
| 2b. PFAS-SN `shared_nonlinear` without global ATP anchor (4,600 steps) | 14.50 / 10.60 | 21.40 / 17.80 | 21.85 / 17.90 | 19.25 / 15.43 | 19.15 [18.38, 20.12] / 16.00 |
| 2b. PFAS-SN `dot` attention + global ATP anchor (4,600 steps) | 12.67 / 9.40 | 20.77 / 17.50 | 20.30 / 16.50 | 17.91 / 14.47 | 18.38 [17.55, 19.23] / 15.40 |
| 2b. PFAS-SN `maxpool` + global ATP anchor (4,600 steps) | 14.83 / 12.80 | 22.73 / 19.20 | 22.15 / 17.70 | 19.91 / 16.57 | 19.59 [18.74, 20.52] / 17.17 |
| 3. Variable crops `T ~ U(90, 180)` (4,600 steps), full-sequence (`<=500f`) eval § | 13.47 / 9.20 | 19.40 / 16.30 | 20.85 / 16.40 | 17.91 / 13.97 | 17.54 [16.76, 18.42] / 13.87 |
| 3. Fixed crops `T = 180` (4,600 steps), full-sequence (`<=500f`) eval | 12.40 / 7.80 | 18.47 / 14.10 | 20.75 / 16.70 | 17.21 / 12.87 | 17.09 [16.24, 17.94] / 12.93 |
| 3. Variable crops `T ~ U(90, 180)` (4,600 steps), short 1.0 s (`100f`) eval § | 18.73 / 12.80 | 25.60 / 21.30 | 26.50 / 21.70 | 23.61 / 18.60 | 23.44 [22.52, 24.34] / 18.67 |
| 3. Fixed crops `T = 180` (4,600 steps), short 1.0 s (`100f`) eval | 18.00 / 13.40 | 26.20 / 20.70 | 27.95 / 22.60 | 24.05 / 18.90 | 23.69 [22.76, 24.68] / 19.27 |
| 4. Horizon: 400 steps (own 400-step cosine schedule) | 23.57 / 19.60 | 26.47 / 24.00 | 21.45 / 18.80 | 23.83 / 20.80 | 24.25 [23.36, 25.31] / 21.27 |
| 4. Horizon: 800 steps (own 800-step cosine schedule) | 21.13 / 18.60 | 25.10 / 22.40 | 22.05 / 18.10 | 22.76 / 19.70 | 23.44 [22.49, 24.27] / 20.70 |
| 4. Horizon: 1,200 steps (own 1,200-step cosine schedule) | 21.60 / 17.80 | 25.03 / 22.10 | 20.60 / 17.20 | 22.41 / 19.03 | 23.16 [22.21, 24.04] / 19.43 |
| 4. Horizon: 2,400 steps (own 2,400-step cosine schedule) | 14.80 / 11.50 | 20.90 / 16.50 | 20.40 / 18.20 | 18.70 / 15.40 | 18.65 [17.84, 19.45] / 16.07 |
| 4. Horizon: 4,600 steps (`S_safe`, own 4,600-step cosine schedule) § | 13.47 / 9.20 | 19.40 / 16.30 | 20.85 / 16.40 | 17.91 / 13.97 | 17.54 [16.76, 18.42] / 13.87 |
| 5a. Mamba unidirectional on LibriSpeech (2,400 steps) § | 14.43 / 10.40 | 27.60 / 23.80 | 21.15 / 18.20 | 21.06 / 17.47 | 21.38 [20.43, 22.28] / 17.63 |
| 5a. Mamba bidirectional on LibriSpeech (2,400 steps) | 15.17 / 11.70 | 32.33 / 29.40 | 23.05 / 20.60 | 23.52 / 20.57 | 23.82 [22.93, 24.77] / 20.93 |
| 5b. Mamba unidirectional on Universal (4,600 steps) § | 16.23 / 12.20 | 21.37 / 18.00 | 20.95 / 17.40 | 19.52 / 15.87 | 19.57 [18.82, 20.46] / 16.57 |
| 5b. Mamba bidirectional on Universal (4,600 steps) | 14.13 / 10.80 | 21.33 / 18.10 | 20.65 / 17.30 | 18.71 / 15.40 | 18.94 [18.09, 19.73] / 15.83 |
| 6a. ECAPA-TDNN `BatchNorm` after activation (v0.5.0 default, 4,600 steps) § | 12.60 / 8.60 | 19.93 / 15.40 | 21.10 / 18.00 | 17.88 / 14.00 | 17.62 [16.86, 18.52] / 14.07 |
| 6a. ECAPA-TDNN `LayerNorm` before activation (legacy v0.4.0 order, 4,600 steps) | 14.27 / 10.70 | 20.37 / 18.00 | 20.15 / 16.60 | 18.26 / 15.10 | 18.32 [17.62, 19.26] / 15.30 |
| 6b. Frontend VAD 26 dB + peak AGC (default, 4,600 steps) § | 13.47 / 9.20 | 19.40 / 16.30 | 20.85 / 16.40 | 17.91 / 13.97 | 17.54 [16.76, 18.42] / 13.87 |
| 6b. Frontend VAD 26 dB without AGC (4,600 steps) | 8.27 / 5.00 | 18.90 / 11.60 | 19.90 / 15.60 | 15.69 / 10.73 | 15.46 [14.69, 16.25] / 11.47 |
| 6b. Frontend VAD 20 dB without AGC (4,600 steps) | 7.87 / 5.50 | 17.93 / 13.00 | 22.70 / 16.30 | 16.17 / 11.60 | 16.16 [15.23, 16.90] / 11.90 |
| 7. `icassp2018_ge2e_config(pure_paper_mode=True)` (3×768 LSTM + 256 proj, 4,600 steps) | 27.60 / 24.90 | 36.83 / 36.90 | 25.45 / 25.10 | 29.96 / 28.97 | 30.52 [29.49, 31.55] / 29.13 |
| 7. `interspeech2021_dr_vectors_config(pure_paper_mode=True)` (200+56 split, 3×256 LReLU, 4,600 steps) | 12.73 / 8.10 | 20.67 / 16.60 | 21.20 / 16.70 | 18.20 / 13.80 | 18.30 [17.53, 19.28] / 14.07 |
| 7. `odyssey2022_conformer_atp_config(pure_paper_mode=True)` (conv-before-MHSA, sin PE, ×2 subsample, 4,600 steps) | 15.07 / 12.30 | 20.70 / 17.30 | 21.60 / 18.90 | 19.12 / 16.17 | 18.98 [18.21, 19.90] / 16.27 |
| 7. `odyssey2022_pfas_config(pure_paper_mode=True)` (`atp_ffn`, 32 tied keys × (16+48), 4,600 steps) | 20.57 / 19.10 | 25.87 / 22.20 | 21.10 / 18.40 | 22.51 / 19.90 | 23.02 [22.12, 23.94] / 21.00 |

### Multi-seed stability at converged `S_safe` (`r2_seed_and_control_results.json`)

| Model (`Steps`) | Seeds | Pooled 1-utt EER per seed (%) | Pooled 1-utt mean ± sd | Macro 1-utt mean ± sd | LS 1-utt mean ± sd | Pooled 3-utt mean ± sd | Released seed-42 pooled / macro 1-utt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `univ_conformer_small_ge2e` (`4,600`) | 0, 1, 2 | 17.52 / 17.61 / 17.54 | 17.56 ± 0.05 | 17.67 ± 0.12 | 12.29 ± 0.39 | 13.84 ± 0.38 | 17.54 / 17.91 |
| `univ_ecapa_tdnn_small_ge2e` (`4,600`) | 0, 1, 2 | 17.40 / 17.96 / 17.56 | 17.64 ± 0.29 | 17.58 ± 0.35 | 12.03 ± 0.17 | 13.97 ± 0.20 | 17.62 / 17.88 |
| `ls_conformer_small_ge2e` (`2,400`) | 0, 1, 2 | 19.45 / 20.26 / 19.71 | 19.81 ± 0.41 | 19.69 ± 0.47 | 11.70 ± 0.66 | 16.19 ± 0.19 | 20.20 / 19.84 |

### Matched-data control (`r2_seed_and_control_results.json`)

| Training configuration | Steps | Speakers / utterances | LS 1-utt | CN 1-utt | VOX 1-utt | Macro 1-utt | Pooled 1-utt [95% CI] | Macro 3-utt | Pooled 3-utt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ls_conformer_small_ge2e` (LibriSpeech-only specialist) § | `2,400` | 232 / 5,788 | 12.07 | 26.20 | 21.25 | 19.84 | 20.20 [19.28, 21.09] | 16.40 | 16.93 |
| Universal subsampled to LibriSpeech utterance count (matched utterances & compute) | `2,400` | 381 / 5,788 | 9.37 | 20.17 | 20.40 | 16.64 | 16.32 [15.61, 17.17] | 12.20 | 11.93 |
| Universal subsampled to LibriSpeech utterance count (`S_safe` 4,600-step schedule) | `4,600` | 381 / 5,788 | 7.83 | 19.17 | 19.70 | 15.57 | 15.29 [14.54, 16.12] | 10.60 | 11.20 |
| `univ_conformer_small_ge2e` (full Universal 3-domain mix) § | `4,600` | 381 / 9,447 | 13.47 | 19.40 | 20.85 | 17.91 | 17.54 [16.76, 18.42] | 13.97 | 13.87 |

### Step-0 loss fingerprint of all 61 released checkpoints (`step0_fingerprints.json`, code `1fffaef+dirty`; tolerance 5e-05)

Histogram: `both_approx` = 1, `variable` = 44, `variable_approx` = 16.

| Checkpoint | Loss | Released `initial_loss` | `HEAD`, fixed T = 180 | `HEAD`, T ~ U(90,180) | Match |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `univ_full_eres2conformer_v2_pfas` | `extended_set_softmax` | 0.2956 | 0.2974 | 0.2946 | `both_approx` |
| `cn_conformer_small_dr_vectors` | `extended_set_softmax` | 2.1795 | 2.0532 | 2.1795 | `variable` |
| `cn_conformer_small_ge2e` | `ge2e_softmax` | 2.1592 | 2.0175 | 2.1592 | `variable` |
| `cn_conformer_small_pfas` | `extended_set_softmax` | 2.0584 | 2.0365 | 2.0584 | `variable` |
| `cn_ecapa_tdnn_small_arcface` | `arcface` | 8.6025 | 7.8710 | 8.6025 | `variable` |
| `ls_conformer_base_ge2e` | `ge2e_softmax` | 2.1430 | 2.1324 | 2.1430 | `variable` |
| `ls_conformer_small_arcface` | `arcface` | 8.9878 | 9.0869 | 8.9878 | `variable` |
| `ls_conformer_small_cosface` | `cosface` | 8.9878 | 9.0869 | 8.9878 | `variable` |
| `ls_conformer_small_dr_vectors` | `extended_set_softmax` | 2.4214 | 2.1569 | 2.4214 | `variable` |
| `ls_conformer_small_ext_softmax` | `extended_set_softmax` | 2.4212 | 2.1592 | 2.4212 | `variable` |
| `ls_conformer_small_ge2e` | `ge2e_softmax` | 2.2379 | 2.1676 | 2.2379 | `variable` |
| `ls_conformer_small_ge2e_contrast` | `ge2e_contrast` | 1.0005 | 1.0002 | 1.0005 | `variable` |
| `ls_conformer_small_pfas` | `extended_set_softmax` | 2.1508 | 2.0298 | 2.1508 | `variable` |
| `ls_conformer_small_pfas_ge2e` | `ge2e_softmax` | 2.1126 | 2.0200 | 2.1126 | `variable` |
| `ls_conformer_small_sphereface` | `sphereface` | 9.0034 | 9.1025 | 9.0034 | `variable` |
| `ls_conformer_small_triplet` | `triplet` | 0.0828 | 0.1019 | 0.0828 | `variable` |
| `ls_conformer_tiny_ge2e` | `ge2e_softmax` | 2.1182 | 2.1087 | 2.1182 | `variable` |
| `ls_ecapa_tdnn_base_ge2e` | `ge2e_softmax` | 2.0984 | 2.0722 | 2.0984 | `variable` |
| `ls_ecapa_tdnn_small_ge2e` | `ge2e_softmax` | 2.1113 | 2.1299 | 2.1113 | `variable` |
| `ls_ecapa_tdnn_tiny_ge2e` | `ge2e_softmax` | 2.1247 | 2.1216 | 2.1247 | `variable` |
| `ls_lstm_small_ge2e` | `ge2e_softmax` | 2.1498 | 2.0719 | 2.1498 | `variable` |
| `ls_mamba_small_ge2e` | `ge2e_softmax` | 2.0742 | 2.0839 | 2.0742 | `variable` |
| `ls_resnet_small_ge2e` | `ge2e_softmax` | 2.0705 | 2.0628 | 2.0705 | `variable` |
| `ls_transformer_small_ge2e` | `ge2e_softmax` | 2.1544 | 2.1363 | 2.1544 | `variable` |
| `univ_conformer_base_ge2e` | `ge2e_softmax` | 2.1637 | 2.0584 | 2.1637 | `variable` |
| `univ_conformer_small_arcface` | `arcface` | 9.3033 | 9.1251 | 9.3033 | `variable` |
| `univ_conformer_small_cosface` | `cosface` | 9.3033 | 9.1251 | 9.3033 | `variable` |
| `univ_conformer_small_dr_vectors` | `extended_set_softmax` | 2.2977 | 2.3310 | 2.2977 | `variable` |
| `univ_conformer_small_ext_softmax` | `extended_set_softmax` | 2.2948 | 2.3341 | 2.2948 | `variable` |
| `univ_conformer_small_ge2e` | `ge2e_softmax` | 2.2212 | 2.1639 | 2.2212 | `variable` |
| `univ_conformer_small_ge2e_contrast` | `ge2e_contrast` | 1.0005 | 1.0002 | 1.0005 | `variable` |
| `univ_conformer_small_pfas` | `extended_set_softmax` | 2.1066 | 2.2174 | 2.1066 | `variable` |
| `univ_conformer_small_pfas_ge2e` | `ge2e_softmax` | 2.0829 | 2.1965 | 2.0829 | `variable` |
| `univ_conformer_small_sphereface` | `sphereface` | 9.3188 | 9.1407 | 9.3188 | `variable` |
| `univ_conformer_small_triplet` | `triplet` | 0.0918 | 0.0753 | 0.0918 | `variable` |
| `univ_conformer_tiny_ge2e` | `ge2e_softmax` | 2.1522 | 2.0950 | 2.1522 | `variable` |
| `univ_ecapa_tdnn_base_ge2e` | `ge2e_softmax` | 2.1458 | 2.0685 | 2.1458 | `variable` |
| `univ_ecapa_tdnn_small_ge2e` | `ge2e_softmax` | 2.1851 | 2.0147 | 2.1851 | `variable` |
| `univ_ecapa_tdnn_tiny_ge2e` | `ge2e_softmax` | 2.1651 | 2.0579 | 2.1651 | `variable` |
| `univ_lstm_small_ge2e` | `ge2e_softmax` | 2.1943 | 2.1068 | 2.1943 | `variable` |
| `univ_mamba_small_ge2e` | `ge2e_softmax` | 2.1628 | 2.1082 | 2.1628 | `variable` |
| `univ_resnet_small_ge2e` | `ge2e_softmax` | 2.0878 | 1.9963 | 2.0878 | `variable` |
| `univ_transformer_small_ge2e` | `ge2e_softmax` | 2.2208 | 2.1089 | 2.2208 | `variable` |
| `vox_conformer_small_ge2e` | `ge2e_softmax` | 2.1807 | 2.1082 | 2.1807 | `variable` |
| `vox_ecapa_tdnn_small_ext_softmax` | `extended_set_softmax` | 2.0068 | 2.0288 | 2.0068 | `variable` |
| `univ_full_conformer_large_arcface` | `arcface` | 12.5414 | 12.6062 | 12.5421 | `variable_approx` |
| `univ_full_conformer_large_dr_vectors` | `extended_set_softmax` | 0.1967 | 0.1513 | 0.1969 | `variable_approx` |
| `univ_full_conformer_large_pfas` | `extended_set_softmax` | 2.4578 | 2.3256 | 2.4580 | `variable_approx` |
| `univ_full_ecapa_c1024_arcface` | `arcface` | 12.4876 | 12.4590 | 12.4881 | `variable_approx` |
| `univ_full_eres2conformer_base_diar` | `subcenter_arcface` | 12.3947 | 12.4420 | 12.3946 | `variable_approx` |
| `univ_full_eres2conformer_large` | `subcenter_arcface` | 11.7771 | 11.7526 | 11.7810 | `variable_approx` |
| `univ_full_eres2conformer_large_pfas` | `extended_set_softmax` | 0.4037 | 0.4142 | 0.4045 | `variable_approx` |
| `univ_full_eres2conformer_v2_diar` | `subcenter_arcface` | 14.2460 | 14.2647 | 14.2432 | `variable_approx` |
| `univ_full_eres2conformer_v2_large` | `subcenter_arcface` | 11.7756 | 11.7063 | 11.7803 | `variable_approx` |
| `univ_full_eres2conformer_xl` | `subcenter_arcface` | 11.7048 | 11.6712 | 11.7055 | `variable_approx` |
| `univ_full_eres2conformer_xl_diar` | `subcenter_arcface` | 12.4283 | 12.5042 | 12.4294 | `variable_approx` |
| `univ_full_eres2conformer_xl_diar_adapt` | `subcenter_arcface` | 14.3797 | 14.4202 | 14.3801 | `variable_approx` |
| `univ_full_eres2conformer_xl_diar_pfas` | `extended_set_softmax` | 0.1360 | 0.1536 | 0.1361 | `variable_approx` |
| `univ_full_eres2conformer_xl_pfas` | `extended_set_softmax` | 0.1884 | 0.1609 | 0.1888 | `variable_approx` |
| `univ_full_eres2conformer_xl_vox2_diar` | `subcenter_arcface` | 12.2420 | 12.4263 | 12.2425 | `variable_approx` |
| `univ_full_resnet34_arcface` | `arcface` | 12.4063 | 12.7355 | 12.4057 | `variable_approx` |
---

## 11. Production Export: Hugging Face Hub, Dynamic ONNX & TensorFlow Lite (`FP32` and `INT8`)

Every trained model (`61/61`) is published on the Hugging Face Hub across two curated collections—the **6 core production flagships** in [**`wq2012/FlaxSpeaker`**](https://huggingface.co/collections/wq2012/flaxspeaker) and the **55 paper ablation & historical baseline checkpoints** in [**`wq2012/FlaxSpeaker Ablation Zoo`**](https://huggingface.co/collections/wq2012/flaxspeaker-ablation-zoo) (`https://huggingface.co/wq2012/<experiment_name>`)—and exported locally under [`pretrained_models/<experiment_name>/`](pretrained_models/) containing `config.json`, `model.safetensors`, `flax_model.msgpack`, `eval_results.json`, and `README.md`. All `11` cosine Tier-2 flagships additionally include bundled zero-Vox1 calibration (`cohort_centroids.npz`, `calibration.json`) and dynamic-length `(B, T, 80)` ONNX exports (`model_fp32.onnx`, `model_int8.onnx` — see Section 8.5 for `ONNXSpeakerRunner` and multi-window TFLite results).

In addition, **17 converged cosine-scored models (`34` `.tflite` files: `11` Tier-2 `univ_full_*` flagships + `6` Tier-1 models)** were exported to **TensorFlow Lite (`.tflite`)** in both **FP32** and **dynamic-range INT8 quantized** formats (`180`-frame = `1.8 s` fixed encoder window) and evaluated via `scripts/eval_tflite_models.py`:

| Model | FP32 / INT8 size (MB) | Ratio | Primary eval set | TFLite FP32 EER (%) [95% CI] | TFLite INT8 EER (%) [95% CI] | JAX full-seq EER (%) | `cos(FP32, INT8)` mean (min) | CPU latency FP32 / INT8 (ms, 50-run mean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wq2012/univ_full_conformer_large_arcface`](https://huggingface.co/wq2012/univ_full_conformer_large_arcface) | 88.27 / **23.00** | **`3.84×`** | `voxceleb1_o (37,611 trials)` | 5.98% [5.74, 6.24] | **6.01%** [5.76, 6.24] | 2.66% | **`0.999580`** (`0.998910`) | 56.52 / 49.31 ms |
| [`wq2012/univ_full_ecapa_c1024_arcface`](https://huggingface.co/wq2012/univ_full_ecapa_c1024_arcface) | 59.58 / **15.35** | **`3.88×`** | `voxceleb1_o (37,611 trials)` | 5.84% [5.60, 6.07] | **5.83%** [5.58, 6.08] | 2.54% | **`0.999187`** (`0.995276`) | 59.43 / 51.95 ms |
| [`wq2012/univ_full_resnet34_arcface`](https://huggingface.co/wq2012/univ_full_resnet34_arcface) | 98.33 / **24.97** | **`3.94×`** | `voxceleb1_o (37,611 trials)` | 4.26% [4.08, 4.47] | **4.29%** [4.10, 4.51] | 1.81% | **`0.999603`** (`0.998747`) | 346.72 / 315.27 ms |
| [`wq2012/univ_full_eres2conformer_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_large) | 127.79 / **33.12** | **`3.86×`** | `voxceleb1_o (37,611 trials)` | 2.38% [2.21, 2.54] | **2.41%** [2.24, 2.56] | 0.84% | **`0.999707`** (`0.998887`) | 495.29 / 475.38 ms |
| [`wq2012/univ_full_eres2conformer_v2_large`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_large) | 145.83 / **37.82** | **`3.86×`** | `voxceleb1_o (37,611 trials)` | 2.11% [1.96, 2.25] | **2.14%** [1.99, 2.28] | 0.66% | **`0.999355`** (`0.997561`) | 497.50 / 483.57 ms |
| [`wq2012/univ_full_eres2conformer_xl`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl) | 258.11 / **66.42** | **`3.89×`** | `voxceleb1_o (37,611 trials)` | 1.67% [1.54, 1.83] | **1.70%** [1.55, 1.83] | 0.44% | **`0.999556`** (`0.996425`) | 860.11 / 803.73 ms |
| [`wq2012/univ_full_eres2conformer_v2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_v2_diar) | 145.87 / **37.86** | **`3.85×`** | `voxceleb1_o (37,611 trials)` | 1.91% [1.78, 2.05] | **1.96%** [1.80, 2.09] | 0.64% | **`0.999495`** (`0.998374`) | 520.90 / 493.14 ms |
| [`wq2012/univ_full_eres2conformer_xl_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar) | 258.17 / **66.48** | **`3.88×`** | `voxceleb1_o (37,611 trials)` | 1.61% [1.49, 1.74] | **1.62%** [1.50, 1.75] | 0.57% | **`0.999352`** (`0.997949`) | 858.25 / 799.61 ms |
| [`wq2012/univ_full_eres2conformer_xl_diar_adapt`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt) | 258.17 / **66.48** | **`3.88×`** | `voxceleb1_o (37,611 trials)` | 1.58% [1.45, 1.69] | **1.57%** [1.45, 1.69] | 0.47% | **`0.999639`** (`0.998364`) | 942.10 / 863.21 ms |
| [`wq2012/univ_full_eres2conformer_base_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_base_diar) | 29.29 / **7.88** | **`3.72×`** | `voxceleb1_o (37,611 trials)` | 2.73% [2.55, 2.88] | **2.74%** [2.59, 2.91] | 1.12% | **`0.999403`** (`0.998442`) | 76.35 / 80.37 ms |
| [`wq2012/univ_full_eres2conformer_xl_vox2_diar`](https://huggingface.co/wq2012/univ_full_eres2conformer_xl_vox2_diar) | 257.96 / **66.28** | **`3.89×`** | `voxceleb1_o (37,611 trials)` | 2.20% [2.05, 2.35] | **2.16%** [2.02, 2.32] | 0.87% | **`0.999269`** (`0.997110`) | 851.87 / 795.14 ms |
| [`wq2012/univ_conformer_small_ge2e`](https://huggingface.co/wq2012/univ_conformer_small_ge2e) | 8.25 / **2.33** | **`3.54×`** | `universal_pooled` | 20.26% [19.39, 21.14] | **20.40%** [19.48, 21.17] | 17.54% | **`0.999974`** (`0.999853`) | 10.61 / 9.79 ms |
| [`wq2012/univ_ecapa_tdnn_small_ge2e`](https://huggingface.co/wq2012/univ_ecapa_tdnn_small_ge2e) | 6.82 / **1.86** | **`3.66×`** | `universal_pooled` | 19.93% [19.14, 20.80] | **19.96%** [19.12, 20.82] | 17.62% | **`0.999988`** (`0.999968`) | 8.05 / 7.18 ms |
| [`wq2012/univ_lstm_small_ge2e`](https://huggingface.co/wq2012/univ_lstm_small_ge2e) | 7.09 / **2.06** | **`3.44×`** | `universal_pooled` | 21.94% [21.11, 22.84] | **22.02%** [21.12, 22.86] | 19.14% | **`0.999978`** (`0.999889`) | 31.59 / 17.02 ms |
| [`wq2012/ls_conformer_small_ge2e`](https://huggingface.co/wq2012/ls_conformer_small_ge2e) | 8.25 / **2.33** | **`3.54×`** | `librispeech` | 14.57% [13.52, 15.93] | **14.70%** [13.42, 15.93] | 12.07% | **`0.999980`** (`0.999910`) | 9.61 / 10.13 ms |
| [`wq2012/ls_ecapa_tdnn_small_ge2e`](https://huggingface.co/wq2012/ls_ecapa_tdnn_small_ge2e) | 6.82 / **1.86** | **`3.66×`** | `librispeech` | 13.40% [12.40, 14.67] | **13.40%** [12.40, 14.65] | 11.37% | **`0.999987`** (`0.999955`) | 7.54 / 7.94 ms |
| [`wq2012/ls_lstm_small_ge2e`](https://huggingface.co/wq2012/ls_lstm_small_ge2e) | 7.09 / **2.06** | **`3.44×`** | `librispeech` | 16.80% [15.57, 18.27] | **16.80%** [15.58, 18.27] | 14.00% | **`0.999972`** (`0.999896`) | 32.16 / 16.62 ms |
---

## 12. Citations

```bibtex
@article{wang2026flaxspeaker,
  title={FlaxSpeaker: An Open-Source Speaker Verification Framework in JAX and Flax},
  author={Wang, Quan},
  journal={arXiv preprint arXiv:2612.45261},
  year={2026},
  url={https://arxiv.org/abs/2612.45261}
}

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
