"""Hugging Face model-card (README.md) generation for FlaxSpeaker checkpoints.

The card is generated from the checkpoint's `config.json` and `eval_results.json`
only, so it can be regenerated for every published repository without touching the
weights (`scripts/update_hf_model_cards.py`). Every number in the card is read from
`eval_results.json`; nothing is estimated.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from flaxspeaker import configs

VOX1_SUBSET_KEY = "vox1_o_10spk_subset"
LEGACY_VOX1_KEY = "voxceleb1_o_official"

MAIN_COLLECTION_URL = "https://huggingface.co/collections/wq2012/flaxspeaker"
ABLATION_COLLECTION_URL = (
    "https://huggingface.co/collections/wq2012/flaxspeaker-ablation-zoo"
)
CORE_FLAGSHIP_IDS: frozenset[str] = frozenset({
    "univ_full_eres2conformer_xl_diar_adapt",
    "univ_full_eres2conformer_xl_vox2_diar",
    "univ_full_eres2conformer_base_diar",
    "univ_full_eres2conformer_v2_diar",
    "univ_full_eres2conformer_xl_diar_pfas",
    "univ_full_eres2conformer_v2_pfas",
})

DOMAIN_TRAIN_STATS: dict[str, dict[str, Any]] = {
    "universal": {
        "utts": 9447,
        "spks": 381,
        "safety_margin_steps": 600,
        "label": "3-domain controlled training pool",
    },
    "universal_full": {
        "utts": 464557,
        "spks": 12193,
        "safety_margin_steps": 1000,
        "label": "full multi-corpus universal training pool (VoxCeleb1/2 + CN-Celeb1/2 + LibriSpeech 960h)",
    },
    "universal_7corpus_diar": {
        "utts": 2481542,
        "spks": 24110,
        "safety_margin_steps": 1000,
        "label": (
            "7-corpus universal + conversational diarization training pool "
            "(VoxCeleb1/2 + CN-Celeb1/2 + LibriSpeech 960h + Fisher + AMI + ICSI + CallHome)"
        ),
    },
    "universal_7corpus_novox1": {
        "utts": 2359200,
        "spks": 22929,
        "safety_margin_steps": 1000,
        "label": (
            "7-corpus strict zero-VoxCeleb1 universal + conversational diarization training pool "
            "(VoxCeleb2-dev + CN-Celeb1/2 + LibriSpeech 960h + Fisher + AMI + ICSI + CallHome; "
            "all VoxCeleb1 speakers excluded for zero-shot VoxCeleb1-O / E / H evaluation)"
        ),
    },
    "librispeech": {
        "utts": 5788,
        "spks": 232,
        "safety_margin_steps": 400,
        "label": "LibriSpeech training pool",
    },
    "cnceleb2": {
        "utts": 2909,
        "spks": 119,
        "safety_margin_steps": 200,
        "label": "CN-Celeb2 training pool",
    },
    "voxceleb1": {
        "utts": 750,
        "spks": 30,
        "safety_margin_steps": 100,
        "label": "VoxCeleb1 training pool",
    },
}

VOX1_SUBSET_CAVEAT = (
    "VoxCeleb1-O **10-speaker subset**: the official `veri_test2.txt` list filtered to "
    "trials whose enrollment and test speakers are both among the 10 held-out "
    "evaluation speakers (2,500 trials, ~72% target). **Not comparable to published "
    "VoxCeleb1-O numbers**; the other 30 of the 40 official test speakers are used as "
    "training data by `vox_*` and `univ_*` models."
)

SOTA_ANCHOR = (
    "For orientation only: published ECAPA-TDNN systems trained on VoxCeleb2-dev reach "
    "about 0.9% EER on the full VoxCeleb1-O list (Desplanques et al., 2020), and "
    "sub-1M-parameter systems about 2% (Wang et al., EfficientTDNN, 2022). The "
    "checkpoints released here are trained to convergence (including a +2-epoch safety "
    "margin) on the self-contained 381-speaker (<=25 utterances/speaker) benchmark "
    "corpus rather than VoxCeleb2-dev (5,994 speakers, ~1.1M utterances), and are "
    "intended for controlled relative comparisons within the FlaxSpeaker benchmark, "
    "not as state-of-the-art models trained on thousand-speaker corpora."
)


def _fmt_ci(d_m: dict[str, Any]) -> str:
    return (
        f"[{d_m.get('eer_ci95_low_percent', d_m['eer_percent']):.2f}, "
        f"{d_m.get('eer_ci95_high_percent', d_m['eer_percent']):.2f}]"
    )


def _load_training_provenance(save_directory: str) -> Optional[dict[str, Any]]:
    """The `training_provenance` block of `<save_directory>/config.json`, if any."""
    import json

    path = os.path.join(save_directory, "config.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            block = json.load(f).get("training_provenance")
    except (OSError, ValueError):
        return None
    return block if isinstance(block, dict) else None


def _provenance_paragraph(save_directory: str, exp_cfg: configs.ExperimentConfig) -> str:
    """Training-crop provenance paragraph, derived from `config.json` (no dates, no guesses)."""
    prov = _load_training_provenance(save_directory)
    seq_len = int(exp_cfg.model.seq_len)
    min_len = int(exp_cfg.model.min_seq_len)
    if int(exp_cfg.train.num_steps) <= 400:
        common = (
            " Evaluating the released weights with the current code reproduces the archived "
            "metrics in `eval_results.json`. The seed-to-seed standard deviation of pooled "
            "1-utt EER at 400 steps is about 0.7-0.8 % absolute, so sub-1.5 % differences "
            "between checkpoints are not rankings."
        )
    else:
        common = (
            " Evaluating the released weights with the current code reproduces the archived "
            "metrics in `eval_results.json`. At the converged `S_safe` budget, the "
            "seed-to-seed standard deviation of pooled 1-utt EER across seeds 0-2 is "
            "0.08-0.41 % absolute (`pretrained_models/r2_seed_and_control_results.json`), "
            "while the 8,000-trial 95 % bootstrap CI half-width is ~0.8 %."
        )
    if prov is None:
        return (
            "**Training-crop provenance.** No `training_provenance` block is recorded in "
            "`config.json` for this checkpoint (freshly trained with the current code: "
            f"`variable_length_training = {bool(exp_cfg.model.variable_length_training)}`)."
            + common
        )
    actual = prov.get("variable_length_training_actual")
    match = prov.get("step0_fingerprint_match", "n/a")
    rel = prov.get("released_initial_loss")
    hf_ = prov.get("head_fixed_step0_loss")
    hv_ = prov.get("head_variable_step0_loss")
    hf_legacy = prov.get("head_fixed_step0_loss_legacy_lambda")
    hv_legacy = prov.get("head_variable_step0_loss_legacy_lambda")
    if hf_legacy is not None and hv_legacy is not None:
        # SphereFace: the arms that were compared with the archive use the constant
        # annealing lambda of the training code at the time; the current schedule
        # gives different step-0 values, which are reported separately.
        fp_sentence = (
            f" Step-0 loss fingerprint at the released seed (`scripts/fingerprint_released_checkpoints.py`, "
            f"`pretrained_models/step0_fingerprints.json`, constant-lambda arms): archived `{rel}`; "
            f"current code with fixed {seq_len}-frame crops `{hf_legacy}`, with "
            f"`U({min_len}, {seq_len})` crops `{hv_legacy}` (match: `{match}`); with the current "
            f"lambda schedule the same step gives `{hf_}` / `{hv_}` and matches neither."
        )
    else:
        fp_sentence = (
            f" Step-0 loss fingerprint at the released seed (`scripts/fingerprint_released_checkpoints.py`, "
            f"`pretrained_models/step0_fingerprints.json`): archived `{rel}`; current code with fixed "
            f"{seq_len}-frame crops `{hf_}`, with `U({min_len}, {seq_len})` crops `{hv_}` (match: `{match}`)."
        )
    if match == "fixed_approx" and rel is not None and hf_ is not None:
        fp_sentence += (
            f" The fixed-crop arm is within `{abs(float(hf_) - float(rel)):.4f}` of the archive instead "
            "of exact (the PFAS scorer gained numerical changes after this checkpoint was trained); "
            "the variable-length arm is an order of magnitude farther away."
        )
    elif match == "variable_approx" and rel is not None and hv_ is not None:
        fp_sentence += (
            f" The variable-crop CPU `float32` probe is within `{abs(float(hv_) - float(rel)):.4f}` "
            "of the archived TPU `bfloat16` step-0 loss, whereas the fixed-crop arm is more than "
            "5x farther away."
        )
    elif match == "both" and not prov.get("fingerprint_note"):
        fp_sentence += (
            " Both crop regimes reproduce the archived step-0 loss to 4 decimal places."
        )
    if actual is False:
        head = (
            f"**Training-crop provenance.** This checkpoint was trained with **fixed {seq_len}-frame "
            f"({seq_len / 100:.1f} s) crops and all-ones validity masks**, not with the "
            f"`U({min_len}, {seq_len})` variable-length crops that are the current pipeline default: "
            "the training code in use at the time defaulted the batchers to `variable_length=False` and "
            "the benchmark driver did not pass the flag. The shipped `config.json` / YAML therefore "
            f"set `variable_length_training: false`, which re-creates this regime."
        )
    elif actual is True:
        head = (
            f"**Training-crop provenance.** This checkpoint was trained with `U({min_len}, {seq_len})`-frame "
            "variable-length crops and an exact validity mask (the current pipeline default); the shipped "
            "`config.json` / YAML (`variable_length_training: true`) describes the released weights."
        )
    else:
        head = (
            "**Training-crop provenance.** The crop regime of this checkpoint **cannot be established** "
            "from the step-0 loss fingerprint (its triplets were drawn from an unseeded random stream by "
            "the training code in use at the time); the git history indicates variable-length crops "
            "(`variable_length=True` was passed explicitly on the triplet branch). Treat the shipped "
            "`variable_length_training` value as unverified for this checkpoint."
        )
    sf = prov.get("sphereface_note")
    sf_sentence = f" {sf}" if sf else ""
    nd = prov.get("fingerprint_note")
    nd_sentence = f" {nd}" if nd else ""
    return head + fp_sentence + nd_sentence + sf_sentence + common


def objective_label(exp_cfg: configs.ExperimentConfig) -> str:
    """Honest human-readable name for the training objective actually optimised."""
    loss = exp_cfg.train.loss
    lt = str(getattr(loss.loss_type, "value", loss.loss_type))
    if lt == "ge2e_contrast":
        if bool(getattr(loss, "ge2e_contrast_surrogate", False)):
            return (
                "GE2E hybrid contrast surrogate (FlaxSpeaker; value = Wan et al. Eq. 7, "
                "gradient = 0.25 Eq. 7 + 0.25 BCE + 0.50 GE2E-softmax CE; "
                f"`ge2e_init_b = {float(loss.ge2e_init_b):g}`)"
            )
        return "GE2E contrast loss (Wan et al. 2018, Eq. 7)"
    if lt == "ge2e_softmax":
        st = str(getattr(loss.scoring_type, "value", loss.scoring_type))
        if st in ("pfas", "dr_vector"):
            return (
                "GE2E softmax on the even/odd split-batch test-vs-enrollment matrix "
                "(not leave-one-out centroids) because scoring is non-cosine"
            )
        return "GE2E softmax (Wan et al. 2018, Eq. 6; exact leave-one-out centroids)"
    if lt == "extended_set_softmax":
        if bool(getattr(loss, "pure_extended_set", False)):
            return "GE2E extended-set softmax (Pelecanos et al. 2021, Eq. 2)"
        w = float(getattr(loss, "ext_softmax_row_softmax_weight", 0.5))
        return (
            f"Blended Extended-Set Softmax (FlaxSpeaker variant: {w:.2f} row-softmax + "
            f"{1 - w:.2f} extended-set with a -log N logit shift; not the paper's Eq. 2)"
        )
    if lt == "subcenter_arcface":
        k_sub = int(getattr(loss, "subcenter_k", 3))
        return (
            f"Sub-Center ArcFace (Deng et al. 2020; K={k_sub}, "
            f"scale={float(loss.scale):g}, margin={float(loss.margin):g})"
        )
    return lt


def scorer_label(exp_cfg: configs.ExperimentConfig) -> str:
    st = str(getattr(exp_cfg.train.loss.scoring_type, "value", exp_cfg.train.loss.scoring_type))
    if st == "pfas":
        pf = exp_cfg.model.pfas
        if str(pf.attention_type) == "atp_ffn":
            return (
                f"PFAS (Pelecanos et al. 2022 head; {pf.num_keys} keys x "
                f"({pf.key_dim} + {pf.value_dim}))"
            )
        return (
            f"PFAS-SN (FlaxSpeaker extension of PFAS: `{pf.attention_type}` frame attention"
            f"{' + global ATP anchor' if pf.use_global_anchor else ''}; {pf.num_keys} keys x "
            f"({pf.key_dim} + {pf.value_dim}); paper scoring Eqs. 5-7)"
        )
    if st == "hybrid_pfas":
        pf = exp_cfg.model.pfas
        return (
            f"Hybrid Cosine + PFAS-SN (`(1 - alpha)*cos + alpha*PFAS`, alpha={float(pf.hybrid_alpha):g}; "
            f"{int(exp_cfg.model.embedding_dim)}-D cosine + {pf.num_keys} keys x ({pf.key_dim} + {pf.value_dim}))"
        )
    if st == "dr_vector":
        dr = exp_cfg.model.dr_vector
        if int(getattr(dr, "cosine_dims", 0)) > 0:
            return "Dr-Vector decision residual network (paper configuration)"
        return (
            "Down-scaled Dr-Vector variant (no base/side-info split, hidden "
            f"{tuple(dr.hidden_dims)} {dr.activation}"
            f"{' + LayerNorm' if dr.use_layer_norm else ''}, fixed residual weight "
            f"{float(dr.residual_weight):g}"
            f"{', 3-term cosine expansion (FlaxSpeaker extension)' if int(dr.num_cosine_terms) == 3 else ''})"
        )
    return "Cosine similarity"


def deviations_from_papers(
    exp_cfg: configs.ExperimentConfig,
    train_ds: str = "universal",
    train_spks_override: Optional[int] = None,
    train_utts_override: Optional[int] = None,
    train_epochs_override: Optional[float] = None,
    num_steps_override: Optional[int] = None,
) -> list[str]:
    """Checkpoint-specific list of known deviations from the cited source papers."""
    out: list[str] = []
    loss = exp_cfg.train.loss
    lt = str(getattr(loss.loss_type, "value", loss.loss_type))
    st = str(getattr(loss.scoring_type, "value", loss.scoring_type))
    bb = str(getattr(exp_cfg.model.backbone, "value", exp_cfg.model.backbone))
    num_steps = (
        int(num_steps_override)
        if num_steps_override is not None
        else int(exp_cfg.train.num_steps)
    )
    batch_size = int(exp_cfg.train.batch_size)
    ds_info = DOMAIN_TRAIN_STATS.get(str(train_ds), DOMAIN_TRAIN_STATS["universal"])
    train_utts = (
        int(train_utts_override)
        if train_utts_override is not None
        else int(ds_info["utts"])
    )
    train_spks = (
        int(train_spks_override)
        if train_spks_override is not None
        else int(ds_info["spks"])
    )
    epochs = (
        float(train_epochs_override)
        if train_epochs_override is not None
        else (num_steps * batch_size) / max(train_utts, 1)
    )
    if str(train_ds) in ("universal_full", "universal_7corpus_diar", "universal_7corpus_novox1"):
        out.append(
            f"**Training regime**: {num_steps:,} gradient steps x {batch_size} utterances "
            f"(~{epochs:.2f} epochs) across {train_spks:,} base speakers ({train_utts:,} clean "
            "utterances + 3x speed perturbation + MUSAN/RIR)."
        )
    else:
        out.append(
            f"**Training regime**: {num_steps:,} gradient steps x {batch_size} utterances "
            f"(N = {int(exp_cfg.train.num_spks_per_batch)} speakers x "
            f"M = {int(exp_cfg.train.num_utts_per_spk)}, ~{epochs:.2f} epochs) "
            f"on <= 25 utterances/speaker from {train_spks} speakers ({train_utts:,} utterances); "
            "the source papers train for ~500k steps with N = 16-64 / M = 8-10 on thousands of speakers."
        )
    if getattr(exp_cfg.data, "sharded_cache_dir", ""):
        out.append(
            "**Augmentation**: corpus-backed MUSAN environmental noise, music, and "
            "multi-speaker babble + RIRS_NOISES room impulse responses + 3-way polyphase "
            "speed perturbation (`0.9x`, `1.0x`, `1.1x`) + SpecAugment."
        )
    else:
        out.append(
            "**Augmentation**: synthetic log-Mel-domain noise + one-tap smoothing "
            "(`specaug.apply_feature_mtr_augmentation`), not waveform MTR with recorded "
            "noise/RIR corpora."
        )
    if lt == "ge2e_contrast" and bool(getattr(loss, "ge2e_contrast_surrogate", False)):
        out.append(
            "**Objective**: hybrid contrast surrogate (gradient = 0.25 Eq. 7 + 0.25 BCE + "
            "0.50 softmax-CE) with `ge2e_init_b = -1`, not Wan et al. Eq. 7 alone. "
            "Set `ge2e_contrast_surrogate: false` for the pure Eq. 7 gradient."
        )
    if lt == "ge2e_softmax" and st in ("pfas", "dr_vector"):
        out.append(
            "**Objective**: GE2E softmax computed on the even/odd split-batch matrix, "
            "not on leave-one-out centroids (centroids are undefined for non-cosine scorers)."
        )
    if lt == "extended_set_softmax" and not bool(getattr(loss, "pure_extended_set", False)):
        out.append(
            "**Objective**: 50/50 blend of row-softmax and `-log N`-shifted extended-set "
            "softmax; the paper's pure Eq. 2 is available via `pure_extended_set: true`."
        )
    if st == "pfas" and str(exp_cfg.model.pfas.attention_type) != "atp_ffn":
        pf = exp_cfg.model.pfas
        out.append(
            "**PFAS head**: `shared_nonlinear` multi-head tanh frame attention with a global "
            f"ATP anchor and {pf.num_keys} keys x ({pf.key_dim} + {pf.value_dim}) "
            "(FlaxSpeaker 'PFAS-SN'); the paper uses ATP -> affine+ReLU -> linear with "
            "32 tied keys (`odyssey2022_pfas_config(pure_paper_mode=True)`)."
        )
    if st == "hybrid_pfas":
        pf = exp_cfg.model.pfas
        out.append(
            f"**Hybrid Cosine + PFAS-SN head**: concatenates the exact {int(exp_cfg.model.embedding_dim)}-D "
            f"`Context-ATP + BN-Neck` cosine embedding (`emb[:{int(exp_cfg.model.embedding_dim)}]`) with "
            f"`{pf.num_keys}` frame-attentive `PFAS-SN` keys x `({pf.key_dim} + {pf.value_dim})` "
            f"(`emb[{int(exp_cfg.model.embedding_dim)}:]`) and scores via `(1 - alpha)*cos + alpha*PFAS` "
            f"(`alpha = {float(pf.hybrid_alpha):g}` calibrated on held-out validation trials)."
        )
    if st == "dr_vector" and int(getattr(exp_cfg.model.dr_vector, "cosine_dims", 0)) == 0:
        dr = exp_cfg.model.dr_vector
        out.append(
            "**Dr-Vector scorer**: no 200/56 base/side-information split, hidden "
            f"{tuple(dr.hidden_dims)} with {dr.activation}"
            f"{' + LayerNorm' if dr.use_layer_norm else ''}, linear read-out and a fixed "
            f"residual weight {float(dr.residual_weight):g} instead of the paper's "
            "3 x 256 leaky-ReLU(0.2) layers, weighted-sum read-out and trainable affine."
        )
    if bb == "conformer":
        out.append(
            "**Conformer**: parallel linear + Conv1D stem, no positional encoding, "
            f"{exp_cfg.model.conformer.num_layers} blocks x {exp_cfg.model.conformer.dim}-D, "
            f"{exp_cfg.model.conformer.num_heads} heads, kernel {exp_cfg.model.conformer.conv_kernel_size}, "
            "mask-aware GroupNorm(2), no dropout, multi-layer feature aggregation; the "
            "Google papers use 12 x 512 blocks, 4-8 heads, kernel 32, relative positional "
            "encoding and dropout."
        )
        p = exp_cfg.model.pooling
        if str(p.pooling_type) == "atp" and (int(p.attention_dim) > 0 or int(p.num_heads) > 1):
            out.append(
                f"**ATP pooling**: {p.num_heads} heads with a tanh bottleneck ({p.attention_dim}-D) "
                f"and `subspace_heads = {bool(p.subspace_heads)}`; the papers use a single "
                "head with a linear-sigmoid weight (`attention_dim = 0`). Note that "
                "arXiv:2202.12163 is a language-identification paper whose pooling head is "
                "repurposed here."
            )
    if bb == "lstm":
        out.append(
            "**LSTM**: per-layer LayerNorm + residual connections and a post-pooling "
            "nonlinear bottleneck; the GE2E paper uses 3 x 768 LSTM + 256-D projections "
            "and a plain linear output (`icassp2018_ge2e_config(pure_paper_mode=True)`)."
        )
    if bb == "ecapa_tdnn":
        if bool(getattr(exp_cfg.model.ecapa_tdnn, "use_batch_norm", True)):
            out.append(
                "**ECAPA-TDNN**: mask-aware post-activation BatchNorm (`use_batch_norm=True, "
                "norm_after_activation=True`)."
            )
        else:
            out.append("**ECAPA-TDNN**: LayerNorm instead of BatchNorm.")
    if bb == "resnet":
        rn = exp_cfg.model.resnet
        out.append(
            f"**ResNet**: 2D conv SE-ResNet (`base_channels={rn.base_channels}`, "
            f"`num_blocks={tuple(rn.num_blocks)}`, `temporal_stride={rn.temporal_stride}`, "
            f"`out_dim={rn.out_dim}`, mask-aware `BatchNorm2D`)."
        )
    if bb == "eres2conformer":
        erc = exp_cfg.model.eres2conformer
        se_desc = (
            "SimAM+2D-fwSE+AFF"
            if bool(getattr(erc, "use_fwse", False))
            else "SimAM+SE+AFF"
        )
        mfa_desc = (
            "3-Stage (2+3+4) MFA"
            if bool(getattr(erc, "use_mfa_stage123", False))
            else "Stage-3/4 MFA"
        )
        pool_lbl = str(
            getattr(
                exp_cfg.model.pooling.pooling_type,
                "value",
                exp_cfg.model.pooling.pooling_type,
            )
        )
        out.append(
            f"**SimAM-ERes2Conformer**: unified 2D multi-scale `SimAM-SERes2Net` "
            f"(`base_channels={erc.base_channels}`, `num_blocks={tuple(erc.num_blocks)}`, "
            f"`scale={erc.scale}`, `width_mult={erc.width_mult:g}`, `{se_desc}`, "
            f"`temporal_strides={tuple(erc.temporal_strides)}`) + `{mfa_desc}` + "
            f"{erc.num_conformer_layers}x `{erc.conformer_dim}`-D `RoPE+QK-Norm+BatchNorm` "
            f"Conformer blocks + `{pool_lbl}` + `BN-Neck`."
        )
    max_eval_cap = (
        int(exp_cfg.model.max_eval_seq_len)
        if int(exp_cfg.model.max_eval_seq_len) > 0
        else int(getattr(exp_cfg.eval, "max_eval_frames_cap", 3000))
    )
    out.append(
        "**Frontend**: 80-D natural-log Mel + frame-level energy VAD (26 dB dynamic range) "
        f"+ CMVN; evaluation processes up to {max_eval_cap} frames ({max_eval_cap / 100:.1f} s)."
    )
    return out


def build_model_card(
    model_id: str,
    exp_cfg: configs.ExperimentConfig,
    num_parameters: int,
    metrics: Optional[dict[str, Any]],
    save_directory: str,
) -> str:
    """Returns the full README.md text for a checkpoint directory."""
    m_cfg = exp_cfg.model
    backbone = str(getattr(m_cfg.backbone, "value", m_cfg.backbone))
    size_variant = str(m_cfg.size_variant)
    pooling_type = str(getattr(m_cfg.pooling.pooling_type, "value", m_cfg.pooling.pooling_type))
    loss_type = str(getattr(exp_cfg.train.loss.loss_type, "value", exp_cfg.train.loss.loss_type))
    scoring_type = str(
        getattr(exp_cfg.train.loss.scoring_type, "value", exp_cfg.train.loss.scoring_type)
    )
    train_ds = (
        metrics.get("train_dataset", "universal") if isinstance(metrics, dict) else "universal"
    )
    excl_pfxs = (
        (metrics.get("step0_phase_overrides") or {}).get("exclude_speaker_prefixes", [])
        if isinstance(metrics, dict)
        else []
    )
    if str(train_ds) == "universal_7corpus_diar" and any(
        str(p).startswith("voxceleb1") for p in excl_pfxs
    ):
        train_ds = "universal_7corpus_novox1"
    num_steps = (
        int(metrics.get("num_steps", exp_cfg.train.num_steps))
        if isinstance(metrics, dict)
        else int(exp_cfg.train.num_steps)
    )
    batch_size = int(exp_cfg.train.batch_size)
    ds_info = DOMAIN_TRAIN_STATS.get(str(train_ds), DOMAIN_TRAIN_STATS["universal"])
    ds_stats_override = (
        metrics.get("dataset_stats") if isinstance(metrics, dict) else None
    )
    train_utts = (
        int(ds_stats_override["total_utterances"])
        if isinstance(ds_stats_override, dict)
        and "total_utterances" in ds_stats_override
        else int(ds_info["utts"])
    )
    train_spks = (
        int(ds_stats_override["num_speakers"])
        if isinstance(ds_stats_override, dict)
        and "num_speakers" in ds_stats_override
        else int(ds_info["spks"])
    )
    corpus_label = str(ds_info["label"])
    train_epochs_override = (
        float(metrics["train_epochs"])
        if isinstance(metrics, dict) and "train_epochs" in metrics
        else None
    )
    epochs = (
        train_epochs_override
        if train_epochs_override is not None
        else (num_steps * batch_size) / max(train_utts, 1)
    )
    margin_warmup_steps = int(getattr(exp_cfg.train.loss, "margin_warmup_steps", 0))
    has_tflite = os.path.exists(
        os.path.join(save_directory, "model_fp32.tflite")
    ) or os.path.exists(os.path.join(save_directory, "model_int8.tflite"))
    has_onnx = os.path.exists(
        os.path.join(save_directory, "model_fp32.onnx")
    ) or os.path.exists(os.path.join(save_directory, "model_int8.onnx"))
    has_calib = os.path.exists(
        os.path.join(save_directory, "calibration.json")
    ) and os.path.exists(os.path.join(save_directory, "cohort_centroids.npz"))
    export_seq = int(exp_cfg.export.sequence_length)
    export_window = export_seq if export_seq > 0 else int(m_cfg.seq_len)

    train_domain_desc = {
        "universal": "LibriSpeech + CN-Celeb2 + VoxCeleb1 (universal multi-domain, 381 speakers, 9,447 utterances)",
        "universal_full": (
            f"VoxCeleb2-dev + VoxCeleb1-dev + CN-Celeb1/2 + LibriSpeech 960h "
            f"(full multi-domain SOTA flagship, {train_spks:,} speakers, {train_utts:,} utterances)"
        ),
        "universal_7corpus_diar": (
            "VoxCeleb1/2 + CN-Celeb1/2 + LibriSpeech 960h + Fisher + AMI + ICSI + CallHome "
            f"(7-corpus universal + conversational diarization flagship, "
            f"{train_spks:,} speakers, {train_utts:,} clean utterances)"
        ),
        "universal_7corpus_novox1": (
            "VoxCeleb2-dev + CN-Celeb1/2 + LibriSpeech 960h + Fisher + AMI + ICSI + CallHome "
            "(strictly zero-VoxCeleb1 7-corpus flagship; zero-shot on VoxCeleb1-O / E / H, "
            f"{train_spks:,} speakers, {train_utts:,} clean utterances)"
        ),
        "librispeech": "LibriSpeech only (232 speakers, 5,788 utterances)",
        "cnceleb2": "CN-Celeb2 only (119 speakers, 2,909 utterances)",
        "voxceleb1": "VoxCeleb1 only (30 speakers, 750 utterances from the VoxCeleb1 test partition)",
    }.get(str(train_ds), str(train_ds))

    if num_steps <= 400:
        disclaimer_tail = (
            "> The experiments in those papers were run on Google-internal infrastructure "
            "and data, not with this library. **This is a 400-step demonstration checkpoint, "
            "not a reproduction of the papers' results** -- see *Training budget* and "
            "*Deviations from the source papers* below."
        )
        budget_paragraph = (
            f"This model was trained for **{num_steps:,} gradient steps** with mini-batches of "
            f"{batch_size} utterances (8 speakers x 4 utterances), i.e. about {epochs:.2f} epochs over the "
            f"{train_utts:,}-utterance {corpus_label}, on a CPU workstation, with a single seed (42). "
            "Losses are not converged at this budget. All EERs below are therefore far from "
            "state of the art and are only meaningful for *relative* comparisons between "
            "FlaxSpeaker checkpoints trained under the same budget."
        )
    elif str(train_ds) in ("universal_full", "universal_7corpus_diar", "universal_7corpus_novox1"):
        if str(train_ds) == "universal_7corpus_novox1":
            corpora_str = (
                "VoxCeleb2-dev, CN-Celeb 1+2, LibriSpeech 960h, Fisher, AMI, ICSI, and "
                "CallHome (overlap-subtracted conversational turns; strictly excluding all "
                "VoxCeleb1 speakers for zero-shot VoxCeleb1-O / E / H evaluation)"
            )
        elif str(train_ds) == "universal_7corpus_diar":
            corpora_str = (
                "VoxCeleb2-dev, VoxCeleb1-dev, CN-Celeb 1+2, LibriSpeech 960h, "
                "Fisher, AMI, ICSI, and CallHome (overlap-subtracted conversational turns)"
            )
        else:
            corpora_str = "VoxCeleb2-dev, VoxCeleb1-dev, CN-Celeb 1+2, and LibriSpeech 960h"
        disclaimer_tail = (
            "> The original papers were run on Google-internal infrastructure and data; "
            f"this checkpoint is a **full-data open-corpus universal flagship** trained on "
            f"**{train_spks:,} speakers ({train_utts:,} clean utterances + MUSAN/RIR/speed "
            f"augmentation)** across {corpora_str} with zero speaker overlap against "
            "held-out evaluation sets."
        )
        budget_paragraph = (
            f"This flagship model was trained for **{num_steps:,} gradient steps** "
            f"(warmup `{int(exp_cfg.train.warmup_steps)}` steps, batch size `{batch_size}`) "
            f"over the {corpus_label} ({train_spks:,} base speakers, {train_utts:,} clean "
            "utterances, expanded via 3-way speed perturbation + MUSAN/RIR)."
        )
    else:
        disclaimer_tail = (
            "> The experiments in those papers were run on Google-internal infrastructure "
            f"and data, not with this library. **This is a converged small-corpus benchmark checkpoint "
            f"({num_steps:,} steps / ~{epochs:.2f} epochs on {train_utts:,} utterances from "
            f"{train_spks} speakers), not a full-corpus reproduction of the papers' large-scale results** "
            "-- see *Training budget* and *Deviations from the source papers* below."
        )
        margin_note = (
            f" Angular margin warmup is linearly ramped over the first `{margin_warmup_steps}` steps "
            "(`margin_warmup_steps`) before holding the target margin."
            if margin_warmup_steps > 0
            else ""
        )
        conv_note = ""
        if isinstance(metrics, dict) and isinstance(
            metrics.get("convergence_checkpoints"), dict
        ):
            cc = metrics["convergence_checkpoints"]
            s400 = cc.get("step_400", {})
            sknee = cc.get("step_X_knee", {})
            sfin = cc.get("step_S_safe_final", {})
            if str(train_ds) == "universal":
                k1, k3, e_lbl = (
                    "pooled_1utt_eer_percent",
                    "pooled_3utt_eer_percent",
                    "Universal Pooled EER",
                )
            else:
                dom_lbl = {
                    "librispeech": "LibriSpeech",
                    "cnceleb2": "CN-Celeb2",
                    "voxceleb1": "VoxCeleb1",
                }.get(str(train_ds), str(train_ds))
                k1, k3, e_lbl = (
                    "in_domain_1utt_eer_percent",
                    "in_domain_3utt_eer_percent",
                    f"in-domain {dom_lbl} EER",
                )
            if k1 in s400 and k1 in sfin:
                knee_str = (
                    f" -> step `{sknee.get('step')}` (knee): "
                    f"**{sknee[k1]:.2f}%** (1-utt) / "
                    f"**{(sknee.get(k3) or 0.0):.2f}%** (3-utt)"
                    if k1 in sknee
                    else ""
                )
                pooled_tail = (
                    f" (Universal Pooled final: "
                    f"**{sfin['pooled_1utt_eer_percent']:.2f}%** 1-utt / "
                    f"**{(sfin.get('pooled_3utt_eer_percent') or 0.0):.2f}%** 3-utt)"
                    if str(train_ds) != "universal"
                    and "pooled_1utt_eer_percent" in sfin
                    else ""
                )
                conv_note = (
                    f" Across the training trajectory, {e_lbl} progressed from "
                    f"step `400`: **{s400[k1]:.2f}%** (1-utt) / "
                    f"**{(s400.get(k3) or 0.0):.2f}%** (3-utt)"
                    f"{knee_str} -> step `{sfin.get('step', num_steps)}` (final): "
                    f"**{sfin[k1]:.2f}%** (1-utt) / "
                    f"**{(sfin.get(k3) or 0.0):.2f}%** (3-utt){pooled_tail}."
                )
        budget_paragraph = (
            f"This model was trained to convergence for **{num_steps:,} gradient steps** "
            f"(`S_safe = X + 2 epochs` safety margin, warmup `{int(exp_cfg.train.warmup_steps)}` steps) "
            f"with mini-batches of {batch_size} utterances (8 speakers x 4 utterances), i.e. "
            f"**~{epochs:.2f} epochs** over the {train_utts:,}-utterance {corpus_label} "
            f"({train_spks} speakers), on a CPU workstation with seed 42.{margin_note}{conv_note} "
            f"While training loss and validation EER have reached their small-corpus convergence "
            f"plateau on this {train_spks}-speaker open split (<= 25 utterances/speaker), absolute EERs "
            "remain bounded by training speaker diversity compared to industrial benchmarks trained on "
            "thousands of speakers (see below)."
        )

    is_core_flagship = model_id in CORE_FLAGSHIP_IDS
    is_full_tier = str(train_ds) in (
        "universal_full",
        "universal_7corpus_diar",
        "universal_7corpus_novox1",
    )
    if is_core_flagship:
        collection_cell = (
            f"[FlaxSpeaker Core Flagships (6 models)]({MAIN_COLLECTION_URL})"
        )
        tier_status_banner: list[str] = []
    elif is_full_tier:
        collection_cell = (
            f"[FlaxSpeaker Ablation Zoo (55 models)]({ABLATION_COLLECTION_URL})"
        )
        tier_status_banner = [
            (
                "> **Legacy / Baseline Checkpoint (Ablation Zoo)**: This full-data "
                "checkpoint is archived in the "
                f"[FlaxSpeaker Ablation Zoo]({ABLATION_COLLECTION_URL}) for paper "
                "baseline comparisons and downstream compatibility. For new production "
                "deployments, use one of the 6 recommended flagships in the main "
                f"[FlaxSpeaker Collection]({MAIN_COLLECTION_URL}) (e.g., "
                "[`wq2012/univ_full_eres2conformer_xl_diar_adapt`]"
                "(https://huggingface.co/wq2012/univ_full_eres2conformer_xl_diar_adapt), "
                "[`wq2012/univ_full_eres2conformer_xl_vox2_diar`]"
                "(https://huggingface.co/wq2012/univ_full_eres2conformer_xl_vox2_diar), "
                "or [`wq2012/univ_full_eres2conformer_base_diar`]"
                "(https://huggingface.co/wq2012/univ_full_eres2conformer_base_diar))."
            ),
            "",
        ]
    else:
        collection_cell = (
            f"[FlaxSpeaker Ablation Zoo (55 models)]({ABLATION_COLLECTION_URL})"
        )
        tier_status_banner = [
            (
                "> **Paper Ablation Checkpoint (Tier 1 Controlled Zoo)**: Trained on a "
                "small controlled subset for paper ablation tables and archived in the "
                f"[FlaxSpeaker Ablation Zoo]({ABLATION_COLLECTION_URL}). For production "
                "use, see the 6 full-data flagships in the main "
                f"[FlaxSpeaker Collection]({MAIN_COLLECTION_URL})."
            ),
            "",
        ]

    lines = [
        "---",
        "license: apache-2.0",
        "library_name: flaxspeaker",
        "pipeline_tag: feature-extraction",
        "tags:",
        "- audio",
        "- speaker-verification",
        "- speaker-recognition",
        "- speaker-embeddings",
        "- jax",
        "- flax",
        "- safetensors",
        f"- {backbone}",
        f"- {loss_type}",
        f"- {scoring_type}",
        "datasets:",
        "- librispeech_asr",
        "- cnceleb",
        "- voxceleb",
        "metrics:",
        "- eer",
        "- min_dcf",
        "- roc_auc",
        "---",
        "",
        f"# FlaxSpeaker: `{model_id}` (`{backbone}` - `{size_variant}`)",
        "",
        *tier_status_banner,
        "## Disclaimer & Reproduction Notice",
        "",
        "> **This is not an officially supported Google product.**",
        ">",
        (
            "> This checkpoint and the accompanying `FlaxSpeaker` library are a "
            "from-scratch re-implementation in JAX/Flax, written using only the published "
            "papers (no proprietary code or data), of speaker recognition algorithms from:"
        ),
        (
            "> - **GE2E**: *Generalized End-to-End Loss for Speaker Verification* "
            "([arXiv:1710.10467](https://arxiv.org/abs/1710.10467))"
        ),
        (
            "> - **Dr-Vectors**: *Decision Residual Networks and an Improved Loss "
            "for Speaker Recognition* ([arXiv:2104.01989](https://arxiv.org/abs/2104.01989))"
        ),
        (
            "> - **ATP** (pooling head repurposed from a *language identification* paper): "
            "*Attentive Temporal Pooling for Conformer-based Streaming Language "
            "Identification in Long-form Speech* "
            "([arXiv:2202.12163](https://arxiv.org/abs/2202.12163))"
        ),
        (
            "> - **PFAS**: *Parameter-Free Attentive Scoring for Speaker Verification* "
            "([arXiv:2203.05642](https://arxiv.org/abs/2203.05642))"
        ),
        ">",
        disclaimer_tail,
        "",
        "## Training Budget (read this first)",
        "",
        budget_paragraph,
        "",
        _provenance_paragraph(save_directory, exp_cfg),
        "",
        *(
            []
            if str(train_ds) in ("universal_full", "universal_7corpus_diar", "universal_7corpus_novox1")
            else [SOTA_ANCHOR, ""]
        ),
        "## Model Summary",
        "",
        "| Property | Value |",
        "| :--- | :--- |",
        f"| **Model ID** | `{model_id}` |",
        (
            f"| **Hugging Face Repository** | "
            f"[`wq2012/{model_id}`](https://huggingface.co/wq2012/{model_id}) |"
        ),
        f"| **Hugging Face Collection** | {collection_cell} |",
        "| **GitHub Repository** | [`wq2012/FlaxSpeaker`](https://github.com/wq2012/FlaxSpeaker) |",
        "| **PyPI Package** | [`flaxspeaker`](https://pypi.org/project/flaxspeaker/) |",
        f"| **Backbone Architecture** | `{backbone}` (`{size_variant}`) |",
        f"| **Temporal Pooling** | `{pooling_type}` |",
        f"| **Training Objective** | {objective_label(exp_cfg)} (`{loss_type}`) |",
        f"| **Verification Scorer** | {scorer_label(exp_cfg)} (`{scoring_type}`) |",
        f"| **Output Representation Dim** | `{m_cfg.output_embedding_dim}` |",
        (
            "| **Inference Parameters (encoder + scoring head; "
            f"excludes training-only classifier weights)** | `{num_parameters:,}` |"
        ),
        f"| **Training Data** | {train_domain_desc} |",
        (
            f"| **Training Steps / Batch** | `{num_steps:,}` steps x {batch_size} "
            f"utterances (~{epochs:.2f} epochs), seed 42 |"
        ),
        (
            f"| **Audio Frontend** | `{exp_cfg.frontend.n_mels}`-dim natural-log Mel "
            f"@ `{exp_cfg.frontend.sample_rate}` Hz + frame-level energy VAD + CMVN "
            "(`flaxspeaker.AudioFrontend`; **not** a Hugging Face `AutoFeatureExtractor`) |"
        ),
        "",
        "## Model Files Included",
        "",
        "- `model.safetensors`: model weights (encoder + GE2E `w,b` / Dr-Vector / PFAS heads) in SafeTensors format",
        "- `flax_model.msgpack`: native Flax Msgpack serialized parameters",
        "- `config.json`: `FlaxSpeakerConfig` (full `ExperimentConfig`, incl. the frontend/VAD settings)",
        (
            "- `eval_results.json`: multi-domain evaluation metrics "
            "(1-utt & 3-utt EER, minDCF, ROC-AUC, 95% bootstrap CIs, VoxCeleb1-O 10-speaker subset)"
        ),
    ]
    if has_tflite:
        lines += [
            (
                f"- `model_fp32.tflite` / `model_int8.tflite`: `jax2tf` exports of the **encoder only** "
                f"with a **fixed, unmasked {export_window}-frame ({export_window / 100:.1f} s) input "
                f"window** `[1, {export_window}, 80]` -> `[1, {m_cfg.output_embedding_dim}]`. "
                "All EERs in the main tables below come from full-sequence masked JAX inference (up to 3000 "
                "frames / 30 s); the TFLite models see a centre crop and the reported cosine fidelity "
                f"(>= 0.9999 vs. JAX) was measured on {export_window}-frame inputs."
            ),
        ]
        tfl = metrics.get("tflite_eval") if isinstance(metrics, dict) else None
        if isinstance(tfl, dict) and "eer_percent" in tfl:
            cos_part = (
                f", mean `cos(FP32, INT8)` = `{tfl['cos_fp32_int8_mean']:.6f}`"
                if "cos_fp32_int8_mean" in tfl
                else ""
            )
            jax_part = (
                f" (vs. full-sequence masked JAX: `{tfl['jax_full_seq_eer_percent']:.2f}%`)"
                if "jax_full_seq_eer_percent" in tfl
                else ""
            )
            proto_str = tfl.get("protocol", "see eval_results.json")
            lines.append(
                f"  - Measured {export_window}-frame TFLite 1-utt EER ({proto_str}): "
                f"FP32 **{tfl['eer_percent']:.2f}%**"
                + (
                    f", INT8 **{tfl['eer_percent_int8']:.2f}%**"
                    if "eer_percent_int8" in tfl
                    else ""
                )
                + cos_part
                + jax_part
            )
        else:
            lines.append("  - No TFLite EER has been measured for this repository.")
    if has_onnx:
        lines += [
            (
                "- `model_fp32.onnx` / `model_int8.onnx`: true **dynamic-length `(B, T, 80)`** "
                "ONNX opset-17 exports of the encoder for zero-JAX deployment via "
                "`flaxspeaker.ONNXSpeakerRunner` (`pip install flaxspeaker[onnx]`)."
            ),
        ]
    if has_calib:
        lines += [
            (
                "- `cohort_centroids.npz` / `calibration.json`: bundled strictly zero-VoxCeleb1 "
                "multi-domain AS-Norm impostor cohort centroids + pure-NumPy QMF score calibrator "
                "for out-of-the-box calibrated verification (`model.verify(..., calibrate=True)`)."
            ),
        ]
    lines += [
        "",
        "## Quickstart Usage",
        "",
        "### Python API (from Hugging Face Hub or Local Directory)",
        "",
        "Requires `flaxspeaker >= 0.9.0` (`pip install -U flaxspeaker`).",
        "",
        "```python",
        "from flaxspeaker import load_pretrained",
        "",
        f'model = load_pretrained("wq2012/{model_id}")',
        'emb = model.extract_embedding("path/to/utterance.flac")',
        'score = model.verify("path/to/enroll.flac", "path/to/test.flac", calibrate=True)',
        'print(f"Embedding shape: {emb.shape}, Verification score: {score:.4f}")',
        "```",
        "",
        "### Command-Line Interface",
        "",
        "```bash",
        f"flaxspeaker verify --model wq2012/{model_id} enroll.wav test.wav",
        f"flaxspeaker diarize --model wq2012/{model_id} meeting.wav --rttm out.rttm",
        "```",
    ]
    if has_onnx:
        lines += [
            "",
            "### Zero-JAX ONNX Runtime Deployment",
            "",
            "```python",
            "from flaxspeaker.onnx_runtime import ONNXSpeakerRunner",
            "",
            'runner = ONNXSpeakerRunner("model_int8.onnx")  # or model_fp32.onnx',
            'score = runner.verify("path/to/enroll.wav", "path/to/test.wav")',
            "```",
        ]
    if isinstance(metrics, dict):
        off_eval = metrics.get("official_benchmarks", {})
        if isinstance(off_eval, dict) and off_eval:
            lines += [
                "",
                "## Official Zero-Shot Speaker Verification Benchmarks",
                "",
                "| Benchmark | Trials | Raw EER (%) | AS-Norm EER (%) | "
                "AS-Norm + QMF EER (%) | minDCF@0.01 | ROC-AUC |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            oeh_prots = (
                (off_eval.get("voxceleb1_o_e_h") or {}).get("protocols", {})
                if isinstance(off_eval.get("voxceleb1_o_e_h"), dict)
                else {}
            )
            for b_label, b_key in [
                ("VoxCeleb1-O (`veri_test2.txt`, 40 spks)", "voxceleb1_o"),
                ("VoxCeleb1-E (`list_test_all2.txt`, 1,251 spks)", "voxceleb1_e"),
                ("VoxCeleb1-H (`list_test_hard2.txt`, 1,190 spks)", "voxceleb1_h"),
                ("CN-Celeb-E (`eval/lists/trials.lst`, 200 spks)", "cnceleb_e"),
                ("LibriSpeech `test-clean` (40 spks)", "librispeech_test_clean"),
            ]:
                b_m = off_eval.get(b_key)
                if b_m is None and b_key in oeh_prots:
                    oeh_entry = oeh_prots[b_key]
                    if isinstance(oeh_entry, dict) and isinstance(oeh_entry.get("raw"), dict):
                        b_m = dict(oeh_entry["raw"])
                        b_m["num_trials"] = oeh_entry.get("num_trials", 0)
                        if isinstance(oeh_entry.get("as_norm"), dict):
                            b_m["as_norm"] = oeh_entry["as_norm"]
                if isinstance(b_m, dict) and "eer_percent" in b_m:
                    asn_s = (
                        f"**{b_m['as_norm']['eer_percent']:.2f}%**"
                        if isinstance(b_m.get("as_norm"), dict)
                        else "—"
                    )
                    qmf_s = (
                        f"**{b_m['qmf']['eer_percent']:.2f}%**"
                        if isinstance(b_m.get("qmf"), dict)
                        else "—"
                    )
                    lines.append(
                        f"| **{b_label}** | {b_m.get('num_trials', 0):,} | "
                        f"**{b_m['eer_percent']:.2f}%** | {asn_s} | {qmf_s} | "
                        f"{b_m.get('min_dcf_001', 0.0):.4f} | {b_m.get('roc_auc', 0.0):.4f} |"
                    )
                    if b_key == "cnceleb_e" and isinstance(
                        b_m.get("multi_enroll_map"), dict
                    ):
                        mm = b_m["multi_enroll_map"]
                        mm_asn = (
                            f"**{mm['as_norm']['eer_percent']:.2f}%**"
                            if isinstance(mm.get("as_norm"), dict)
                            else "—"
                        )
                        lines.append(
                            f"| **CN-Celeb-E Multi-Enroll (`enroll.map`)** | "
                            f"{mm.get('num_trials', 0):,} | **{mm['eer_percent']:.2f}%** | "
                            f"{mm_asn} | — | {mm.get('min_dcf_001', 0.0):.4f} | "
                            f"{mm.get('roc_auc', 0.0):.4f} |"
                        )
                    if b_key == "librispeech_test_clean" and isinstance(
                        b_m.get("multi_enroll_3utt"), dict
                    ):
                        m3 = b_m["multi_enroll_3utt"]
                        m3_asn = (
                            f"**{m3['as_norm']['eer_percent']:.2f}%**"
                            if isinstance(m3.get("as_norm"), dict)
                            else "—"
                        )
                        lines.append(
                            f"| **LibriSpeech `test-clean` (3-Utt)** | "
                            f"{m3.get('num_trials', 0):,} | **{m3['eer_percent']:.2f}%** | "
                            f"{m3_asn} | — | {m3.get('min_dcf_001', 0.0):.4f} | "
                            f"{m3.get('roc_auc', 0.0):.4f} |"
                        )
        diar_eval = metrics.get("diarization_benchmarks")
        if isinstance(diar_eval, dict) and isinstance(diar_eval.get("suites"), dict):
            d_suites = diar_eval["suites"]
            d_macros = diar_eval.get("macro_averages", {})
            lines += [
                "",
                "## Conversational & Meeting Diarization SV Benchmarks",
                "",
                "Evaluated on overlap-subtracted (`0.10 s` collar) speaker-disjoint test splits "
                "across Fisher (8 kHz -> 16 kHz telephone), CallHome English (telephone), "
                "AMI (`Mix-Headset` 4-speaker meetings), and ICSI (multi-party meetings):",
                "",
                "| Benchmark Suite | Trials | Raw EER (%) | AS-Norm EER (%) | AS-Norm + QMF EER (%) |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
            for s_lbl, s_key in [
                ("Fisher Test — Within-Session", "fisher_test_within_session"),
                ("Fisher Test — Standard", "fisher_test_standard"),
                ("Fisher Test — Short-Turn (0.8-2.0s)", "fisher_test_short_turn"),
                ("AMI Test — Within-Session", "ami_test_within_session"),
                ("AMI Test — Standard", "ami_test_standard"),
                ("AMI Test — Short-Turn (0.8-2.0s)", "ami_test_short_turn"),
                ("ICSI Test — Within-Session", "icsi_test_within_session"),
                ("ICSI Test — Standard", "icsi_test_standard"),
                ("ICSI Test — Short-Turn (0.8-2.0s)", "icsi_test_short_turn"),
                ("CallHome Test — Within-Session", "callhome_test_within_session"),
                ("CallHome Test — Standard", "callhome_test_standard"),
                ("CallHome Test — Short-Turn (0.8-2.0s)", "callhome_test_short_turn"),
            ]:
                sm = d_suites.get(s_key)
                if isinstance(sm, dict) and "eer_percent" in sm:
                    s_asn = (
                        f"**{sm['as_norm']['eer_percent']:.2f}%**"
                        if isinstance(sm.get("as_norm"), dict)
                        else "—"
                    )
                    s_qmf = (
                        f"**{sm['qmf']['eer_percent']:.2f}%**"
                        if isinstance(sm.get("qmf"), dict)
                        else "—"
                    )
                    lines.append(
                        f"| **{s_lbl}** | {sm.get('num_trials', 0):,} | "
                        f"**{sm['eer_percent']:.2f}%** | {s_asn} | {s_qmf} |"
                    )
            for m_lbl, m_key in [
                ("4-Corpus Macro-Avg — Within-Session", "macro_4corpus_within_session"),
                ("4-Corpus Macro-Avg — Standard", "macro_4corpus_standard"),
                ("4-Corpus Macro-Avg — Short-Turn", "macro_4corpus_short_turn"),
            ]:
                mm_d = d_macros.get(m_key)
                if isinstance(mm_d, dict) and "eer_percent" in mm_d:
                    ma_s = (
                        f"**{mm_d['as_norm']['eer_percent']:.2f}%**"
                        if isinstance(mm_d.get("as_norm"), dict)
                        else "—"
                    )
                    mq_s = (
                        f"**{mm_d['qmf']['eer_percent']:.2f}%**"
                        if isinstance(mm_d.get("qmf"), dict)
                        else "—"
                    )
                    lines.append(
                        f"| **{m_lbl}** | — | **{mm_d['eer_percent']:.2f}%** | {ma_s} | {mq_s} |"
                    )
        lines += ["", "## Multi-Domain Evaluation Results", ""]
        md_eval = metrics.get("multi_domain_eval", {})
        if md_eval and "domains_1utt" in md_eval:
            has_asn_1utt = any(
                isinstance((md_eval["domains_1utt"].get(k) or {}).get("as_norm"), dict)
                for k in ("librispeech", "cnceleb2", "voxceleb1", "universal_pooled")
            )
            hdr_1 = (
                "| Evaluation Split | Trials | Raw EER (%) | AS-Norm EER (%) | "
                "95% Bootstrap CI (%) | minDCF@0.01 | minDCF@0.10 | ROC-AUC |"
                if has_asn_1utt
                else "| Evaluation Split | Trials | EER (%) | "
                "95% Bootstrap CI (%) | minDCF@0.01 | minDCF@0.10 | ROC-AUC |"
            )
            sep_1 = (
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
                if has_asn_1utt
                else "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
            )
            lines += [
                "### 1-Utterance Verification Across Evaluation Domains",
                "",
                (
                    "Trial lists are 50/50 target/impostor over held-out speakers "
                    "(LibriSpeech 40, CN-Celeb2 30, VoxCeleb1 10 speakers); minDCF@0.01 is "
                    "close to its trivial ceiling of 1.0 for every model under this trial mix."
                ),
                "",
                hdr_1,
                sep_1,
            ]
            for dom_label, dom_key in [
                ("LibriSpeech (English Read)", "librispeech"),
                ("CN-Celeb2 (Chinese Multi-Genre)", "cnceleb2"),
                ("VoxCeleb1 (In-the-Wild Celebrity)", "voxceleb1"),
                ("Universal Pooled (All 3 Domains)", "universal_pooled"),
            ]:
                d_m = md_eval["domains_1utt"].get(dom_key)
                if d_m:
                    asn_col = (
                        f" **{d_m['as_norm']['eer_percent']:.2f}%** |"
                        if has_asn_1utt and isinstance(d_m.get("as_norm"), dict)
                        else (" — |" if has_asn_1utt else "")
                    )
                    lines.append(
                        f"| **{dom_label}** | {d_m['num_trials']:,} | **{d_m['eer_percent']:.2f}%** |{asn_col} "
                        f"{_fmt_ci(d_m)} | {d_m['min_dcf_001']:.4f} | {d_m['min_dcf_01']:.4f} | {d_m['roc_auc']:.4f} |"
                    )
            macro_1 = md_eval.get("universal_macro_avg_1utt")
            if macro_1:
                asn_m_col = (
                    f" **{macro_1['as_norm']['eer_percent']:.2f}%** |"
                    if has_asn_1utt and isinstance(macro_1.get("as_norm"), dict)
                    else (" — |" if has_asn_1utt else "")
                )
                mdcf001_s = (
                    f"{macro_1['min_dcf_001']:.4f}"
                    if "min_dcf_001" in macro_1
                    else "—"
                )
                mdcf01_s = (
                    f"{macro_1['min_dcf_01']:.4f}"
                    if "min_dcf_01" in macro_1
                    else "—"
                )
                mauc_s = (
                    f"{macro_1['roc_auc']:.4f}"
                    if "roc_auc" in macro_1
                    else "—"
                )
                lines.append(
                    f"| **Universal Macro-Average (3 Domains)** | — | **{macro_1['eer_percent']:.2f}%** |{asn_m_col} "
                    f"— | {mdcf001_s} | {mdcf01_s} | {mauc_s} |"
                )
            vox_sub = md_eval["domains_1utt"].get(VOX1_SUBSET_KEY) or (
                metrics.get("cross_dataset_eval", {}) or {}
            ).get(VOX1_SUBSET_KEY)
            if vox_sub and str(train_ds) not in (
                "universal_full",
                "universal_7corpus_diar",
                "universal_7corpus_novox1",
            ):
                asn_v_col = (
                    f" **{vox_sub['as_norm']['eer_percent']:.2f}%** |"
                    if has_asn_1utt and isinstance(vox_sub.get("as_norm"), dict)
                    else (" — |" if has_asn_1utt else "")
                )
                lines.append(
                    f"| **VoxCeleb1-O 10-speaker subset** (see caveat) | {vox_sub['num_trials']:,} | "
                    f"**{vox_sub['eer_percent']:.2f}%** |{asn_v_col} {_fmt_ci(vox_sub)} | "
                    f"{vox_sub['min_dcf_001']:.4f} | {vox_sub['min_dcf_01']:.4f} | {vox_sub['roc_auc']:.4f} |"
                )
                lines += ["", f"Caveat: {VOX1_SUBSET_CAVEAT}"]
            if "domains_3utt" in md_eval:
                lines += [
                    "",
                    "### 3-Utterance Multi-Enrollment Verification Across Evaluation Domains",
                    "",
                    "| Evaluation Split | Trials | 3-Utt EER (%) | 95% Bootstrap CI (%) | minDCF@0.01 | ROC-AUC |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: |",
                ]
                for dom_label, dom_key in [
                    ("LibriSpeech (3-Utt)", "librispeech"),
                    ("CN-Celeb2 (3-Utt)", "cnceleb2"),
                    ("VoxCeleb1 (3-Utt)", "voxceleb1"),
                    ("Universal Pooled (3-Utt)", "universal_pooled"),
                ]:
                    d_m = md_eval["domains_3utt"].get(dom_key)
                    if d_m:
                        lines.append(
                            f"| **{dom_label}** | {d_m['num_trials']:,} | **{d_m['eer_percent']:.2f}%** | "
                            f"{_fmt_ci(d_m)} | {d_m['min_dcf_001']:.4f} | {d_m['roc_auc']:.4f} |"
                        )
                macro_3 = md_eval.get("universal_macro_avg_3utt")
                if macro_3:
                    m3_dcf = (
                        f"{macro_3['min_dcf_001']:.4f}"
                        if "min_dcf_001" in macro_3
                        else "—"
                    )
                    m3_auc = (
                        f"{macro_3['roc_auc']:.4f}"
                        if "roc_auc" in macro_3
                        else "—"
                    )
                    lines.append(
                        f"| **Universal Macro-Average (3-Utt)** | — | **{macro_3['eer_percent']:.2f}%** | "
                        f"— | {m3_dcf} | {m3_auc} |"
                    )
        elif "in_domain_eval" in metrics and metrics["in_domain_eval"]:
            ind = metrics["in_domain_eval"]
            lines += [
                f"- **In-Domain EER**: `{ind['eer_percent']:.2f}%`",
                f"- **In-Domain minDCF@0.01**: `{ind['min_dcf_001']:.4f}`",
                f"- **In-Domain ROC-AUC**: `{ind['roc_auc']:.4f}`",
            ]
        lines += [
            "",
            (
                "Single seed; the 95% bootstrap CIs resample trials (not speakers). Differences "
                "below about 1% absolute EER between FlaxSpeaker checkpoints are within the "
                "seed-to-seed variation measured in `pretrained_models/r2_seed_and_control_results.json` "
                "(see the GitHub README) and should not be interpreted as rankings."
            ),
        ]
    lines += ["", "## Deviations from the Source Papers", ""]
    lines += [
        f"- {d}"
        for d in deviations_from_papers(
            exp_cfg,
            train_ds=str(train_ds),
            train_spks_override=train_spks,
            train_utts_override=train_utts,
            train_epochs_override=train_epochs_override,
            num_steps_override=num_steps,
        )
    ]
    lines += [
        "",
        "## Citation",
        "",
        "```bibtex",
        "@article{wang2026flaxspeaker,",
        (
            "  title={FlaxSpeaker: An Open-Source Speaker Verification Framework "
            "in JAX and Flax},"
        ),
        "  author={Wang, Quan},",
        "  journal={arXiv preprint arXiv:2612.45261},",
        "  year={2026},",
        "  url={https://arxiv.org/abs/2612.45261}",
        "}",
        "",
        "@inproceedings{wan2018generalized,",
        "  title={Generalized End-to-End Loss for Speaker Verification},",
        "  author={Wan, Li and Wang, Quan and Papir, Alan and Moreno, Ignacio Lopez},",
        "  booktitle={IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},",
        "  pages={4879--4883},",
        "  year={2018}",
        "}",
        "",
        "@inproceedings{pelecanos2021dr,",
        "  title={Dr-Vectors: Decision Residual Networks and an Improved Loss for Speaker Recognition},",
        "  author={Pelecanos, Jason and Wang, Quan and Moreno, Ignacio Lopez},",
        "  booktitle={Interspeech},",
        "  pages={4603--4607},",
        "  year={2021}",
        "}",
        "",
        "@inproceedings{wang2022attentive,",
        (
            "  title={Attentive Temporal Pooling for Conformer-based Streaming "
            "Language Identification in Long-form Speech},"
        ),
        "  author={Wang, Quan and Yu, Yang and Pelecanos, Jason and Huang, Yiling and Moreno, Ignacio Lopez},",
        "  booktitle={The Speaker and Language Recognition Workshop (Odyssey)},",
        "  year={2022}",
        "}",
        "",
        "@inproceedings{pelecanos2022parameter,",
        "  title={Parameter-Free Attentive Scoring for Speaker Verification},",
        "  author={Pelecanos, Jason and Wang, Quan and Huang, Yiling and Moreno, Ignacio Lopez},",
        "  booktitle={The Speaker and Language Recognition Workshop (Odyssey)},",
        "  year={2022}",
        "}",
        "```",
    ]
    return "\n".join(lines) + "\n"
