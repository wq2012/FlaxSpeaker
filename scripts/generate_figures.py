#!/usr/bin/env python3
"""Generate publication-quality vector PDF and PNG figures for the FlaxSpeaker paper."""

import argparse
import json
import os

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

# Embed TrueType (Type 42) fonts in PDF/PS output (no Type 3 bitmap fonts)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "sans-serif"

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if os.path.basename(_PARENT_DIR) == "FlaxSpeaker":
    _DEFAULT_REPO_ROOT = _PARENT_DIR
    _DEFAULT_FIG_DIR = os.path.join(_PARENT_DIR, "resources")
else:
    _DEFAULT_REPO_ROOT = os.path.join(
        os.path.dirname(_PARENT_DIR), "FlaxSpeaker"
    )
    _DEFAULT_FIG_DIR = _THIS_DIR

PAPER_FIG_DIR = os.environ.get("FLAXSPEAKER_PAPER_FIG_DIR", _DEFAULT_FIG_DIR)
REPO_ROOT = os.environ.get("FLAXSPEAKER_REPO_ROOT", _DEFAULT_REPO_ROOT)


def _ci(entry, lo_default=0.8):
    """Returns (err_low, err_high) for an eval entry with bootstrap CI fields."""
    v = entry["eer_percent"]
    return (
        v - entry.get("eer_ci95_low_percent", v - lo_default),
        entry.get("eer_ci95_high_percent", v + lo_default) - v,
    )


def draw_architecture_diagram(
    repo_root: str = REPO_ROOT,
    paper_fig_dir: str = PAPER_FIG_DIR,
) -> None:
    """Draws Figure 1: End-to-End FlaxSpeaker Universal Speaker Recognition Pipeline."""
    os.makedirs(paper_fig_dir, exist_ok=True)
    os.makedirs(os.path.join(repo_root, "resources"), exist_ok=True)
    plt.close("all")
    fig, ax = plt.subplots(figsize=(11.6, 4.05), dpi=300)
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 4.05)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(
        5.8,
        3.86,
        "FlaxSpeaker: Multi-Domain Speaker Verification Pipeline (JAX / Flax)",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
    )

    def add_stage(x, y, w, h, title, shape_tag, items, bg, border, hdr):
        rect = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.10",
            linewidth=1.5,
            edgecolor=border,
            facecolor=bg,
        )
        ax.add_patch(rect)
        hdr_h = 0.36
        hdr_rect = FancyBboxPatch(
            (x, y + h - hdr_h),
            w,
            hdr_h,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            linewidth=1.1,
            edgecolor=border,
            facecolor=hdr,
        )
        ax.add_patch(hdr_rect)
        ax.text(
            x + w / 2,
            y + h - hdr_h / 2,
            title,
            ha="center",
            va="center",
            fontsize=9.3,
            fontweight="bold",
            color="#FFFFFF",
        )
        # Tensor shape pill
        ax.text(
            x + w / 2,
            y + h - hdr_h - 0.19,
            shape_tag,
            ha="center",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color=hdr,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#FFFFFF",
                edgecolor=border,
                lw=0.8,
            ),
        )
        top_y = y + h - hdr_h - 0.41
        step = (h - hdr_h - 0.46) / max(len(items), 1)
        for idx, item in enumerate(items):
            prefix = "  " if item.startswith("  ") else "• "
            ax.text(
                x + 0.10,
                top_y - idx * step,
                f"{prefix}{item}",
                ha="left",
                va="center",
                fontsize=8.1,
                color="#1E293B",
            )

    def add_arrow(x1, y1, x2, y2, label=""):
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3.2",
            mutation_scale=1.0,
            lw=1.6,
            color="#334155",
        )
        ax.add_patch(arr)
        if label:
            ax.text(
                (x1 + x2) / 2,
                (y1 + y2) / 2 + 0.11,
                label,
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color="#0F172A",
            )

    # Top row: 4 main forward-pass stages
    y_top, h_top = 1.74, 1.92
    add_stage(
        0.15,
        y_top,
        2.50,
        h_top,
        "1. Multi-Domain & VAD",
        "Waveform (B, L) @ 16 kHz",
        [
            "Tier-1 (381 spk) + Tier-2 (24,110 spk)",
            "Vox1/2+CN1/2+LS+Fisher/AMI/ICSI/CH",
            "Peak AGC (1.0) + 80-d log-Mel",
            "Energy VAD: max($-42$ dB,",
            "  $P_{95}-26$ dB, $P_{10}+4.5$ dB) + CMVN",
        ],
        "#EFF6FF",
        "#3B82F6",
        "#1D4ED8",
    )

    add_stage(
        2.95,
        y_top,
        2.50,
        h_top,
        "2. Stratified Batch & Aug",
        "Features (B, T, 80) + Mask (B, T)",
        [
            "75% Within / 25% Cross-Domain",
            "Domain temp: $p_d \\propto |\\mathcal{S}_d|^{0.35}$",
            "MUSAN + RIR + 3x speed perturb,",
            "  SpecAug + NB/Tilt + $T \\sim \\mathcal{U}(90, 240)$",
            "Tier-1 $S_{\\mathrm{safe}}$ + Tier-2 5.0–5.8s LMFT",
        ],
        "#F0FDF4",
        "#22C55E",
        "#15803D",
    )

    bench_path_arch = os.path.join(
        repo_root, "pretrained_models", "benchmark_results.json"
    )
    n_total_m, n_flag_m, n_tfl_b = 55, 11, 24
    if os.path.isfile(bench_path_arch):
        with open(bench_path_arch, "r", encoding="utf-8") as fb:
            b_arch = json.load(fb)
        n_total_m = len(b_arch.get("experiments", {}))
        n_flag_m = sum(
            1 for k in b_arch.get("experiments", {}) if k.startswith("univ_full_")
        )
        n_tfl_b = len(b_arch.get("tflite_exports", {}))

    add_stage(
        5.75,
        y_top,
        2.65,
        h_top,
        "3. Masked Backbones (x7)",
        "Frame states $\\mathbf{H} \\in \\mathbb{R}^{B \\times T' \\times D}$",
        [
            "SimAM-ERes2Conformer (Large / V2 / XL)",
            "Conformer (Small–Large) | Mamba SSM",
            "ECAPA-TDNN (BN) | SE-ResNet-18/34",
            "Transformer (pre-LN + MFA) | LSTM",
            "  Exact padding-mask propagation",
        ],
        "#FEFCE8",
        "#EAB308",
        "#A16207",
    )

    add_stage(
        8.70,
        y_top,
        2.75,
        h_top,
        "4. Pooling Heads (x10) & Neck",
        "Embedding $\\mathbf{e} \\in \\mathbb{R}^{B \\times d_e}$ (PFAS: 640–2048-D)",
        [
            "Context-ATP, Hybrid-PFAS, ATP, ASP,",
            "  SAP, Stats, Mean, Last, CumStats",
            "  → LN/BN-Neck → FC(256) → $L_2$",
            "PFAS / Hybrid-PFAS: $K = 4$–$32$ keys",
            "  ($d_k = 16$–$32$, $d_v = 48$–$128$)",
        ],
        "#FAF5FF",
        "#A855F7",
        "#7E22CE",
    )

    # Arrows across top row
    add_arrow(2.65, y_top + 0.96, 2.95, y_top + 0.96)
    add_arrow(5.45, y_top + 0.96, 5.75, y_top + 0.96)
    add_arrow(8.40, y_top + 0.96, 8.70, y_top + 0.96)

    # Bottom row: Losses & Scoring + Deployment
    y_bot, h_bot = 0.08, 1.24
    add_stage(
        0.15,
        y_bot,
        6.60,
        h_bot,
        "5. Ten Losses & Four Scorers (+ Clean-K3 LMFT & Inter-TopK)",
        (
            "Batch ($N = 8$–$128$, $M = 4$) → loss $\\mathcal{L}$;  "
            "trial ($\\mathbf{e}_{\\mathrm{test}}$, $\\mathbf{e}_{\\mathrm{enr}}$) → score $s$"
        ),
        [
            "Losses: Sub-Center ($K_{\\mathrm{sc}}{=}3$) ArcFace (+ Inter-TopK) | CosFace, SphereFace, Softmax",
            "  | GE2E softmax / contrast | Extended-Set Softmax (pure Eq. 2 or BXS) | Pairwise, Triplet",
            (
                "Scoring: cosine (+ AS-Norm & QMF/QMF-v2) | Hybrid-PFAS "
                "| PFAS | Dr-Vector"
            ),
        ],
        "#FFF1F2",
        "#F43F5E",
        "#BE123C",
    )

    add_stage(
        7.10,
        y_bot,
        4.35,
        h_bot,
        "6. Edge Export & Production Ecosystem",
        f"{n_total_m} HF Hub Models + Dynamic ONNX & {n_tfl_b} TFLite",
        [
            f"Hugging Face Hub (wq2012/*): 44 Tier-1 + {n_flag_m} Tier-2 Flagships",
            "Dynamic (B,T,80) ONNX & Multi-Win TFLite + Calib.",
            "flaxspeaker CLI (verify/diarize/export) + Gradio + 100-test CI",
        ],
        "#ECFEFF",
        "#06B6D4",
        "#0E7490",
    )

    # Connecting arrows from Stage 4 to Stages 5 & 6
    # Stage 4 -> Stage 5 (loss / scoring) and Stage 4 -> Stage 6 (export): orthogonal routing.
    y_mid = (y_top + y_bot + h_bot) / 2
    for (xa, ya, xb, yb) in ((9.40, y_top, 9.40, y_mid), (9.40, y_mid, 6.40, y_mid)):
        ax.add_patch(
            FancyArrowPatch(
                (xa, ya), (xb, yb), arrowstyle="-", lw=1.6, color="#334155", zorder=6
            )
        )
    add_arrow(6.40, y_mid, 6.40, y_bot + h_bot)
    add_arrow(10.60, y_top, 10.60, y_bot + h_bot)
    ax.text(7.90, y_mid + 0.03, "train / score", ha="center", va="bottom", fontsize=7.4, color="#0F172A")
    ax.text(10.66, y_mid, "export", ha="left", va="center", fontsize=7.4, color="#0F172A")

    plt.tight_layout(pad=0.15)
    fig.savefig(
        os.path.join(paper_fig_dir, "fig1_architecture.pdf"),
        bbox_inches="tight",
    )
    fig.savefig(
        os.path.join(repo_root, "resources", "architecture_diagram.png"),
        bbox_inches="tight",
        dpi=250,
    )
    plt.close(fig)


def draw_benchmark_charts(
    repo_root: str = REPO_ROOT,
    paper_fig_dir: str = PAPER_FIG_DIR,
    benchmark_json: str | None = None,
) -> None:
    """Draws Figure 2: 4-Panel Empirical Benchmark Summary from benchmark_results.json."""
    os.makedirs(paper_fig_dir, exist_ok=True)
    os.makedirs(os.path.join(repo_root, "resources"), exist_ok=True)
    bench_path = benchmark_json or os.path.join(
        repo_root, "pretrained_models", "benchmark_results.json"
    )
    with open(
        bench_path,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)
    by_name = data["experiments"]

    plt.close("all")
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel (a): Universal Backbones 1-Utt EER across 3 domains + Pooled
    ax = axes[0, 0]
    backbones = [
        ("Conformer", "univ_conformer_small_ge2e"),
        ("Mamba", "univ_mamba_small_ge2e"),
        ("Transformer", "univ_transformer_small_ge2e"),
        ("LSTM", "univ_lstm_small_ge2e"),
        ("ECAPA-TDNN", "univ_ecapa_tdnn_small_ge2e"),
        ("ResNet-18", "univ_resnet_small_ge2e"),
    ]
    x = np.arange(len(backbones))
    w = 0.20
    ls_vals = [
        by_name[k]["multi_domain_eval"]["domains_1utt"]["librispeech"][
            "eer_percent"
        ]
        for _, k in backbones
    ]
    cn_vals = [
        by_name[k]["multi_domain_eval"]["domains_1utt"]["cnceleb2"][
            "eer_percent"
        ]
        for _, k in backbones
    ]
    vx_vals = [
        by_name[k]["multi_domain_eval"]["domains_1utt"]["voxceleb1"][
            "eer_percent"
        ]
        for _, k in backbones
    ]
    pl_vals = [
        by_name[k]["multi_domain_eval"]["domains_1utt"]["universal_pooled"][
            "eer_percent"
        ]
        for _, k in backbones
    ]
    pl_ci_low = [
        pl_vals[i]
        - by_name[k]["multi_domain_eval"]["domains_1utt"][
            "universal_pooled"
        ].get("eer_ci95_low_percent", pl_vals[i] - 0.8)
        for i, (_, k) in enumerate(backbones)
    ]
    pl_ci_high = [
        by_name[k]["multi_domain_eval"]["domains_1utt"][
            "universal_pooled"
        ].get("eer_ci95_high_percent", pl_vals[i] + 0.8)
        - pl_vals[i]
        for i, (_, k) in enumerate(backbones)
    ]

    def _dom_ci(dom):
        errs = [_ci(by_name[k]["multi_domain_eval"]["domains_1utt"][dom]) for _, k in backbones]
        return [[e[0] for e in errs], [e[1] for e in errs]]

    err_kw = {"lw": 0.8, "ecolor": "#475569"}
    ax.bar(
        x - 1.5 * w,
        ls_vals,
        w,
        yerr=_dom_ci("librispeech"),
        capsize=1.8,
        label="LibriSpeech (EN)",
        color="#3B82F6",
        error_kw=err_kw,
    )
    ax.bar(
        x - 0.5 * w,
        cn_vals,
        w,
        yerr=_dom_ci("cnceleb2"),
        capsize=1.8,
        label="CN-Celeb2 (ZH)",
        color="#F59E0B",
        error_kw=err_kw,
    )
    vx_ci = _dom_ci("voxceleb1")
    ax.bar(
        x + 0.5 * w,
        vx_vals,
        w,
        yerr=vx_ci,
        capsize=1.8,
        label="VoxCeleb1 (EN)",
        color="#10B981",
        error_kw=err_kw,
    )
    bars_p = ax.bar(
        x + 1.5 * w,
        pl_vals,
        w,
        yerr=[pl_ci_low, pl_ci_high],
        capsize=2.2,
        label="Universal Pooled",
        color="#1E293B",
        error_kw={"lw": 0.9, "ecolor": "#475569"},
    )
    for b, c_hi in zip(bars_p, pl_ci_high):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + c_hi + 0.45,
            f"{b.get_height():.1f}",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=7.0,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in backbones], fontsize=8.8)
    ax.set_ylabel("1-Utterance EER (%) [Lower is Better]", fontsize=9.2)
    ax.set_title(
        "(a) Universal backbones (Small, GE2E, 4,600 steps); 95% CIs",
        fontsize=10.0,
        fontweight="bold",
    )
    ax.set_ylim(0, 32.0)
    ax.legend(fontsize=7.8, ncol=2, loc="upper left", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Universal Losses & Scoring (Conformer-Small)
    ax = axes[0, 1]
    losses = [
        ("GE2E\nATP+cos", "univ_conformer_small_ge2e"),
        ("GE2E-C$^*$\nATP+cos", "univ_conformer_small_ge2e_contrast"),
        ("BXS$^*$\nATP+DrV$^*$", "univ_conformer_small_dr_vectors"),
        ("GE2E\nPFAS-SN$^*$", "univ_conformer_small_pfas_ge2e"),
        ("BXS$^*$\nPFAS-SN$^*$", "univ_conformer_small_pfas"),
        ("BXS$^*$\nATP+cos", "univ_conformer_small_ext_softmax"),
        ("Triplet\nATP+cos", "univ_conformer_small_triplet"),
        ("ArcFace\nATP+cos", "univ_conformer_small_arcface"),
        ("CosFace\nATP+cos", "univ_conformer_small_cosface"),
        ("SphereF.\nATP+cos", "univ_conformer_small_sphereface"),
    ]
    x2 = np.arange(len(losses))
    w2 = 0.35
    e1 = [
        by_name[k]["multi_domain_eval"]["domains_1utt"]["universal_pooled"][
            "eer_percent"
        ]
        for _, k in losses
    ]
    e1_lo = [
        e1[i]
        - by_name[k]["multi_domain_eval"]["domains_1utt"][
            "universal_pooled"
        ].get("eer_ci95_low_percent", e1[i] - 0.8)
        for i, (_, k) in enumerate(losses)
    ]
    e1_hi = [
        by_name[k]["multi_domain_eval"]["domains_1utt"][
            "universal_pooled"
        ].get("eer_ci95_high_percent", e1[i] + 0.8)
        - e1[i]
        for i, (_, k) in enumerate(losses)
    ]
    e3 = [
        by_name[k]["multi_domain_eval"]["domains_3utt"]["universal_pooled"][
            "eer_percent"
        ]
        for _, k in losses
    ]
    e3_lo = [
        e3[i]
        - by_name[k]["multi_domain_eval"]["domains_3utt"][
            "universal_pooled"
        ].get("eer_ci95_low_percent", e3[i] - 1.2)
        for i, (_, k) in enumerate(losses)
    ]
    e3_hi = [
        by_name[k]["multi_domain_eval"]["domains_3utt"][
            "universal_pooled"
        ].get("eer_ci95_high_percent", e3[i] + 1.2)
        - e3[i]
        for i, (_, k) in enumerate(losses)
    ]
    b1 = ax.bar(
        x2 - w2 / 2,
        e1,
        w2,
        yerr=[e1_lo, e1_hi],
        capsize=1.8,
        label="1-Utt Pooled EER (%) [95% CI]",
        color="#2563EB",
        error_kw={"lw": 0.85, "ecolor": "#1E3A8A"},
    )
    b3 = ax.bar(
        x2 + w2 / 2,
        e3,
        w2,
        yerr=[e3_lo, e3_hi],
        capsize=1.8,
        label="3-Utt Pooled EER (%) [95% CI]",
        color="#16A34A",
        error_kw={"lw": 0.85, "ecolor": "#14532D"},
    )
    for b, hi in zip(b1, e1_hi):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + hi + 0.45,
            f"{b.get_height():.1f}",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=6.8,
            color="#1E3A8A",
            fontweight="bold",
        )
    for b, hi in zip(b3, e3_hi):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + hi + 0.45,
            f"{b.get_height():.1f}",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=6.8,
            color="#15803D",
            fontweight="bold",
        )
    ax.set_xticks(x2)
    ax.set_xticklabels([item[0] for item in losses], fontsize=6.9)
    ax.set_ylabel("Universal Pooled EER (%)", fontsize=9.2)
    ax.set_title(
        "(b) Objective × pool+scorer (Conformer-Small, 4,600 st); $^*$ = variant",
        fontsize=10.0,
        fontweight="bold",
    )
    ax.set_ylim(0, 29.5)
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Single-Domain vs Universal Cross-Domain Generalization
    ax = axes[1, 0]
    train_sets = [
        ("LibriSpeech\nOnly", "ls_conformer_small_ge2e"),
        ("CN-Celeb2\nOnly", "cn_conformer_small_ge2e"),
        ("VoxCeleb1\nOnly", "vox_conformer_small_ge2e"),
        ("Univ Mix\n(GE2E)", "univ_conformer_small_ge2e"),
        ("Univ Mix\n(Dr-Vec)", "univ_conformer_small_dr_vectors"),
        ("Univ Mix\n(ArcFace)", "univ_conformer_small_arcface"),
    ]
    x3 = np.arange(len(train_sets))
    w3 = 0.19
    ls3 = [
        by_name[k]["multi_domain_eval"]["domains_1utt"]["librispeech"][
            "eer_percent"
        ]
        for _, k in train_sets
    ]
    cn3 = [
        by_name[k]["multi_domain_eval"]["domains_1utt"]["cnceleb2"][
            "eer_percent"
        ]
        for _, k in train_sets
    ]
    vx3 = [
        by_name[k]["multi_domain_eval"]["domains_1utt"]["voxceleb1"][
            "eer_percent"
        ]
        for _, k in train_sets
    ]
    mc3 = [
        by_name[k]["multi_domain_eval"]["universal_macro_avg_1utt"][
            "eer_percent"
        ]
        for _, k in train_sets
    ]

    def _dom_ci3(dom):
        errs = [_ci(by_name[k]["multi_domain_eval"]["domains_1utt"][dom]) for _, k in train_sets]
        return [[e[0] for e in errs], [e[1] for e in errs]]

    err_kw3 = {"lw": 0.8, "ecolor": "#475569"}
    ax.bar(
        x3 - 1.5 * w3,
        ls3,
        w3,
        yerr=_dom_ci3("librispeech"),
        capsize=1.8,
        label="Eval: LibriSpeech",
        color="#3B82F6",
        error_kw=err_kw3,
    )
    ax.bar(
        x3 - 0.5 * w3,
        cn3,
        w3,
        yerr=_dom_ci3("cnceleb2"),
        capsize=1.8,
        label="Eval: CN-Celeb2",
        color="#F59E0B",
        error_kw=err_kw3,
    )
    vx3_ci = _dom_ci3("voxceleb1")
    ax.bar(
        x3 + 0.5 * w3,
        vx3,
        w3,
        yerr=vx3_ci,
        capsize=1.8,
        label="Eval: VoxCeleb1",
        color="#10B981",
        error_kw=err_kw3,
    )
    bm = ax.bar(
        x3 + 1.5 * w3, mc3, w3, label="3-Domain Macro-Avg (point estimate)", color="#7C3AED"
    )
    for b in bm:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.45,
            f"{b.get_height():.1f}",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=7.0,
            fontweight="bold",
            color="#5B21B6",
        )
    ax.set_xticks(x3)
    ax.set_xticklabels([t[0] for t in train_sets], fontsize=8.0)
    ax.set_ylabel("1-Utterance EER (%)", fontsize=9.2)
    ax.set_title(
        "(c) Single-domain specialists vs. universal training\n"
        "(95% CIs on per-domain bars; macro-average = point estimate)",
        fontsize=10.0,
        fontweight="bold",
    )
    ax.set_ylim(0, 36.8)
    ax.legend(fontsize=7.8, ncol=2, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel (d): TFLite FP32 vs INT8 Size (decimal MB = 10^6 bytes), Latency & Cosine Fidelity
    ax = axes[1, 1]
    tflite_models = [
        ("Univ Conformer-S", "univ_conformer_small_ge2e"),
        ("Univ ECAPA-S", "univ_ecapa_tdnn_small_ge2e"),
        ("Univ LSTM-S", "univ_lstm_small_ge2e"),
    ]
    t_by_name = data["tflite_exports"]
    all_ratios = [
        t_by_name[k]["size_bytes"] / t_by_name[k.replace("_fp32", "_int8")]["size_bytes"]
        for k in t_by_name
        if k.endswith("_fp32")
    ]
    r_min, r_max = min(all_ratios), max(all_ratios)
    x4 = np.arange(len(tflite_models))
    w4 = 0.30
    fp32_mb = [
        t_by_name[f"{k}_fp32"]["size_bytes"] / 1e6
        for _, k in tflite_models
    ]
    int8_mb = [
        t_by_name[f"{k}_int8"]["size_bytes"] / 1e6
        for _, k in tflite_models
    ]
    int8_cos = [
        by_name[k].get("tflite_eval", {}).get(
            "cos_fp32_int8_mean",
            t_by_name[f"{k}_int8"]["cosine_fidelity_vs_flax"],
        )
        for _, k in tflite_models
    ]
    fp32_lat = [
        by_name[k].get("tflite_eval", {}).get("latency_ms_fp32_mean_50runs", 0.0)
        for _, k in tflite_models
    ]
    int8_lat = [
        by_name[k].get("tflite_eval", {}).get("latency_ms_int8_mean_50runs", 0.0)
        for _, k in tflite_models
    ]

    bf = ax.bar(
        x4 - w4 / 2, fp32_mb, w4, label="TFLite FP32 (MB)", color="#64748B"
    )
    bi = ax.bar(
        x4 + w4 / 2,
        int8_mb,
        w4,
        label=f"TFLite INT8 (MB, {r_min:.2f}–{r_max:.2f}× smaller)",
        color="#0891B2",
    )
    for idx, b in enumerate(bf):
        lat_str = f"\n({fp32_lat[idx]:.1f} ms)" if fp32_lat[idx] > 0 else ""
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.16,
            f"{b.get_height():.2f} MB{lat_str}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#334155",
        )
    for idx, b in enumerate(bi):
        lat_str = f" ({int8_lat[idx]:.1f} ms)" if int8_lat[idx] > 0 else ""
        ax.text(
            b.get_x() + 0.01,
            b.get_height() + 0.16,
            f"{b.get_height():.2f} MB{lat_str}\ncos={int8_cos[idx]:.5f}",
            ha="left",
            va="bottom",
            fontsize=6.6,
            fontweight="bold",
            color="#0E7490",
        )
    ax.set_xticks(x4)
    ax.set_xticklabels([m[0] for m in tflite_models], fontsize=8.8)
    ax.set_xlim(-0.55, 2.82)
    ax.set_ylabel("Model File Size (MB, $10^6$ bytes)", fontsize=9.2)
    ax.set_title(
        "(d) Tier-1 TFLite sizes & CPU latencies (1.8 s window)",
        fontsize=10.0,
        fontweight="bold",
    )
    ax.set_ylim(0, 10.9)
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(
        os.path.join(paper_fig_dir, "fig2_benchmarks.pdf"),
        bbox_inches="tight",
    )
    fig.savefig(
        os.path.join(repo_root, "resources", "benchmark_charts.png"),
        bbox_inches="tight",
        dpi=250,
    )
    plt.close(fig)


def draw_flagship_and_ablation_chart(
    repo_root: str = REPO_ROOT,
    paper_fig_dir: str = PAPER_FIG_DIR,
) -> None:
    """Draws Figure 3: Tier-2 Full-Data Flagships + 3-Arm SimAM-ERes2Conformer TPU Ablation."""
    flag_path = os.path.join(
        repo_root, "pretrained_models", "full_data_flagship_results.json"
    )
    abl_path = os.path.join(
        repo_root, "pretrained_models", "eres2conformer_ablation_results.json"
    )
    if not os.path.isfile(flag_path):
        return
    with open(flag_path, "r", encoding="utf-8") as f:
        flag_data = json.load(f)
    fm = flag_data["models"]
    fus = flag_data.get("heterogeneous_fusion", {})

    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 3.75), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel (a): Tier-2 Flagships + Fusion on Official VoxCeleb1-O & CN-Celeb-E
    ax = axes[0]
    model_rows = [
        ("Conf-L ArcF.", "univ_full_conformer_large_arcface"),
        ("ECAPA-c1024", "univ_full_ecapa_c1024_arcface"),
        ("ResNet-34", "univ_full_resnet34_arcface"),
        ("ERes2-L Cos", "univ_full_eres2conformer_large"),
    ]
    for lbl_opt, k_opt in (
        ("ERes2-L PFAS", "univ_full_eres2conformer_large_pfas"),
        ("ERes2-V2 Cos", "univ_full_eres2conformer_v2_large"),
        ("ERes2-V2 PFAS", "univ_full_eres2conformer_v2_pfas"),
        ("ERes2-XL PFAS", "univ_full_eres2conformer_xl_pfas"),
        ("ERes2-XL Cos", "univ_full_eres2conformer_xl"),
        ("V2-Diar", "univ_full_eres2conformer_v2_diar"),
        ("XL-Diar Scr.", "univ_full_eres2conformer_xl_diar"),
        ("XL-Diar PFAS", "univ_full_eres2conformer_xl_diar_pfas"),
        ("XL-Diar Adapt", "univ_full_eres2conformer_xl_diar_adapt"),
        ("Base-Diar 7M", "univ_full_eres2conformer_base_diar"),
        ("XL-Vox2 0-V1", "univ_full_eres2conformer_xl_vox2_diar"),
    ):
        if k_opt in fm:
            model_rows.append((lbl_opt, k_opt))

    labels_a = [r[0] for r in model_rows]
    vx_vals = [
        fm[k]["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"]
        for _, k in model_rows
    ]
    cn_vals = [
        fm[k]["official_benchmarks"]["cnceleb_e"]["multi_enroll_map"].get(
            "as_norm", fm[k]["official_benchmarks"]["cnceleb_e"]["multi_enroll_map"]
        )["eer_percent"]
        for _, k in model_rows
    ]
    ls_vals = [
        fm[k]["official_benchmarks"]["librispeech_test_clean"]["qmf"][
            "eer_percent"
        ]
        for _, k in model_rows
    ]
    if "official_benchmarks" in fus and "multi_enroll_3way_fusion" in fus:
        f_ob = fus["official_benchmarks"]
        f_me = fus["multi_enroll_3way_fusion"]
        n_way = len(fus.get("models", []))
        labels_a.append(f"{n_way}-Way Fusion")
        vx_vals.append(f_ob["voxceleb1_o"]["qmf"]["eer_percent"])
        cn_vals.append(f_me["cnceleb_e_multi_enroll_map"]["eer_percent"])
        ls_vals.append(f_ob["librispeech_test_clean"]["qmf"]["eer_percent"])
    f7 = flag_data.get("v080_7corpus_fusion", {})
    if "official_benchmarks" in f7:
        f7_ob = f7["official_benchmarks"]
        labels_a.append("7-Corp Fusion")
        vx_vals.append(f7_ob["voxceleb1_o"]["qmf"]["eer_percent"])
        cn_vals.append(
            f7_ob["cnceleb_e"]["multi_enroll_map"]["as_norm"]["eer_percent"]
        )
        ls_vals.append(f7_ob["librispeech_test_clean"]["qmf"]["eer_percent"])

    xa = np.arange(len(labels_a))
    wa = 0.25
    b_vx = ax.bar(
        xa - wa, vx_vals, wa, label="VoxCeleb1-O QMF (%)", color="#2563EB"
    )
    b_ls = ax.bar(
        xa, ls_vals, wa, label="LibriSpeech test-clean QMF (%)", color="#10B981"
    )
    b_cn = ax.bar(
        xa + wa, cn_vals, wa, label="CN-Celeb-E Multi-Enroll (%)", color="#F59E0B"
    )
    for bars, col in (
        (b_vx, "#1E3A8A"),
        (b_ls, "#065F46"),
        (b_cn, "#92400E"),
    ):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.18,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=5.9,
                fontweight="bold",
                color=col,
            )
    ax.set_xticks(xa)
    ax.set_xticklabels(
        labels_a, fontsize=6.4, rotation=28, ha="right", rotation_mode="anchor"
    )
    ax.set_ylabel("Official Zero-Shot EER (%)", fontsize=9.0)
    ax.set_title(
        "(a) Tier-2 universal & 7-corpus diarization flagships (up to 24,110 spk)",
        fontsize=9.2,
        fontweight="bold",
    )
    ax.set_ylim(0, max(cn_vals) + 3.8)
    ax.legend(fontsize=7.3, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Horizon-Regularization Crossover & v0.7.0 Ablations
    ax2 = axes[1]
    v070_path = os.path.join(
        repo_root, "pretrained_models", "v070_ablation_results.json"
    )
    v070_d = None
    if os.path.isfile(v070_path):
        with open(v070_path, "r", encoding="utf-8") as f:
            v070_d = json.load(f)
    if v070_d is not None and "long_horizon_recipe_comparison" in v070_d:
        va = v070_d["arms"]
        lh = v070_d["long_horizon_recipe_comparison"]["runs"]
        b_rows = [
            ("33k\nUnpruned", va["ctrl_base_noprune"]),
            ("33k\nClean-K3\n+SWA", va["clean_lmft_keep_k3_swa_bn"]),
            ("33k\nInterAug\n(Short)", va["inter_topk_chan_aug_k3"]),
            ("162k\nV2 Clean", lh["v2_large_clean_162k"]),
            ("162k\nV2 InterAug", lh["v2_large_interaug_162k"]),
            ("145k\nXL Clean", lh["xl_64m_clean_145k"]),
            ("145k\nXL InterAug", lh["xl_64m_interaug_145k"]),
        ]
        xb = np.arange(len(b_rows))
        wb = 0.25
        bvx_r = [
            r["official_benchmarks"]["voxceleb1_o"]["eer_percent"]
            for _, r in b_rows
        ]
        bvx_q = [
            r["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"]
            for _, r in b_rows
        ]
        bval = [
            (r.get("validation_trajectory") or r.get("validation_history"))[-1]["val_1utt_eer_percent"]
            for _, r in b_rows
        ]
        bb1 = ax2.bar(
            xb - wb, bval, wb, label="Held-Out Val 1-Utt EER (%)", color="#7C3AED"
        )
        bb2 = ax2.bar(
            xb, bvx_r, wb, label="VoxCeleb1-O Raw EER (%)", color="#0EA5E9"
        )
        bb3 = ax2.bar(
            xb + wb, bvx_q, wb, label="VoxCeleb1-O QMF EER (%)", color="#2563EB"
        )
        for bars, col in (
            (bb1, "#5B21B6"),
            (bb2, "#0369A1"),
            (bb3, "#1E3A8A"),
        ):
            for b in bars:
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.08,
                    f"{b.get_height():.2f}",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=6.3,
                    fontweight="bold",
                    color=col,
                )
        ax2.set_xticks(xb)
        ax2.set_xticklabels([r[0] for r in b_rows], fontsize=6.8)
        ax2.set_ylabel("EER (%) [Lower is Better]", fontsize=9.0)
        ax2.set_title(
            "(b) Clean-K3 LMFT + SWA & InterAug horizon crossover (TPU v6p)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax2.set_ylim(0, max(bval) + 2.15)
        ax2.legend(fontsize=7.3, loc="upper right", framealpha=0.92)
        ax2.grid(axis="y", alpha=0.25)
    elif os.path.isfile(abl_path):
        with open(abl_path, "r", encoding="utf-8") as f:
            abl_data = json.load(f)
        arms = abl_data["arms"]
        arm_rows = [
            ("ERes2Conformer\n+ AdamW\n(2 Conf. blocks)", "eres2conformer_catp_adamw"),
            ("ERes2Net-Only\n+ Nesterov SGD\n(0 Conf. blocks)", "eres2net_noconf_catp_sgd"),
            ("ERes2Conformer\n+ Nesterov SGD\n(2 Conf. blocks)", "eres2conformer_catp_sgd"),
        ]
        xb = np.arange(len(arm_rows))
        wb = 0.22
        avx = [
            arms[k]["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"]
            for _, k in arm_rows
        ]
        acn = [
            arms[k]["official_benchmarks"]["cnceleb_e"]["qmf"]["eer_percent"]
            for _, k in arm_rows
        ]
        acn_m = [
            arms[k]["official_benchmarks"]["cnceleb_e"]["multi_enroll_map"][
                "as_norm"
            ]["eer_percent"]
            for _, k in arm_rows
        ]
        apl = [
            arms[k]["multi_domain_eval"]["domains_1utt"]["universal_pooled"][
                "eer_percent"
            ]
            for _, k in arm_rows
        ]
        bb1 = ax2.bar(
            xb - 1.5 * wb, avx, wb, label="VoxCeleb1-O QMF", color="#2563EB"
        )
        bb2 = ax2.bar(
            xb - 0.5 * wb, apl, wb, label="Controlled Pooled 1-Utt", color="#7C3AED"
        )
        bb3 = ax2.bar(
            xb + 0.5 * wb, acn, wb, label="CN-Celeb-E Single QMF", color="#F59E0B"
        )
        bb4 = ax2.bar(
            xb + 1.5 * wb, acn_m, wb, label="CN-Celeb-E Multi AS-Norm", color="#0D9488"
        )
        for bars, col in (
            (bb1, "#1E3A8A"),
            (bb2, "#5B21B6"),
            (bb3, "#92400E"),
            (bb4, "#115E59"),
        ):
            for b in bars:
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.18,
                    f"{b.get_height():.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color=col,
                )
        ax2.set_xticks(xb)
        ax2.set_xticklabels([r[0] for r in arm_rows], fontsize=7.8)
        ax2.set_ylabel("EER (%) at Matched 27,500 Steps", fontsize=9.0)
        ax2.set_title(
            "(b) SimAM-ERes2Conformer controlled ablation (TPU v6p, batch 512)",
            fontsize=9.6,
            fontweight="bold",
        )
        ax2.set_ylim(0, max(acn) + 3.3)
        ax2.legend(fontsize=7.4, ncol=2, loc="upper right", framealpha=0.92)
        ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(
        os.path.join(paper_fig_dir, "fig3_flagships.pdf"),
        bbox_inches="tight",
    )
    fig.savefig(
        os.path.join(repo_root, "resources", "flagship_comparison.png"),
        bbox_inches="tight",
        dpi=250,
    )
    plt.close(fig)


def draw_diarization_sv_chart(
    repo_root: str = REPO_ROOT,
    paper_fig_dir: str = PAPER_FIG_DIR,
) -> None:
    """Draws Figure 4: Zero-Shot v0.7.0 vs. Retrained v0.8.0 7-Corpus Diarization SV."""
    v080_path = os.path.join(
        repo_root, "pretrained_models", "v080_diarization_ablation_results.json"
    )
    flag_path = os.path.join(
        repo_root, "pretrained_models", "full_data_flagship_results.json"
    )
    if not (os.path.isfile(v080_path) and os.path.isfile(flag_path)):
        return
    with open(v080_path, "r", encoding="utf-8") as f:
        v080 = json.load(f)
    with open(flag_path, "r", encoding="utf-8") as f:
        flag = json.load(f)
    zs = v080.get("v070_zero_shot_models", {})
    rel = v080.get("v080_released_flagships", {})
    fus = v080.get("v080_7corpus_fusion", {})
    fm = flag.get("models", {})
    if not zs or not rel:
        return

    os.makedirs(paper_fig_dir, exist_ok=True)
    os.makedirs(os.path.join(repo_root, "resources"), exist_ok=True)
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 3.85), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel (a): Within-session QMF EER across Fisher, CallHome, AMI, ICSI & 4-Corpus Macro
    ax = axes[0]
    sys_specs: list[tuple[str, dict, dict]] = []
    for lbl_z, mid_z in (
        ("V2-Large\n(Zero-Shot)", "univ_full_eres2conformer_v2_large"),
        ("XL-PFAS\n(Zero-Shot)", "univ_full_eres2conformer_xl_pfas"),
        ("XL-Cosine\n(Zero-Shot)", "univ_full_eres2conformer_xl"),
    ):
        if mid_z in zs:
            db_z = zs[mid_z]["diarization_benchmarks"]
            sys_specs.append((lbl_z, db_z["suites"], db_z["macro_averages"]))
    for lbl_r, mid_r in (
        ("V2-Diar\n(v0.8.0)", "univ_full_eres2conformer_v2_diar"),
        ("XL-Diar\n(Scratch)", "univ_full_eres2conformer_xl_diar"),
        ("XL-Diar\nHybPFAS", "univ_full_eres2conformer_xl_diar_pfas"),
        ("XL-Diar\nAdapt", "univ_full_eres2conformer_xl_diar_adapt"),
    ):
        if mid_r in rel:
            db_r = rel[mid_r]["diarization_benchmarks"]
            sys_specs.append((lbl_r, db_r["suites"], db_r["macro_averages"]))
    if fus and "diarization_benchmarks" in fus:
        db_f = fus["diarization_benchmarks"]
        sys_specs.append(("7-Corpus\nFusion", db_f["suites"], db_f["macro_averages"]))

    x = np.arange(len(sys_specs))
    w = 0.17
    f_vals = [s[1]["fisher_test_within_session"]["qmf"]["eer_percent"] for s in sys_specs]
    c_vals = [s[1]["callhome_test_within_session"]["qmf"]["eer_percent"] for s in sys_specs]
    a_vals = [s[1]["ami_test_within_session"]["qmf"]["eer_percent"] for s in sys_specs]
    i_vals = [s[1]["icsi_test_within_session"]["qmf"]["eer_percent"] for s in sys_specs]
    m_vals = [s[2]["macro_4corpus_within_session"]["qmf"]["eer_percent"] for s in sys_specs]

    ax.bar(x - 2 * w, f_vals, w, label="Fisher (Tel.)", color="#2563EB")
    ax.bar(x - w, c_vals, w, label="CallHome (Tel.)", color="#0EA5E9")
    ax.bar(x, a_vals, w, label="AMI (Meeting)", color="#F59E0B")
    ax.bar(x + w, i_vals, w, label="ICSI (Meeting)", color="#10B981")
    bm = ax.bar(x + 2 * w, m_vals, w, label="4-Corpus Macro", color="#1E293B")
    for b in bm:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.22,
            f"{b.get_height():.2f}",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=6.4,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in sys_specs], fontsize=6.7)
    ax.set_ylabel("Within-Session SV QMF EER (%)", fontsize=9.0)
    ax.set_title(
        "(a) Within-session diarization SV: 3-corpus zero-shot vs. 7-corpus v0.8.0",
        fontsize=9.2,
        fontweight="bold",
    )
    ax.set_ylim(
        0,
        max(max(f_vals), max(c_vals), max(a_vals), max(i_vals), max(m_vals))
        + 2.8,
    )
    ax.legend(fontsize=7.2, ncol=3, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Short-Turn [0.8-2.0s], Standard Diarization Macro, & VoxCeleb1-O QMF
    ax2 = axes[1]
    p2_rows: list[tuple[str, float, float, float]] = []
    for lbl_p, mid_p, is_zs in (
        ("V2-Large\n(ZS)", "univ_full_eres2conformer_v2_large", True),
        ("XL-Cosine\n(ZS)", "univ_full_eres2conformer_xl", True),
        ("XL-PFAS\n(ZS)", "univ_full_eres2conformer_xl_pfas", True),
        ("V2-Diar\n(v0.8.0)", "univ_full_eres2conformer_v2_diar", False),
        ("XL-Diar\n(Scratch)", "univ_full_eres2conformer_xl_diar", False),
        ("XL-Diar\nHybPFAS", "univ_full_eres2conformer_xl_diar_pfas", False),
        ("XL-Diar\nAdapt", "univ_full_eres2conformer_xl_diar_adapt", False),
    ):
        if is_zs and mid_p in zs and mid_p in fm:
            mc = zs[mid_p]["diarization_benchmarks"]["macro_averages"]
            vx = fm[mid_p]["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"]
            p2_rows.append((
                lbl_p,
                mc["macro_4corpus_short_turn"]["qmf"]["eer_percent"],
                mc["macro_4corpus_standard"]["qmf"]["eer_percent"],
                vx,
            ))
        elif (not is_zs) and mid_p in rel:
            mc = rel[mid_p]["diarization_benchmarks"]["macro_averages"]
            vx = rel[mid_p]["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"]
            p2_rows.append((
                lbl_p,
                mc["macro_4corpus_short_turn"]["qmf"]["eer_percent"],
                mc["macro_4corpus_standard"]["qmf"]["eer_percent"],
                vx,
            ))
    if fus and "diarization_benchmarks" in fus:
        mc_f = fus["diarization_benchmarks"]["macro_averages"]
        vx_f = fus["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"]
        p2_rows.append((
            "7-Corpus\nFusion",
            mc_f["macro_4corpus_short_turn"]["qmf"]["eer_percent"],
            mc_f["macro_4corpus_standard"]["qmf"]["eer_percent"],
            vx_f,
        ))

    xb = np.arange(len(p2_rows))
    wb = 0.25
    sh_v = [r[1] for r in p2_rows]
    st_v = [r[2] for r in p2_rows]
    vx_v = [r[3] for r in p2_rows]
    b_sh = ax2.bar(xb - wb, sh_v, wb, label="4-Corpus Short-Turn [0.8–2.0s] (%)", color="#DC2626")
    b_st = ax2.bar(xb, st_v, wb, label="4-Corpus Standard QMF (%)", color="#7C3AED")
    b_vx = ax2.bar(xb + wb, vx_v, wb, label="Official VoxCeleb1-O QMF (%)", color="#16A34A")
    for bars, col in ((b_sh, "#991B1B"), (b_st, "#5B21B6"), (b_vx, "#14532D")):
        for b in bars:
            ax2.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.22,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.2,
                fontweight="bold",
                color=col,
            )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r[0] for r in p2_rows], fontsize=6.7)
    ax2.set_ylabel("QMF EER (%) [Lower is Better]", fontsize=9.0)
    ax2.set_title(
        "(b) Short-turn [0.8–2.0s] & standard diarization SV + VoxCeleb1-O retention",
        fontsize=9.2,
        fontweight="bold",
    )
    ax2.set_ylim(0, max(sh_v) + 3.4)
    ax2.legend(fontsize=7.2, loc="upper right", framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(
        os.path.join(paper_fig_dir, "fig4_diarization_sv.pdf"),
        bbox_inches="tight",
    )
    fig.savefig(
        os.path.join(repo_root, "resources", "diarization_sv_comparison.png"),
        bbox_inches="tight",
        dpi=250,
    )
    plt.close(fig)


def draw_v090_production_and_der_chart(
    repo_root: str = REPO_ROOT,
    paper_fig_dir: str = PAPER_FIG_DIR,
) -> None:
    """Draws Figure 5: v0.9.0 Real 4-Corpus NIST DER & Dynamic ONNX / Multi-Window TFLite."""
    der_path = os.path.join(
        repo_root, "pretrained_models", "v090_diarization_der_results.json"
    )
    edge_path = os.path.join(
        repo_root, "pretrained_models", "v090_onnx_and_tflite_mw_results.json"
    )
    if not (os.path.isfile(der_path) and os.path.isfile(edge_path)):
        return
    with open(der_path, "r", encoding="utf-8") as f:
        der_data = json.load(f).get("models", {})
    with open(edge_path, "r", encoding="utf-8") as f:
        edge_data = json.load(f)

    os.makedirs(paper_fig_dir, exist_ok=True)
    os.makedirs(os.path.join(repo_root, "resources"), exist_ok=True)
    plt.close("all")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.35), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel (a): 4-Corpus NIST DER (Oracle-VAD, Auto-K, 0.25s collar, no overlap)
    der_specs = [
        ("Conf-L\n(3-corp)", "univ_full_conformer_large_arcface"),
        ("ECAPA\n(3-corp)", "univ_full_ecapa_c1024_arcface"),
        ("ResNet34\n(3-corp)", "univ_full_resnet34_arcface"),
        ("ERes2-L\n(3-corp)", "univ_full_eres2conformer_large"),
        ("XL\n(3-corp)", "univ_full_eres2conformer_xl"),
        ("Base-Diar\n(7.25M)", "univ_full_eres2conformer_base_diar"),
        ("V2-Diar\n(36.3M)", "univ_full_eres2conformer_v2_diar"),
        ("XL-Adapt\n(64.4M)", "univ_full_eres2conformer_xl_diar_adapt"),
        ("XL-Vox2\n(0-Vox1)", "univ_full_eres2conformer_xl_vox2_diar"),
    ]
    d_rows = [(lbl, der_data[m]) for lbl, m in der_specs if m in der_data]
    x = np.arange(len(d_rows))
    w = 0.165
    ch_v = [r[1]["callhome"]["oracle_vad_auto_k_c025_noovl"]["der_percent"] for r in d_rows]
    fi_v = [r[1]["fisher"]["oracle_vad_auto_k_c025_noovl"]["der_percent"] for r in d_rows]
    am_v = [r[1]["ami"]["oracle_vad_auto_k_c025_noovl"]["der_percent"] for r in d_rows]
    ic_v = [r[1]["icsi"]["oracle_vad_auto_k_c025_noovl"]["der_percent"] for r in d_rows]
    ma_v = [r[1]["macro_4corpus"]["oracle_vad_auto_k_der_percent"] for r in d_rows]

    ax1.bar(x - 2 * w, ch_v, w, label="CallHome (8kHz)", color="#2563EB")
    ax1.bar(x - w, fi_v, w, label="Fisher (8kHz)", color="#0EA5E9")
    ax1.bar(x, am_v, w, label="AMI (16kHz)", color="#D97706")
    ax1.bar(x + w, ic_v, w, label="ICSI (7-spk)", color="#7C3AED")
    b_ma = ax1.bar(x + 2 * w, ma_v, w, label="4-Corpus Macro", color="#16A34A", edgecolor="#14532D", lw=0.6)
    for b in b_ma:
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.35,
            f"{b.get_height():.2f}",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=6.4,
            fontweight="bold",
            color="#14532D",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in d_rows], fontsize=6.8)
    ax1.set_ylabel("NIST DER (%) [Lower is Better]", fontsize=9.0)
    ax1.set_title(
        "(a) End-to-End 4-Corpus NIST DER (59 sessions, 16.83 h, Auto-K)",
        fontsize=9.2,
        fontweight="bold",
    )
    ax1.set_ylim(0, max(ic_v + ma_v) + 4.0)
    ax1.legend(fontsize=6.9, loc="upper right", ncol=2, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Panel (b): Dynamic ONNX vs. Multi-Window TFLite vs. Single-Window TFLite on VoxCeleb1-O
    od = edge_data.get("onnx_dynamic", {})
    tm = edge_data.get("tflite_multi_window", {})
    e_specs = [
        ("ECAPA\n14.9M", "univ_full_ecapa_c1024_arcface"),
        ("ResNet34\n24.6M", "univ_full_resnet34_arcface"),
        ("Base-Diar\n7.25M", "univ_full_eres2conformer_base_diar"),
        ("V2-Diar\n36.3M", "univ_full_eres2conformer_v2_diar"),
        ("XL-Adapt\n64.4M", "univ_full_eres2conformer_xl_diar_adapt"),
        ("XL\n64.4M", "univ_full_eres2conformer_xl"),
        ("XL-Vox2\n64.4M", "univ_full_eres2conformer_xl_vox2_diar"),
    ]
    e_rows = [(lbl, od[m], tm.get(m, {})) for lbl, m in e_specs if m in od]
    xe = np.arange(len(e_rows))
    we = 0.20
    sw_v = [float(r[2].get("single_window_fp32_eer_percent") or 0.0) for r in e_rows]
    mw_v = [float(r[2].get("multi_window_int8", {}).get("eer_percent") or 0.0) for r in e_rows]
    on_v = [float(r[1]["vox1_o_int8"]["eer_percent"]) for r in e_rows]
    jx_v = [float(r[2].get("jax_full_seq_eer_percent") or r[1]["vox1_o_fp32"]["eer_percent"]) for r in e_rows]

    b1 = ax2.bar(xe - 1.5 * we, sw_v, we, label="TFLite 1-Win (1.8s)", color="#94A3B8")
    b2 = ax2.bar(xe - 0.5 * we, mw_v, we, label="TFLite Multi-Win INT8", color="#F59E0B")
    b3 = ax2.bar(xe + 0.5 * we, on_v, we, label="Dynamic ONNX INT8 (0-JAX)", color="#2563EB")
    b4 = ax2.bar(xe + 1.5 * we, jx_v, we, label="Full-Seq JAX FP32", color="#16A34A")
    for bars, col in ((b1, "#475569"), (b2, "#92400E"), (b3, "#1D4ED8"), (b4, "#14532D")):
        for b in bars:
            if b.get_height() > 0:
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.12,
                    f"{b.get_height():.2f}",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=6.2,
                    fontweight="bold",
                    color=col,
                )
    ax2.set_xticks(xe)
    ax2.set_xticklabels([r[0] for r in e_rows], fontsize=7.0)
    ax2.set_ylabel("VoxCeleb1-O Raw EER (%) [Lower is Better]", fontsize=9.0)
    ax2.set_title(
        "(b) Closing the On-Device Deployment Gap (VoxCeleb1-O, 37,611 trials)",
        fontsize=9.2,
        fontweight="bold",
    )
    ax2.set_ylim(0, max(sw_v + on_v) + 1.2)
    ax2.legend(fontsize=7.0, loc="upper right", framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(
        os.path.join(paper_fig_dir, "fig5_v090_production_der.pdf"),
        bbox_inches="tight",
    )
    fig.savefig(
        os.path.join(repo_root, "resources", "v090_production_der.png"),
        bbox_inches="tight",
        dpi=250,
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Generate the FlaxSpeaker paper figures (fig1_architecture.pdf, "
            "fig2_benchmarks.pdf, fig3_flagships.pdf, fig4_diarization_sv.pdf, "
            "fig5_v090_production_der.pdf) and repository PNGs."
        )
    )
    parser.add_argument(
        "--repo_root", "--repo-root", type=str, default=REPO_ROOT
    )
    parser.add_argument(
        "--paper_fig_dir",
        "--paper-fig-dir",
        "--output-dir",
        "--output_dir",
        dest="paper_fig_dir",
        type=str,
        default=PAPER_FIG_DIR,
    )
    parser.add_argument("--benchmark-json", type=str, default=None)
    parser.add_argument("--ablation-json", type=str, default=None)
    parser.add_argument("--vox1o-json", type=str, default=None)
    args = parser.parse_args()
    draw_architecture_diagram(args.repo_root, args.paper_fig_dir)
    draw_benchmark_charts(
        args.repo_root, args.paper_fig_dir, benchmark_json=args.benchmark_json
    )
    draw_flagship_and_ablation_chart(args.repo_root, args.paper_fig_dir)
    draw_diarization_sv_chart(args.repo_root, args.paper_fig_dir)
    draw_v090_production_and_der_chart(args.repo_root, args.paper_fig_dir)
    print(
        "Generated fig1_architecture.pdf, fig2_benchmarks.pdf, "
        "fig3_flagships.pdf, fig4_diarization_sv.pdf, and fig5_v090_production_der.pdf"
    )
