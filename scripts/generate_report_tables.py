#!/usr/bin/env python3
"""Regenerate the number-bearing tables of README.md and RESEARCH_REPORT.md from JSON archives.

Prints Markdown to stdout so that no benchmark number in README.md or RESEARCH_REPORT.md
is typed by hand:

    python scripts/generate_report_tables.py --section all > /tmp/report_tables.md
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PM = os.path.join(REPO_ROOT, "pretrained_models")

ALL_FLAGSHIP_ORDER = [
    "univ_full_conformer_large_dr_vectors",
    "univ_full_conformer_large_pfas",
    "univ_full_ecapa_c1024_arcface",
    "univ_full_conformer_large_arcface",
    "univ_full_resnet34_arcface",
    "univ_full_eres2conformer_large",
    "univ_full_eres2conformer_large_pfas",
    "univ_full_eres2conformer_v2_large",
    "univ_full_eres2conformer_v2_pfas",
    "univ_full_eres2conformer_xl_pfas",
    "univ_full_eres2conformer_xl",
    "univ_full_eres2conformer_v2_diar",
    "univ_full_eres2conformer_xl_diar",
    "univ_full_eres2conformer_xl_diar_pfas",
    "univ_full_eres2conformer_xl_diar_adapt",
    "univ_full_eres2conformer_base_diar",
    "univ_full_eres2conformer_xl_vox2_diar",
]


def load(name: str):
    with open(os.path.join(PM, name), "r", encoding="utf-8") as f:
        return json.load(f)


def f2(x: float) -> str:
    return f"{x:.2f}"


def f4(x: float) -> str:
    return f"{x:.4f}"


def d1(e: dict, dom: str) -> dict:
    return e["multi_domain_eval"]["domains_1utt"][dom]


def d3(e: dict, dom: str) -> dict:
    return e["multi_domain_eval"]["domains_3utt"][dom]


def mac(e: dict, n: int) -> dict:
    return e["multi_domain_eval"][f"universal_macro_avg_{n}utt"]


def bmin(val: float, vals: list[float], suffix: str = "%") -> str:
    s = f"{f2(val)}{suffix}"
    return f"**{s}**" if round(val, 4) == round(min(vals), 4) else s


def render_flagship_tables(flagship: dict, pfas_sweep: dict) -> list[str]:
    out: list[str] = []
    fm = flagship["models"]
    flagship_order = [m for m in ALL_FLAGSHIP_ORDER if m in fm]
    fus = flagship["heterogeneous_fusion"]
    fus2 = fus["official_benchmarks"]
    fus3 = fus["multi_enroll_3way_fusion"]

    out.append("<!-- BEGIN README_FLAGSHIP_TABLE -->")
    out.append(
        "| Hugging Face Repository | Backbone / Head / Objective | Params | Steps | "
        "VoxCeleb1-O Official (`37,611` trials) Raw / AS-Norm / QMF EER (%) | "
        "CN-Celeb-E Official (`3.48M` trials) Single Raw / QMF / Multi-Enroll EER (%) | "
        "LibriSpeech `test-clean` (`10,000` trials) 1-Utt Raw / QMF / 3-Utt EER (%) | "
        "Controlled 3-Domain Pooled 1-Utt / 3-Utt EER (%) | Controlled Macro-Avg 1-Utt / 3-Utt EER (%) |"
    )
    out.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    min_vx_qmf = min(round(fm[mid]["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"], 2) for mid in flagship_order)
    min_cn_qmf = min(round(fm[mid]["official_benchmarks"]["cnceleb_e"]["qmf"]["eer_percent"], 2) for mid in flagship_order)
    min_cn_me = min(
        round(
            fm[mid]["official_benchmarks"]["cnceleb_e"]["multi_enroll_map"].get(
                "as_norm", fm[mid]["official_benchmarks"]["cnceleb_e"]["multi_enroll_map"]
            )["eer_percent"],
            2,
        )
        for mid in flagship_order
    )
    min_ls_qmf = min(round(fm[mid]["official_benchmarks"]["librispeech_test_clean"]["qmf"]["eer_percent"], 2) for mid in flagship_order)
    min_ls_3 = min(
        round(
            fm[mid]["official_benchmarks"]["librispeech_test_clean"]["multi_enroll_3utt"].get(
                "as_norm", fm[mid]["official_benchmarks"]["librispeech_test_clean"]["multi_enroll_3utt"]
            )["eer_percent"],
            2,
        )
        for mid in flagship_order
    )
    min_p1 = min(round(d1(fm[mid], "universal_pooled")["eer_percent"], 2) for mid in flagship_order)
    min_p3 = min(
        round(
            min(
                d3(fm[mid], "universal_pooled")["eer_percent"],
                d3(fm[mid], "universal_pooled").get("as_norm", {}).get(
                    "eer_percent", d3(fm[mid], "universal_pooled")["eer_percent"]
                ),
            ),
            2,
        )
        for mid in flagship_order
    )
    min_m1 = min(round(mac(fm[mid], 1)["eer_percent"], 2) for mid in flagship_order)
    min_m3 = min(round(mac(fm[mid], 3)["eer_percent"], 2) for mid in flagship_order)
    for mid in flagship_order:
        m = fm[mid]
        ob = m["official_benchmarks"]
        vx = ob["voxceleb1_o"]
        cn = ob["cnceleb_e"]
        ls = ob["librispeech_test_clean"]
        vx_as = f"{f2(vx['as_norm']['eer_percent'])}%" if "as_norm" in vx else "—"
        vx_qmf = f"**{f2(vx['qmf']['eer_percent'])}%**" if round(vx["qmf"]["eer_percent"], 2) == min_vx_qmf else f"{f2(vx['qmf']['eer_percent'])}%"
        cn_me = cn["multi_enroll_map"].get("as_norm", cn["multi_enroll_map"])["eer_percent"]
        cn_qmf = f"**{f2(cn['qmf']['eer_percent'])}%**" if round(cn["qmf"]["eer_percent"], 2) == min_cn_qmf else f"{f2(cn['qmf']['eer_percent'])}%"
        cn_me_s = f"**{f2(cn_me)}%**" if round(cn_me, 2) == min_cn_me else f"{f2(cn_me)}%"
        ls_qmf = f"**{f2(ls['qmf']['eer_percent'])}%**" if round(ls["qmf"]["eer_percent"], 2) == min_ls_qmf else f"{f2(ls['qmf']['eer_percent'])}%"
        ls_3_val = ls["multi_enroll_3utt"].get("as_norm", ls["multi_enroll_3utt"])["eer_percent"]
        ls_3 = f"**{f2(ls_3_val)}%**" if round(ls_3_val, 2) == min_ls_3 else f"{f2(ls_3_val)}%"
        p1 = d1(m, "universal_pooled")["eer_percent"]
        p3_raw = d3(m, "universal_pooled")["eer_percent"]
        p3_best = d3(m, "universal_pooled").get("as_norm", {}).get("eer_percent", p3_raw)
        p3_disp = min(p3_raw, p3_best)
        m1_raw = mac(m, 1)["eer_percent"]
        m3_raw = mac(m, 3)["eer_percent"]
        p1_s = f"**{f2(p1)}%**" if round(p1, 2) == min_p1 else f"{f2(p1)}%"
        p3_s = f"**{f2(p3_disp)}%**" if round(p3_disp, 2) == min_p3 else f"{f2(p3_disp)}%"
        m1_s = f"**{f2(m1_raw)}%**" if round(m1_raw, 2) == min_m1 else f"{f2(m1_raw)}%"
        m3_s = f"**{f2(m3_raw)}%**" if round(m3_raw, 2) == min_m3 else f"{f2(m3_raw)}%"
        out.append(
            f"| [`wq2012/{mid}`](https://huggingface.co/wq2012/{mid}) | "
            f"`{m['backbone']}` (`{m['size_variant']}`) / `{m['pooling_type']}` / `{m['loss_type']}` (`{m['scoring_type']}`) | "
            f"`{int(m['num_parameters']):,}` | `{int(m['num_steps']):,}` | "
            f"{f2(vx['eer_percent'])}% / {vx_as} / {vx_qmf} | "
            f"{f2(cn['eer_percent'])}% / {cn_qmf} / {cn_me_s} | "
            f"{f2(ls['eer_percent'])}% / {ls_qmf} / {ls_3} | "
            f"{p1_s} / {p3_s} (raw {f2(p3_raw)}%) | "
            f"{m1_s} / {m3_s} |"
        )

    p_2way = int(fm["univ_full_conformer_large_arcface"]["num_parameters"]) + int(fm["univ_full_ecapa_c1024_arcface"]["num_parameters"])
    if "two_way_official_benchmarks" in fus:
        fus_2w = fus["two_way_official_benchmarks"]
        w2 = fus.get("two_way_weights_selected_on_val", [0.5, 0.5])
        fus_cands = [fus_2w, fus2]
        if "three_way_backbone_official_benchmarks" in fus and "univ_full_resnet34_arcface" in fm:
            fus_cands.append(fus["three_way_backbone_official_benchmarks"])
        if "four_way_backbone_official_benchmarks" in fus and "univ_full_eres2conformer_large" in fm:
            fus_cands.append(fus["four_way_backbone_official_benchmarks"])
        if "six_way_cosine_official_benchmarks" in fus and "univ_full_eres2conformer_xl" in fm:
            fus_cands.append(fus["six_way_cosine_official_benchmarks"])
        if "v080_7corpus_official_benchmarks" in fus:
            fus_cands.append(fus["v080_7corpus_official_benchmarks"])
        min_f_vx_as = min(round(fc["voxceleb1_o"]["eer_percent"], 2) for fc in fus_cands)
        min_f_vx_qmf = min(round(fc["voxceleb1_o"]["qmf"]["eer_percent"], 2) for fc in fus_cands)
        min_f_cn_qmf = min(round(fc["cnceleb_e"]["qmf"]["eer_percent"], 2) for fc in fus_cands)
        min_f_ls_qmf = min(round(fc["librispeech_test_clean"]["qmf"]["eer_percent"], 2) for fc in fus_cands)

        def fmt_fus_row(fc: dict) -> tuple[str, str, str]:
            va = fc["voxceleb1_o"]["eer_percent"]
            vq = fc["voxceleb1_o"]["qmf"]["eer_percent"]
            cq = fc["cnceleb_e"]["qmf"]["eer_percent"]
            lq = fc["librispeech_test_clean"]["qmf"]["eer_percent"]
            va_s = f"**{f2(va)}%**" if round(va, 2) == min_f_vx_as else f"{f2(va)}%"
            vq_s = f"**{f2(vq)}%**" if round(vq, 2) == min_f_vx_qmf else f"{f2(vq)}%"
            cq_s = f"**{f2(cq)}%**" if round(cq, 2) == min_f_cn_qmf else f"{f2(cq)}%"
            lq_s = f"**{f2(lq)}%**" if round(lq, 2) == min_f_ls_qmf and round(lq, 2) <= min_ls_qmf else f"{f2(lq)}%"
            return f"— / {va_s} / {vq_s}", f"— / {cq_s} / —", f"— / {lq_s} / —"

        r2_vx, r2_cn, r2_ls = fmt_fus_row(fus_2w)
        out.append(
            f"| **2-Way Score Fusion (`{w2[0]:.2g}·Conformer-L + {w2[1]:.2g}·ECAPA-c1024`)** | "
            f"Heterogeneous Cosine + AS-Norm + QMF | `{p_2way:,}` | — | "
            f"{r2_vx} | {r2_cn} | {r2_ls} | — | — |"
        )
        if "three_way_backbone_official_benchmarks" in fus and "univ_full_resnet34_arcface" in fm:
            fus_3bb = fus["three_way_backbone_official_benchmarks"]
            w3b = fus.get("three_way_backbone_weights_selected_on_val", [0.35, 0.30, 0.35])
            p_3bb = p_2way + int(fm["univ_full_resnet34_arcface"]["num_parameters"])
            r3_vx, r3_cn, r3_ls = fmt_fus_row(fus_3bb)
            out.append(
                f"| **3-Way Backbone Fusion (`{w3b[0]:.2g}·Conf-L + {w3b[1]:.2g}·ECAPA + {w3b[2]:.2g}·ResNet-34`)** | "
                f"3-Architecture Cosine + AS-Norm + QMF | `{p_3bb:,}` | — | "
                f"{r3_vx} | {r3_cn} | {r3_ls} | — | — |"
            )
        if "four_way_backbone_official_benchmarks" in fus and "univ_full_eres2conformer_large" in fm:
            fus_4bb = fus["four_way_backbone_official_benchmarks"]
            w4b = fus.get("four_way_backbone_weights_selected_on_val", [0.15, 0.15, 0.25, 0.45])
            p_4bb = (
                p_2way
                + int(fm["univ_full_resnet34_arcface"]["num_parameters"])
                + int(fm["univ_full_eres2conformer_large"]["num_parameters"])
            )
            r4_vx, r4_cn, r4_ls = fmt_fus_row(fus_4bb)
            out.append(
                f"| **4-Way Backbone Fusion (`{w4b[0]:.2g}·Conf-L + {w4b[1]:.2g}·ECAPA + {w4b[2]:.2g}·ResNet-34 + {w4b[3]:.2g}·ERes2Conf`)** | "
                f"4-Architecture Cosine + AS-Norm + QMF | `{p_4bb:,}` | — | "
                f"{r4_vx} | {r4_cn} | {r4_ls} | — | — |"
            )
        if "six_way_cosine_official_benchmarks" in fus and "univ_full_eres2conformer_xl" in fm:
            fus_6c = fus["six_way_cosine_official_benchmarks"]
            cos_mids = fus.get("six_way_cosine_models", [])
            p_6c = sum(int(fm[m]["num_parameters"]) for m in cos_mids if m in fm)
            r6c_vx, r6c_cn, r6c_ls = fmt_fus_row(fus_6c)
            out.append(
                "| **6-Way Cosine Backbone Fusion (`Conf-L + ECAPA + ResNet-34 + ERes2Conf-L + V2-Large + XL`)** | "
                f"6-Backbone Pure Cosine + AS-Norm + QMF | `{p_6c:,}` | — | "
                f"{r6c_vx} | {r6c_cn} | {r6c_ls} | — | — |"
            )
        act_mids = fus.get("models", flagship_order)
        p_act = sum(int(fm[m]["num_parameters"]) for m in act_mids if m in fm)
        n_way = len(act_mids)
        if "univ_full_eres2conformer_xl_pfas" in act_mids:
            lbl_fus = "6-Way Flagship Fusion (`ERes2Conf Large/V2/XL Cosine + Large/V2/XL Hybrid-PFAS`)"
        elif n_way == 6:
            lbl_fus = "6-Way Flagship Fusion (`Conf-L + ECAPA + ResNet-34 + ERes2Conf + PFAS + DrV`)"
        elif n_way == 5:
            lbl_fus = "5-Way Flagship Fusion (`Conf-L + ECAPA + ResNet-34 + PFAS + DrV`)"
        else:
            lbl_fus = f"{n_way}-Way Flagship Fusion"
        r5_vx, r5_cn, r5_ls = fmt_fus_row(fus2)
        out.append(
            f"| **{lbl_fus}** | "
            f"Heterogeneous {n_way}-Way AS-Norm + QMF | `{p_act:,}` | — | "
            f"{r5_vx} | {r5_cn} | {r5_ls} | — | — |"
        )
        if "v080_7corpus_official_benchmarks" in fus:
            fus_v8 = fus["v080_7corpus_official_benchmarks"]
            v8_mids = fus.get("v080_7corpus_models", [])
            p_v8 = sum(int(fm[m]["num_parameters"]) for m in v8_mids if m in fm)
            rv8_vx, rv8_cn, rv8_ls = fmt_fus_row(fus_v8)
            if "v080_7corpus_multi_enroll_fusion" in fus:
                v8_me = fus["v080_7corpus_multi_enroll_fusion"]
                v8_cn_me = v8_me["cnceleb_e_multi_enroll_map"]["eer_percent"]
                v8_ls_me = v8_me["librispeech_test_clean_3utt"]["eer_percent"]
                v8_cq = fus_v8["cnceleb_e"]["qmf"]["eer_percent"]
                v8_lq = fus_v8["librispeech_test_clean"]["qmf"]["eer_percent"]
                v8_cq_s = f"**{f2(v8_cq)}%**" if round(v8_cq, 2) == min_f_cn_qmf else f"{f2(v8_cq)}%"
                v8_lq_s = f"**{f2(v8_lq)}%**" if round(v8_lq, 2) == min_f_ls_qmf and round(v8_lq, 2) <= min_ls_qmf else f"{f2(v8_lq)}%"
                v8_cn_me_s = f"**{f2(v8_cn_me)}%**" if round(v8_cn_me, 2) <= min_cn_me else f"{f2(v8_cn_me)}%"
                v8_ls_me_s = f"**{f2(v8_ls_me)}%**" if round(v8_ls_me, 2) <= min_ls_3 else f"{f2(v8_ls_me)}%"
                rv8_cn = f"— / {v8_cq_s} / {v8_cn_me_s}"
                rv8_ls = f"— / {v8_lq_s} / {v8_ls_me_s}"
            out.append(
                f"| **{len(v8_mids)}-Way 7-Corpus Diarization Fusion (`V2-Diar + XL-Diar + XL-Diar-Adapt + XL-Diar-PFAS`)** | "
                f"7-Corpus Cosine + Hybrid-PFAS QMF | `{p_v8:,}` | — | "
                f"{rv8_vx} | {rv8_cn} | {rv8_ls} | — | — |"
            )
    else:
        out.append(
            f"| **2-Way Score Fusion (`Conformer-L + ECAPA-c1024`)** | "
            f"Heterogeneous Cosine + AS-Norm + QMF | `{p_2way:,}` | — | "
            f"— / {f2(fus2['voxceleb1_o']['eer_percent'])}% / **{f2(fus2['voxceleb1_o']['qmf']['eer_percent'])}%** | "
            f"— / {f2(fus2['cnceleb_e']['qmf']['eer_percent'])}% / — | "
            f"— / {f2(fus2['librispeech_test_clean']['qmf']['eer_percent'])}% / — | "
            f"— | — |"
        )
    me_mids = fus3.get("models", ["univ_full_conformer_large_arcface", "univ_full_ecapa_c1024_arcface", "univ_full_conformer_large_pfas"])
    p_me = sum(int(fm[m]["num_parameters"]) for m in me_mids if m in fm)
    me_cn = fus3["cnceleb_e_multi_enroll_map"]["eer_percent"]
    me_ls = fus3["librispeech_test_clean_3utt"]["eer_percent"]
    me_cn_s = f"**{f2(me_cn)}%**" if round(me_cn, 2) <= min_cn_me else f"{f2(me_cn)}%"
    me_ls_s = f"**{f2(me_ls)}%**" if round(me_ls, 2) <= min_ls_3 else f"{f2(me_ls)}%"
    out.append(
        f"| **{len(me_mids)}-Way Multi-Enroll Fusion** | "
        f"Cosine AS-Norm + Frame-Level PFAS | `{p_me:,}` | — | "
        f"— | — / — / {me_cn_s} (`AUC {f4(fus3['cnceleb_e_multi_enroll_map']['roc_auc'])}`) | "
        f"— / — / {me_ls_s} (`AUC {f4(fus3['librispeech_test_clean_3utt']['roc_auc'])}`) | "
        f"— | — |"
    )
    out.append("<!-- END README_FLAGSHIP_TABLE -->\n")

    eres_abl_path = os.path.join(PM, "eres2conformer_ablation_results.json")
    if os.path.isfile(eres_abl_path):
        with open(eres_abl_path, "r", encoding="utf-8") as f:
            eres_abl = json.load(f)
        arms = eres_abl["arms"]
        arm_order = [
            "eres2conformer_catp_sgd",
            "eres2net_noconf_catp_sgd",
            "eres2conformer_catp_adamw",
        ]
        out.append("<!-- BEGIN ERES2CONF_ABLATION_TABLE -->")
        out.append(
            "| Ablation Arm (`27,500` steps = `25k` Stage-1 + `2.5k` `5.0 s` LMFT, batch `512`) | "
            "Conformer Blocks | Optimizer | Params | "
            "VoxCeleb1-O Raw / AS-Norm / QMF EER (%) | "
            "CN-Celeb-E Single Raw / QMF / Multi-Enroll EER (%) | "
            "LibriSpeech `test-clean` 1-Utt Raw / QMF / 3-Utt EER (%) | "
            "Controlled Pooled 1/3-Utt EER (%) | Controlled Macro 1/3-Utt EER (%) |"
        )
        out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for aid in arm_order:
            a = arms[aid]
            ob = a["official_benchmarks"]
            vx, cn, ls = ob["voxceleb1_o"], ob["cnceleb_e"], ob["librispeech_test_clean"]
            b = "**" if aid == eres_abl["winner"] else ""
            cn_me = cn["multi_enroll_map"]["as_norm"]["eer_percent"]
            ls_3 = ls["multi_enroll_3utt"]["as_norm"]["eer_percent"]
            p1 = d1(a, "universal_pooled")["eer_percent"]
            p3 = d3(a, "universal_pooled").get("as_norm", d3(a, "universal_pooled"))["eer_percent"]
            m1 = mac(a, 1)["eer_percent"]
            m3 = mac(a, 3)["eer_percent"]
            out.append(
                f"| {b}`{aid}`{b} | `{a['num_conformer_layers']}` | `{a['optimizer']}` | "
                f"`{int(a['num_parameters']):,}` | "
                f"{f2(vx['eer_percent'])}% / {f2(vx['as_norm']['eer_percent'])}% / {b}{f2(vx['qmf']['eer_percent'])}%{b} | "
                f"{f2(cn['eer_percent'])}% / {b}{f2(cn['qmf']['eer_percent'])}%{b} / {b}{f2(cn_me)}%{b} | "
                f"{f2(ls['eer_percent'])}% / {b}{f2(ls['qmf']['eer_percent'])}%{b} / {b}{f2(ls_3)}%{b} | "
                f"{b}{f2(p1)}%{b} / {b}{f2(p3)}%{b} | {b}{f2(m1)}%{b} / {b}{f2(m3)}%{b} |"
            )
        out.append("<!-- END ERES2CONF_ABLATION_TABLE -->\n")

    v070_abl_path = os.path.join(PM, "v070_ablation_results.json")
    if os.path.isfile(v070_abl_path):
        with open(v070_abl_path, "r", encoding="utf-8") as f:
            v070_abl = json.load(f)
        v_arms = v070_abl["arms"]
        v_order = [
            ("ctrl_base_noprune", "1. Base `ERes2Conf-L` (`33k` = `30k` + `3k` unpruned LMFT)"),
            ("clean_lmft_medoid_k1", "2. `+ Medoid K=1` collapse (`33k`, collapses intra-spk modes)"),
            ("clean_lmft_keep_k3_swa_bn", "3. `+ Clean-K3 LMFT + SWA + Exact BN + QMF-v2` (`33k`)"),
            ("inter_topk_chan_aug_k3", "4. `+ Inter-TopK (K=5, 0.06) + NB/Tilt` at short `33k` horizon"),
            ("v2_large_fwse_mfa123", "5. `V2-Large` (`2D-fwSE + 3-Stage MFA + 3x Conf`, `33k` Clean)"),
            ("xl_64m_clean_k3", "6. `XL-64M` (`C=80, (3,4,8,3), 4x640D Conf`, `28k` Clean)"),
            ("hybrid_pfas_attentive_scoring", "7. `+ Hybrid-PFAS` (`20k` episodes on frozen `Large` trunk)"),
        ]
        out.append("<!-- BEGIN V070_ABLATION_TABLE -->")
        out.append(
            "| Controlled `v0.7.0` Arm (`113` Shards / `1.26M` Clean Utts, TPU v6p, Batch `512`) | "
            "Params | Steps | VoxCeleb1-O Raw / AS-Norm / QMF EER (%) | "
            "CN-Celeb-E Single Raw / QMF / Multi-Enroll EER (%) | "
            "LibriSpeech `test-clean` 1-Utt Raw / QMF / 3-Utt EER (%) | "
            "Controlled Pooled 1/3-Utt EER (%) |"
        )
        out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k_arm, lbl_arm in v_order:
            if k_arm not in v_arms:
                continue
            va = v_arms[k_arm]
            ob = va["official_benchmarks"]
            vx, cn, ls = ob["voxceleb1_o"], ob["cnceleb_e"], ob["librispeech_test_clean"]
            cn_me = cn["multi_enroll_map"].get("as_norm", cn["multi_enroll_map"])["eer_percent"]
            ls_3 = ls["multi_enroll_3utt"].get("as_norm", ls["multi_enroll_3utt"])["eer_percent"]
            p1 = d1(va, "universal_pooled")["eer_percent"]
            p3 = min(
                d3(va, "universal_pooled")["eer_percent"],
                d3(va, "universal_pooled").get("as_norm", {}).get(
                    "eer_percent", d3(va, "universal_pooled")["eer_percent"]
                ),
            )
            out.append(
                f"| {lbl_arm} | `{int(va['num_parameters']):,}` | `{int(va['num_steps']):,}` | "
                f"{f2(vx['eer_percent'])}% / {f2(vx['as_norm']['eer_percent'])}% / {f2(vx['qmf']['eer_percent'])}% | "
                f"{f2(cn['eer_percent'])}% / {f2(cn['qmf']['eer_percent'])}% / {f2(cn_me)}% | "
                f"{f2(ls['eer_percent'])}% / {f2(ls['qmf']['eer_percent'])}% / {f2(ls_3)}% | "
                f"{f2(p1)}% / {f2(p3)}% |"
            )
        out.append("<!-- END V070_ABLATION_TABLE -->\n")

        lh = v070_abl.get("long_horizon_recipe_comparison", {}).get("runs", {})
        if lh:
            out.append("<!-- BEGIN V070_HORIZON_TABLE -->")
            out.append(
                "| Full-Corpus Long-Horizon Run (`145` Shards / `1.71M` Clean Utts / `4.35M` Items) | "
                "Steps | Final Train Loss | Held-Out Val 1-Utt / Composite EER (%) | "
                "VoxCeleb1-O Raw / AS-Norm / QMF EER (%) | "
                "CN-Celeb-E Single QMF / Multi-Enroll EER (%) | "
                "LibriSpeech 1-Utt QMF / 3-Utt EER (%) |"
            )
            out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for k_lh, lbl_lh, win_b in [
                ("v2_large_clean_162k", "`V2-Large` (`36.32M`) — Clean Recipe (`0 / 0 / 0`)", ""),
                ("v2_large_interaug_162k", "`V2-Large` (`36.32M`) — `InterAug` (`K=5, m=0.06, NB 0.20, Tilt 0.25`) [Val Winner]", "**"),
                ("xl_64m_clean_145k", "`XL-64M` (`64.38M`) — Clean Recipe (`0 / 0 / 0`)", ""),
                ("xl_64m_interaug_145k", "`XL-64M` (`64.38M`) — `InterAug` (`K=5, m=0.06, NB 0.20, Tilt 0.25`) [Val Winner]", "**"),
            ]:
                if k_lh not in lh:
                    continue
                r_lh = lh[k_lh]
                ob = r_lh["official_benchmarks"]
                vx, cn, ls = ob["voxceleb1_o"], ob["cnceleb_e"], ob["librispeech_test_clean"]
                vt_last = r_lh["validation_trajectory"][-1]
                val_1 = vt_last["val_1utt_eer_percent"]
                val_c = vt_last["val_composite_eer_percent"]
                cn_me = cn["multi_enroll_map"]["as_norm"]["eer_percent"]
                ls_3 = ls["multi_enroll_3utt"]["as_norm"]["eer_percent"]
                out.append(
                    f"| {win_b}{lbl_lh}{win_b} | `{int(r_lh['num_steps']):,}` | `{r_lh['final_loss']:.4f}` | "
                    f"{win_b}{f2(val_1)}% / {f2(val_c)}%{win_b} | "
                    f"{win_b}{f2(vx['eer_percent'])}% / {f2(vx['as_norm']['eer_percent'])}% / {f2(vx['qmf']['eer_percent'])}%{win_b} | "
                    f"{f2(cn['qmf']['eer_percent'])}% / {f2(cn_me)}% | "
                    f"{f2(ls['qmf']['eer_percent'])}% / {f2(ls_3)}% |"
                )
            out.append("<!-- END V070_HORIZON_TABLE -->\n")

    out.append("<!-- BEGIN PFAS_SWEEP_TABLE -->")
    out.append(
        "| Rank | PFAS Candidate | Attention (`K × (d_k, d_v)`) | Output Dim | Anchor (`λ_loc`) | Loss (`Pure`) | "
        "Params | Val 1-Utt EER (%) [95% CI] | Val 3-Utt EER (%) [95% CI] | Composite Val EER (%) |"
    )
    out.append("| :---: | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |")
    cands = pfas_sweep["candidates"]
    for item in pfas_sweep["ranking"]:
        cname = item["name"]
        c = cands[cname]
        sp = c["spec"]
        v1 = c["val_1utt_metrics"]
        v3 = c["val_3utt_metrics"]
        anchor_str = f"`True` (`{sp['local_value_scale']:.2f}`)" if sp["use_global_anchor"] else "`False`"
        loss_str = f"`{sp['loss_type']}` (`{sp['pure_extended_set']}`)"
        bold = "**" if item["rank"] == 1 else ""
        out.append(
            f"| {bold}{item['rank']}{bold} | `{cname}` | "
            f"`{sp['attention_type']}` (`{sp['num_keys']}×({sp['key_dim']},{sp['value_dim']})`) | "
            f"`{c['representation_dim']}` | {anchor_str} | {loss_str} | `{int(c['num_parameters']):,}` | "
            f"{bold}{f2(v1['eer_percent'])}%{bold} [{f2(v1['eer_ci95_low_percent'])}, {f2(v1['eer_ci95_high_percent'])}] | "
            f"{bold}{f2(v3['eer_percent'])}%{bold} [{f2(v3['eer_ci95_low_percent'])}, {f2(v3['eer_ci95_high_percent'])}] | "
            f"{bold}{f2(c['composite_val_eer_percent'])}%{bold} |"
        )
    out.append("<!-- END PFAS_SWEEP_TABLE -->\n")

    v080_abl_path = os.path.join(PM, "v080_diarization_ablation_results.json")
    if os.path.isfile(v080_abl_path):
        with open(v080_abl_path, "r", encoding="utf-8") as f:
            v080_d = json.load(f)
        zs_models = v080_d.get("v070_zero_shot_models", {})
        rel_v080 = v080_d.get("v080_released_flagships", {})
        fus_v080 = v080_d.get("v080_7corpus_fusion", {})
        abl_v080 = v080_d.get("v080_controlled_ablations", {})

        out.append("<!-- BEGIN DIARIZATION_SV_TABLE -->")
        out.append(
            "| Model / Regime | Train Corpora (`Spks`) | VoxCeleb1-O QMF (%) | "
            "Fisher (Tel.) WS / Std / Short QMF (%) | "
            "CallHome (Tel.) WS / Std / Short QMF (%) | "
            "AMI (Meeting) WS / Std / Short QMF (%) | "
            "ICSI (Meeting) WS / Std / Short QMF (%) | "
            "4-Corpus Macro WS / Std / Short QMF (%) |"
        )
        out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        diar_rows: list[tuple[str, str, float, dict, dict]] = []
        for zmid in (
            "univ_full_ecapa_c1024_arcface",
            "univ_full_resnet34_arcface",
            "univ_full_eres2conformer_large",
            "univ_full_eres2conformer_v2_large",
            "univ_full_eres2conformer_v2_pfas",
            "univ_full_eres2conformer_xl_pfas",
            "univ_full_eres2conformer_xl",
        ):
            if zmid in zs_models and zmid in fm:
                vx_q = fm[zmid]["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"]
                db_z = zs_models[zmid]["diarization_benchmarks"]
                diar_rows.append((
                    f"[`wq2012/{zmid}`](https://huggingface.co/wq2012/{zmid}) (Zero-Shot)",
                    "3-Corpus (`12,193`)",
                    vx_q,
                    db_z["suites"],
                    db_z["macro_averages"],
                ))
        for rmid in (
            "univ_full_eres2conformer_v2_diar",
            "univ_full_eres2conformer_xl_diar",
            "univ_full_eres2conformer_xl_diar_pfas",
            "univ_full_eres2conformer_xl_diar_adapt",
        ):
            if rmid in rel_v080:
                rm = rel_v080[rmid]
                vx_q = rm["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"]
                db_r = rm["diarization_benchmarks"]
                diar_rows.append((
                    f"**[`wq2012/{rmid}`](https://huggingface.co/wq2012/{rmid})** (`v0.8.0`)",
                    "7-Corpus (`24,110`)",
                    vx_q,
                    db_r["suites"],
                    db_r["macro_averages"],
                ))
        for rmid in (
            "univ_full_eres2conformer_base_diar",
            "univ_full_eres2conformer_xl_vox2_diar",
        ):
            if rmid in fm and "diarization_benchmarks" in fm[rmid]:
                rm = fm[rmid]
                vx_q = rm["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"]
                db_r = rm["diarization_benchmarks"]
                diar_rows.append((
                    f"**[`wq2012/{rmid}`](https://huggingface.co/wq2012/{rmid})** (`v0.9.0`, 0-Vox1)",
                    "7-Corpus (`22,929`, 0-Vox1)",
                    vx_q,
                    db_r["suites"],
                    db_r["macro_averages"],
                ))
        if fus_v080 and "diarization_benchmarks" in fus_v080:
            n_vf = len(fus_v080.get("models", []))
            vx_qf = fus_v080["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"]
            db_f = fus_v080["diarization_benchmarks"]
            diar_rows.append((
                f"**{n_vf}-Way 7-Corpus Score Fusion**",
                "7-Corpus (`24,110`)",
                vx_qf,
                db_f["suites"],
                db_f["macro_averages"],
            ))

        if diar_rows:
            min_dvx = min(round(r[2], 2) for r in diar_rows)
            min_mws = min(round(r[4]["macro_4corpus_within_session"]["qmf"]["eer_percent"], 2) for r in diar_rows)
            min_mstd = min(round(r[4]["macro_4corpus_standard"]["qmf"]["eer_percent"], 2) for r in diar_rows)
            min_msh = min(round(r[4]["macro_4corpus_short_turn"]["qmf"]["eer_percent"], 2) for r in diar_rows)
            for lbl_d, corp_s, vx_q, suites_d, macros_d in diar_rows:
                vx_s = f"**{f2(vx_q)}%**" if round(vx_q, 2) == min_dvx else f"{f2(vx_q)}%"

                def _c3(c_name: str, sd: dict = suites_d) -> str:
                    ws_v = sd[f"{c_name}_test_within_session"]["qmf"]["eer_percent"]
                    st_v = sd[f"{c_name}_test_standard"]["qmf"]["eer_percent"]
                    sh_v = sd[f"{c_name}_test_short_turn"]["qmf"]["eer_percent"]
                    return f"{f2(ws_v)}% / {f2(st_v)}% / {f2(sh_v)}%"

                m_ws = macros_d["macro_4corpus_within_session"]["qmf"]["eer_percent"]
                m_st = macros_d["macro_4corpus_standard"]["qmf"]["eer_percent"]
                m_sh = macros_d["macro_4corpus_short_turn"]["qmf"]["eer_percent"]
                m_ws_s = f"**{f2(m_ws)}%**" if round(m_ws, 2) == min_mws else f"{f2(m_ws)}%"
                m_st_s = f"**{f2(m_st)}%**" if round(m_st, 2) == min_mstd else f"{f2(m_st)}%"
                m_sh_s = f"**{f2(m_sh)}%**" if round(m_sh, 2) == min_msh else f"{f2(m_sh)}%"
                out.append(
                    f"| {lbl_d} | {corp_s} | {vx_s} | "
                    f"{_c3('fisher')} | {_c3('callhome')} | {_c3('ami')} | {_c3('icsi')} | "
                    f"{m_ws_s} / {m_st_s} / {m_sh_s} |"
                )
        out.append("<!-- END DIARIZATION_SV_TABLE -->\n")

        if abl_v080:
            out.append("<!-- BEGIN V080_ABLATION_TABLE -->")
            out.append(
                "| `v0.8.0` 7-Corpus Adaptation / Hybrid-PFAS Arm | Steps | Trunk Regime | "
                "VoxCeleb1-O Raw / QMF (%) | CN-Celeb-E Multi-Enroll (%) | "
                "Fisher WS Raw / QMF (%) | AMI WS Raw / QMF (%) | "
                "4-Corpus Macro WS / Std / Short QMF (%) |"
            )
            out.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
            v080_arm_specs: list[tuple[str, str, dict]] = []
            if "xl_diar_adapt_gentle_41k" in abl_v080:
                v080_arm_specs.append((
                    "1. `XL-Diar-Adapt` (Gentle `lr=0.012`, `41k` steps)",
                    "Unfrozen SGD (`lr=0.012`)",
                    abl_v080["xl_diar_adapt_gentle_41k"],
                ))
            if "univ_full_eres2conformer_xl_diar_adapt" in rel_v080:
                v080_arm_specs.append((
                    "**2. `XL-Diar-Adapt` (`lr=0.045`, `78k` = `3k + 65k + 10k` Bimodal LMFT) [Released]**",
                    "3k Head Align + Unfrozen SGD (`0.045`)",
                    rel_v080["univ_full_eres2conformer_xl_diar_adapt"],
                ))
            if "univ_full_eres2conformer_xl_diar" in rel_v080:
                v080_arm_specs.append((
                    "3. `XL-Diar` (`162k` = `150k + 12k` 100% From-Scratch) [Released]",
                    "100% From-Scratch SGD (`lr=0.10`)",
                    rel_v080["univ_full_eres2conformer_xl_diar"],
                ))
            if "xl_diar_pfas_unfrozen_lr002" in abl_v080:
                v080_arm_specs.append((
                    "4. `XL-Diar-PFAS` (`trunk_lr_mult=0.02`, `20k` ep.)",
                    "Jointly Unfrozen AdamW (`0.02×`)",
                    abl_v080["xl_diar_pfas_unfrozen_lr002"],
                ))
            if "xl_diar_pfas_unfrozen_lr0004" in abl_v080:
                v080_arm_specs.append((
                    "5. `XL-Diar-PFAS` (`trunk_lr_mult=0.004`, `15k` ep.)",
                    "Micro-Unfrozen AdamW (`0.004×`)",
                    abl_v080["xl_diar_pfas_unfrozen_lr0004"],
                ))
            if "xl_diar_pfas_frozen_20k_v1" in abl_v080:
                v080_arm_specs.append((
                    "6. `XL-Diar-PFAS` (`100%` Frozen on Gentle `41k` trunk, `20k` ep.)",
                    "100% Frozen Trunk (`trunk_lr=0`)",
                    abl_v080["xl_diar_pfas_frozen_20k_v1"],
                ))
            if "univ_full_eres2conformer_xl_diar_pfas" in rel_v080:
                v080_arm_specs.append((
                    "**7. `XL-Diar-PFAS` (`100%` Frozen on `78k` `XL-Diar-Adapt` trunk) [Released]**",
                    "100% Frozen Trunk (`trunk_lr=0`)",
                    rel_v080["univ_full_eres2conformer_xl_diar_pfas"],
                ))
            for albl, treg, ad in v080_arm_specs:
                ob_a = ad["official_benchmarks"]
                vx_a = ob_a["voxceleb1_o"]
                cn_me_a = ob_a["cnceleb_e"]["multi_enroll_map"].get(
                    "as_norm", ob_a["cnceleb_e"]["multi_enroll_map"]
                )["eer_percent"]
                db_a = ad["diarization_benchmarks"]
                fs_a = db_a["suites"]["fisher_test_within_session"]
                am_a = db_a["suites"]["ami_test_within_session"]
                mc_a = db_a["macro_averages"]
                out.append(
                    f"| {albl} | `{int(ad['num_steps']):,}` | {treg} | "
                    f"{f2(vx_a['eer_percent'])}% / {f2(vx_a['qmf']['eer_percent'])}% | "
                    f"{f2(cn_me_a)}% | "
                    f"{f2(fs_a['eer_percent'])}% / {f2(fs_a['qmf']['eer_percent'])}% | "
                    f"{f2(am_a['eer_percent'])}% / {f2(am_a['qmf']['eer_percent'])}% | "
                    f"{f2(mc_a['macro_4corpus_within_session']['qmf']['eer_percent'])}% / "
                    f"{f2(mc_a['macro_4corpus_standard']['qmf']['eer_percent'])}% / "
                    f"{f2(mc_a['macro_4corpus_short_turn']['qmf']['eer_percent'])}% |"
                )
            out.append("<!-- END V080_ABLATION_TABLE -->\n")

    # v0.9.0 Strict Zero-Vox1 VoxCeleb1-O/E/H table
    oeh_rows = []
    for mid_z, lbl_z in (
        ("univ_full_eres2conformer_base_diar", "`ERes2Conf-Base-Diar` (`7.25M`, 0-Vox1)"),
        ("univ_full_eres2conformer_xl_vox2_diar", "`ERes2Conf-XL-Vox2-Diar` (`64.38M`, 0-Vox1)"),
    ):
        oeh_p = os.path.join(PM, mid_z, "vox1_oeh_eval_results.json")
        if os.path.isfile(oeh_p):
            with open(oeh_p, "r", encoding="utf-8") as f_oeh:
                oeh = json.load(f_oeh)
            p = oeh.get("protocols", {})
            if all(k in p for k in ("voxceleb1_o", "voxceleb1_e", "voxceleb1_h")):
                vo, ve, vh = p["voxceleb1_o"], p["voxceleb1_e"], p["voxceleb1_h"]
                qmf_o = fm.get(mid_z, {}).get("official_benchmarks", {}).get("voxceleb1_o", {}).get("qmf", {}).get("eer_percent")
                qmf_s = f" / **{f2(qmf_o)}%** QMF" if qmf_o is not None else ""
                oeh_rows.append(
                    f"| **[`wq2012/{mid_z}`](https://huggingface.co/wq2012/{mid_z})** ({lbl_z}) | "
                    f"{f2(vo['raw']['eer_percent'])}% / {f2(vo['as_norm']['eer_percent'])}%{qmf_s} (`{vo['raw']['min_dcf_001']:.4f}`) | "
                    f"{f2(ve['raw']['eer_percent'])}% / **{f2(ve['as_norm']['eer_percent'])}%** (`{ve['as_norm']['min_dcf_001']:.4f}`) | "
                    f"**{f2(vh['raw']['eer_percent'])}%** / {f2(vh['as_norm']['eer_percent'])}% (`{vh['raw']['min_dcf_001']:.4f}`) |"
                )
    if oeh_rows:
        out.append("<!-- BEGIN V090_VOX1_OEH_TABLE -->")
        out.append(
            "| Strict Zero-Vox1 Model (`22,929` Spks, `0` VoxCeleb1 Speakers) | "
            "VoxCeleb1-O (`37,611`) Raw / AS-Norm / QMF (`DCF@0.01`) | "
            "VoxCeleb1-E (`579,818`) Raw / AS-Norm (`DCF@0.01`) | "
            "VoxCeleb1-H (`550,894`) Raw / AS-Norm (`DCF@0.01`) |"
        )
        out.append("| :--- | :---: | :---: | :---: |")
        out.extend(oeh_rows)
        out.append("<!-- END V090_VOX1_OEH_TABLE -->\n")

    # v0.9.0 Real 4-Corpus NIST DER table
    der_p = os.path.join(PM, "v090_diarization_der_results.json")
    if os.path.isfile(der_p):
        with open(der_p, "r", encoding="utf-8") as f_der:
            der_d = json.load(f_der).get("models", {})
        der_order = [
            ("univ_full_conformer_large_arcface", "3-Corpus (`12,193`)"),
            ("univ_full_ecapa_c1024_arcface", "3-Corpus (`12,193`)"),
            ("univ_full_resnet34_arcface", "3-Corpus (`12,193`)"),
            ("univ_full_eres2conformer_large", "3-Corpus (`12,193`)"),
            ("univ_full_eres2conformer_v2_large", "3-Corpus (`12,193`)"),
            ("univ_full_eres2conformer_xl", "3-Corpus (`12,193`)"),
            ("univ_full_eres2conformer_base_diar", "7-Corpus (`22,929`, `7.25M`, 0-Vox1)"),
            ("univ_full_eres2conformer_v2_diar", "7-Corpus (`24,110`)"),
            ("univ_full_eres2conformer_xl_diar", "7-Corpus (`24,110`)"),
            ("univ_full_eres2conformer_xl_vox2_diar", "7-Corpus (`22,929`, 0-Vox1)"),
            ("univ_full_eres2conformer_xl_diar_adapt", "7-Corpus (`24,110`)"),
        ]
        avail_der = [(m_id, reg_s, der_d[m_id]) for m_id, reg_s in der_order if m_id in der_d]
        if avail_der:
            min_ch = min(round(r[2]["callhome"]["oracle_vad_auto_k_c025_noovl"]["der_percent"], 2) for r in avail_der)
            min_fi = min(round(r[2]["fisher"]["oracle_vad_auto_k_c025_noovl"]["der_percent"], 2) for r in avail_der)
            min_am = min(round(r[2]["ami"]["oracle_vad_auto_k_c025_noovl"]["der_percent"], 2) for r in avail_der)
            min_ic = min(round(r[2]["icsi"]["oracle_vad_auto_k_c025_noovl"]["der_percent"], 2) for r in avail_der)
            min_ma = min(round(r[2]["macro_4corpus"]["oracle_vad_auto_k_der_percent"], 2) for r in avail_der)
            min_mo = min(round(r[2]["macro_4corpus"]["oracle_vad_oracle_k_der_percent"], 2) for r in avail_der)
            out.append("<!-- BEGIN V090_DER_TABLE -->")
            out.append(
                "| Speaker Encoder (`flaxspeaker.diarization`, `59` sessions / `16.83 h`) | Training Regime | "
                "CallHome (`20`) | Fisher (`20`) | AMI (`16`) | ICSI (`3`) | "
                "4-Corpus Macro Auto-K DER (%) | Macro Oracle-K DER (%) | Strict `0.00s` w/ Overlap (%) |"
            )
            out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for m_id, reg_s, rm in avail_der:
                def _bd(val: float, mv: float) -> str:
                    return f"**{f2(val)}%**" if round(val, 2) == mv else f"{f2(val)}%"

                ch_v = rm["callhome"]["oracle_vad_auto_k_c025_noovl"]["der_percent"]
                fi_v = rm["fisher"]["oracle_vad_auto_k_c025_noovl"]["der_percent"]
                am_v = rm["ami"]["oracle_vad_auto_k_c025_noovl"]["der_percent"]
                ic_v = rm["icsi"]["oracle_vad_auto_k_c025_noovl"]["der_percent"]
                ma_v = rm["macro_4corpus"]["oracle_vad_auto_k_der_percent"]
                mo_v = rm["macro_4corpus"]["oracle_vad_oracle_k_der_percent"]
                st_v = rm["macro_4corpus"]["oracle_vad_strict_der_percent"]
                out.append(
                    f"| [`wq2012/{m_id}`](https://huggingface.co/wq2012/{m_id}) | {reg_s} | "
                    f"{_bd(ch_v, min_ch)} | {_bd(fi_v, min_fi)} | {_bd(am_v, min_am)} | "
                    f"{_bd(ic_v, min_ic)} | {_bd(ma_v, min_ma)} | {_bd(mo_v, min_mo)} | {f2(st_v)}% |"
                )
            out.append("<!-- END V090_DER_TABLE -->\n")

    # v0.9.0 Zero-JAX Dynamic ONNX + Multi-Window TFLite + Bundled Calibration table
    edge_p = os.path.join(PM, "v090_onnx_and_tflite_mw_results.json")
    if os.path.isfile(edge_p):
        with open(edge_p, "r", encoding="utf-8") as f_ed:
            ed_d = json.load(f_ed)
        od = ed_d.get("onnx_dynamic", {})
        tm = ed_d.get("tflite_multi_window", {})
        bc = ed_d.get("bundled_calibration", {})
        edge_order = [
            "univ_full_ecapa_c1024_arcface",
            "univ_full_resnet34_arcface",
            "univ_full_eres2conformer_base_diar",
            "univ_full_eres2conformer_v2_diar",
            "univ_full_eres2conformer_xl",
            "univ_full_eres2conformer_xl_diar_adapt",
        ]
        e_rows = []
        for m_id in edge_order:
            if m_id not in od:
                continue
            ro = od[m_id]
            rt = tm.get(m_id, {})
            rc = bc.get(m_id, {})
            jax_r = rt.get("jax_full_seq_eer_percent")
            sw_r = rt.get("single_window_fp32_eer_percent")
            mw_fp = rt.get("multi_window_fp32", {}).get("eer_percent")
            mw_i8 = rt.get("multi_window_int8", {}).get("eer_percent")
            cal_q = rc.get("vox1_o_qmf_eer")
            e_rows.append(
                f"| [`wq2012/{m_id}`](https://huggingface.co/wq2012/{m_id}) | "
                f"{f2(jax_r)}% | {f2(sw_r)}% | **{f2(mw_fp)}%** / {f2(mw_i8)}% | "
                f"**{f2(ro['vox1_o_fp32']['eer_percent'])}%** / **{f2(ro['vox1_o_int8']['eer_percent'])}%** | "
                f"`{ro['cos_jax_onnx_fp32_mean']:.6f}` / `{ro['cos_jax_onnx_int8_mean']:.4f}` | "
                f"{ro['fp32_size_mb']:.1f} / **{ro['int8_size_mb']:.1f} MB** | "
                + (f"**{f2(cal_q)}%**" if cal_q is not None else "—")
                + " |"
            )
        if e_rows:
            out.append("<!-- BEGIN V090_EDGE_TABLE -->")
            out.append(
                "| Flagship Model (`VoxCeleb1-O`, `37,611` trials) | JAX Raw | TFLite 1-Win FP32 | "
                "TFLite Multi-Win FP32 / INT8 | Dynamic ONNX FP32 / INT8 | "
                "`cos(JAX, ONNX)` FP32 / INT8 | ONNX Size FP32 / INT8 | Bundled Zero-Vox1 QMF |"
            )
            out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            out.extend(e_rows)
            out.append("<!-- END V090_EDGE_TABLE -->\n")
    return out


def render_readme_tables(ex: dict) -> list[str]:
    out: list[str] = []
    univ_ids = sorted(
        [k for k in ex if k.startswith("univ_") and not k.startswith("univ_full_")],
        key=lambda k: (d1(ex[k], "universal_pooled")["eer_percent"], mac(ex[k], 1)["eer_percent"]),
    )

    out.append("<!-- BEGIN README_UNIV_TABLE -->")
    out.append(
        "| Hugging Face Repository | Steps | Backbone / Size | Pooling / Loss / Scoring | Params | "
        "LS 1-Utt / 3-Utt EER (%) | CN 1-Utt / 3-Utt EER (%) | VOX 1-Utt / 3-Utt EER (%) | "
        "Macro-Avg 1-Utt / 3-Utt EER (%) | Pooled 1-Utt / 3-Utt EER (%) | Macro 1-Utt / 3-Utt minDCF@0.01 |"
    )
    out.append("| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    ls1_v = [d1(ex[k], "librispeech")["eer_percent"] for k in univ_ids]
    ls3_v = [d3(ex[k], "librispeech")["eer_percent"] for k in univ_ids]
    cn1_v = [d1(ex[k], "cnceleb2")["eer_percent"] for k in univ_ids]
    cn3_v = [d3(ex[k], "cnceleb2")["eer_percent"] for k in univ_ids]
    vx1_v = [d1(ex[k], "voxceleb1")["eer_percent"] for k in univ_ids]
    vx3_v = [d3(ex[k], "voxceleb1")["eer_percent"] for k in univ_ids]
    mc1_v = [mac(ex[k], 1)["eer_percent"] for k in univ_ids]
    mc3_v = [mac(ex[k], 3)["eer_percent"] for k in univ_ids]
    pl1_v = [d1(ex[k], "universal_pooled")["eer_percent"] for k in univ_ids]
    pl3_v = [d3(ex[k], "universal_pooled")["eer_percent"] for k in univ_ids]
    dcf1_v = [mac(ex[k], 1)["min_dcf_001"] for k in univ_ids]
    dcf3_v = [mac(ex[k], 3)["min_dcf_001"] for k in univ_ids]

    for mid in univ_ids:
        e = ex[mid]
        dcf1 = mac(e, 1)["min_dcf_001"]
        dcf3 = mac(e, 3)["min_dcf_001"]
        dcf1_s = f"**`{f4(dcf1)}`**" if round(dcf1, 4) == round(min(dcf1_v), 4) else f"`{f4(dcf1)}`"
        dcf3_s = f"**`{f4(dcf3)}`**" if round(dcf3, 4) == round(min(dcf3_v), 4) else f"`{f4(dcf3)}`"
        out.append(
            f"| [`wq2012/{mid}`](https://huggingface.co/wq2012/{mid}) | `{e['num_steps']:,}` | "
            f"`{e['backbone']}` (`{e['size_variant']}`) | "
            f"`{e['pooling_type']}` / `{e['loss_type']}` / `{e['scoring_type']}` | "
            f"`{int(e['num_parameters']):,}` | "
            f"{bmin(d1(e, 'librispeech')['eer_percent'], ls1_v)} / {bmin(d3(e, 'librispeech')['eer_percent'], ls3_v)} | "
            f"{bmin(d1(e, 'cnceleb2')['eer_percent'], cn1_v)} / {bmin(d3(e, 'cnceleb2')['eer_percent'], cn3_v)} | "
            f"{bmin(d1(e, 'voxceleb1')['eer_percent'], vx1_v)} / {bmin(d3(e, 'voxceleb1')['eer_percent'], vx3_v)} | "
            f"{bmin(mac(e, 1)['eer_percent'], mc1_v)} / {bmin(mac(e, 3)['eer_percent'], mc3_v)} | "
            f"{bmin(d1(e, 'universal_pooled')['eer_percent'], pl1_v)} / {bmin(d3(e, 'universal_pooled')['eer_percent'], pl3_v)} | "
            f"{dcf1_s} / {dcf3_s} |"
        )
    out.append("<!-- END README_UNIV_TABLE -->\n")

    single_ids = sorted(
        [k for k in ex if not k.startswith("univ_")],
        key=lambda k: (
            {"librispeech": 0, "cnceleb2": 1, "voxceleb1": 2}[ex[k]["train_dataset"]],
            d1(ex[k], ex[k]["train_dataset"])["eer_percent"],
        ),
    )
    out.append("<!-- BEGIN README_SINGLE_TABLE -->")
    out.append(
        "| Hugging Face Repository | Train Domain (`Steps`) | Backbone / Size | Pooling / Loss / Scoring | Params | "
        "LS 1-Utt / 3-Utt EER (%) | CN 1-Utt / 3-Utt EER (%) | VOX 1-Utt / 3-Utt EER (%) | "
        "Macro-Avg 1-Utt / 3-Utt EER (%) | Pooled 1-Utt / 3-Utt EER (%) |"
    )
    out.append("| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    s_ls1 = [d1(ex[k], "librispeech")["eer_percent"] for k in single_ids]
    s_ls3 = [d3(ex[k], "librispeech")["eer_percent"] for k in single_ids]
    s_cn1 = [d1(ex[k], "cnceleb2")["eer_percent"] for k in single_ids]
    s_cn3 = [d3(ex[k], "cnceleb2")["eer_percent"] for k in single_ids]
    s_vx1 = [d1(ex[k], "voxceleb1")["eer_percent"] for k in single_ids]
    s_vx3 = [d3(ex[k], "voxceleb1")["eer_percent"] for k in single_ids]
    s_mc1 = [mac(ex[k], 1)["eer_percent"] for k in single_ids]
    s_mc3 = [mac(ex[k], 3)["eer_percent"] for k in single_ids]
    s_pl1 = [d1(ex[k], "universal_pooled")["eer_percent"] for k in single_ids]
    s_pl3 = [d3(ex[k], "universal_pooled")["eer_percent"] for k in single_ids]
    for mid in single_ids:
        e = ex[mid]
        out.append(
            f"| [`wq2012/{mid}`](https://huggingface.co/wq2012/{mid}) | `{e['train_dataset']}` (`{e['num_steps']:,}`) | "
            f"`{e['backbone']}` (`{e['size_variant']}`) | "
            f"`{e['pooling_type']}` / `{e['loss_type']}` / `{e['scoring_type']}` | "
            f"`{int(e['num_parameters']):,}` | "
            f"{bmin(d1(e, 'librispeech')['eer_percent'], s_ls1)} / {bmin(d3(e, 'librispeech')['eer_percent'], s_ls3)} | "
            f"{bmin(d1(e, 'cnceleb2')['eer_percent'], s_cn1)} / {bmin(d3(e, 'cnceleb2')['eer_percent'], s_cn3)} | "
            f"{bmin(d1(e, 'voxceleb1')['eer_percent'], s_vx1)} / {bmin(d3(e, 'voxceleb1')['eer_percent'], s_vx3)} | "
            f"{bmin(mac(e, 1)['eer_percent'], s_mc1)} / {bmin(mac(e, 3)['eer_percent'], s_mc3)} | "
            f"{bmin(d1(e, 'universal_pooled')['eer_percent'], s_pl1)} / {bmin(d3(e, 'universal_pooled')['eer_percent'], s_pl3)} |"
        )
    out.append("<!-- END README_SINGLE_TABLE -->\n")
    return out


def render_report_studies(ex: dict) -> list[str]:
    out: list[str] = []
    bb_ids = [
        "univ_lstm_small_ge2e",
        "univ_resnet_small_ge2e",
        "univ_conformer_small_ge2e",
        "univ_ecapa_tdnn_small_ge2e",
        "univ_transformer_small_ge2e",
        "univ_mamba_small_ge2e",
    ]
    out.append("<!-- BEGIN STUDY_5_TABLES -->")
    out.append("### 5.1 Universal Backbones — 1-Utterance Verification Results\n")
    out.append(
        "| Hugging Face Repository | Backbone (`Pooling`) | Params | LibriSpeech EER (%) [95% CI] | "
        "CN-Celeb2 EER (%) [95% CI] | VoxCeleb1 EER (%) [95% CI] | Universal Macro-Avg EER (%) | "
        "Universal Pooled EER (%) [95% CI] | Pooled ROC-AUC |"
    )
    out.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mid in sorted(bb_ids, key=lambda k: d1(ex[k], "universal_pooled")["eer_percent"]):
        e = ex[mid]
        ls, cn, vx, pl = d1(e, "librispeech"), d1(e, "cnceleb2"), d1(e, "voxceleb1"), d1(e, "universal_pooled")
        out.append(
            f"| **[`wq2012/{mid}`](https://huggingface.co/wq2012/{mid})** | `{e['backbone']}` (`{e['pooling_type']}`) | "
            f"{int(e['num_parameters']):,} | "
            f"{f2(ls['eer_percent'])}% [{f2(ls['eer_ci95_low_percent'])}, {f2(ls['eer_ci95_high_percent'])}] | "
            f"{f2(cn['eer_percent'])}% [{f2(cn['eer_ci95_low_percent'])}, {f2(cn['eer_ci95_high_percent'])}] | "
            f"{f2(vx['eer_percent'])}% [{f2(vx['eer_ci95_low_percent'])}, {f2(vx['eer_ci95_high_percent'])}] | "
            f"{f2(mac(e, 1)['eer_percent'])}% | "
            f"{f2(pl['eer_percent'])}% [{f2(pl['eer_ci95_low_percent'])}, {f2(pl['eer_ci95_high_percent'])}] | "
            f"{f4(pl['roc_auc'])} |"
        )
    out.append("\n### 5.2 Universal Backbones — 3-Utterance Multi-Enrollment Verification Results\n")
    out.append(
        "| Hugging Face Repository | Backbone (`Pooling`) | LibriSpeech 3-Utt EER (%) | CN-Celeb2 3-Utt EER (%) | "
        "VoxCeleb1 3-Utt EER (%) | Universal Macro-Avg 3-Utt EER (%) | Universal Pooled 3-Utt EER (%) [95% CI] | "
        "Macro 3-Utt minDCF@0.01 | Macro 3-Utt ROC-AUC |"
    )
    out.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mid in sorted(bb_ids, key=lambda k: d3(ex[k], "universal_pooled")["eer_percent"]):
        e = ex[mid]
        ls3, cn3, vx3, pl3 = d3(e, "librispeech"), d3(e, "cnceleb2"), d3(e, "voxceleb1"), d3(e, "universal_pooled")
        m3 = mac(e, 3)
        out.append(
            f"| **[`wq2012/{mid}`](https://huggingface.co/wq2012/{mid})** | `{e['backbone']}` (`{e['pooling_type']}`) | "
            f"{f2(ls3['eer_percent'])}% | {f2(cn3['eer_percent'])}% | {f2(vx3['eer_percent'])}% | "
            f"{f2(m3['eer_percent'])}% | "
            f"{f2(pl3['eer_percent'])}% [{f2(pl3['eer_ci95_low_percent'])}, {f2(pl3['eer_ci95_high_percent'])}] | "
            f"{f4(m3['min_dcf_001'])} | {f4(m3['roc_auc'])} |"
        )
    out.append("<!-- END STUDY_5_TABLES -->\n")

    obj_ids = [
        k for k in ex
        if k.startswith("univ_conformer_small_")
    ]
    out.append("<!-- BEGIN STUDY_6_TABLES -->")
    out.append("### 6.1 Universal Losses & Scoring — 1-Utterance Verification\n")
    out.append(
        "| Hugging Face Repository | Loss Function | Scoring | Pooling | LibriSpeech EER (%) | CN-Celeb2 EER (%) | "
        "VoxCeleb1 EER (%) | Macro-Avg 1-Utt EER (%) | Pooled 1-Utt EER (%) [95% CI] | "
        "Macro 1-Utt minDCF@0.01 | Pooled 1-Utt ROC-AUC |"
    )
    out.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mid in sorted(obj_ids, key=lambda k: (d1(ex[k], "universal_pooled")["eer_percent"], mac(ex[k], 1)["eer_percent"])):
        e = ex[mid]
        pl = d1(e, "universal_pooled")
        out.append(
            f"| **[`wq2012/{mid}`](https://huggingface.co/wq2012/{mid})** | `{e['loss_type']}` | `{e['scoring_type']}` | "
            f"`{e['pooling_type']}` | {f2(d1(e, 'librispeech')['eer_percent'])}% | {f2(d1(e, 'cnceleb2')['eer_percent'])}% | "
            f"{f2(d1(e, 'voxceleb1')['eer_percent'])}% | {f2(mac(e, 1)['eer_percent'])}% | "
            f"{f2(pl['eer_percent'])}% [{f2(pl['eer_ci95_low_percent'])}, {f2(pl['eer_ci95_high_percent'])}] | "
            f"{f4(mac(e, 1)['min_dcf_001'])} | {f4(pl['roc_auc'])} |"
        )
    out.append("\n### 6.2 Universal Losses & Scoring — 3-Utterance Multi-Enrollment Verification\n")
    out.append(
        "| Hugging Face Repository | Loss Function | Scoring | LibriSpeech 3-Utt EER (%) | CN-Celeb2 3-Utt EER (%) | "
        "VoxCeleb1 3-Utt EER (%) | Macro-Avg 3-Utt EER (%) | Pooled 3-Utt EER (%) [95% CI] | "
        "Macro 3-Utt minDCF@0.01 | Pooled 3-Utt ROC-AUC |"
    )
    out.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mid in sorted(obj_ids, key=lambda k: (d3(ex[k], "universal_pooled")["eer_percent"], mac(ex[k], 3)["eer_percent"])):
        e = ex[mid]
        pl3 = d3(e, "universal_pooled")
        out.append(
            f"| **[`wq2012/{mid}`](https://huggingface.co/wq2012/{mid})** | `{e['loss_type']}` | `{e['scoring_type']}` | "
            f"{f2(d3(e, 'librispeech')['eer_percent'])}% | {f2(d3(e, 'cnceleb2')['eer_percent'])}% | "
            f"{f2(d3(e, 'voxceleb1')['eer_percent'])}% | {f2(mac(e, 3)['eer_percent'])}% | "
            f"{f2(pl3['eer_percent'])}% [{f2(pl3['eer_ci95_low_percent'])}, {f2(pl3['eer_ci95_high_percent'])}] | "
            f"{f4(mac(e, 3)['min_dcf_001'])} | {f4(pl3['roc_auc'])} |"
        )
    out.append("<!-- END STUDY_6_TABLES -->\n")

    scale_ids = [
        "univ_conformer_tiny_ge2e", "univ_conformer_small_ge2e", "univ_conformer_base_ge2e",
        "univ_ecapa_tdnn_tiny_ge2e", "univ_ecapa_tdnn_small_ge2e", "univ_ecapa_tdnn_base_ge2e",
        "ls_conformer_tiny_ge2e", "ls_conformer_small_ge2e", "ls_conformer_base_ge2e",
        "ls_ecapa_tdnn_tiny_ge2e", "ls_ecapa_tdnn_small_ge2e", "ls_ecapa_tdnn_base_ge2e",
    ]
    out.append("<!-- BEGIN STUDY_7_TABLE -->")
    out.append(
        "| Hugging Face Repository | Train (`Steps`) | Backbone & Size | Params | LibriSpeech 1-Utt EER (%) | "
        "CN-Celeb2 1-Utt EER (%) | VoxCeleb1 1-Utt EER (%) | Macro-Avg 1-Utt EER (%) | "
        "Pooled 1-Utt EER (%) [95% CI] | Macro-Avg 3-Utt EER (%) | Pooled 3-Utt EER (%) [95% CI] |"
    )
    out.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mid in scale_ids:
        e = ex[mid]
        pl1, pl3 = d1(e, "universal_pooled"), d3(e, "universal_pooled")
        out.append(
            f"| **[`wq2012/{mid}`](https://huggingface.co/wq2012/{mid})** | `{e['train_dataset']}` (`{e['num_steps']:,}`) | "
            f"`{e['backbone']}-{e['size_variant']}` | {int(e['num_parameters']):,} | "
            f"{f2(d1(e, 'librispeech')['eer_percent'])}% | {f2(d1(e, 'cnceleb2')['eer_percent'])}% | "
            f"{f2(d1(e, 'voxceleb1')['eer_percent'])}% | {f2(mac(e, 1)['eer_percent'])}% | "
            f"{f2(pl1['eer_percent'])}% [{f2(pl1['eer_ci95_low_percent'])}, {f2(pl1['eer_ci95_high_percent'])}] | "
            f"{f2(mac(e, 3)['eer_percent'])}% | "
            f"{f2(pl3['eer_percent'])}% [{f2(pl3['eer_ci95_low_percent'])}, {f2(pl3['eer_ci95_high_percent'])}] |"
        )
    out.append("<!-- END STUDY_7_TABLE -->\n")
    return out


def render_section10_and_11(bench: dict, abl: dict, vox: dict, r2: dict, fps: dict) -> list[str]:
    ex = bench["experiments"]
    out: list[str] = []

    # Vox1-O subset table
    out.append(f"### VoxCeleb1-O 10-speaker subset (all {len(vox['models'])} models)\n")
    out.append(
        f"Protocol: `{vox['protocol']}` — {vox['num_trials']:,} trials "
        f"({vox['num_target_trials']:,} target / {vox['num_impostor_trials']:,} impostor, "
        f"{100 * vox['num_target_trials'] / vox['num_trials']:.1f}% target), {vox['num_unique_utterances']} utterances "
        f"from {len(vox['eval_speakers'])} held-out speakers (`{'`, `'.join(vox['eval_speakers'])}`), "
        f"VAD {vox['vad_energy_db_threshold']:.0f} dB (matched to training). "
        f"**Not comparable to published VoxCeleb1-O numbers (see Section 8 for Official 37,611-trial VoxCeleb1-O).**\n"
    )
    out.append("| Model | Subset EER (%) [95% CI] | minDCF@0.01 | ROC-AUC | Pooled 1-utt EER (%) |")
    out.append("| :--- | :---: | :---: | :---: | :---: |")
    for mid, m in sorted(vox["models"].items(), key=lambda kv: kv[1]["eer_percent"]):
        pooled = d1(ex[mid], "universal_pooled")["eer_percent"]
        out.append(
            f"| `{mid}` | {f2(m['eer_percent'])} [{f2(m['eer_ci95_low_percent'])}, {f2(m['eer_ci95_high_percent'])}] | "
            f"{m['min_dcf_001']:.4f} | {m['roc_auc']:.4f} | {f2(pooled)} |"
        )
    out.append("")

    # Ablations
    def row(label: str, mde: dict) -> str:
        d_1, d_3 = mde["domains_1utt"], mde["domains_3utt"]
        p1 = d_1["universal_pooled"]
        return (
            f"| {label} | {f2(d_1['librispeech']['eer_percent'])} / {f2(d_3['librispeech']['eer_percent'])} | "
            f"{f2(d_1['cnceleb2']['eer_percent'])} / {f2(d_3['cnceleb2']['eer_percent'])} | "
            f"{f2(d_1['voxceleb1']['eer_percent'])} / {f2(d_3['voxceleb1']['eer_percent'])} | "
            f"{f2(mde['universal_macro_avg_1utt']['eer_percent'])} / {f2(mde['universal_macro_avg_3utt']['eer_percent'])} | "
            f"{f2(p1['eer_percent'])} [{f2(p1['eer_ci95_low_percent'])}, {f2(p1['eer_ci95_high_percent'])}] / "
            f"{f2(d_3['universal_pooled']['eer_percent'])} |"
        )

    out.append(
        "### Controlled ablations (`ablation_results.json`, `r2_seed_and_control_results.json`; "
        "§ = matched converged v0.5.0 checkpoint in `benchmark_results.json`, 4,600 steps on Universal / "
        "2,400 steps on LibriSpeech, seed 42, variable-length crops `T ~ U(90, 180)`)\n"
    )
    out.append("| Variant | LS 1/3-utt | CN 1/3-utt | VOX 1/3-utt | Macro 1/3-utt | Pooled 1-utt [95% CI] / 3-utt |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    dm = abl["domain_mixing_ablation"]
    out.append(row("1. Stratified batching: `within_domain_prob = 0.00` (pure cross-domain, 4,600 steps)", dm["p_within_0.0"]["multi_domain_eval"]))
    out.append(row("1. Stratified batching: `within_domain_prob = 0.75` (default hybrid, 4,600 steps) §", dm["p_within_0.75"]["multi_domain_eval"]))
    out.append(row("1. Stratified batching: `within_domain_prob = 1.00` (pure within-domain, 4,600 steps)", dm["p_within_1.0"]["multi_domain_eval"]))

    xs = abl["extended_set_and_dr_ablation"]
    st = abl.get("studies", {})
    out.append(row("2. Pure extended-set softmax (paper Eq. 2), cosine (4,600 steps)", xs["ext_softmax_pure_eq3"]["multi_domain_eval"]))
    out.append(row("2. Blended extended-set softmax (FlaxSpeaker BXS variant), cosine (4,600 steps) §", xs["ext_softmax_blended"]["multi_domain_eval"]))
    out.append(row("2. 3-term Dr-Vector variant (`[c, c^2, sqrt(max(c,0))]`) + pure extended-set (4,600 steps)", xs["dr_vectors_3term_pure_eq7"]["multi_domain_eval"]))
    out.append(row("2. 1-term down-scaled Dr-Vector variant + blended extended-set (4,600 steps) §", xs["dr_vectors_1term_blended"]["multi_domain_eval"]))
    if "dr_vector_terms_and_contrast_ablation" in st:
        dvc = st["dr_vector_terms_and_contrast_ablation"]
        out.append(row("2. 3-term Dr-Vector symmetric skip + blended extended-set (4,600 steps)", dvc["dr_vector_3term_sym_skip"]["multi_domain_eval"]))
        out.append(row("2. Hybrid `ge2e_contrast` surrogate (4,600 steps) §", dvc["ge2e_contrast_stabilized"]["multi_domain_eval"]))
    if "pfas_sn_attention_and_anchor_ablation" in st:
        pfa = st["pfas_sn_attention_and_anchor_ablation"]
        out.append(row("2b. PFAS-SN `shared_nonlinear` + global ATP anchor (4,600 steps) §", pfa["pfas_sn_mlp_with_anchor"]["multi_domain_eval"]))
        out.append(row("2b. PFAS-SN `shared_nonlinear` without global ATP anchor (4,600 steps)", pfa["pfas_sn_mlp_no_anchor"]["multi_domain_eval"]))
        out.append(row("2b. PFAS-SN `dot` attention + global ATP anchor (4,600 steps)", pfa["pfas_sn_dot_with_anchor"]["multi_domain_eval"]))
        out.append(row("2b. PFAS-SN `maxpool` + global ATP anchor (4,600 steps)", pfa["pfas_sn_maxpool_with_anchor"]["multi_domain_eval"]))

    vl = abl["variable_length_ablation"]
    out.append(row("3. Variable crops `T ~ U(90, 180)` (4,600 steps), full-sequence (`<=500f`) eval §", vl["variable_length_true"]["full_seq_eval"]))
    out.append(row("3. Fixed crops `T = 180` (4,600 steps), full-sequence (`<=500f`) eval", vl["variable_length_false"]["full_seq_eval"]))
    out.append(row("3. Variable crops `T ~ U(90, 180)` (4,600 steps), short 1.0 s (`100f`) eval §", vl["variable_length_true"]["short_1s_eval"]))
    out.append(row("3. Fixed crops `T = 180` (4,600 steps), short 1.0 s (`100f`) eval", vl["variable_length_false"]["short_1s_eval"]))

    own_h = r2.get("own_schedule_horizon", {})
    for steps_k, label_s in (
        ("steps_400", "400 steps (own 400-step cosine schedule)"),
        ("steps_800", "800 steps (own 800-step cosine schedule)"),
        ("steps_1200", "1,200 steps (own 1,200-step cosine schedule)"),
        ("steps_2400", "2,400 steps (own 2,400-step cosine schedule)"),
        ("steps_4600", "4,600 steps (`S_safe`, own 4,600-step cosine schedule) §"),
    ):
        if steps_k in own_h:
            out.append(row(f"4. Horizon: {label_s}", own_h[steps_k]["multi_domain_eval"]))

    m_ls = abl["mamba_directionality_ablation"]
    out.append(row("5a. Mamba unidirectional on LibriSpeech (2,400 steps) §", m_ls["unidirectional"]["multi_domain_eval"]))
    out.append(row("5a. Mamba bidirectional on LibriSpeech (2,400 steps)", m_ls["bidirectional"]["multi_domain_eval"]))
    if "mamba_direction_ablation" in st:
        m_u = st["mamba_direction_ablation"]
        out.append(row("5b. Mamba unidirectional on Universal (4,600 steps) §", m_u["mamba_unidirectional"]["multi_domain_eval"]))
        out.append(row("5b. Mamba bidirectional on Universal (4,600 steps)", m_u["mamba_bidirectional"]["multi_domain_eval"]))

    if "ecapa_norm_order_ablation" in st:
        ec = st["ecapa_norm_order_ablation"]
        out.append(row("6a. ECAPA-TDNN `BatchNorm` after activation (v0.5.0 default, 4,600 steps) §", ec["ecapa_bn_style_after_act"]["multi_domain_eval"]))
        out.append(row("6a. ECAPA-TDNN `LayerNorm` before activation (legacy v0.4.0 order, 4,600 steps)", ec["ecapa_ln_before_act"]["multi_domain_eval"]))
    if "vad_and_agc_ablation" in st:
        va = st["vad_and_agc_ablation"]
        out.append(row("6b. Frontend VAD 26 dB + peak AGC (default, 4,600 steps) §", va["vad_26db_with_agc"]["multi_domain_eval"]))
        out.append(row("6b. Frontend VAD 26 dB without AGC (4,600 steps)", va["vad_26db_no_agc"]["multi_domain_eval"]))
        out.append(row("6b. Frontend VAD 20 dB without AGC (4,600 steps)", va["vad_20db_no_agc"]["multi_domain_eval"]))

    if "paper_faithful_presets_smoke_test" in st:
        pf = st["paper_faithful_presets_smoke_test"]
        out.append(row("7. `icassp2018_ge2e_config(pure_paper_mode=True)` (3×768 LSTM + 256 proj, 4,600 steps)", pf["icassp2018_ge2e_pure_paper"]["multi_domain_eval"]))
        out.append(row("7. `interspeech2021_dr_vectors_config(pure_paper_mode=True)` (200+56 split, 3×256 LReLU, 4,600 steps)", pf["interspeech2021_dr_vectors_pure_paper"]["multi_domain_eval"]))
        out.append(row("7. `odyssey2022_conformer_atp_config(pure_paper_mode=True)` (conv-before-MHSA, sin PE, ×2 subsample, 4,600 steps)", pf["odyssey2022_conformer_atp_pure_paper"]["multi_domain_eval"]))
        out.append(row("7. `odyssey2022_pfas_config(pure_paper_mode=True)` (`atp_ffn`, 32 tied keys × (16+48), 4,600 steps)", pf["odyssey2022_pfas_pure_paper"]["multi_domain_eval"]))
    out.append("")

    # Multi-seed stability
    out.append("### Multi-seed stability at converged `S_safe` (`r2_seed_and_control_results.json`)\n")
    out.append(
        "| Model (`Steps`) | Seeds | Pooled 1-utt EER per seed (%) | Pooled 1-utt mean ± sd | "
        "Macro 1-utt mean ± sd | LS 1-utt mean ± sd | Pooled 3-utt mean ± sd | Released seed-42 pooled / macro 1-utt |"
    )
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    ms_all = r2.get("multi_seed_stability", {})
    for mid, mv in ms_all.items():
        s1, s3 = mv["summary_1utt"], mv["summary_3utt"]
        per = sorted(mv["per_seed"], key=lambda r: int(r["seed"]))
        seeds_str = ", ".join(str(r["seed"]) for r in per)
        vals_str = " / ".join(f2(r["summary"]["pooled_1utt_eer"]) for r in per)
        rel = ex[mid]
        out.append(
            f"| `{mid}` (`{rel['num_steps']:,}`) | {seeds_str} | {vals_str} | "
            f"{f2(s1['universal_pooled']['mean'])} ± {f2(s1['universal_pooled']['std'])} | "
            f"{f2(s1['macro_avg']['mean'])} ± {f2(s1['macro_avg']['std'])} | "
            f"{f2(s1['librispeech']['mean'])} ± {f2(s1['librispeech']['std'])} | "
            f"{f2(s3['universal_pooled']['mean'])} ± {f2(s3['universal_pooled']['std'])} | "
            f"{f2(d1(rel, 'universal_pooled')['eer_percent'])} / {f2(mac(rel, 1)['eer_percent'])} |"
        )
    out.append("")

    # Matched-data control
    md_ctrl = r2.get("matched_data_control", {})
    out.append("### Matched-data control (`r2_seed_and_control_results.json`)\n")
    out.append("| Training configuration | Steps | Speakers / utterances | LS 1-utt | CN 1-utt | VOX 1-utt | Macro 1-utt | Pooled 1-utt [95% CI] | Macro 3-utt | Pooled 3-utt |")
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    def mrow_entry(label: str, steps: int, spk: int, utt: int, mde: dict) -> str:
        p1 = mde["domains_1utt"]["universal_pooled"]
        return (
            f"| {label} | `{steps:,}` | {spk} / {utt:,} | "
            f"{f2(mde['domains_1utt']['librispeech']['eer_percent'])} | "
            f"{f2(mde['domains_1utt']['cnceleb2']['eer_percent'])} | "
            f"{f2(mde['domains_1utt']['voxceleb1']['eer_percent'])} | "
            f"{f2(mde['universal_macro_avg_1utt']['eer_percent'])} | "
            f"{f2(p1['eer_percent'])} [{f2(p1['eer_ci95_low_percent'])}, {f2(p1['eer_ci95_high_percent'])}] | "
            f"{f2(mde['universal_macro_avg_3utt']['eer_percent'])} | "
            f"{f2(mde['domains_3utt']['universal_pooled']['eer_percent'])} |"
        )

    out.append(mrow_entry("`ls_conformer_small_ge2e` (LibriSpeech-only specialist) §", 2400, 232, 5788, ex["ls_conformer_small_ge2e"]["multi_domain_eval"]))
    if "univ_subsampled_5788_2400steps" in md_ctrl:
        m24 = md_ctrl["univ_subsampled_5788_2400steps"]
        out.append(mrow_entry("Universal subsampled to LibriSpeech utterance count (matched utterances & compute)", 2400, m24["num_train_speakers"], m24["num_train_utterances"], m24["multi_domain_eval"]))
    if "univ_subsampled_5788_4600steps" in md_ctrl:
        m46 = md_ctrl["univ_subsampled_5788_4600steps"]
        out.append(mrow_entry("Universal subsampled to LibriSpeech utterance count (`S_safe` 4,600-step schedule)", 4600, m46["num_train_speakers"], m46["num_train_utterances"], m46["multi_domain_eval"]))
    out.append(mrow_entry("`univ_conformer_small_ge2e` (full Universal 3-domain mix) §", 4600, 381, 9447, ex["univ_conformer_small_ge2e"]["multi_domain_eval"]))
    out.append("")

    # Step-0 fingerprint
    ck = fps["checkpoints"]
    hist = fps["histogram"]
    out.append(
        f"### Step-0 loss fingerprint of all {len(ck)} released checkpoints "
        f"(`step0_fingerprints.json`, code `{fps.get('code_commit', '')}`; tolerance {fps['tolerance']})\n"
    )
    out.append("Histogram: " + ", ".join(f"`{k}` = {v}" for k, v in sorted(hist.items())) + ".\n")
    out.append("| Checkpoint | Loss | Released `initial_loss` | `HEAD`, fixed T = 180 | `HEAD`, T ~ U(90,180) | Match |")
    out.append("| :--- | :--- | :---: | :---: | :---: | :--- |")
    for mid, v in sorted(ck.items(), key=lambda kv: (kv[1]["match"], kv[0])):
        fx = v["head_fixed_legacy_lambda"] if v.get("legacy_lambda_used") else v["head_fixed"]
        vr = v["head_variable_legacy_lambda"] if v.get("legacy_lambda_used") else v["head_variable"]
        out.append(f"| `{mid}` | `{v['loss_type']}` | {v['released_initial_loss']:.4f} | {fx:.4f} | {vr:.4f} | `{v['match']}` |")
    out.append("")

    # TFLite 180-frame verification EER & latency table (9 models = 18 FP32/INT8 binaries)
    out.append("### TFLite 180-frame (1.8 s) verification EER & latency (`benchmark_results.json`)\n")
    out.append(
        "| Model | FP32 / INT8 size (MB) | Ratio | Primary eval set | TFLite FP32 EER (%) [95% CI] | "
        "TFLite INT8 EER (%) [95% CI] | JAX full-seq EER (%) | `cos(FP32, INT8)` mean (min) | "
        "CPU latency FP32 / INT8 (ms, 50-run mean) |"
    )
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    tfl_ex = bench.get("tflite_exports", {})
    for mid in (
        "univ_full_conformer_large_arcface",
        "univ_full_ecapa_c1024_arcface",
        "univ_full_resnet34_arcface",
        "univ_full_eres2conformer_large",
        "univ_full_eres2conformer_v2_large",
        "univ_full_eres2conformer_xl",
        "univ_full_eres2conformer_v2_diar",
        "univ_full_eres2conformer_xl_diar",
        "univ_full_eres2conformer_xl_diar_adapt",
        "univ_full_eres2conformer_base_diar",
        "univ_full_eres2conformer_xl_vox2_diar",
        "univ_conformer_small_ge2e",
        "univ_ecapa_tdnn_small_ge2e",
        "univ_lstm_small_ge2e",
        "ls_conformer_small_ge2e",
        "ls_ecapa_tdnn_small_ge2e",
        "ls_lstm_small_ge2e",
    ):
        if mid not in ex or f"{mid}_fp32" not in tfl_ex:
            continue
        te = ex[mid].get("tflite_eval", {})
        fp_b = tfl_ex[f"{mid}_fp32"]["size_bytes"]
        in_b = tfl_ex[f"{mid}_int8"]["size_bytes"]
        if "domains_1utt_fp32" in te:
            prim = te["primary_domain"]
            r32 = te["domains_1utt_fp32"][prim]
            r8 = te["domains_1utt_int8"][prim]
            fp_ci = f" [{f2(r32['eer_ci95_low'])}, {f2(r32['eer_ci95_high'])}]"
            in_ci = f" [{f2(r8['eer_ci95_low'])}, {f2(r8['eer_ci95_high'])}]"
            cos_min_s = f" (`{te['cos_fp32_int8_min']:.6f}`)"
        else:
            prim = "voxceleb1_o (37,611 trials)"
            fp_ci = (
                f" [{f2(te['eer_ci95_fp32'][0])}, {f2(te['eer_ci95_fp32'][1])}]"
                if "eer_ci95_fp32" in te
                else ""
            )
            in_ci = (
                f" [{f2(te['eer_ci95_int8'][0])}, {f2(te['eer_ci95_int8'][1])}]"
                if "eer_ci95_int8" in te
                else ""
            )
            cos_min_s = (
                f" (`{te['cos_fp32_int8_min']:.6f}`)"
                if "cos_fp32_int8_min" in te
                else ""
            )
        out.append(
            f"| [`wq2012/{mid}`](https://huggingface.co/wq2012/{mid}) | {fp_b / 1e6:.2f} / **{in_b / 1e6:.2f}** | "
            f"**`{fp_b / in_b:.2f}×`** | `{prim}` | "
            f"{f2(te['eer_percent'])}%{fp_ci} | "
            f"**{f2(te['eer_percent_int8'])}%**{in_ci} | "
            f"{f2(te['jax_full_seq_eer_percent'])}% | "
            f"**`{te['cos_fp32_int8_mean']:.6f}`**{cos_min_s} | "
            f"{f2(te['latency_ms_fp32_mean_50runs'])} / {f2(te['latency_ms_int8_mean_50runs'])} ms |"
        )
    out.append("")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", choices=["all", "flagship", "readme", "studies", "controls"], default="all")
    args = parser.parse_args()

    bench = load("benchmark_results.json")
    abl = load("ablation_results.json")
    vox = load("vox1_o_10spk_subset_results.json")
    r2 = load("r2_seed_and_control_results.json")
    fps = load("step0_fingerprints.json")
    flagship = load("full_data_flagship_results.json")
    pfas_sweep = load("pfas_hparam_sweep.json")
    ex = bench["experiments"]

    chunks: list[str] = []
    if args.section in ("all", "flagship"):
        chunks.extend(render_flagship_tables(flagship, pfas_sweep))
    if args.section in ("all", "readme"):
        chunks.extend(render_readme_tables(ex))
    if args.section in ("all", "studies"):
        chunks.extend(render_report_studies(ex))
    if args.section in ("all", "controls"):
        chunks.extend(render_section10_and_11(bench, abl, vox, r2, fps))

    sys.stdout.write("\n".join(chunks))


if __name__ == "__main__":
    main()
