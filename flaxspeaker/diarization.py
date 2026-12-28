"""End-to-end speaker diarization pipeline, RTTM export, and DER evaluation.

Provides:
- `DiarizationConfig` and `DiarizationSegment`: typed configuration and output
  segments with standard NIST RTTM formatting (`to_rttm_line`, `write_rttm`).
- `detect_speech_regions`: adaptive energy + noise-floor VAD with morphological
  gap closing and short-burst filtering (or pass external/oracle VAD regions).
- `cluster_speaker_embeddings`: spectral clustering via `spectralcluster`
  (with a pure NumPy/SciPy normalized-Laplacian + eigengap fallback when
  `spectralcluster` is not installed) or agglomerative cosine clustering.
- `diarize_audio`: one-line end-to-end diarization compatible with
  `FlaxSpeakerModel` (batched JAX), `ONNXSpeakerRunner` (zero-JAX ONNX), or
  any callable returning `(N, D)` embeddings.
- `compute_diarization_error_rate`: exact Hungarian-matched frame-level DER
  (`missed_speech`, `false_alarm`, `speaker_confusion`, `der`) with collar and
  overlap-ignore options.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import os
from typing import Any, Optional, Union

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


@dataclasses.dataclass(frozen=True)
class DiarizationSegment:
    """Single diarized speaker segment."""

    start_sec: float
    end_sec: float
    speaker: str
    session_id: str = "recording"

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_rttm_line(self) -> str:
        return (
            f"SPEAKER {self.session_id} 1 {self.start_sec:.3f} "
            f"{self.duration_sec:.3f} <NA> <NA> {self.speaker} <NA> <NA>"
        )


@dataclasses.dataclass
class DiarizationConfig:
    """Configuration for sliding-window embedding extraction and clustering."""

    sample_rate: int = 16000
    window_sec: float = 1.50
    step_sec: float = 0.75
    min_segment_sec: float = 0.40
    vad_frame_ms: float = 25.0
    vad_hop_ms: float = 10.0
    vad_top_db: float = 26.0
    vad_snr_margin_db: float = 5.0
    vad_min_speech_sec: float = 0.25
    vad_min_silence_sec: float = 0.25
    min_speakers: int = 1
    max_speakers: int = 10
    num_speakers: Optional[int] = None
    clustering_method: str = "spectral"
    p_percentile: float = 0.90
    gaussian_blur_sigma: float = 1.0
    cosine_threshold: float = 0.45
    merge_gap_sec: float = 0.30
    batch_size: int = 32
    speaker_prefix: str = "SPEAKER_"


def format_rttm(segments: Sequence[DiarizationSegment]) -> str:
    """Formats diarization segments into NIST RTTM text."""
    return "\n".join(seg.to_rttm_line() for seg in segments) + (
        "\n" if segments else ""
    )


def write_rttm(
    segments: Sequence[DiarizationSegment], output_path: str
) -> str:
    """Writes diarization segments to an RTTM file on disk."""
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    text = format_rttm(segments)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    return output_path


def detect_speech_regions(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    config: Optional[DiarizationConfig] = None,
) -> list[tuple[float, float]]:
    """Adaptive frame-energy VAD returning merged `(start_sec, end_sec)` regions."""
    cfg = config or DiarizationConfig(sample_rate=sample_rate)
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return []
    win = max(1, int(round(sample_rate * cfg.vad_frame_ms / 1000.0)))
    hop = max(1, int(round(sample_rate * cfg.vad_hop_ms / 1000.0)))
    if wav.size <= win:
        rms = float(np.sqrt(np.mean(wav * wav)))
        return [(0.0, wav.size / float(sample_rate))] if rms > 1e-4 else []

    n_frames = 1 + (wav.size - win) // hop
    strides = (wav.strides[0] * hop, wav.strides[0])
    framed = np.lib.stride_tricks.as_strided(
        wav, shape=(n_frames, win), strides=strides
    )
    energy = np.mean(framed.astype(np.float64) ** 2, axis=1)
    energy_db = 10.0 * np.log10(np.maximum(energy, 1e-12))
    peak_db = float(np.percentile(energy_db, 95.0))
    if peak_db < -70.0:
        return []
    noise_floor = float(np.percentile(energy_db, 15.0))
    thr = max(
        peak_db - float(cfg.vad_top_db),
        noise_floor + float(cfg.vad_snr_margin_db),
    )
    active = energy_db >= thr

    # Smooth short pauses via 1D binary closing, then drop tiny bursts
    hop_sec = hop / float(sample_rate)
    close_frames = max(1, int(round(cfg.vad_min_silence_sec / hop_sec)))
    if close_frames > 1:
        active = ndimage.binary_closing(
            active, structure=np.ones(close_frames, dtype=bool)
        )

    regions: list[tuple[float, float]] = []
    in_seg = False
    seg_start = 0
    for idx, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            seg_start = idx
        elif not flag and in_seg:
            in_seg = False
            s_t = seg_start * hop_sec
            e_t = min(wav.size / float(sample_rate), idx * hop_sec + win / float(sample_rate))
            if e_t - s_t >= cfg.vad_min_speech_sec:
                regions.append((round(s_t, 4), round(e_t, 4)))
    if in_seg:
        s_t = seg_start * hop_sec
        e_t = wav.size / float(sample_rate)
        if e_t - s_t >= cfg.vad_min_speech_sec:
            regions.append((round(s_t, 4), round(e_t, 4)))
    return regions


def slice_diarization_windows(
    waveform: np.ndarray,
    sample_rate: int,
    speech_regions: Sequence[tuple[float, float]],
    config: Optional[DiarizationConfig] = None,
) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    """Slices sliding waveform windows across active speech regions."""
    cfg = config or DiarizationConfig(sample_rate=sample_rate)
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    total_sec = wav.size / float(sample_rate)
    win_wavs: list[np.ndarray] = []
    win_spans: list[tuple[float, float]] = []

    for s_raw, e_raw in speech_regions:
        s = max(0.0, float(s_raw))
        e = min(total_sec, float(e_raw))
        dur = e - s
        if dur < cfg.min_segment_sec:
            continue
        if dur <= cfg.window_sec + 1e-6:
            si = int(round(s * sample_rate))
            ei = min(wav.size, int(round(e * sample_rate)))
            if ei > si:
                win_wavs.append(wav[si:ei])
                win_spans.append((s, e))
            continue
        cur = s
        while cur + cfg.min_segment_sec <= e + 1e-6:
            we = min(e, cur + cfg.window_sec)
            if e - we < cfg.min_segment_sec and we < e:
                we = e
            si = int(round(cur * sample_rate))
            ei = min(wav.size, int(round(we * sample_rate)))
            if ei > si:
                win_wavs.append(wav[si:ei])
                win_spans.append((cur, we))
            if we >= e - 1e-6:
                break
            cur += cfg.step_sec
    return win_wavs, win_spans


def _kmeans_pp_np(
    x: np.ndarray, k: int, max_iter: int = 50, seed: int = 42
) -> np.ndarray:
    """Deterministic k-means++ clustering in pure NumPy."""
    n = x.shape[0]
    if k <= 1 or n <= 1:
        return np.zeros((n,), dtype=np.int32)
    k = min(k, n)
    rng = np.random.default_rng(seed)
    centers = np.empty((k, x.shape[1]), dtype=np.float64)
    centers[0] = x[int(rng.integers(0, n))]
    for c_idx in range(1, k):
        dists = np.min(
            np.sum((x[:, None, :] - centers[None, :c_idx, :]) ** 2, axis=-1),
            axis=1,
        )
        total = float(np.sum(dists))
        if total <= 1e-12:
            centers[c_idx] = x[c_idx % n]
        else:
            probs = dists / total
            centers[c_idx] = x[int(rng.choice(n, p=probs))]
    labels = np.zeros((n,), dtype=np.int32)
    for _ in range(max_iter):
        dists = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_idx in range(k):
            mask = labels == c_idx
            if np.any(mask):
                centers[c_idx] = np.mean(x[mask], axis=0)
    return labels


def _spectral_cluster_fallback(
    embs_norm: np.ndarray, cfg: DiarizationConfig
) -> np.ndarray:
    """Pure NumPy/SciPy normalized-Laplacian + eigengap spectral clustering."""
    n = embs_norm.shape[0]
    if n <= 1:
        return np.zeros((n,), dtype=np.int32)
    aff = np.clip(embs_norm @ embs_norm.T, 0.0, 1.0).astype(np.float64)
    np.fill_diagonal(aff, 0.0)
    if cfg.gaussian_blur_sigma > 0.0 and n >= 4:
        aff = ndimage.gaussian_filter(aff, sigma=cfg.gaussian_blur_sigma)
    if 0.0 < cfg.p_percentile < 1.0 and n >= 4:
        thresh = np.quantile(aff, cfg.p_percentile, axis=1, keepdims=True)
        aff = np.where(aff >= thresh, aff, aff * 0.01)
    aff = 0.5 * (aff + aff.T)
    deg = np.sum(aff, axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
    lap = np.eye(n) - (inv_sqrt_d[:, None] * aff * inv_sqrt_d[None, :])
    eigvals, eigvecs = np.linalg.eigh(lap)

    if cfg.num_speakers is not None:
        k = max(1, min(int(cfg.num_speakers), n))
    else:
        lo = max(1, int(cfg.min_speakers))
        hi = min(int(cfg.max_speakers), n)
        if hi <= lo:
            k = lo
        else:
            gaps = np.diff(eigvals[:hi + 1])
            # Index `j` in gaps corresponds to k = j + 1 speakers
            sub_gaps = gaps[lo - 1:hi]
            k = lo + int(np.argmax(sub_gaps))
    if k <= 1:
        return np.zeros((n,), dtype=np.int32)
    spec_feats = eigvecs[:, :k]
    spec_feats = spec_feats / np.maximum(
        np.linalg.norm(spec_feats, axis=1, keepdims=True), 1e-8
    )
    return _kmeans_pp_np(spec_feats, k)


def cluster_speaker_embeddings(
    embeddings: np.ndarray,
    config: Optional[DiarizationConfig] = None,
) -> np.ndarray:
    """Clusters window speaker embeddings into speaker IDs `0..K-1`."""
    cfg = config or DiarizationConfig()
    embs = np.asarray(embeddings, dtype=np.float32)
    if embs.ndim != 2 or embs.shape[0] == 0:
        return np.zeros((0,), dtype=np.int32)
    n = embs.shape[0]
    if n == 1:
        return np.zeros((1,), dtype=np.int32)
    if cfg.num_speakers is not None and int(cfg.num_speakers) <= 1:
        return np.zeros((n,), dtype=np.int32)

    embs_norm = embs / np.maximum(
        np.linalg.norm(embs, axis=1, keepdims=True), 1e-8
    )
    method = str(cfg.clustering_method).lower().strip()

    if method == "agglomerative":
        from sklearn.cluster import AgglomerativeClustering

        if cfg.num_speakers is not None:
            k = max(1, min(int(cfg.num_speakers), n))
            cl = AgglomerativeClustering(
                n_clusters=k, metric="cosine", linkage="average"
            )
        else:
            cl = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=max(0.05, 1.0 - float(cfg.cosine_threshold)),
                metric="cosine",
                linkage="average",
            )
        return np.asarray(cl.fit_predict(embs_norm), dtype=np.int32)

    # Default: Spectral clustering (`spectralcluster` library if installed, else fallback)
    try:
        from spectralcluster import SpectralClusterer  # pytype: disable=import-error
        from spectralcluster import configs as sc_configs  # pytype: disable=import-error
        from spectralcluster import fallback_clusterer as sc_fallback  # pytype: disable=import-error
        from spectralcluster import utils as sc_utils  # pytype: disable=import-error
    except ImportError:
        return _spectral_cluster_fallback(embs_norm, cfg)

    min_k = (
        int(cfg.num_speakers)
        if cfg.num_speakers is not None
        else int(cfg.min_speakers)
    )
    max_k = (
        int(cfg.num_speakers)
        if cfg.num_speakers is not None
        else min(int(cfg.max_speakers), n)
    )
    min_k = max(1, min(min_k, n))
    max_k = max(min_k, min(max_k, n))
    use_autotune = n >= 8
    eff_n = min(n, 1200)
    # Cap p_percentile_max so every node keeps >= ~8-24 affinity neighbors
    # across both short clips (n ~ 20) and long multi-party meetings (n >= 1200).
    p_max = round(min(0.98, max(0.85, 1.0 - 8.0 / float(max(eff_n, 1)))), 2)
    step = 0.02 if p_max > 0.95 else 0.05
    autotune_obj = (
        sc_configs.AutoTune(
            p_percentile_min=0.40,
            p_percentile_max=p_max,
            init_search_step=step,
            search_level=1,
        )
        if use_autotune
        else None
    )
    ref_opts = (
        sc_configs.turntodiarize_refinement_options
        if use_autotune
        else sc_configs.RefinementOptions(
            gaussian_blur_sigma=float(cfg.gaussian_blur_sigma),
            p_percentile=float(cfg.p_percentile),
        )
    )
    eg_type = (
        sc_utils.EigenGapType.NormalizedDiff
        if (cfg.num_speakers is None and n >= 100)
        else sc_utils.EigenGapType.Ratio
    )
    clusterer = SpectralClusterer(
        min_clusters=min_k,
        max_clusters=max_k,
        autotune=autotune_obj,
        laplacian_type=sc_configs.LaplacianType.GraphCut,
        eigengap_type=eg_type,
        row_wise_renorm=use_autotune,
        custom_dist="cosine",
        max_spectral_size=1200,
        refinement_options=ref_opts,
        fallback_options=sc_fallback.FallbackOptions(
            spectral_min_embeddings=max(2, min_k + 1),
        ),
    )
    labels = clusterer.predict(embs_norm)
    return np.asarray(labels, dtype=np.int32)


def _merge_labeled_windows(
    spans: Sequence[tuple[float, float]],
    labels: Sequence[int],
    session_id: str,
    cfg: DiarizationConfig,
) -> list[DiarizationSegment]:
    """Converts overlapping labeled windows into non-overlapping merged speaker turns."""
    if not spans:
        return []
    # Build ordered non-overlapping intervals by midpoint splitting between adjacent windows
    ordered = sorted(zip(spans, labels), key=lambda x: (x[0][0], x[0][1]))
    trimmed: list[tuple[float, float, int]] = []
    for i, ((s, e), lbl) in enumerate(ordered):
        cur_s, cur_e = float(s), float(e)
        if trimmed:
            prev_s, prev_e, prev_lbl = trimmed[-1]
            if cur_s < prev_e:
                if prev_lbl == int(lbl):
                    trimmed[-1] = (prev_s, max(prev_e, cur_e), prev_lbl)
                    continue
                mid = 0.5 * (cur_s + prev_e)
                trimmed[-1] = (prev_s, mid, prev_lbl)
                cur_s = mid
        if cur_e > cur_s + 1e-4:
            trimmed.append((cur_s, cur_e, int(lbl)))

    # Merge contiguous or closely separated turns of the same speaker
    merged: list[tuple[float, float, int]] = []
    for s, e, lbl in trimmed:
        if (
            merged
            and merged[-1][2] == lbl
            and s - merged[-1][1] <= cfg.merge_gap_sec + 1e-6
        ):
            merged[-1] = (merged[-1][0], max(merged[-1][1], e), lbl)
        else:
            merged.append((s, e, lbl))

    # Canonicalize speaker labels in order of first appearance (SPEAKER_00, SPEAKER_01, ...)
    remap: dict[int, str] = {}
    out: list[DiarizationSegment] = []
    for s, e, lbl in merged:
        if lbl not in remap:
            remap[lbl] = f"{cfg.speaker_prefix}{len(remap):02d}"
        out.append(
            DiarizationSegment(
                start_sec=round(s, 3),
                end_sec=round(e, 3),
                speaker=remap[lbl],
                session_id=session_id,
            )
        )
    return out


def diarize_audio(
    audio_or_path: Union[str, np.ndarray],
    model_or_runner: Any,
    config: Optional[DiarizationConfig] = None,
    *,
    speech_regions: Optional[Sequence[tuple[float, float]]] = None,
    session_id: Optional[str] = None,
    output_rttm: Optional[str] = None,
) -> list[DiarizationSegment]:
    """Runs end-to-end speaker diarization on an audio file or 1D waveform.

    Accepts `FlaxSpeakerModel`, `ONNXSpeakerRunner`, `TFLiteSpeakerRunner`, or
    any callable mapping a list of 1D waveforms to `(N, D)` embeddings.
    """
    cfg = config or DiarizationConfig()
    if isinstance(audio_or_path, str):
        from flaxspeaker import feature_extraction

        wav = feature_extraction.load_waveform(
            audio_or_path, target_sr=cfg.sample_rate
        )
        sess = session_id or os.path.splitext(os.path.basename(audio_or_path))[0]
    else:
        wav = np.asarray(audio_or_path, dtype=np.float32).reshape(-1)
        sess = session_id or "recording"

    regions = (
        list(speech_regions)
        if speech_regions is not None
        else detect_speech_regions(wav, sample_rate=cfg.sample_rate, config=cfg)
    )
    if not regions:
        if output_rttm:
            write_rttm([], output_rttm)
        return []

    win_wavs, win_spans = slice_diarization_windows(
        wav, cfg.sample_rate, regions, config=cfg
    )
    if not win_wavs:
        if output_rttm:
            write_rttm([], output_rttm)
        return []

    if hasattr(model_or_runner, "extract_embeddings_batch"):
        # Disable inner per-window VAD because speech regions are already speech-gated
        try:
            embs = model_or_runner.extract_embeddings_batch(
                win_wavs, batch_size=cfg.batch_size, apply_vad=False
            )
        except TypeError:
            embs = model_or_runner.extract_embeddings_batch(
                win_wavs, apply_vad=False
            )
    elif hasattr(model_or_runner, "extract_embedding"):
        embs = np.stack(
            [model_or_runner.extract_embedding(w, apply_vad=False) for w in win_wavs],
            axis=0,
        )
    else:
        embs = np.asarray(model_or_runner(win_wavs), dtype=np.float32)

    # For Hybrid-PFAS models, cluster using the 256-D cosine slice for clean geometry
    if hasattr(model_or_runner, "exp_config"):
        cos_dim = int(model_or_runner.exp_config.model.embedding_dim)
        if embs.shape[1] > cos_dim:
            embs = embs[:, :cos_dim]

    labels = cluster_speaker_embeddings(embs, config=cfg)
    segments = _merge_labeled_windows(win_spans, labels, sess, cfg)
    if output_rttm:
        write_rttm(segments, output_rttm)
    return segments


def compute_diarization_error_rate(
    ref_segments: Sequence[Union[DiarizationSegment, tuple[float, float, str]]],
    hyp_segments: Sequence[Union[DiarizationSegment, tuple[float, float, str]]],
    *,
    collar_sec: float = 0.25,
    ignore_overlap: bool = False,
    frame_step_sec: float = 0.01,
) -> dict[str, float]:
    """Computes exact frame-level NIST Diarization Error Rate (DER).

    Uses optimal 1-to-1 speaker mapping via Hungarian assignment
    (`scipy.optimize.linear_sum_assignment`). Supports standard `collar_sec`
    forgiveness around reference segment boundaries and `ignore_overlap`.
    """
    def _unpack(segs: Sequence[Any]) -> list[tuple[float, float, str]]:
        out: list[tuple[float, float, str]] = []
        for s in segs:
            if isinstance(s, DiarizationSegment):
                out.append((float(s.start_sec), float(s.end_sec), str(s.speaker)))
            else:
                out.append((float(s[0]), float(s[1]), str(s[2])))
        return out

    refs = _unpack(ref_segments)
    hyps = _unpack(hyp_segments)
    max_t = max(
        [0.0] + [e for _, e, _ in refs] + [e for _, e, _ in hyps]
    )
    if max_t <= 0.0 or not refs:
        return {
            "der": 0.0,
            "der_percent": 0.0,
            "missed_speech": 0.0,
            "false_alarm": 0.0,
            "speaker_confusion": 0.0,
            "ref_speech_sec": 0.0,
        }

    n_frames = int(np.ceil(max_t / frame_step_sec)) + 1
    ref_spks = sorted({spk for _, _, spk in refs})
    hyp_spks = sorted({spk for _, _, spk in hyps})
    r_idx = {s: i for i, s in enumerate(ref_spks)}
    h_idx = {s: i for i, s in enumerate(hyp_spks)}

    ref_mat = np.zeros((len(ref_spks), n_frames), dtype=bool)
    collar_mask = np.ones((n_frames,), dtype=bool)
    half_c = int(round(collar_sec / frame_step_sec))

    for s, e, spk in refs:
        si = max(0, int(round(s / frame_step_sec)))
        ei = min(n_frames, int(round(e / frame_step_sec)))
        if ei > si:
            ref_mat[r_idx[spk], si:ei] = True
        if half_c > 0:
            collar_mask[max(0, si - half_c):min(n_frames, si + half_c)] = False
            collar_mask[max(0, ei - half_c):min(n_frames, ei + half_c)] = False

    hyp_mat = np.zeros((len(hyp_spks), n_frames), dtype=bool)
    for s, e, spk in hyps:
        si = max(0, int(round(s / frame_step_sec)))
        ei = min(n_frames, int(round(e / frame_step_sec)))
        if ei > si:
            hyp_mat[h_idx[spk], si:ei] = True

    ref_cnt = np.sum(ref_mat, axis=0)
    hyp_cnt = np.sum(hyp_mat, axis=0)
    eval_mask = collar_mask.copy()
    if ignore_overlap:
        eval_mask &= ref_cnt <= 1

    r_eval = ref_mat[:, eval_mask]
    h_eval = hyp_mat[:, eval_mask]
    rc_eval = ref_cnt[eval_mask]
    hc_eval = hyp_cnt[eval_mask]

    total_ref_frames = float(np.sum(rc_eval))
    if total_ref_frames <= 0.0:
        return {
            "der": 0.0,
            "der_percent": 0.0,
            "missed_speech": 0.0,
            "false_alarm": 0.0,
            "speaker_confusion": 0.0,
            "ref_speech_sec": 0.0,
        }

    missed = float(np.sum(np.maximum(rc_eval - hc_eval, 0)))
    fa = float(np.sum(np.maximum(hc_eval - rc_eval, 0)))

    # Optimal speaker correspondence maximizing matched speaker-frames
    matched = 0.0
    if len(ref_spks) > 0 and len(hyp_spks) > 0:
        cooc = (r_eval.astype(np.float64) @ h_eval.astype(np.float64).T)
        row_ind, col_ind = linear_sum_assignment(-cooc)
        matched = float(np.sum(cooc[row_ind, col_ind]))

    common_active = float(np.sum(np.minimum(rc_eval, hc_eval)))
    confusion = max(0.0, common_active - matched)
    der = (missed + fa + confusion) / total_ref_frames
    return {
        "der": float(der),
        "der_percent": round(100.0 * float(der), 2),
        "missed_speech": round(100.0 * missed / total_ref_frames, 2),
        "false_alarm": round(100.0 * fa / total_ref_frames, 2),
        "speaker_confusion": round(100.0 * confusion / total_ref_frames, 2),
        "ref_speech_sec": round(total_ref_frames * frame_step_sec, 2),
    }


compute_der = compute_diarization_error_rate
