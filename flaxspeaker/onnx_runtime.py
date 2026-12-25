"""Zero-JAX, zero-TensorFlow ONNX Runtime speaker inference for FlaxSpeaker.

Allows PyTorch, C++, and lightweight server/edge deployments to run exported
FlaxSpeaker `.onnx` models using only `onnxruntime`, `numpy`, `soundfile`,
and `librosa` (no JAX, Flax, or TensorFlow required).
"""

from __future__ import annotations

from collections.abc import Sequence
import os
from typing import Optional, Union

import numpy as np


def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, eps)


def _extract_log_mel_standalone(
    audio_or_path: Union[str, np.ndarray],
    *,
    sample_rate: int = 16000,
    n_mels: int = 80,
    frame_size_ms: float = 25.0,
    frame_step_ms: float = 10.0,
    n_fft: int = 512,
    fmin: float = 20.0,
    fmax: float = 7600.0,
    preemph: float = 0.97,
    log_offset: float = 1e-6,
    apply_cmvn: bool = True,
    apply_vad: bool = True,
    vad_top_db: float = 26.0,
    vad_snr_margin_db: float = 4.5,
) -> np.ndarray:
    """Pure NumPy/librosa log-Mel + VAD + CMVN frontend matching `AudioFrontend`."""
    import librosa
    import soundfile as sf

    if isinstance(audio_or_path, str):
        wav, orig_sr = sf.read(audio_or_path, dtype="float32")
        if wav.ndim == 2:
            wav = np.mean(wav, axis=1)
        if int(orig_sr) != int(sample_rate):
            wav = librosa.resample(
                wav, orig_sr=int(orig_sr), target_sr=int(sample_rate)
            )
        wav = np.asarray(wav, dtype=np.float32)
    else:
        wav = np.asarray(audio_or_path, dtype=np.float32).reshape(-1)

    if wav.size == 0:
        return np.zeros((1, n_mels), dtype=np.float32)

    peak = float(np.max(np.abs(wav)))
    if peak > 1e-8:
        wav = wav / peak

    win_len = max(1, int(round(sample_rate * frame_size_ms / 1000.0)))
    hop_len = max(1, int(round(sample_rate * frame_step_ms / 1000.0)))
    fft_n = max(int(n_fft), win_len)

    if preemph > 0.0 and wav.size > 1:
        emphasized = np.empty_like(wav)
        emphasized[0] = wav[0]
        emphasized[1:] = wav[1:] - np.float32(preemph) * wav[:-1]
    else:
        emphasized = wav

    stft = librosa.stft(
        emphasized,
        n_fft=fft_n,
        hop_length=hop_len,
        win_length=win_len,
        window="hann",
        center=True,
    )
    power = np.abs(stft) ** 2
    mel_basis = librosa.filters.mel(
        sr=sample_rate,
        n_fft=fft_n,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=False,
        norm="slaney",
    ).astype(np.float32)
    mel = np.matmul(mel_basis, power)
    feats = np.log(np.maximum(mel, 0.0) + float(log_offset)).T.astype(np.float32)

    if apply_vad and feats.shape[0] > 4:
        frame_energy = np.mean(power, axis=0)
        energy_db = 10.0 * np.log10(np.maximum(frame_energy, 1e-12))
        max_db = float(np.max(energy_db))
        noise_floor = float(np.percentile(energy_db, 15.0))
        thr = max(max_db - float(vad_top_db), noise_floor + float(vad_snr_margin_db))
        active = energy_db >= thr
        if int(np.sum(active)) >= max(8, int(0.1 * feats.shape[0])):
            feats = feats[active]

    if apply_cmvn and feats.shape[0] > 0:
        feats = feats - np.mean(feats, axis=0, keepdims=True)
    return feats.astype(np.float32)


class ONNXSpeakerRunner:
    """Zero-JAX production inference runner for exported FlaxSpeaker `.onnx` models.

    Supports both dynamic-length `(B, T, F)` ONNX graphs (full-sequence inference
    with zero cropping loss) and fixed-window `(1, seq_len, F)` ONNX graphs (with
    automatic multi-window sliding aggregation over full utterances).
    """

    def __init__(
        self,
        onnx_path: str,
        *,
        providers: Optional[Sequence[str]] = None,
        time_divisor: int = 1,
        max_eval_frames: int = 3000,
        multi_window: bool = True,
        window_hop_ratio: float = 0.5,
        sample_rate: int = 16000,
        apply_vad: bool = True,
    ):
        import onnxruntime as ort  # pytype: disable=import-error

        if not os.path.isfile(onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        self.onnx_path = onnx_path
        avail = list(ort.get_available_providers())
        chosen = list(providers) if providers is not None else avail
        self.session = ort.InferenceSession(onnx_path, providers=chosen)
        inp = self.session.get_inputs()[0]
        self.input_name = str(inp.name)
        self.output_name = str(self.session.get_outputs()[0].name)
        self.input_shape = tuple(inp.shape)
        self.is_dynamic_batch = not isinstance(self.input_shape[0], int)
        self.is_dynamic_time = not isinstance(self.input_shape[1], int)
        self.seq_len: Optional[int] = (
            None if self.is_dynamic_time else int(self.input_shape[1])
        )
        self.feat_dim = (
            int(self.input_shape[2]) if isinstance(self.input_shape[2], int) else 80
        )
        self.time_divisor = max(1, int(time_divisor))
        self.max_eval_frames = max(64, int(max_eval_frames))
        self.multi_window = bool(multi_window)
        self.window_hop_ratio = float(window_hop_ratio)
        self.sample_rate = int(sample_rate)
        self.apply_vad = bool(apply_vad)

    def _run_raw(self, batch_feats: np.ndarray) -> np.ndarray:
        arr = np.asarray(batch_feats, dtype=np.float32)
        out = self.session.run([self.output_name], {self.input_name: arr})[0]
        return np.asarray(out, dtype=np.float32)

    def _pad_to_divisor(self, arr_2d: np.ndarray) -> np.ndarray:
        t = int(arr_2d.shape[0])
        min_t = max(32, self.time_divisor * 8)
        if t < min_t:
            reps = (min_t // max(1, t)) + 1
            arr_2d = np.tile(arr_2d, (reps, 1))[:min_t]
            t = min_t
        if t > self.max_eval_frames:
            off = (t - self.max_eval_frames) // 2
            arr_2d = arr_2d[off:off + self.max_eval_frames]
            t = self.max_eval_frames
        rem = t % self.time_divisor
        if rem != 0:
            pad_n = self.time_divisor - rem
            arr_2d = np.pad(arr_2d, ((0, pad_n), (0, 0)), mode="edge")
        return arr_2d.astype(np.float32)

    def _extract_fixed_window_2d(
        self, arr_2d: np.ndarray, *, multi_window: Optional[bool] = None
    ) -> np.ndarray:
        assert self.seq_len is not None
        win = self.seq_len
        use_mw = self.multi_window if multi_window is None else bool(multi_window)
        t = int(arr_2d.shape[0])
        if t < win:
            reps = (win // max(1, t)) + 1
            tiled = np.tile(arr_2d, (reps, 1))[:win]
            return self._run_raw(tiled[None, :, :])[0]
        if not use_mw or t <= win + 8:
            off = (t - win) // 2
            crop = arr_2d[off:off + win]
            return self._run_raw(crop[None, :, :])[0]
        hop = max(1, int(round(win * self.window_hop_ratio)))
        starts = list(range(0, max(1, t - win + 1), hop))
        if starts[-1] + win < t:
            starts.append(t - win)
        windows = [arr_2d[s:s + win] for s in starts]
        if self.is_dynamic_batch:
            embs = self._run_raw(np.stack(windows, axis=0))
        else:
            embs = np.stack([self._run_raw(w[None, :, :])[0] for w in windows], axis=0)
        embs_norm = _l2_normalize(embs)
        return _l2_normalize(np.mean(embs_norm, axis=0))

    def __call__(
        self, features: np.ndarray, *, multi_window: Optional[bool] = None
    ) -> np.ndarray:
        """Compute speaker embedding(s) from `(T, F)` or batched `(B, T, F)` features."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[0] == 0:
                raise ValueError("ONNXSpeakerRunner: empty feature matrix (0 frames).")
            if arr.shape[1] != self.feat_dim:
                raise ValueError(
                    f"ONNXSpeakerRunner: expected {self.feat_dim} feature dims, got {arr.shape[1]}."
                )
            if self.is_dynamic_time:
                prepped = self._pad_to_divisor(arr)
                return self._run_raw(prepped[None, :, :])[0]
            return self._extract_fixed_window_2d(arr, multi_window=multi_window)
        if arr.ndim == 3:
            if self.is_dynamic_batch or arr.shape[0] == 1:
                return self._run_raw(arr)
            return np.stack(
                [self._run_raw(arr[i:i + 1])[0] for i in range(arr.shape[0])],
                axis=0,
            )
        raise ValueError(
            f"ONNXSpeakerRunner: expected 2-D or 3-D array, got ndim={arr.ndim}."
        )

    def extract_embedding(
        self,
        audio_or_path: Union[str, np.ndarray],
        *,
        apply_vad: Optional[bool] = None,
        multi_window: Optional[bool] = None,
    ) -> np.ndarray:
        """Extract speaker embedding directly from an audio path or 1D waveform."""
        use_vad = self.apply_vad if apply_vad is None else bool(apply_vad)
        feats = _extract_log_mel_standalone(
            audio_or_path,
            sample_rate=self.sample_rate,
            n_mels=self.feat_dim,
            apply_vad=use_vad,
        )
        return self(feats, multi_window=multi_window)

    def extract_embeddings_batch(
        self,
        audios_or_paths: Sequence[Union[str, np.ndarray]],
        *,
        apply_vad: Optional[bool] = None,
        multi_window: Optional[bool] = None,
    ) -> np.ndarray:
        """Extract embeddings for a sequence of audio paths or 1D waveforms."""
        items = list(audios_or_paths)
        if not items:
            return np.zeros((0, 0), dtype=np.float32)
        embs = [
            self.extract_embedding(
                item, apply_vad=apply_vad, multi_window=multi_window
            )
            for item in items
        ]
        return np.stack(embs, axis=0)

    def verify(
        self,
        enroll_input: Union[str, np.ndarray, Sequence[Union[str, np.ndarray]]],
        test_input: Union[str, np.ndarray],
        *,
        is_features: bool = False,
        apply_vad: Optional[bool] = None,
        multi_window: Optional[bool] = None,
    ) -> float:
        """Compute cosine similarity between enrollment and test audio (or features)."""
        def _to_emb(item: Union[str, np.ndarray]) -> np.ndarray:
            if is_features and isinstance(item, np.ndarray) and item.ndim >= 2:
                return self(item, multi_window=multi_window)
            return self.extract_embedding(
                item, apply_vad=apply_vad, multi_window=multi_window
            )

        if isinstance(enroll_input, (list, tuple)):
            e_embs = np.stack([_l2_normalize(_to_emb(x)) for x in enroll_input], axis=0)
            e1 = _l2_normalize(np.mean(e_embs, axis=0))
        else:
            e1 = _l2_normalize(_to_emb(enroll_input))
        e2 = _l2_normalize(_to_emb(test_input))
        return float(np.dot(e1, e2))
