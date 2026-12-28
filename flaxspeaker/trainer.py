"""Unified multi-device (CPU / multi-GPU / multi-TPU) trainer for FlaxSpeaker.

Provides `TrainerConfig` and `FlaxSpeakerTrainer` consolidating FlaxSpeaker's
full research & production training pipeline into a single pure-JAX API:
- Automatic `jax.pmap` data parallelism across all local GPUs/TPUs (with clean
  single-device JIT fallback on CPU / single-GPU).
- Supports both memory-mapped `float16` `ShardedFeatureStore` caches (multi-million
  utterance multi-corpus training) and CSV-backed `FeatureCache` datasets.
- Resumable checkpointing (`resume_state.msgpack` + `resume_meta.json`).
- Stage-2 Clean-K3 Large-Margin Fine-Tuning (`LMFT`), late-checkpoint Stochastic
  Weight Averaging (`SWA` / model soup), and exact unbiased population `BatchNorm`
  recalibration (`recompute_clean_batch_stats`).
- Direct export to Hugging Face SafeTensors / Flax Msgpack (preserving `batch_stats`).
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import time
from typing import Any, Optional

import flax
from flax import jax_utils
import jax
import jax.numpy as jnp
import numpy as np

from flaxspeaker import configs
from flaxspeaker import dataset
from flaxspeaker import evaluation
from flaxspeaker import feature_extraction
from flaxspeaker import hf_compat
from flaxspeaker import neural_net
from flaxspeaker import shard_cache


@dataclasses.dataclass
class TrainerConfig:
    """High-level orchestration options for `FlaxSpeakerTrainer`."""

    output_dir: str = "outputs/flaxspeaker_run"
    use_pmap: bool = True
    resume: bool = True
    checkpoint_every: int = 1000
    log_every: int = 50
    lmft_steps: int = 0
    lmft_seq_len: int = 560
    lmft_batch_size: int = 0
    lmft_lr: float = 0.0
    lmft_margin: float = 0.46
    clean_lmft_prune: bool = True
    swa_last_k: int = 0
    recalibrate_bn_batches: int = 0
    dom_probs: Optional[tuple[float, ...]] = None
    cache_dir: Optional[str] = None
    precompute_workers: int = 8


def _replicate_if_pmap(
    state: neural_net.SpeakerTrainState, use_pmap: bool
) -> neural_net.SpeakerTrainState:
    return jax_utils.replicate(state) if use_pmap else state


def _unreplicate_if_pmap(
    state: neural_net.SpeakerTrainState, use_pmap: bool
) -> neural_net.SpeakerTrainState:
    return jax_utils.unreplicate(state) if use_pmap else state


def _shard_batch(
    arr: Optional[jax.Array], n_devices: int, use_pmap: bool
) -> Optional[jax.Array]:
    if arr is None or not use_pmap:
        return arr
    if arr.shape[0] % n_devices != 0:
        raise ValueError(
            f"Global batch size {arr.shape[0]} must be divisible by {n_devices} devices."
        )
    return arr.reshape((n_devices, arr.shape[0] // n_devices) + arr.shape[1:])


class FlaxSpeakerTrainer:
    """End-to-end single- or multi-device JAX/Flax speaker encoder trainer."""

    def __init__(
        self,
        exp_cfg: configs.ExperimentConfig,
        trainer_cfg: Optional[TrainerConfig] = None,
    ):
        self.exp_cfg = exp_cfg
        self.trainer_cfg = trainer_cfg or TrainerConfig(
            output_dir=exp_cfg.train.saved_model_dir or "outputs/flaxspeaker_run"
        )
        self.n_devices = int(jax.local_device_count())
        self.use_pmap = bool(self.trainer_cfg.use_pmap and self.n_devices > 1)
        self.frontend = feature_extraction.AudioFrontend(
            exp_cfg.frontend, exp_cfg.vad
        )

    def _save_resume(
        self,
        state: neural_net.SpeakerTrainState,
        step: int,
        stage: str,
        losses: list[float],
    ) -> None:
        os.makedirs(self.trainer_cfg.output_dir, exist_ok=True)
        ckpt_path = os.path.join(
            self.trainer_cfg.output_dir, f"resume_{stage}.msgpack"
        )
        meta_path = os.path.join(
            self.trainer_cfg.output_dir, f"resume_{stage}.json"
        )
        payload = {
            "params": state.params,
            "batch_stats": state.batch_stats,
            "opt_state": state.opt_state,
            "step": int(state.step),
        }
        tmp_ckpt = ckpt_path + ".tmp"
        with open(tmp_ckpt, "wb") as f:
            f.write(flax.serialization.to_bytes(payload))
        os.replace(tmp_ckpt, ckpt_path)
        meta = {
            "stage": stage,
            "completed_steps": int(step),
            "last_loss": round(float(losses[-1]), 6) if losses else None,
        }
        tmp_meta = meta_path + ".tmp"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp_meta, meta_path)

    def _try_load_resume(
        self, state: neural_net.SpeakerTrainState, stage: str
    ) -> tuple[neural_net.SpeakerTrainState, int]:
        if not self.trainer_cfg.resume:
            return state, 0
        ckpt_path = os.path.join(
            self.trainer_cfg.output_dir, f"resume_{stage}.msgpack"
        )
        meta_path = os.path.join(
            self.trainer_cfg.output_dir, f"resume_{stage}.json"
        )
        if not (os.path.isfile(ckpt_path) and os.path.isfile(meta_path)):
            return state, 0
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            template = {
                "params": state.params,
                "batch_stats": state.batch_stats,
                "opt_state": state.opt_state,
                "step": int(state.step),
            }
            with open(ckpt_path, "rb") as f:
                restored = flax.serialization.from_bytes(template, f.read())
            restored_state = state.replace(
                params=restored["params"],
                batch_stats=restored["batch_stats"],
                opt_state=restored["opt_state"],
                step=int(restored["step"]),
            )
            return restored_state, int(meta.get("completed_steps", 0))
        except Exception:
            return state, 0

    def _sample_csv_batch(
        self,
        spk_train: dict[str, list[str]],
        speaker_to_id: dict[str, int],
        cache: feature_extraction.FeatureCache,
        loss_type: str,
        is_cls: bool,
        batch_size: int,
        seq_len: int,
        min_seq_len: int,
        rng: np.random.Generator,
        triplet_rng: random.Random,
    ) -> tuple[jax.Array, Optional[jax.Array], jax.Array]:
        cfg = self.exp_cfg
        var_len = bool(getattr(cfg.model, "variable_length_training", True))
        within_prob = float(getattr(cfg.data, "within_domain_prob", 0.75))
        temp_alpha = float(getattr(cfg.data, "domain_temp_alpha", 0.35))
        if loss_type == "triplet":
            batch_list, mask_list = [], []
            for _ in range(batch_size):
                a_u, p_u, n_u = dataset.get_triplet(spk_train, rng=triplet_rng)
                for u in (a_u, p_u, n_u):
                    feat = cache.get(u)
                    crop_aug, mask, _ = (
                        feature_extraction.sample_variable_length_features(
                            feat,
                            max_seq_len=seq_len,
                            min_seq_len=min_seq_len,
                            variable_length=var_len,
                            specaug_config=cfg.train.specaug,
                            waveform_aug_config=cfg.train.waveform_aug,
                            rng=rng,
                        )
                    )
                    batch_list.append(crop_aug)
                    mask_list.append(mask)
            return (
                jnp.asarray(np.stack(batch_list, axis=0), dtype=jnp.float32),
                None,
                jnp.asarray(np.stack(mask_list, axis=0), dtype=jnp.float32),
            )
        if is_cls:
            return feature_extraction.get_batched_classification_input(
                spk_train,
                speaker_to_id,
                batch_size=batch_size,
                seq_len=seq_len,
                frontend=self.frontend,
                specaug_config=cfg.train.specaug,
                waveform_aug_config=cfg.train.waveform_aug,
                cache=cache,
                rng=rng,
                min_seq_len=min_seq_len,
                variable_length=var_len,
                return_mask=True,
                domain_temp_alpha=temp_alpha,
            )
        return feature_extraction.get_batched_nm_input(
            spk_train,
            num_speakers=cfg.train.loss.num_speakers_per_batch,
            num_utts_per_speaker=cfg.train.loss.num_utts_per_speaker,
            seq_len=seq_len,
            frontend=self.frontend,
            specaug_config=cfg.train.specaug,
            waveform_aug_config=cfg.train.waveform_aug,
            cache=cache,
            rng=rng,
            min_seq_len=min_seq_len,
            variable_length=var_len,
            return_mask=True,
            within_domain_prob=within_prob,
            domain_temp_alpha=temp_alpha,
        )

    def fit(self) -> tuple[hf_compat.FlaxSpeakerModel, dict[str, Any]]:
        """Runs Stage-1 training, optional Clean-K3 LMFT + SWA + BN recalibration, and saves."""
        cfg = self.exp_cfg
        t_cfg = self.trainer_cfg
        os.makedirs(t_cfg.output_dir, exist_ok=True)
        loss_type = str(cfg.train.loss.loss_type).lower()
        is_cls = loss_type in (
            "arcface",
            "subcenter_arcface",
            "cosface",
            "sphereface",
            "softmax",
        )

        store: Optional[shard_cache.ShardedFeatureStore] = None
        spk_train: dict[str, list[str]] = {}
        speaker_to_id: dict[str, int] = {}
        cache: Optional[feature_extraction.FeatureCache] = None

        if cfg.data.sharded_cache_dir and os.path.isdir(cfg.data.sharded_cache_dir):
            store = shard_cache.ShardedFeatureStore(cfg.data.sharded_cache_dir)
            num_classes = int(store.num_speakers) if is_cls else 0
        else:
            train_csv = dataset.resolve_data_path(cfg.data.train_csv)
            if not train_csv or not os.path.exists(train_csv):
                raise FileNotFoundError(
                    f"Neither sharded_cache_dir nor train_csv found ('{cfg.data.train_csv}')."
                )
            spk_train = dataset.get_csv_spk_to_utts(train_csv)
            speaker_to_id = {s: i for i, s in enumerate(sorted(spk_train.keys()))}
            num_classes = len(speaker_to_id) if is_cls else 0
            cache = feature_extraction.FeatureCache(
                self.frontend, cache_dir=t_cfg.cache_dir
            )
            cache.precompute_dataset(spk_train, num_workers=t_cfg.precompute_workers)

        encoder, state = neural_net.get_speaker_encoder(cfg, num_classes=num_classes)
        state, start_step = self._try_load_resume(state, stage="stage1")

        step_fn = (
            neural_net.make_pmap_train_step(cfg)
            if self.use_pmap
            else neural_net.make_modern_train_step(cfg)
        )
        run_state = _replicate_if_pmap(state, self.use_pmap)
        rng = np.random.default_rng(int(cfg.train.seed) + start_step)
        triplet_rng = random.Random(int(cfg.train.seed) + start_step)

        t0 = time.time()
        losses: list[float] = []
        swa_pool: list[dict[str, Any]] = []
        total_steps = int(cfg.train.num_steps)
        g_bs = int(cfg.train.batch_size)
        if self.use_pmap and g_bs % self.n_devices != 0:
            g_bs = max(self.n_devices, (g_bs // self.n_devices) * self.n_devices)

        for step in range(start_step, total_steps):
            if store is not None:
                if is_cls:
                    bx, by, bm = store.sample_classification_batch(
                        batch_size=g_bs,
                        max_seq_len=int(cfg.model.seq_len),
                        min_seq_len=int(cfg.model.min_seq_len),
                        specaug_config=cfg.train.specaug,
                        rng=rng,
                    )
                else:
                    bx, by, bm = store.sample_nm_batch(
                        num_speakers=int(cfg.train.loss.num_speakers_per_batch),
                        num_utts_per_speaker=int(cfg.train.loss.num_utts_per_speaker),
                        max_seq_len=int(cfg.model.seq_len),
                        min_seq_len=int(cfg.model.min_seq_len),
                        specaug_config=cfg.train.specaug,
                        rng=rng,
                    )
                batch_in = jnp.asarray(bx, dtype=jnp.float32)
                batch_lbl = jnp.asarray(by, dtype=jnp.int32)
                batch_mask = jnp.asarray(bm, dtype=jnp.float32)
            else:
                assert cache is not None
                batch_in, batch_lbl, batch_mask = self._sample_csv_batch(
                    spk_train,
                    speaker_to_id,
                    cache,
                    loss_type,
                    is_cls,
                    g_bs,
                    int(cfg.model.seq_len),
                    int(cfg.model.min_seq_len),
                    rng,
                    triplet_rng,
                )

            sx = _shard_batch(batch_in, self.n_devices, self.use_pmap)
            sy = _shard_batch(batch_lbl, self.n_devices, self.use_pmap)
            sm = _shard_batch(batch_mask, self.n_devices, self.use_pmap)
            run_state, loss_val = step_fn(run_state, sx, sy, sm)
            loss_f = float(np.mean(np.asarray(loss_val)))
            losses.append(loss_f)

            if (
                step == start_step
                or (step + 1) % max(1, t_cfg.log_every) == 0
                or step + 1 == total_steps
            ):
                print(
                    f"[Stage-1 step {step + 1}/{total_steps}] loss={loss_f:.4f} "
                    f"(devices={self.n_devices}, pmap={self.use_pmap})",
                    flush=True,
                )
            if (
                t_cfg.checkpoint_every > 0
                and (step + 1) % t_cfg.checkpoint_every == 0
                and step + 1 < total_steps
            ):
                single_s = _unreplicate_if_pmap(run_state, self.use_pmap)
                self._save_resume(single_s, step + 1, "stage1", losses)
            if t_cfg.swa_last_k > 0 and t_cfg.lmft_steps <= 0:
                if step >= total_steps - t_cfg.swa_last_k:
                    single_s = _unreplicate_if_pmap(run_state, self.use_pmap)
                    swa_pool.append(single_s.params)

        state = _unreplicate_if_pmap(run_state, self.use_pmap)
        self._save_resume(state, total_steps, "stage1", losses)

        # Optional Stage-2 Clean-K3 LMFT on ShardedFeatureStore
        lmft_losses: list[float] = []
        if t_cfg.lmft_steps > 0 and store is not None and is_cls:
            lmft_bs = t_cfg.lmft_batch_size or max(self.n_devices, g_bs // 2)
            lmft_lr = (
                t_cfg.lmft_lr
                if t_cfg.lmft_lr > 0.0
                else max(float(cfg.train.min_learning_rate), float(cfg.train.learning_rate) * 0.05)
            )
            state, lmft_losses = neural_net.run_lmft_stage(
                state=state,
                base_cfg=cfg,
                shard_store=store,
                lmft_steps=t_cfg.lmft_steps,
                lmft_seq_len=t_cfg.lmft_seq_len,
                lmft_batch_size=lmft_bs,
                lmft_lr=lmft_lr,
                lmft_margin=t_cfg.lmft_margin,
            )
            if t_cfg.swa_last_k > 0:
                swa_pool.append(state.params)

        if len(swa_pool) >= 2:
            souped_p = neural_net.soup_checkpoints(swa_pool)
            state = state.replace(params=souped_p)

        if t_cfg.recalibrate_bn_batches > 0 and state.batch_stats:
            bn_batches: list[tuple[np.ndarray, np.ndarray]] = []
            for _ in range(t_cfg.recalibrate_bn_batches):
                if store is not None:
                    bx, _, bm = store.sample_classification_batch(
                        batch_size=min(32, g_bs),
                        max_seq_len=int(cfg.model.seq_len),
                        min_seq_len=int(cfg.model.min_seq_len),
                        specaug_config=None,
                        rng=rng,
                    )
                    bn_batches.append((np.asarray(bx), np.asarray(bm)))
                elif cache is not None:
                    bx, _, bm = feature_extraction.get_batched_classification_input(
                        spk_train,
                        speaker_to_id,
                        batch_size=min(32, g_bs),
                        seq_len=int(cfg.model.seq_len),
                        frontend=self.frontend,
                        specaug_config=None,
                        waveform_aug_config=None,
                        cache=cache,
                        rng=rng,
                        min_seq_len=int(cfg.model.min_seq_len),
                        variable_length=True,
                        return_mask=True,
                    )
                    bn_batches.append((np.asarray(bx), np.asarray(bm)))
            new_bs = neural_net.recompute_clean_batch_stats(
                encoder.apply, state.params, state.batch_stats, bn_batches
            )
            state = state.replace(batch_stats=new_bs)

        train_time_sec = round(time.time() - t0, 2)
        metrics: dict[str, Any] = {
            "backbone": str(cfg.model.backbone),
            "size_variant": str(cfg.model.size_variant),
            "loss_type": loss_type,
            "scoring_type": str(cfg.train.loss.scoring_type),
            "num_steps": total_steps + int(t_cfg.lmft_steps),
            "lmft_steps": int(t_cfg.lmft_steps),
            "num_devices": self.n_devices,
            "use_pmap": self.use_pmap,
            "train_time_sec": train_time_sec,
            "initial_loss": round(losses[0], 4) if losses else None,
            "final_loss": round(float(np.mean(losses[-20:])), 4) if losses else None,
        }
        if lmft_losses:
            metrics["lmft_final_loss"] = round(float(np.mean(lmft_losses[-20:])), 4)

        trials_path = (
            dataset.resolve_data_path(cfg.data.trials_file)
            if cfg.data.trials_file
            else ""
        )
        if trials_path and os.path.exists(trials_path):
            trials = dataset.load_trials_file(trials_path)
            metrics["in_domain_eval"] = evaluation.evaluate_verification_trials(
                state, trials, cfg, feature_cache=cache
            )

        hf_cfg = hf_compat.FlaxSpeakerConfig.from_experiment_config(cfg)
        hf_model = hf_compat.FlaxSpeakerModel(
            config=hf_cfg,
            params=state.params,
            batch_stats=getattr(state, "batch_stats", None),
        )
        hf_model.save_pretrained(t_cfg.output_dir, metrics=metrics)
        return hf_model, metrics


Trainer = FlaxSpeakerTrainer
