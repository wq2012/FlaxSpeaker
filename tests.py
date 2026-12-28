import functools
from multiprocessing import pool as mp_pool
import os
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from flaxspeaker import configs
from flaxspeaker import dataset
from flaxspeaker import evaluation
from flaxspeaker import export
from flaxspeaker import feature_extraction
from flaxspeaker import hf_compat
from flaxspeaker import losses
from flaxspeaker import neural_net
from flaxspeaker import pooling
from flaxspeaker import resources
from flaxspeaker import scoring
from flaxspeaker import shard_cache
from flaxspeaker import specaug
from flaxspeaker import vad
from flaxspeaker import waveform_aug


EPS = 1e-5


def _released_weights_available(model_id: str = "univ_conformer_tiny_ge2e") -> bool:
    """True if the released checkpoint can be loaded without network access.

    `model.safetensors` is git-ignored, so a fresh clone has no local weights and
    `from_pretrained` would fall back to the Hub; tests that need real released weights
    skip when neither local weights nor Hub access (`HF_HUB_OFFLINE` unset and a cached
    snapshot or connectivity) are available.
    """
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained_models", model_id)
    if hf_compat.FlaxSpeakerModel._has_local_weights(local):
        return True
    if os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes"):
        return False
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=f"wq2012/{model_id}", allow_patterns=["config.json"])
        return True
    except Exception:
        return False


class TestBase(unittest.TestCase):

    def setUp(self):
        super().setUp()
        self.config = configs.ExperimentConfig.from_yaml("myconfig.yml")
        self.config.model.seq_len = 100
        self.config.model.sliding_window_step = 50
        self.config.data.train_librispeech_dir = (
            "testdata/LibriSpeech/train-clean-100"
        )
        self.config.data.test_librispeech_dir = (
            "testdata/LibriSpeech/test-clean"
        )


class TestDataset(TestBase):

    def setUp(self):
        super().setUp()
        self.spk_to_utts = dataset.get_librispeech_spk_to_utts(
            self.config.data.test_librispeech_dir
        )

    def test_get_librispeech_spk_to_utts(self):
        self.assertEqual(len(self.spk_to_utts.keys()), 3)
        self.assertEqual(len(self.spk_to_utts["121"]), 6)

    def test_get_csv_spk_to_utts(self):
        csv_content = """
spk1,/path/to/utt1
spk1, /path/to/utt2
spk2 ,/path/to/utt3
        """
        _, csv_file = tempfile.mkstemp()
        with open(csv_file, "wt") as f:
            f.write(csv_content)
        spk_to_utts = dataset.get_csv_spk_to_utts(csv_file)
        self.assertEqual(len(spk_to_utts.keys()), 2)
        self.assertEqual(len(spk_to_utts["spk1"]), 2)
        self.assertEqual(len(spk_to_utts["spk2"]), 1)

    def test_get_triplet(self):
        anchor1, pos1, neg1 = dataset.get_triplet(self.spk_to_utts)
        anchor1_spk = os.path.basename(anchor1).split("-")[0]
        pos1_spk = os.path.basename(pos1).split("-")[0]
        neg1_spk = os.path.basename(neg1).split("-")[0]
        self.assertEqual(anchor1_spk, pos1_spk)
        self.assertNotEqual(anchor1_spk, neg1_spk)

    def test_splits_and_trials(self):
        train_spk, eval_spk = dataset.split_speakers_train_eval(
            self.spk_to_utts, train_ratio=0.5, min_utts_per_spk=2, seed=42
        )
        self.assertTrue(set(train_spk.keys()).isdisjoint(set(eval_spk.keys())))
        trials = dataset.generate_verification_trials(
            self.spk_to_utts, num_trials=20, seed=42
        )
        self.assertEqual(len(trials), 20)
        multi_trials = dataset.generate_multi_enroll_trials(
            self.spk_to_utts, num_trials=10, num_enroll_utts=2, seed=42
        )
        self.assertEqual(len(multi_trials), 10)
        self.assertEqual(len(multi_trials[0][1]), 2)


class TestSpecAug(TestBase):

    def test_specaug(self):
        features = np.random.rand(
            self.config.model.seq_len, self.config.model.n_mfcc
        )
        outputs = specaug.apply_specaug(features, self.config.train.specaug)
        self.assertEqual(
            outputs.shape,
            (self.config.model.seq_len, self.config.model.n_mfcc),
        )

    def test_specaug_jax_batch(self):
        batch = jnp.ones((4, 50, 40), dtype=jnp.float32)
        rng = jax.random.PRNGKey(0)
        masked = specaug.apply_specaug_batch_jax(batch, rng)
        self.assertEqual(masked.shape, (4, 50, 40))


class TestVadAndFrontend(TestBase):

    def test_vad_modes(self):
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        tone = 0.5 * np.sin(2 * np.pi * 440 * t)
        silence = np.zeros(sr // 2, dtype=np.float32)
        wav = np.concatenate([silence, tone, silence]).astype(np.float32)

        for mode in (
            configs.VadMode.ENERGY,
            configs.VadMode.SPECTRAL,
            configs.VadMode.HYBRID,
        ):
            v_cfg = configs.VadConfig(mode=mode)
            proc = vad.VadProcessor(v_cfg, sample_rate=sr)
            filtered = proc.filter_waveform(wav)
            self.assertGreater(len(filtered), 0)
            self.assertLessEqual(len(filtered), len(wav))

    def test_frontend_feature_types(self):
        sample_flac = os.path.join(
            self.config.data.test_librispeech_dir,
            "61/70968/61-70968-0000.flac",
        )
        for ftype in (
            configs.FeatureType.LOG_MEL,
            configs.FeatureType.WHISPER_MEL,
            configs.FeatureType.HF_COMPAT,
            configs.FeatureType.MFCC,
        ):
            f_cfg = configs.FrontendConfig(
                feature_type=ftype, n_mels=80, n_mfcc=40
            )
            fe = feature_extraction.AudioFrontend(f_cfg)
            feats = fe.extract_from_file(sample_flac)
            self.assertEqual(feats.shape[1], f_cfg.feature_dim)
            self.assertGreater(feats.shape[0], 50)


class TestFeatureExtraction(TestBase):

    def setUp(self):
        super().setUp()
        self.spk_to_utts = dataset.get_librispeech_spk_to_utts(
            self.config.data.test_librispeech_dir
        )

    def test_extract_features(self):
        features = feature_extraction.extract_features(
            os.path.join(
                self.config.data.test_librispeech_dir,
                "61/70968/61-70968-0000.flac",
            ),
            self.config.model.n_mfcc,
        )
        self.assertEqual(features.shape, (154, self.config.model.n_mfcc))

    def test_extract_sliding_windows(self):
        features = feature_extraction.extract_features(
            os.path.join(
                self.config.data.test_librispeech_dir,
                "61/70968/61-70968-0000.flac",
            ),
            self.config.model.n_mfcc,
        )
        sliding_windows = feature_extraction.extract_sliding_windows(
            features, self.config
        )
        self.assertEqual(len(sliding_windows), 2)
        self.assertEqual(
            sliding_windows[0].shape,
            (self.config.model.seq_len, self.config.model.n_mfcc),
        )

    def test_get_triplet_features(self):
        anchor, pos, neg = feature_extraction.get_triplet_features(
            self.spk_to_utts, self.config.model.n_mfcc
        )
        self.assertEqual(self.config.model.n_mfcc, anchor.shape[1])
        self.assertEqual(self.config.model.n_mfcc, pos.shape[1])
        self.assertEqual(self.config.model.n_mfcc, neg.shape[1])

    def test_get_triplet_features_trimmed(self):
        feature_fetcher = functools.partial(
            feature_extraction.get_trimmed_triplet_features,
            spk_to_utts=self.spk_to_utts,
            config=self.config,
        )
        fetched = feature_fetcher(None)
        anchor = fetched[0, :, :]
        pos = fetched[1, :, :]
        neg = fetched[2, :, :]
        self.assertEqual(
            anchor.shape,
            (self.config.model.seq_len, self.config.model.n_mfcc),
        )
        self.assertEqual(
            pos.shape, (self.config.model.seq_len, self.config.model.n_mfcc)
        )
        self.assertEqual(
            neg.shape, (self.config.model.seq_len, self.config.model.n_mfcc)
        )

    def test_get_batched_triplet_input(self):
        self.config.train.batch_size = 4
        batch_input = feature_extraction.get_batched_triplet_input(
            self.spk_to_utts, self.config
        )
        self.assertTupleEqual(
            batch_input.shape,
            (3 * 4, self.config.model.seq_len, self.config.model.n_mfcc),
        )


class TestBackbonesAndPooling(unittest.TestCase):

    def test_all_backbones_and_pooling(self):
        x = jnp.ones((2, 40, 80), dtype=jnp.float32)
        rng = jax.random.PRNGKey(0)

        for b_type in (
            configs.BackboneType.LSTM,
            configs.BackboneType.TRANSFORMER,
            configs.BackboneType.CONFORMER,
            configs.BackboneType.MAMBA,
            configs.BackboneType.ECAPA_TDNN,
            configs.BackboneType.RESNET,
        ):
            cfg = configs.ExperimentConfig()
            cfg.model.backbone = b_type
            cfg.model.apply_size_variant(configs.SizeVariant.TINY)
            cfg.model.embedding_dim = 64
            enc = neural_net.build_modern_encoder_from_config(cfg)
            params = enc.init(rng, x)["params"]
            out = enc.apply({"params": params}, x)
            self.assertEqual(out.shape, (2, 64))
            n_params = neural_net.count_parameters(params)
            self.assertLess(n_params, 100_000_000)

        for p_type in (
            configs.PoolingType.MEAN,
            configs.PoolingType.LAST,
            configs.PoolingType.STATS,
            configs.PoolingType.SAP,
            configs.PoolingType.ASP,
            configs.PoolingType.ATP,
            configs.PoolingType.CUMULATIVE_STATS,
        ):
            cfg = configs.ExperimentConfig()
            cfg.model.backbone = configs.BackboneType.CONFORMER
            cfg.model.apply_size_variant(configs.SizeVariant.TINY)
            cfg.model.pooling.pooling_type = p_type
            cfg.model.embedding_dim = 64
            enc = neural_net.build_modern_encoder_from_config(cfg)
            params = enc.init(rng, x)["params"]
            out = enc.apply({"params": params}, x)
            self.assertEqual(out.shape, (2, 64))

    def test_mask_padding_invariance_all_backbones(self):
        rng = jax.random.PRNGKey(0)
        x_short = jax.random.normal(rng, (2, 30, 80))
        m_short = jnp.ones((2, 30), dtype=jnp.float32)
        x_pad = jnp.pad(x_short, ((0, 0), (0, 30), (0, 0)))
        m_pad = jnp.pad(m_short, ((0, 0), (0, 30)))

        for b_type in (
            configs.BackboneType.CONFORMER,
            configs.BackboneType.TRANSFORMER,
            configs.BackboneType.LSTM,
            configs.BackboneType.MAMBA,
            configs.BackboneType.ECAPA_TDNN,
            configs.BackboneType.RESNET,
        ):
            cfg = configs.ExperimentConfig()
            cfg.model.backbone = b_type
            cfg.model.apply_size_variant(configs.SizeVariant.TINY)
            enc = neural_net.build_modern_encoder_from_config(cfg)
            params = enc.init(rng, x_short, mask=m_short)["params"]
            emb_short = enc.apply({"params": params}, x_short, mask=m_short)
            emb_pad = enc.apply({"params": params}, x_pad, mask=m_pad)
            cos = jnp.sum(emb_short * emb_pad, axis=-1)
            self.assertTrue(np.all(np.asarray(cos) > 0.9999))

    def test_mutually_exclusive_mtr_and_specaug_and_varlen(self):
        rng = np.random.default_rng(123)
        feats = np.ones((120, 80), dtype=np.float32)
        w_cfg = configs.WaveformAugConfig(use_waveform_aug=True, aug_prob=1.0)
        s_cfg = configs.SpecAugConfig(use_specaug=True, apply_prob=1.0)
        out, applied_mtr, applied_spec = specaug.apply_mutually_exclusive_augmentation(
            feats, waveform_aug_config=w_cfg, specaug_config=s_cfg, rng=rng
        )
        self.assertEqual(out.shape, (120, 80))
        self.assertFalse(applied_mtr and applied_spec)
        self.assertTrue(applied_mtr)
        self.assertFalse(applied_spec)


class TestAdvancedLossesAndScoring(unittest.TestCase):

    def test_ge2e_softmax_and_contrast_losses(self):
        rng = jax.random.PRNGKey(42)
        # 4 speakers, 4 utterances per speaker, dim 32
        embs = jax.random.normal(rng, (16, 32))
        w = jnp.array(10.0)
        b = jnp.array(-5.0)

        loss_loo = losses.ge2e_softmax_loss(
            embs, num_speakers=4, num_utts_per_speaker=4, w=w, b=b, split_batch=False
        )
        loss_split = losses.ge2e_softmax_loss(
            embs, num_speakers=4, num_utts_per_speaker=4, w=w, b=b, split_batch=True
        )
        loss_contrast = losses.ge2e_contrast_loss(
            embs, num_speakers=4, num_utts_per_speaker=4, w=w, b=b
        )
        self.assertGreater(float(loss_loo), 0.0)
        self.assertGreater(float(loss_split), 0.0)
        self.assertGreater(float(loss_contrast), 0.0)

    def test_extended_set_softmax_and_dr_vectors(self):
        rng = jax.random.PRNGKey(7)
        embs = jax.random.normal(rng, (16, 32))
        w = jnp.array(10.0)
        b = jnp.array(-5.0)

        dr_net = scoring.DecisionResidualNetwork(hidden_dims=(32, 16))
        dr_params = dr_net.init(rng, jnp.ones((4, 32)), jnp.ones((4, 32)))["params"]

        def score_fn(t: jax.Array, e: jax.Array) -> jax.Array:
            return dr_net.apply({"params": dr_params}, t, e)

        loss_ext = losses.extended_set_softmax_loss(
            embs,
            num_speakers=4,
            num_utts_per_speaker=4,
            w=w,
            b=b,
            score_matrix_fn=score_fn,
        )
        self.assertGreater(float(loss_ext), 0.0)

    def test_pfas_representation_and_scoring(self):
        rng = jax.random.PRNGKey(11)
        head = pooling.PfasRepresentationHead(
            num_keys=4, key_dim=16, value_dim=16, attention_dim=32
        )
        frames = jax.random.normal(rng, (12, 30, 64))
        params = head.init(rng, frames)["params"]
        packed = head.apply({"params": params}, frames)
        self.assertEqual(packed.shape, (12, 4 * (16 + 16)))

        sim_mat = scoring.pfas_score_matrix(
            packed[:6], packed[6:], num_keys=4, key_dim=16, value_dim=16
        )
        self.assertEqual(sim_mat.shape, (6, 6))

        # Multi-utterance PFAS enrollment stacking
        stacked_enroll = scoring.stack_multi_enroll_pfas(
            [packed[0], packed[1], packed[2]], num_keys=4, key_dim=16, value_dim=16
        )
        self.assertEqual(stacked_enroll.shape, (3 * 4 * (16 + 16),))

    def test_margin_classification_losses(self):
        rng = jax.random.PRNGKey(99)
        embs = jax.random.normal(rng, (8, 32))
        weights = jax.random.normal(rng, (32, 10))
        labels = jnp.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=jnp.int32)

        l_arc = losses.arcface_loss(embs, weights, labels, scale=30.0, margin=0.2)
        l_cos = losses.cosface_loss(embs, weights, labels, scale=30.0, margin=0.2)
        l_sph = losses.sphereface_loss(embs, weights, labels, scale=30.0, margin=1.35)
        l_soft = losses.softmax_loss(embs, weights, labels, scale=16.0)

        for val in (l_arc, l_cos, l_sph, l_soft):
            self.assertTrue(np.isfinite(float(val)))
            self.assertGreater(float(val), 0.0)


class TestNeuralNet(TestBase):

    def setUp(self):
        super().setUp()
        self.spk_to_utts = dataset.get_librispeech_spk_to_utts(
            self.config.data.train_librispeech_dir
        )
        self.config.model.saved_model_path = ""

    def test_cosine_similarity(self):
        a = jnp.array([0.6, 0.8, 0.0])
        b = jnp.array([0.6, 0.8, 0.0])
        self.assertAlmostEqual(
            1.0, neural_net.cosine_similarity(a, b).item(), delta=EPS
        )

        a = jnp.array([0.6, 0.8, 0.0])
        b = jnp.array([0.8, -0.6, 0.0])
        self.assertAlmostEqual(
            0.0, neural_net.cosine_similarity(a, b).item(), delta=EPS
        )

        a = jnp.array([0.6, 0.8, 0.0])
        b = jnp.array([0.8, 0.6, 0.0])
        self.assertAlmostEqual(
            0.96, neural_net.cosine_similarity(a, b).item(), delta=EPS
        )

        a = jnp.array([0.6, 0.8, 0.0])
        b = jnp.array([0.0, 0.8, -0.6])
        self.assertAlmostEqual(
            0.64, neural_net.cosine_similarity(a, b).item(), delta=EPS
        )

    def test_get_triplet_loss1(self):
        anchor = jnp.array([[0.0, 1.0]])
        pos = jnp.array([[0.0, 1.0]])
        neg = jnp.array([[0.0, 1.0]])
        loss = neural_net.get_triplet_loss(
            anchor, pos, neg, self.config.train.triplet_alpha
        )
        self.assertAlmostEqual(
            loss.item(), self.config.train.triplet_alpha, delta=EPS
        )

    def test_get_triplet_loss2(self):
        anchor = jnp.array([[0.6, 0.8]])
        pos = jnp.array([[0.6, 0.8]])
        neg = jnp.array([[-0.8, 0.6]])
        loss = neural_net.get_triplet_loss(
            anchor, pos, neg, self.config.train.triplet_alpha
        )
        self.assertAlmostEqual(loss.item(), 0, delta=EPS)

    def test_get_triplet_loss3(self):
        anchor = jnp.array([[0.6, 0.8]])
        pos = jnp.array([[-0.8, 0.6]])
        neg = jnp.array([[0.6, 0.8]])
        loss = neural_net.get_triplet_loss(
            anchor, pos, neg, self.config.train.triplet_alpha
        )
        self.assertAlmostEqual(
            loss.item(), 1 + self.config.train.triplet_alpha, delta=EPS
        )

    def test_get_triplet_loss_from_batch_output1(self):
        batch_output = jnp.array([[0.6, 0.8], [-0.8, 0.6], [0.6, 0.8]])
        loss = neural_net.get_triplet_loss_from_batch_output(
            batch_output,
            batch_size=1,
            triplet_alpha=self.config.train.triplet_alpha,
        )
        self.assertAlmostEqual(
            loss.item(), 1 + self.config.train.triplet_alpha, delta=EPS
        )

    def test_get_triplet_loss_from_batch_output2(self):
        batch_output = jnp.array(
            [
                [0.6, 0.8],
                [-0.8, 0.6],
                [0.6, 0.8],
                [0.6, 0.8],
                [-0.8, 0.6],
                [0.6, 0.8],
            ]
        )
        loss = neural_net.get_triplet_loss_from_batch_output(
            batch_output,
            batch_size=2,
            triplet_alpha=self.config.train.triplet_alpha,
        )
        self.assertAlmostEqual(
            loss.item(), 1 + self.config.train.triplet_alpha, delta=EPS
        )

    def test_train_lstm_last_network(self):
        self.config.model.backbone = configs.BackboneType.LSTM
        self.config.model.apply_size_variant(configs.SizeVariant.TINY)
        self.config.model.pooling.pooling_type = configs.PoolingType.LAST
        self.config.train.loss.loss_type = configs.LossType.TRIPLET
        self.config.train.batch_size = 2
        self.config.train.num_steps = 2
        losses_out = neural_net.train_network(self.spk_to_utts, self.config)
        self.assertEqual(len(losses_out), 2)

    def test_train_lstm_mean_network(self):
        self.config.model.backbone = configs.BackboneType.LSTM
        self.config.model.apply_size_variant(configs.SizeVariant.TINY)
        self.config.model.pooling.pooling_type = configs.PoolingType.MEAN
        self.config.train.loss.loss_type = configs.LossType.TRIPLET
        self.config.train.batch_size = 2
        self.config.train.num_steps = 2
        with mp_pool.ThreadPool(self.config.train.num_processes) as pool:
            losses_out = neural_net.train_network(
                self.spk_to_utts, self.config, pool=pool
            )
        self.assertEqual(len(losses_out), 2)

    def test_train_transformer_network(self):
        self.config.model.backbone = configs.BackboneType.TRANSFORMER
        self.config.model.apply_size_variant(configs.SizeVariant.TINY)
        self.config.model.pooling.pooling_type = configs.PoolingType.ATP
        self.config.train.loss.loss_type = configs.LossType.ARCFACE
        self.config.train.batch_size = 2
        self.config.train.num_steps = 2
        with mp_pool.ThreadPool(self.config.train.num_processes) as pool:
            losses_out = neural_net.train_network(
                self.spk_to_utts, self.config, pool=pool
            )
        self.assertEqual(len(losses_out), 2)


class TestEvaluation(TestBase):

    def setUp(self):
        super().setUp()
        self.spk_to_utts = dataset.get_librispeech_spk_to_utts(
            self.config.data.test_librispeech_dir
        )

    def test_run_lstm_inference(self):
        self.config.model.backbone = configs.BackboneType.LSTM
        self.config.model.apply_size_variant(configs.SizeVariant.TINY)
        self.config.model.pooling.pooling_type = configs.PoolingType.LAST
        self.config.model.full_sequence_inference = False
        frontend = feature_extraction.AudioFrontend(
            self.config.frontend, self.config.vad
        )
        features = frontend.extract_from_file(
            os.path.join(
                self.config.data.test_librispeech_dir,
                "61/70968/61-70968-0000.flac",
            )
        )
        _, self.state = neural_net.get_speaker_encoder(self.config)
        embedding = evaluation.run_inference(features, self.state, self.config)
        self.assertTupleEqual(
            embedding.shape, (self.config.model.output_embedding_dim,)
        )

    def test_run_lstm_full_sequence_inference(self):
        self.config.model.backbone = configs.BackboneType.LSTM
        self.config.model.apply_size_variant(configs.SizeVariant.TINY)
        self.config.model.pooling.pooling_type = configs.PoolingType.MEAN
        self.config.model.full_sequence_inference = True
        frontend = feature_extraction.AudioFrontend(
            self.config.frontend, self.config.vad
        )
        features = frontend.extract_from_file(
            os.path.join(
                self.config.data.test_librispeech_dir,
                "61/70968/61-70968-0000.flac",
            )
        )
        _, self.state = neural_net.get_speaker_encoder(self.config)
        embedding = evaluation.run_inference(features, self.state, self.config)
        self.assertTupleEqual(
            embedding.shape, (self.config.model.output_embedding_dim,)
        )

    def test_run_transformer_inference(self):
        self.config.model.backbone = configs.BackboneType.TRANSFORMER
        self.config.model.apply_size_variant(configs.SizeVariant.TINY)
        frontend = feature_extraction.AudioFrontend(
            self.config.frontend, self.config.vad
        )
        features = frontend.extract_from_file(
            os.path.join(
                self.config.data.test_librispeech_dir,
                "61/70968/61-70968-0000.flac",
            )
        )
        _, self.state = neural_net.get_speaker_encoder(self.config)
        embedding = evaluation.run_inference(features, self.state, self.config)
        self.assertTupleEqual(
            embedding.shape, (self.config.model.output_embedding_dim,)
        )

    def test_evaluate_verification_trials(self):
        self.config.model.backbone = configs.BackboneType.LSTM
        self.config.model.apply_size_variant(configs.SizeVariant.TINY)
        _, self.state = neural_net.get_speaker_encoder(self.config)
        trials = dataset.generate_verification_trials(
            self.spk_to_utts, num_trials=6, seed=42
        )
        metrics = evaluation.evaluate_verification_trials(
            self.state, trials, self.config
        )
        self.assertEqual(metrics["num_trials"], 6)
        self.assertTrue(0.0 <= metrics["eer"] <= 1.0)

    def test_compute_eer(self):
        labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        scores = [0.2, 0.3, 0.4, 0.59, 0.6, 0.588, 0.602, 0.7, 0.8, 0.9]
        eer, eer_threshold = evaluation.compute_eer(
            labels, scores, self.config.eval.threshold_step
        )
        self.assertAlmostEqual(eer, 0.2)
        self.assertAlmostEqual(eer_threshold, 0.59)


class TestExportAndHuggingFaceCompat(TestBase):

    def test_tflite_export_and_runner(self):
        exp_cfg = configs.ExperimentConfig()
        exp_cfg.model.backbone = configs.BackboneType.ECAPA_TDNN
        exp_cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        exp_cfg.model.seq_len = 50
        exp_cfg.model.embedding_dim = 64

        _, state = neural_net.get_speaker_encoder(exp_cfg)
        with tempfile.TemporaryDirectory() as tmpdir:
            tflite_path = os.path.join(tmpdir, "model.tflite")
            info = export.export_to_tflite(
                state, exp_cfg, tflite_path, quantize_int8=False
            )
            self.assertTrue(os.path.exists(info["tflite_path"]))
            runner = export.TFLiteSpeakerRunner(tflite_path)
            dummy_feat = np.ones((50, 80), dtype=np.float32)
            emb = runner(dummy_feat)
            self.assertEqual(emb.shape, (64,))

    def test_hf_save_and_load_pretrained(self):
        exp_cfg = configs.ExperimentConfig()
        exp_cfg.model.backbone = configs.BackboneType.CONFORMER
        exp_cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        exp_cfg.model.seq_len = 50
        exp_cfg.model.embedding_dim = 64

        hf_cfg = hf_compat.FlaxSpeakerConfig.from_experiment_config(exp_cfg)
        model = hf_compat.FlaxSpeakerModel(config=hf_cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "config.json")))
            self.assertTrue(
                os.path.exists(os.path.join(tmpdir, "model.safetensors"))
            )
            loaded = hf_compat.FlaxSpeakerModel.from_pretrained(tmpdir)
            x = jnp.ones((1, 50, 80), dtype=jnp.float32)
            out1 = model(x)
            out2 = loaded(x)
            self.assertTrue(np.allclose(out1, out2, atol=1e-5))

    def test_hf_pretrained_model_ids_and_hub_resolution(self):
        from unittest import mock

        self.assertEqual(len(hf_compat.CONTROLLED_ABLATION_MODEL_IDS), 44)
        self.assertEqual(len(hf_compat.FULL_DATA_FLAGSHIP_IDS), 17)
        self.assertEqual(len(hf_compat.PRETRAINED_MODEL_IDS), 61)
        self.assertEqual(
            hf_compat.HF_COLLECTION_URL,
            "https://huggingface.co/collections/wq2012/flaxspeaker",
        )
        local_pm = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "pretrained_models",
            "univ_conformer_tiny_ge2e",
        )
        if hf_compat.FlaxSpeakerModel._has_local_weights(local_pm) and _released_weights_available():
            m_local = hf_compat.load_pretrained(local_pm)
            m_hub = hf_compat.load_pretrained("wq2012/univ_conformer_tiny_ge2e")
            m_short = hf_compat.load_pretrained("univ_conformer_tiny_ge2e")
            x = jnp.ones((1, 50, 80), dtype=jnp.float32)
            out_local = m_local(x)
            out_hub = m_hub(x)
            out_short = m_short(x)
            self.assertTrue(np.allclose(out_local, out_hub, atol=1e-5))
            self.assertTrue(np.allclose(out_local, out_short, atol=1e-5))

        # Test Hub snapshot_download fallback when local directory lacks weights
        # (e.g. fresh git clone where .safetensors/.msgpack are gitignored) or force_hub=True
        exp_cfg = configs.ExperimentConfig()
        exp_cfg.model.backbone = configs.BackboneType.CONFORMER
        exp_cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        exp_cfg.model.seq_len = 50
        exp_cfg.model.embedding_dim = 64
        hf_cfg = hf_compat.FlaxSpeakerConfig.from_experiment_config(exp_cfg)
        ref_model = hf_compat.FlaxSpeakerModel(config=hf_cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            hub_cache_dir = os.path.join(tmpdir, "hub_snapshot")
            ref_model.save_pretrained(hub_cache_dir)

            weightless_dir = os.path.join(
                tmpdir, "pretrained_models", "univ_conformer_tiny_ge2e"
            )
            os.makedirs(weightless_dir, exist_ok=True)
            hf_cfg.save_pretrained(weightless_dir)
            self.assertFalse(
                hf_compat.FlaxSpeakerModel._has_local_weights(weightless_dir)
            )

            with mock.patch(
                "huggingface_hub.snapshot_download",
                return_value=hub_cache_dir,
            ) as mock_dl:
                m_fallback = hf_compat.load_pretrained(weightless_dir, force_hub=True)
                mock_dl.assert_called_once_with(
                    repo_id="wq2012/univ_conformer_tiny_ge2e",
                    cache_dir=None,
                    revision=None,
                    local_files_only=False,
                )
                x = jnp.ones((1, 50, 80), dtype=jnp.float32)
                self.assertTrue(
                    np.allclose(ref_model(x), m_fallback(x), atol=1e-5)
                )

                # Test default force_hub=False on a fresh git clone (no local weights anywhere)
                mock_dl.reset_mock()
                with mock.patch.object(
                    hf_compat.FlaxSpeakerModel,
                    "_has_local_weights",
                    return_value=False,
                ):
                    hf_compat.load_pretrained(weightless_dir)
                    mock_dl.assert_called_once_with(
                        repo_id="wq2012/univ_conformer_tiny_ge2e",
                        cache_dir=None,
                        revision=None,
                        local_files_only=False,
                    )

                # Test trailing slashes and full Hugging Face URLs
                for ref_str, expected_repo in (
                    (
                        "wq2012/univ_conformer_tiny_ge2e/",
                        "wq2012/univ_conformer_tiny_ge2e",
                    ),
                    (
                        "https://huggingface.co/wq2012/univ_conformer_tiny_ge2e/",
                        "wq2012/univ_conformer_tiny_ge2e",
                    ),
                    (
                        "other_user/custom_model/",
                        "other_user/custom_model",
                    ),
                    (
                        "https://huggingface.co/other_user/custom_model",
                        "other_user/custom_model",
                    ),
                ):
                    mock_dl.reset_mock()
                    hf_compat.load_pretrained(ref_str, force_hub=True)
                    mock_dl.assert_called_once_with(
                        repo_id=expected_repo,
                        cache_dir=None,
                        revision=None,
                        local_files_only=False,
                    )

                # Invalid local paths must raise FileNotFoundError without calling snapshot_download
                mock_dl.reset_mock()
                with self.assertRaises(FileNotFoundError):
                    hf_compat.load_pretrained("/nonexistent/flaxspeaker/model_dir_xyz")
                with self.assertRaises(FileNotFoundError):
                    hf_compat.load_pretrained("./nonexistent_local_dir")
                mock_dl.assert_not_called()

    def test_hf_config_size_variant_and_multi_enroll_verify(self):
        # Verify FlaxSpeakerConfig.to_experiment_config() propagates size_variant
        for variant, expected_dim, expected_layers in (
            ("tiny", 128, 2),
            ("small", 192, 3),
            ("base", 256, 4),
        ):
            hf_cfg = hf_compat.FlaxSpeakerConfig(
                backbone="conformer", size_variant=variant
            )
            exp_cfg = hf_cfg.to_experiment_config()
            self.assertEqual(exp_cfg.model.conformer.dim, expected_dim)
            self.assertEqual(exp_cfg.model.conformer.num_layers, expected_layers)
            self.assertEqual(exp_cfg.model.embedding_dim, expected_dim)

        # Verify multi-utterance verify() and score_embeddings() across cosine, dr_vector, and pfas
        sr = 16000
        rng_np = np.random.default_rng(42)
        wav1 = rng_np.standard_normal(sr).astype(np.float32) * 0.2
        wav2 = rng_np.standard_normal(sr).astype(np.float32) * 0.2
        wav_test = rng_np.standard_normal(sr).astype(np.float32) * 0.2

        for scoring_mode, pool_mode in (
            ("cosine", "atp"),
            ("dr_vector", "atp"),
            ("pfas", "pfas"),
        ):
            exp_cfg = configs.ExperimentConfig()
            exp_cfg.model.backbone = configs.BackboneType.CONFORMER
            exp_cfg.model.apply_size_variant(configs.SizeVariant.TINY)
            exp_cfg.model.pooling.pooling_type = pool_mode
            exp_cfg.model.scoring_type = scoring_mode
            exp_cfg.train.loss.scoring_type = scoring_mode
            exp_cfg.train.loss.loss_type = "extended_set_softmax"
            hf_cfg = hf_compat.FlaxSpeakerConfig.from_experiment_config(exp_cfg)
            model = hf_compat.FlaxSpeakerModel(config=hf_cfg)
            s_single = model.verify(wav1, wav_test)
            s_multi = model.verify([wav1, wav2], wav_test)
            self.assertTrue(np.isfinite(s_single))
            self.assertTrue(np.isfinite(s_multi))
            self.assertNotAlmostEqual(s_single, s_multi, places=4)


class TestAlgorithmicFidelityFixes(unittest.TestCase):

    def test_pfas_maxpool_and_attention_padding_invariance(self):
        rng = jax.random.PRNGKey(123)
        x_short = jax.random.normal(rng, (2, 32, 64))
        m_short = jnp.ones((2, 32), dtype=jnp.float32)
        x_pad = jnp.pad(x_short, ((0, 0), (0, 28), (0, 0)))
        m_pad = jnp.pad(m_short, ((0, 0), (0, 28)))

        seen_param_keys: dict[str, set[str]] = {}
        for attn_type in ("mlp", "dot", "maxpool"):
            for use_anchor in (True, False):
                head = pooling.PfasRepresentationHead(
                    num_keys=4,
                    key_dim=32,
                    value_dim=128,
                    attention_dim=64,
                    attention_type=attn_type,
                    use_global_anchor=use_anchor,
                )
                params = head.init(rng, x_short, mask=m_short)["params"]
                if use_anchor:
                    seen_param_keys[attn_type] = set(params.keys())
                out_short = head.apply(
                    {"params": params}, x_short, mask=m_short
                )
                out_pad = head.apply({"params": params}, x_pad, mask=m_pad)
                max_diff = float(jnp.max(jnp.abs(out_short - out_pad)))
                self.assertLess(
                    max_diff,
                    1e-5,
                    msg=f"PFAS padding invariance failed for {attn_type} (anchor={use_anchor}): {max_diff}",
                )

        self.assertIn("pfas_att_dot", seen_param_keys["dot"])
        self.assertNotIn("pfas_att_hid", seen_param_keys["dot"])
        self.assertIn("pfas_att_hid", seen_param_keys["mlp"])
        self.assertNotIn("pfas_att_dot", seen_param_keys["mlp"])

        bad_head = pooling.PfasRepresentationHead(
            num_keys=4,
            key_dim=32,
            value_dim=128,
            attention_dim=64,
            attention_type="nonexistent_mode",
            use_global_anchor=True,
        )
        with self.assertRaises(ValueError):
            bad_head.init(rng, x_short, mask=m_short)

    def test_ge2e_contrast_non_saturating_grad_and_unclamped_w(self):
        rng = jax.random.PRNGKey(99)
        embs = jax.random.normal(rng, (16, 32))
        embs = embs / (jnp.linalg.norm(embs, axis=-1, keepdims=True) + 1e-6)
        w10 = jnp.array(10.0, dtype=jnp.float32)
        w20 = jnp.array(20.0, dtype=jnp.float32)
        b = jnp.array(-5.0, dtype=jnp.float32)

        l10 = losses.ge2e_contrast_loss(embs, 4, 4, w=w10, b=b)
        l20 = losses.ge2e_contrast_loss(embs, 4, 4, w=w20, b=b)
        # Verify w > 5.0 is NOT clamped to 5.0
        self.assertNotAlmostEqual(float(l10), float(l20), places=3)

        grad_fn = jax.grad(losses.ge2e_contrast_loss, argnums=(0, 3, 4))
        g_embs, g_w, g_b = grad_fn(embs, 4, 4, w10, b)
        self.assertGreater(float(jnp.linalg.norm(g_embs)), 1e-2)
        self.assertTrue(np.isfinite(float(g_w)))
        self.assertTrue(np.isfinite(float(g_b)))

    def test_extended_set_softmax_pure_vs_blended_and_dr_vector_terms(self):
        rng = jax.random.PRNGKey(17)
        embs = jax.random.normal(rng, (16, 32))
        w = jnp.array(10.0, dtype=jnp.float32)
        b = jnp.array(-5.0, dtype=jnp.float32)

        l_blended = losses.extended_set_softmax_loss(
            embs, 4, 4, w=w, b=b, pure_extended_set=False
        )
        l_pure = losses.extended_set_softmax_loss(
            embs, 4, 4, w=w, b=b, pure_extended_set=True
        )
        self.assertGreater(float(l_blended), 0.0)
        self.assertGreater(float(l_pure), 0.0)
        self.assertNotAlmostEqual(float(l_blended), float(l_pure), places=3)

        # Test DecisionResidualNetwork with 3 cosine terms (Pelecanos et al., 2021 Eq. 7) and symmetric input
        dr_net = scoring.DecisionResidualNetwork(
            hidden_dims=(32, 16),
            num_cosine_terms=3,
            symmetric_input=True,
        )
        t_v = jax.random.normal(rng, (4, 32))
        e_v = jax.random.normal(jax.random.PRNGKey(18), (4, 32))
        params = dr_net.init(rng, t_v, e_v)["params"]
        s_te = dr_net.apply({"params": params}, t_v, e_v, method=dr_net.score_pairs)
        s_et = dr_net.apply({"params": params}, e_v, t_v, method=dr_net.score_pairs)
        self.assertTrue(np.allclose(s_te, s_et, atol=1e-5))

    def test_bidirectional_mamba_padding_invariance(self):
        rng = jax.random.PRNGKey(55)
        x_short = jax.random.normal(rng, (2, 24, 80))
        m_short = jnp.ones((2, 24), dtype=jnp.float32)
        x_pad = jnp.pad(x_short, ((0, 0), (0, 16), (0, 0)))
        m_pad = jnp.pad(m_short, ((0, 0), (0, 16)))

        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.MAMBA
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        cfg.model.mamba.bidirectional = True
        enc = neural_net.build_modern_encoder_from_config(cfg)
        params = enc.init(rng, x_short, mask=m_short)["params"]
        out_short = enc.apply({"params": params}, x_short, mask=m_short)
        out_pad = enc.apply({"params": params}, x_pad, mask=m_pad)
        cos = jnp.sum(out_short * out_pad, axis=-1)
        self.assertTrue(np.all(np.asarray(cos) > 0.9999))

    def test_frontend_agc_ecapa_norm_order_and_eval_cap(self):
        wav = np.sin(np.linspace(0.0, 40.0 * np.pi, 16000)).astype(np.float32) * 0.1
        fe_cfg = configs.FrontendConfig(apply_cmvn=False)
        fe_no_agc = feature_extraction.AudioFrontend(
            fe_cfg, configs.VadConfig(enabled=False, apply_agc=False)
        )
        fe_with_agc = feature_extraction.AudioFrontend(
            fe_cfg, configs.VadConfig(enabled=False, apply_agc=True)
        )
        f_no = fe_no_agc.extract_from_waveform(wav)
        f_yes = fe_with_agc.extract_from_waveform(wav)
        self.assertGreater(float(np.max(f_yes - f_no)), 2.0)
        self.assertGreater(float(np.mean(f_yes - f_no)), 0.2)

        rng = jax.random.PRNGKey(77)
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.ECAPA_TDNN
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        cfg.model.ecapa_tdnn.norm_after_activation = True
        cfg.model.max_eval_seq_len = 64
        _, state = neural_net.get_speaker_encoder(cfg)
        long_feats = jax.random.normal(rng, (120, 80))
        emb_long = evaluation.run_inference(long_feats, state, cfg)
        emb_crop = evaluation.run_inference(long_feats[28:92], state, cfg)
        self.assertTrue(np.allclose(np.asarray(emb_long), np.asarray(emb_crop), atol=1e-5))
        self.assertEqual(
            dataset.resolve_data_path("hf_space/examples/librispeech_spk1_utt1.flac"),
            "hf_space/examples/librispeech_spk1_utt1.flac",
        )

    def test_hf_space_gradio_app_verification(self):
        from hf_space import app as hf_app  # pytype: disable=import-error

        models = hf_app.list_available_models()
        self.assertGreaterEqual(len(models), 44)
        if not _released_weights_available("univ_conformer_small_ge2e"):
            self.skipTest("released weights unavailable offline (no local safetensors, no Hub)")
        p1 = "hf_space/examples/librispeech_spk1_utt1.flac"
        p2 = "hf_space/examples/librispeech_spk1_utt2.flac"
        # Default threshold = the model's own pooled EER operating point for the
        # enrollment count actually used (1-utt for one, 3-utt for two or three).
        ops = hf_app.get_default_threshold("univ_conformer_small_ge2e")
        self.assertIn("pooled", ops)
        self.assertIn("pooled_3utt", ops)
        self.assertGreater(ops["pooled"], 0.0)
        self.assertNotEqual(ops["pooled"], ops["pooled_3utt"])
        verdict, details, fig = hf_app.verify_pair(
            p1,
            p2,
            "univ_conformer_small_ge2e",
            None,  # -> per-model default threshold
            enroll_audio_2=p1,
            use_vad=True,
            vad_snr_margin_db=4.5,
        )
        self.assertIn("SPEAKER", verdict)
        self.assertEqual(details["num_enrollment_utterances"], 2)
        self.assertAlmostEqual(details["threshold"], round(ops["pooled_3utt"], 4), places=4)
        self.assertIn("pooled_3utt", details["threshold_source"])
        self.assertIn("model_inference_latency_ms", details)
        self.assertNotIn("as_norm_applied", details)
        self.assertIsNotNone(fig)
        # Single enrollment -> 1-utt operating point; manual slider honoured when
        # `auto_threshold=False`; both VAD knobs are reported.
        _, details_1, _ = hf_app.verify_pair(p1, p2, "univ_conformer_small_ge2e", 0.123)
        self.assertEqual(details_1["num_enrollment_utterances"], 1)
        self.assertAlmostEqual(details_1["threshold"], round(ops["pooled"], 4), places=4)
        _, details_m, _ = hf_app.verify_pair(
            p1, p2, "univ_conformer_small_ge2e", 0.123, auto_threshold=False, vad_top_db=30.0
        )
        self.assertAlmostEqual(details_m["threshold"], 0.123, places=4)
        self.assertEqual(details_m["threshold_source"], "manual slider")
        self.assertAlmostEqual(details_m["vad_top_db"], 30.0)
        self.assertAlmostEqual(details_m["vad_snr_margin_db"], 4.5)

    def test_encode_features_matches_run_inference_and_eer_threshold(self):
        """`encode_features` (masked fixed window; one compiled kernel) == `run_inference`."""
        rng = jax.random.PRNGKey(909)
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.CONFORMER
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        cfg.model.max_eval_seq_len = 96
        _, state = neural_net.get_speaker_encoder(cfg)
        # Two branches where `run_inference` and the benchmark path agree: shorter than
        # the window (zero-padded + masked) and longer than the window (centre-cropped).
        for n_frames in (70, 150):
            feats = jax.random.normal(jax.random.fold_in(rng, n_frames), (n_frames, 80))
            ref = np.asarray(evaluation.run_inference(feats, state, cfg))
            got = evaluation.encode_features(np.asarray(feats), state, cfg)
            padded, mask = evaluation.prepare_eval_input(np.asarray(feats), cfg)
            self.assertEqual(padded.shape, (96, 80))
            self.assertEqual(mask.shape, (96,))
            self.assertEqual(int(mask.sum()), min(n_frames, 96))
            self.assertTrue(
                np.allclose(ref, got, atol=1e-4),
                msg=f"n_frames={n_frames}: max diff {np.max(np.abs(ref - got))}",
            )
        # Utterances shorter than 32 frames are tiled and truncated to 32 valid frames
        # in both `prepare_eval_input` / `encode_features` and `run_inference`.
        short = np.asarray(jax.random.normal(jax.random.fold_in(rng, 10), (10, 80)))
        padded, mask = evaluation.prepare_eval_input(short, cfg)
        self.assertEqual(int(mask.sum()), 32)
        self.assertTrue(np.allclose(padded[:10], short) and np.allclose(padded[10:20], short))
        got = evaluation.encode_features(short, state, cfg)
        ref_short = np.asarray(evaluation.run_inference(short, state, cfg))
        self.assertEqual(got.shape, (cfg.model.output_embedding_dim,))
        self.assertTrue(np.all(np.isfinite(got)))
        self.assertTrue(np.allclose(ref_short, got, atol=1e-4))
        # Checkpoint EER operating point: absent -> None; present -> the archived value.
        hf_cfg = hf_compat.FlaxSpeakerConfig.from_experiment_config(cfg)
        model = hf_compat.FlaxSpeakerModel(config=hf_cfg, params=state.params)
        self.assertIsNone(model.eer_threshold())
        model.eval_results = {
            "multi_domain_eval": {"domains_1utt": {"universal_pooled": {"eer_threshold": 0.625}}}
        }
        self.assertAlmostEqual(model.eer_threshold(), 0.625)
        self.assertIsNone(model.eer_threshold("librispeech"))
        if not _released_weights_available():
            self.skipTest("released weights unavailable offline (no local safetensors, no Hub)")
        released = hf_compat.FlaxSpeakerModel.from_pretrained(
            "pretrained_models/univ_conformer_tiny_ge2e"
        )
        self.assertIsNotNone(released.eval_results)
        thr = released.eer_threshold()
        self.assertIsNotNone(thr)
        self.assertGreater(thr, 0.0)
        self.assertLess(thr, 1.0)

    def test_ge2e_contrast_loss_wan2018_eq7(self):
        rng = jax.random.PRNGKey(303)
        n_spk, n_utt, dim = 4, 3, 16
        embs = jax.random.normal(rng, (n_spk * n_utt, dim))
        embs = embs / (jnp.linalg.norm(embs, axis=-1, keepdims=True) + 1e-6)
        w = jnp.array(8.0, dtype=jnp.float32)
        b = jnp.array(-2.0, dtype=jnp.float32)

        scaled, pos_idx = losses.compute_ge2e_similarity_matrix_leave_one_out(
            embs, n_spk, n_utt, w=w, b=b, exact_leave_one_out=True
        )
        pos_logits = scaled[jnp.arange(n_spk * n_utt), pos_idx]
        neg_mask = jax.nn.one_hot(pos_idx, n_spk) > 0.5
        neg_logits = jnp.where(neg_mask, -1e9, scaled)
        max_neg_logits = jnp.max(neg_logits, axis=-1)
        expected = jnp.mean(
            1.0 - jax.nn.sigmoid(pos_logits) + jax.nn.sigmoid(max_neg_logits)
        )
        actual = losses.ge2e_contrast_loss(
            embs, n_spk, n_utt, w=w, b=b, exact_leave_one_out=True
        )
        self.assertAlmostEqual(float(expected), float(actual), places=5)

    def test_atp_all_pooling_stats_modes_and_dr_skip_concat(self):
        rng = jax.random.PRNGKey(404)
        x = jax.random.normal(rng, (2, 20, 16))
        mask = jnp.ones((2, 20), dtype=jnp.float32)
        expected_dims = {
            "mean": 16,
            "std": 16,
            "var": 16,
            "mean_std": 32,
            "mean_var": 32,
        }
        for stype, exp_d in expected_dims.items():
            pool = pooling.AttentiveTemporalPooling(
                attention_dim=8,
                num_heads=4,
                subspace_heads=True,
                pooling_stats=stype,
            )
            params = pool.init(rng, x, mask=mask)["params"]
            out = pool.apply({"params": params}, x, mask=mask)
            self.assertEqual(out.shape, (2, exp_d))

        dr_skip = scoring.DecisionResidualNetwork(
            hidden_dims=(32, 16),
            num_cosine_terms=3,
            append_cosine_to_final_hidden=True,
        )
        t_v = jax.random.normal(rng, (3, 24))
        e_v = jax.random.normal(jax.random.PRNGKey(405), (3, 24))
        dr_params = dr_skip.init(rng, t_v, e_v)["params"]
        self.assertEqual(dr_params["dr_out"]["kernel"].shape, (16 + 3, 1))
        scores = dr_skip.apply(
            {"params": dr_params}, t_v, e_v, method=dr_skip.score_pairs
        )
        self.assertEqual(scores.shape, (3,))
        self.assertTrue(np.all(np.isfinite(np.asarray(scores))))

    def test_paper_presets_and_foreign_path_resolution(self):
        c_ge2e = configs.icassp2018_ge2e_config(paper_faithful=True)
        self.assertIs(c_ge2e.loss, c_ge2e.train.loss)
        self.assertTrue(c_ge2e.train.loss.ge2e_exact_leave_one_out)
        self.assertEqual(c_ge2e.model.pooling.pooling_type, "last")
        self.assertEqual(c_ge2e.model.lstm.hidden_size, 768)
        self.assertEqual(c_ge2e.model.lstm.proj_size, 256)
        self.assertEqual(c_ge2e.model.embedding_dim, 256)
        self.assertFalse(c_ge2e.model.pooling.use_nonlinear_bottleneck)

        c_dr = configs.interspeech2021_dr_vectors_config(pure_paper_mode=True)
        self.assertIs(c_dr.loss, c_dr.train.loss)
        # Paper (arXiv:2104.01989): no 3-term cosine expansion, d=200 base dims,
        # 3 x 256 leaky-ReLU(0.2), weighted sum, trainable affine, pure Eq. 2.
        self.assertEqual(c_dr.model.dr_vector.num_cosine_terms, 1)
        self.assertEqual(c_dr.model.dr_vector.cosine_dims, 200)
        self.assertEqual(tuple(c_dr.model.dr_vector.hidden_dims), (256, 256, 256))
        self.assertEqual(c_dr.model.dr_vector.activation, "leaky_relu")
        self.assertFalse(c_dr.model.dr_vector.use_layer_norm)
        self.assertEqual(c_dr.model.dr_vector.readout, "weighted_sum")
        self.assertTrue(c_dr.model.dr_vector.trainable_affine)
        self.assertTrue(c_dr.train.loss.pure_extended_set)

        c_atp = configs.odyssey2022_conformer_atp_config(pure_paper_mode=True)
        self.assertIs(c_atp.loss, c_atp.train.loss)
        self.assertEqual(c_atp.model.conformer.layer_order, "conv_before_mhsa")
        self.assertFalse(c_atp.model.conformer.use_conv_stem)
        self.assertTrue(c_atp.model.conformer.use_positional_encoding)
        self.assertEqual(c_atp.model.conformer.subsample_factor, 2)
        self.assertEqual(c_atp.model.pooling.num_heads, 1)
        self.assertEqual(c_atp.model.pooling.attention_dim, 0)

        c_pfas = configs.odyssey2022_pfas_config(pure_paper_mode=True)
        self.assertIs(c_pfas.loss, c_pfas.train.loss)
        self.assertEqual(c_pfas.model.pfas.attention_type, "atp_ffn")
        self.assertEqual(c_pfas.model.pfas.num_keys, 32)
        self.assertEqual(c_pfas.model.pfas.representation_dim, 2048)
        self.assertFalse(c_pfas.model.pfas.use_global_anchor)
        self.assertTrue(c_pfas.model.pfas.apply_global_l2_norm_to_concat_form)
        self.assertEqual(c_pfas.train.loss.loss_type, "extended_set_softmax")
        self.assertTrue(c_pfas.train.loss.pure_extended_set)

        with tempfile.TemporaryDirectory() as tmpdir:
            splits_dir = os.path.join(tmpdir, "splits")
            os.makedirs(splits_dir, exist_ok=True)
            dummy_csv = os.path.join(splits_dir, "dummy.csv")
            with open(dummy_csv, "w", encoding="utf-8") as f:
                f.write("spk1,/other_host/data/speaker_datasets/splits/dummy.csv\n")
            old_env = os.environ.get("FLAXSPEAKER_DATA_ROOT")
            os.environ["FLAXSPEAKER_DATA_ROOT"] = tmpdir
            try:
                resolved = dataset.resolve_data_path(
                    "/other_host/data/speaker_datasets/splits/dummy.csv"
                )
                self.assertEqual(resolved, dummy_csv)
                spk_map = dataset.get_csv_spk_to_utts(
                    "/other_host/data/speaker_datasets/splits/dummy.csv"
                )
                self.assertEqual(spk_map["spk1"], [dummy_csv])
            finally:
                if old_env is None:
                    os.environ.pop("FLAXSPEAKER_DATA_ROOT", None)
                else:
                    os.environ["FLAXSPEAKER_DATA_ROOT"] = old_env


class TestRound2NumericReferences(unittest.TestCase):
    """Numeric-reference tests added in Round 2 (lifted from the reviewers' checks)."""

    def _padding_invariance(self, module, x, valid, atol):
        params = module.init(jax.random.PRNGKey(1), x)
        full = module.apply(params, x[:, :valid], mask=jnp.ones((x.shape[0], valid)))
        mask = jnp.concatenate(
            [jnp.ones((x.shape[0], valid)), jnp.zeros((x.shape[0], x.shape[1] - valid))],
            axis=1,
        )
        padded = module.apply(params, x, mask=mask)
        if padded.ndim == 3:  # frame outputs
            diff = float(jnp.max(jnp.abs(padded[:, :valid] - full)))
            tail = float(jnp.max(jnp.abs(padded[:, valid:])))
            self.assertLessEqual(tail, atol)
        else:  # pooled embeddings
            diff = float(jnp.max(jnp.abs(padded - full)))
        self.assertLessEqual(diff, atol, f"padding leaked: max diff {diff}")

    def test_padding_invariance_all_seven_backbone_variants(self):
        from flaxspeaker import backbones

        x = jax.random.normal(jax.random.PRNGKey(0), (2, 24, 16))
        variants = {
            "lstm_uni": backbones.LstmBackbone(hidden_size=16, num_layers=2),
            "lstm_bi": backbones.LstmBackbone(hidden_size=16, num_layers=2, bidirectional=True),
            "conformer": backbones.ConformerBackbone(dim=16, num_heads=2, num_layers=2, ffn_dim=32),
            "transformer": backbones.TransformerBackbone(dim=16, num_heads=2, num_layers=2, mlp_dim=32),
            "mamba_uni": backbones.MambaBackbone(dim=16, num_layers=2, d_state=4, dt_rank=4),
            "mamba_bi": backbones.MambaBackbone(dim=16, num_layers=2, d_state=4, dt_rank=4, bidirectional=True),
            "ecapa": backbones.EcapaTdnnBackbone(channels=16, mfa_dim=32, se_bottleneck_dim=8),
        }
        for name, module in variants.items():
            with self.subTest(backbone=name):
                self._padding_invariance(module, x, valid=15, atol=5e-5)

    def test_bidirectional_lstm_backward_direction_is_time_aligned(self):
        """`keep_order=True`: the backward half at frame t must depend on frames >= t only."""
        from flaxspeaker import backbones

        module = backbones.LstmBackbone(hidden_size=8, num_layers=1, bidirectional=True)
        x = jax.random.normal(jax.random.PRNGKey(0), (1, 10, 4))
        params = module.init(jax.random.PRNGKey(1), x)
        # Perturbing the *last* frame must change the backward state at frame 0 ...
        x_pert = x.at[0, -1].add(1.0)
        out = module.apply(params, x, mask=jnp.ones((1, 10)))
        out_p = module.apply(params, x_pert, mask=jnp.ones((1, 10)))
        self.assertGreater(float(jnp.max(jnp.abs(out[0, 0] - out_p[0, 0]))), 1e-6)
        # ... but perturbing the *first* frame must not change the backward direction at
        # the last frame (the backward recurrence at t=T-1 has seen only frame T-1). The
        # per-layer LayerNorm mixes fwd/bwd halves, so test the raw reversed RNN with the
        # exact construction used in `LstmBackbone` (reverse=True, keep_order=True).
        from flax import linen as nn

        bwd = nn.RNN(nn.OptimizedLSTMCell(features=8), reverse=True, keep_order=True)
        bp = bwd.init(jax.random.PRNGKey(2), x, seq_lengths=jnp.array([10]))
        y = bwd.apply(bp, x, seq_lengths=jnp.array([10]))
        y_p = bwd.apply(bp, x.at[0, 0].add(1.0), seq_lengths=jnp.array([10]))
        self.assertLess(float(jnp.max(jnp.abs(y[0, -1] - y_p[0, -1]))), 1e-6)
        self.assertGreater(float(jnp.max(jnp.abs(y[0, 0] - y_p[0, 0]))), 1e-6)
        # With a shorter valid length the backward pass must start at the last *valid* frame.
        y_short = bwd.apply(bp, x, seq_lengths=jnp.array([6]))
        y_ref = bwd.apply(bp, x[:, :6], seq_lengths=jnp.array([6]))
        self.assertLess(float(jnp.max(jnp.abs(y_short[0, :6] - y_ref[0]))), 1e-6)

    def test_contrast_loss_pure_vs_surrogate_gradients(self):
        embs = jax.random.normal(jax.random.PRNGKey(3), (16, 12))
        embs = embs / jnp.linalg.norm(embs, axis=-1, keepdims=True)
        w, b = jnp.array(10.0), jnp.array(-5.0)

        def pure(e):
            return losses.ge2e_contrast_loss(e, 4, 4, w, b, surrogate=False)

        def surrogate(e):
            return losses.ge2e_contrast_loss(e, 4, 4, w, b, surrogate=True)

        # Same value, different gradient.
        self.assertAlmostEqual(float(pure(embs)), float(surrogate(embs)), places=6)
        g_pure = jax.grad(pure)(embs)
        g_sur = jax.grad(surrogate)(embs)

        # Pure gradient equals the analytic Eq. 7 gradient computed independently.
        def eq7_reference(e):
            sim, labels = losses.compute_ge2e_similarity_matrix_leave_one_out(
                e, 4, 4, jnp.maximum(jnp.abs(w), 1e-3), b, exact_leave_one_out=True
            )
            sig = jax.nn.sigmoid(sim)
            tm = jax.nn.one_hot(labels, 4)
            pos = jnp.sum(sig * tm, -1)
            neg = jnp.max(jnp.where(tm > 0, -1e9, sig), -1)
            return jnp.mean(1 - pos + neg)

        g_ref = jax.grad(eq7_reference)(embs)
        self.assertLess(float(jnp.max(jnp.abs(g_pure - g_ref))), 1e-5)
        cos = float(jnp.sum(g_pure * g_sur) / (jnp.linalg.norm(g_pure) * jnp.linalg.norm(g_sur)))
        self.assertLess(cos, 0.99, "surrogate gradient should differ from pure Eq. 7")

    def test_unknown_config_key_raises_and_deprecated_key_warns(self):
        with self.assertRaises(ValueError):
            configs.ExperimentConfig.from_dict({"model": {"conformer": {"nmu_layers": 3}}})
        with self.assertRaises(ValueError):
            configs.ExperimentConfig.from_dict({"train": {"lerning_rate": 1e-3}})
        import glob
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cfg = configs.ExperimentConfig.from_dict({"loss": {"num_classes": 256}})
        self.assertTrue(any(issubclass(c.category, DeprecationWarning) for c in caught))
        self.assertFalse(hasattr(cfg.train.loss, "num_classes"))
        # Every shipped YAML loads cleanly (no deprecated keys left).
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            for p in glob.glob(os.path.join(os.path.dirname(__file__), "configs", "*.yml")):
                configs.ExperimentConfig.from_yaml(p)

    def test_pure_paper_mode_fields_change_the_built_module(self):
        """Every field a pure preset sets must be consumed by the built encoder."""
        x = jnp.ones((1, 40, 80))

        def n_params_and_shape(cfg):
            enc = neural_net.build_modern_encoder_from_config(cfg)
            p = enc.init(jax.random.PRNGKey(0), x)["params"]
            return neural_net.count_parameters(p), jax.tree_util.tree_structure(p)

        # Conformer-ATP: conv_before_mhsa / positional encoding / no stem / subsample /
        # single-head linear ATP all change parameters or outputs.
        pure = configs.odyssey2022_conformer_atp_config(pure_paper_mode=True)
        base = configs.odyssey2022_conformer_atp_config(pure_paper_mode=False)
        self.assertNotEqual(n_params_and_shape(pure)[1], n_params_and_shape(base)[1])
        enc_pure = neural_net.build_modern_encoder_from_config(pure)
        p_pure = enc_pure.init(jax.random.PRNGKey(0), x)["params"]
        self.assertIn("subsample_proj", p_pure["backbone"])
        self.assertNotIn("stem_conv", p_pure["backbone"])
        self.assertNotIn("atp_hid", p_pure["pool"])  # attention_dim = 0 -> linear sigmoid
        self.assertEqual(p_pure["pool"]["atp_ffn"]["kernel"].shape[-1], 1)  # single head
        # layer_order changes the forward output for identical parameters.
        swapped = configs.odyssey2022_conformer_atp_config(pure_paper_mode=True)
        swapped.model.conformer.layer_order = "mhsa_before_conv"
        enc_sw = neural_net.build_modern_encoder_from_config(swapped)
        xr = jax.random.normal(jax.random.PRNGKey(5), (1, 40, 80))
        self.assertGreater(
            float(jnp.max(jnp.abs(enc_pure.apply({"params": p_pure}, xr) - enc_sw.apply({"params": p_pure}, xr)))),
            1e-6,
        )
        # positional encoding changes outputs for identical parameters.
        nope = configs.odyssey2022_conformer_atp_config(pure_paper_mode=True)
        nope.model.conformer.use_positional_encoding = False
        enc_np = neural_net.build_modern_encoder_from_config(nope)
        self.assertGreater(
            float(jnp.max(jnp.abs(enc_pure.apply({"params": p_pure}, xr) - enc_np.apply({"params": p_pure}, xr)))),
            1e-6,
        )
        # PFAS pure: atp_ffn head, 32 keys, no LayerNorm.
        pf = configs.odyssey2022_pfas_config(pure_paper_mode=True)
        enc_pf = neural_net.build_modern_encoder_from_config(pf)
        p_pf = enc_pf.init(jax.random.PRNGKey(0), x)["params"]["pfas_head"]
        self.assertIn("pfas_kv_out", p_pf)
        self.assertNotIn("pfas_pool_ln", p_pf)
        self.assertEqual(p_pf["pfas_kv_out"]["kernel"].shape[-1], 32 * (16 + 48))
        full_pf = enc_pf.init(jax.random.PRNGKey(0), x)
        self.assertEqual(enc_pf.apply(full_pf, x).shape, (1, 2048))
        # Dr-Vectors pure: trainable affine params exist, cosine over 200 dims.
        dr = configs.interspeech2021_dr_vectors_config(pure_paper_mode=True)
        _, st = neural_net.get_speaker_encoder(dr, num_classes=0)
        self.assertIn("dr_affine_scale", st.params["_aux_dr_net"])
        self.assertEqual(st.params["_aux_dr_net"]["dr_fc_0"]["kernel"].shape[-1], 256)
        self.assertEqual(st.params["_aux_dr_net"]["dr_out"]["kernel"].shape[0], 3 * 256)
        # GE2E pure: 768-cell LSTM with 256 projection, plain linear output.
        ge = configs.icassp2018_ge2e_config(pure_paper_mode=True)
        _, st_ge = neural_net.get_speaker_encoder(ge, num_classes=0)
        self.assertEqual(st_ge.params["backbone"]["lstm_proj_0"]["kernel"].shape, (768, 256))
        self.assertNotIn("bottleneck_fc", st_ge.params)

    def test_conformer_subsampling_shapes_and_mask_invariance(self):
        from flaxspeaker import backbones

        module = backbones.ConformerBackbone(
            dim=16, num_heads=2, num_layers=3, ffn_dim=32, subsample_factor=2, subsample_after_layer=1
        )
        x = jax.random.normal(jax.random.PRNGKey(0), (2, 21, 8))
        params = module.init(jax.random.PRNGKey(1), x)
        out = module.apply(params, x, mask=jnp.ones((2, 21)))
        self.assertEqual(out.shape, (2, 11, 16))
        self.assertEqual(backbones.subsample_mask(jnp.ones((2, 21)), 2).shape, (2, 11))
        # Padding invariance on the subsampled frames (valid = 14 -> 7 groups).
        full = module.apply(params, x[:, :14], mask=jnp.ones((2, 14)))
        mask = jnp.concatenate([jnp.ones((2, 14)), jnp.zeros((2, 7))], axis=1)
        padded = module.apply(params, x, mask=mask)
        self.assertLess(float(jnp.max(jnp.abs(padded[:, :7] - full))), 1e-4)
        self.assertLess(float(jnp.max(jnp.abs(padded[:, 7:]))), 1e-6)
        # Unsupported layer order is rejected.
        bad = backbones.ConformerBackbone(dim=16, num_heads=2, num_layers=1, ffn_dim=32, layer_order="foo")
        with self.assertRaises(ValueError):
            bad.init(jax.random.PRNGKey(1), x)

    def test_contrast_loss_with_pfas_scoring_is_rejected(self):
        cfg = configs.odyssey2022_pfas_config(loss_type="ge2e_contrast", pure_paper_mode=False)
        with self.assertRaises(ValueError):
            neural_net.make_modern_train_step(cfg)

    def test_as_norm_requires_disjoint_cohort(self):
        rng = np.random.default_rng(0)
        utt_to_emb = {f"u{i}": rng.standard_normal(8).astype(np.float32) for i in range(12)}
        with self.assertRaises(ValueError):
            evaluation.require_disjoint_cohort(None, utt_to_emb)
        with self.assertRaises(ValueError):  # too small
            evaluation.require_disjoint_cohort(rng.standard_normal((3, 8)), utt_to_emb)
        with self.assertRaises(ValueError):  # cohort == eval set
            evaluation.require_disjoint_cohort(np.stack(list(utt_to_emb.values())), utt_to_emb)
        cohort = evaluation.require_disjoint_cohort(rng.standard_normal((20, 8)), utt_to_emb)
        self.assertEqual(cohort.shape, (20, 8))
        # End-to-end: evaluating with AS-Norm on and no cohort raises.
        cfg = configs.ExperimentConfig()
        cfg.eval.use_as_norm = True
        cfg.model.apply_size_variant("tiny")
        _, state = neural_net.get_speaker_encoder(cfg, num_classes=0)
        emb = {f"u{i}": rng.standard_normal(cfg.model.embedding_dim).astype(np.float32) for i in range(12)}
        trials = [(1, "u0", "u1"), (0, "u2", "u3"), (1, "u4", "u5"), (0, "u6", "u7")]
        with self.assertRaises(ValueError):
            evaluation.evaluate_verification_trials(
                state, trials, cfg, precomputed_embeddings=emb
            )

    def test_export_window_resolution_has_no_sentinel(self):
        cfg = configs.ExperimentConfig()
        cfg.model.seq_len = 180
        cfg.export.sequence_length = 0
        self.assertEqual(export._resolve_export_seq_len(cfg), 180)
        cfg.export.sequence_length = 100  # used to be a magic "unset" value
        self.assertEqual(export._resolve_export_seq_len(cfg), 100)
        cfg.export.sequence_length = 250
        self.assertEqual(export._resolve_export_seq_len(cfg), 250)
        self.assertEqual(export._resolve_export_seq_len(cfg, seq_len=64), 64)
        # Every shipped config declares the 180-frame window the TFLite files were traced with.
        import glob

        for p in glob.glob(os.path.join(os.path.dirname(__file__), "configs", "*.yml")):
            c = configs.ExperimentConfig.from_yaml(p)
            self.assertEqual(export._resolve_export_seq_len(c), 180, p)

    def test_min_learning_rate_is_honoured(self):
        import optax

        cfg = configs.ExperimentConfig()
        cfg.train.learning_rate = 1e-3
        cfg.train.min_learning_rate = 1e-6
        cfg.train.num_steps = 100
        cfg.train.warmup_steps = 10
        cfg.train.lr_schedule_cosine = True
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=1e-4, peak_value=1e-3, warmup_steps=10, decay_steps=100, end_value=1e-6
        )
        tx = neural_net.build_optimizer(cfg)
        params = {"w": jnp.ones((2, 2))}
        state = tx.init(params)
        # Drive the optimizer to the last step and compare the applied LR with the schedule.
        g = {"w": jnp.ones((2, 2))}
        for _ in range(100):
            updates, state = tx.update(g, state, params)
        # AdamW with constant unit gradients gives update magnitude ~ lr at convergence.
        self.assertAlmostEqual(float(-updates["w"][0, 0]), float(schedule(99)), delta=2e-7)

    def test_decision_residual_network_paper_options(self):
        rng = jax.random.PRNGKey(0)
        net = scoring.DecisionResidualNetwork(
            hidden_dims=(256, 256, 256), activation="leaky_relu", use_layer_norm=False,
            cosine_dims=200, readout="weighted_sum", trainable_affine=True, residual_weight=1.0,
        )
        t = jax.random.normal(rng, (5, 256))
        e = jax.random.normal(jax.random.PRNGKey(1), (5, 256))
        params = net.init(rng, t, e)["params"]
        self.assertEqual(params["dr_out"]["kernel"].shape, (3 * 256, 1))
        self.assertIn("dr_affine_scale", params)
        self.assertNotIn("dr_ln_0", params)
        scores = net.apply({"params": params}, t, e, method=net.score_pairs)
        # With dr_out ~ 0 at init and affine = identity, score ~ cosine over first 200 dims.
        tb = t[:, :200] / jnp.linalg.norm(t[:, :200], axis=-1, keepdims=True)
        eb = e[:, :200] / jnp.linalg.norm(e[:, :200], axis=-1, keepdims=True)
        self.assertLess(float(jnp.max(jnp.abs(scores - jnp.sum(tb * eb, -1)))), 0.1)
        with self.assertRaises(ValueError):
            scoring.DecisionResidualNetwork(readout="bogus").init(rng, t, e)
        with self.assertRaises(ValueError):
            scoring.DecisionResidualNetwork(cosine_dims=300).init(rng, t, e)

    def test_hf_model_score_embeddings_pure_paper_dr_vectors_and_extract_overrides(self):
        """FlaxSpeakerModel.score_embeddings must forward all paper Dr-Vector fields."""
        cfg = configs.interspeech2021_dr_vectors_config(pure_paper_mode=True)
        cfg.model.apply_size_variant("tiny")
        cfg.model.embedding_dim = 256
        hf_cfg = hf_compat.FlaxSpeakerConfig.from_experiment_config(cfg)
        model = hf_compat.FlaxSpeakerModel(config=hf_cfg)
        e1 = np.ones((256,), dtype=np.float32) / np.sqrt(256.0)
        e2 = np.ones((256,), dtype=np.float32) / np.sqrt(256.0)
        s = model.score_embeddings(e1, e2)
        self.assertTrue(np.isfinite(s))

        # Test extract_embedding and verify optional full_sequence / apply_vad / vad_top_db overrides
        wav = (
            np.sin(np.linspace(0.0, 80.0 * np.pi, 16000 * 2)).astype(np.float32)
            * 0.3
        )
        emb_full = model.extract_embedding(wav, full_sequence=True)
        emb_slide = model.extract_embedding(wav, full_sequence=False)
        emb_novad = model.extract_embedding(
            wav, apply_vad=False, vad_top_db=20.0
        )
        self.assertEqual(emb_full.shape, (256,))
        self.assertEqual(emb_slide.shape, (256,))
        self.assertEqual(emb_novad.shape, (256,))
        v_score = model.verify(
            wav, wav, full_sequence=True, apply_vad=True, vad_top_db=26.0
        )
        self.assertTrue(np.isfinite(v_score))

        # Test FLAXSPEAKER_PRETRAINED_ROOT resolution in from_pretrained
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_dir = os.path.join(tmpdir, "univ_conformer_tiny_ge2e")
            model.save_pretrained(custom_dir)
            old_env = os.environ.get("FLAXSPEAKER_PRETRAINED_ROOT")
            os.environ["FLAXSPEAKER_PRETRAINED_ROOT"] = tmpdir
            try:
                loaded = hf_compat.FlaxSpeakerModel.from_pretrained(
                    "univ_conformer_tiny_ge2e"
                )
                self.assertEqual(loaded.exp_config.model.embedding_dim, 256)
            finally:
                if old_env is None:
                    os.environ.pop("FLAXSPEAKER_PRETRAINED_ROOT", None)
                else:
                    os.environ["FLAXSPEAKER_PRETRAINED_ROOT"] = old_env

        from scripts import inference as inference_cli  # pytype: disable=import-error

        cli_parser = inference_cli.build_parser()
        parsed_1 = cli_parser.parse_args(
            [
                "--model_dir",
                "wq2012/univ_conformer_tiny_ge2e",
                "--apply_vad",
                "--vad_top_db",
                "22.5",
                "--full_sequence",
            ]
        )
        self.assertTrue(parsed_1.apply_vad)
        self.assertAlmostEqual(parsed_1.vad_top_db, 22.5)
        self.assertTrue(parsed_1.full_sequence)
        parsed_2 = cli_parser.parse_args(
            [
                "--model_dir",
                "wq2012/univ_conformer_tiny_ge2e",
                "--no_vad",
                "--sliding_window",
            ]
        )
        self.assertFalse(parsed_2.apply_vad)
        self.assertFalse(parsed_2.full_sequence)

    def test_seeded_triplet_determinism_and_degenerate_eval_labels(self):
        import random

        spk_map = {
            "spk1": ["u1_a", "u1_b", "u1_c"],
            "spk2": ["u2_a", "u2_b", "u2_c"],
            "spk3": ["u3_a", "u3_b", "u3_c"],
        }
        draws_1 = [
            dataset.get_triplet(spk_map, rng=random.Random(42 + i))
            for i in range(5)
        ]
        draws_2 = [
            dataset.get_triplet(spk_map, rng=random.Random(42 + i))
            for i in range(5)
        ]
        self.assertEqual(draws_1, draws_2)

        # Degenerate single-class or empty trial lists must raise ValueError
        for bad_labels, bad_scores in (
            ([], []),
            ([1, 1, 1, 1], [0.1, 0.2, 0.8, 0.9]),
            ([0, 0, 0, 0], [0.1, 0.2, 0.8, 0.9]),
        ):
            with self.assertRaises(ValueError):
                evaluation.compute_eer(bad_labels, bad_scores)
            with self.assertRaises(ValueError):
                evaluation.compute_eer_exact(bad_labels, bad_scores)
            with self.assertRaises(ValueError):
                evaluation.compute_min_dcf(bad_labels, bad_scores)
            with self.assertRaises(ValueError):
                evaluation.compute_roc_auc(bad_labels, bad_scores)
            with self.assertRaises(ValueError):
                evaluation.compute_bootstrap_eer_ci(bad_labels, bad_scores)


class TestRound3ReleaseHygiene(unittest.TestCase):
    """Round-3 checks: packaging, documentation references and training provenance."""

    REPO = os.path.dirname(os.path.abspath(__file__))

    def test_version_consistency(self):
        import re

        import flaxspeaker

        with open(os.path.join(self.REPO, "pyproject.toml"), "r", encoding="utf-8") as f:
            m_py = re.search(r'^version = "([^"]+)"', f.read(), re.M)
        with open(os.path.join(self.REPO, "setup.py"), "r", encoding="utf-8") as f:
            m_setup = re.search(r'^VERSION = "([^"]+)"', f.read(), re.M)
        self.assertIsNotNone(m_py)
        self.assertIsNotNone(m_setup)
        assert m_py is not None and m_setup is not None
        py_ver = m_py.group(1)
        setup_ver = m_setup.group(1)
        self.assertEqual(flaxspeaker.__version__, py_ver)
        self.assertEqual(flaxspeaker.__version__, setup_ver)
        # The published 0.2.0 wheel predates the released checkpoints; anything that
        # ships `load_pretrained` must carry a strictly newer version number.
        self.assertGreaterEqual(tuple(int(x) for x in py_ver.split(".")[:3]), (0, 3, 0))
        with open(os.path.join(self.REPO, "CHANGELOG.md"), "r", encoding="utf-8") as f:
            self.assertIn(f"## {py_ver}", f.read())

    def test_readme_script_references_exist(self):
        import re

        for doc in ("README.md", "RESEARCH_REPORT.md", "CHANGELOG.md"):
            with open(os.path.join(self.REPO, doc), "r", encoding="utf-8") as f:
                text = f.read()
            for rel in sorted(set(re.findall(r"scripts/[a-z_0-9]+\.py", text))):
                self.assertTrue(
                    os.path.exists(os.path.join(self.REPO, rel)),
                    f"{doc} references non-existent {rel}",
                )

    def test_training_provenance_recorded_for_all_released_checkpoints(self):
        import json

        pm = os.path.join(self.REPO, "pretrained_models")
        fp_path = os.path.join(pm, "step0_fingerprints.json")
        with open(fp_path, "r", encoding="utf-8") as f:
            fps = json.load(f)["checkpoints"]
        self.assertEqual(len(fps), len(hf_compat.PRETRAINED_MODEL_IDS))
        for mid in hf_compat.PRETRAINED_MODEL_IDS:
            with open(os.path.join(pm, mid, "config.json"), "r", encoding="utf-8") as f:
                cfg_json = json.load(f)
            prov = cfg_json.get("training_provenance")
            self.assertIsInstance(prov, dict, f"{mid}: no training_provenance block")
            self.assertIn(prov["variable_length_training_actual"], (True, False, "unknown"))
            self.assertEqual(prov["step0_fingerprint_match"], fps[mid]["match"])
            self.assertEqual(prov["released_initial_loss"], fps[mid]["released_initial_loss"])
            flag = cfg_json["experiment_dict"]["model"]["variable_length_training"]
            if prov["variable_length_training_actual"] != "unknown":
                self.assertEqual(flag, prov["variable_length_training_actual"], mid)
            ycfg = configs.ExperimentConfig.from_yaml(
                os.path.join(self.REPO, "configs", f"{mid}.yml")
            )
            self.assertEqual(bool(ycfg.model.variable_length_training), bool(flag), mid)
            # The block round-trips through FlaxSpeakerConfig.
            hf_cfg = hf_compat.FlaxSpeakerConfig.from_pretrained(os.path.join(pm, mid))
            self.assertEqual(hf_cfg.training_provenance, prov)
        # All 48 v0.5.0 checkpoints were trained at HEAD with seeded RNGs and
        # variable_length_training=True, so zero checkpoints are unknown or fixed-only.
        unknown = sorted(m for m, v in fps.items() if v["match"] == "neither")
        self.assertEqual(unknown, [])
        fixed_only = sorted(
            m for m, v in fps.items() if v["match"] in ("fixed", "fixed_approx")
        )
        self.assertEqual(fixed_only, [])

    def test_model_card_provenance_paragraph(self):
        import json
        from flaxspeaker import model_card

        pm = os.path.join(self.REPO, "pretrained_models")
        for mid, needle in (
            ("univ_conformer_small_ge2e", "variable-length crops"),
            ("univ_conformer_small_ge2e_contrast", "variable-length crops"),
            ("univ_conformer_small_triplet", "variable-length crops"),
            ("univ_full_conformer_large_arcface", "variable-length crops"),
        ):
            exp_cfg = hf_compat.FlaxSpeakerModel.load_exp_config(os.path.join(pm, mid))
            text = model_card._provenance_paragraph(os.path.join(pm, mid), exp_cfg)
            self.assertIn(needle, text, mid)
            self.assertIn("step0_fingerprints.json", text)
            self.assertNotIn("2026-10", text)  # no date-based reasoning

        # Also unit-test the both-crop, fixed-crop, and unknown provenance rendering branches.
        with tempfile.TemporaryDirectory() as tmp:
            exp_cfg = configs.ExperimentConfig()
            exp_cfg.model.seq_len = 180
            exp_cfg.model.min_seq_len = 90
            for sub, prov, needle in (
                (
                    "both_case",
                    {
                        "variable_length_training_actual": True,
                        "step0_fingerprint_match": "both",
                        "released_initial_loss": 1.0005,
                        "head_fixed_step0_loss": 1.0005,
                        "head_variable_step0_loss": 1.0005,
                    },
                    "Both crop regimes reproduce",
                ),
                (
                    "fixed_case",
                    {
                        "variable_length_training_actual": False,
                        "step0_fingerprint_match": "fixed",
                        "released_initial_loss": 2.05,
                        "head_fixed_step0_loss": 2.05,
                        "head_variable_step0_loss": 2.12,
                    },
                    "fixed 180-frame",
                ),
                (
                    "unknown_case",
                    {
                        "variable_length_training_actual": "unknown",
                        "step0_fingerprint_match": "neither",
                        "released_initial_loss": 0.09,
                        "head_fixed_step0_loss": 0.10,
                        "head_variable_step0_loss": 0.08,
                    },
                    "cannot be established",
                ),
            ):
                d = os.path.join(tmp, sub)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "experiment_dict": exp_cfg.to_dict(),
                            "training_provenance": prov,
                        },
                        f,
                    )
                rendered = model_card._provenance_paragraph(d, exp_cfg)
                self.assertIn(needle, rendered, sub)
                self.assertIn("step0_fingerprints.json", rendered)

    def test_feature_cache_signature_and_legacy_fallback(self):
        cfg = configs.ExperimentConfig()
        fe = feature_extraction.AudioFrontend(cfg.frontend, cfg.vad)
        with tempfile.TemporaryDirectory() as tmp:
            c = feature_extraction.FeatureCache(fe, cache_dir=os.path.join(tmp, "librispeech"))
            self.assertTrue(c._cfg_signature.startswith("v3_"))
            self.assertIsNotNone(c._legacy_signature)
            self.assertTrue(c._legacy_signature.startswith("v2_"))
            # Changing a field the v2 signature omitted changes the v3 signature and
            # disables the legacy fallback (no stale .npy can match).
            cfg2 = configs.ExperimentConfig()
            cfg2.frontend.fmax = 7000.0
            c2 = feature_extraction.FeatureCache(
                feature_extraction.AudioFrontend(cfg2.frontend, cfg2.vad),
                cache_dir=os.path.join(tmp, "librispeech"),
            )
            self.assertNotEqual(c._cfg_signature, c2._cfg_signature)
            self.assertIsNone(c2._legacy_signature)
            cfg3 = configs.ExperimentConfig()
            cfg3.vad.snr_margin_db = 6.0
            c3 = feature_extraction.FeatureCache(
                feature_extraction.AudioFrontend(cfg3.frontend, cfg3.vad),
                cache_dir=os.path.join(tmp, "librispeech"),
            )
            self.assertNotEqual(c._cfg_signature, c3._cfg_signature)
            self.assertIsNone(c3._legacy_signature)
            # A legacy (v2-named) file is found by the v3 cache with default config.
            arr = np.zeros((7, 80), dtype=np.float32)
            legacy_name = c._digest_name(c._legacy_signature, "/x/a.flac")
            np.save(os.path.join(tmp, "librispeech", legacy_name), arr)
            self.assertTrue(np.allclose(c.get("/x/a.flac"), arr))
            v3_name = c._digest_name(c2._cfg_signature, "/x/a.flac")
            self.assertFalse(os.path.exists(os.path.join(tmp, "librispeech", v3_name)))
            # merged() unions in-memory entries and refuses mismatched signatures.
            m = feature_extraction.FeatureCache.merged(fe, [c], cache_dir=os.path.join(tmp, "universal"))
            self.assertEqual(len(m), 1)
            with self.assertRaises(ValueError):
                feature_extraction.FeatureCache.merged(fe, [c2], cache_dir=os.path.join(tmp, "universal"))
            # Bounded memory.
            small = feature_extraction.FeatureCache(fe, cache_dir=os.path.join(tmp, "librispeech"), max_memory_items=1)
            small._cache["k1"] = arr
            small._cache["k2"] = arr
            small._evict_if_needed()
            self.assertEqual(len(small), 1)

    def test_vad_processor_does_not_mutate_config(self):
        vc = configs.VadConfig(enabled=True, sample_rate=16000)
        proc = vad.VadProcessor(vc, sample_rate=8000)
        self.assertEqual(vc.sample_rate, 16000)
        self.assertEqual(proc.config.sample_rate, 8000)

    def test_eer_threshold_by_enrollment_count_and_vad_knobs(self):
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.CONFORMER
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        hf_cfg = hf_compat.FlaxSpeakerConfig.from_experiment_config(cfg)
        model = hf_compat.FlaxSpeakerModel(config=hf_cfg)
        model.eval_results = {
            "multi_domain_eval": {
                "domains_1utt": {"universal_pooled": {"eer_threshold": 0.6}},
                "domains_3utt": {"universal_pooled": {"eer_threshold": 0.7}},
            }
        }
        self.assertAlmostEqual(model.eer_threshold(), 0.6)
        self.assertAlmostEqual(model.eer_threshold(num_enroll=1), 0.6)
        self.assertAlmostEqual(model.eer_threshold(num_enroll=2), 0.7)
        self.assertAlmostEqual(model.eer_threshold(num_enroll=3), 0.7)
        fe = model.resolve_frontend(vad_top_db=30.0, vad_snr_margin_db=6.0)
        self.assertAlmostEqual(fe.vad_processor.config.energy_db_threshold, 30.0)
        self.assertAlmostEqual(fe.vad_processor.config.snr_margin_db, 6.0)
        self.assertIs(model.resolve_frontend(), model.frontend)
        # The private alias used by older scripts still works.
        self.assertIs(model._resolve_frontend(), model.frontend)

    def test_angular_margin_warmup_steps(self):
        x = jnp.ones((4, 30, 80), dtype=jnp.float32)
        labels = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
        mask = jnp.ones((4, 30), dtype=jnp.float32)

        def _make_cls_cfg(
            loss_type: str,
            margin: float = 0.2,
            sphere_m: float = 1.35,
            warmup: int = 0,
        ):
            cfg = configs.ExperimentConfig()
            cfg.model.backbone = configs.BackboneType.CONFORMER
            cfg.model.apply_size_variant(configs.SizeVariant.TINY)
            cfg.train.loss.loss_type = loss_type
            cfg.train.loss.margin = margin
            cfg.train.loss.sphereface_m = sphere_m
            cfg.train.loss.margin_warmup_steps = warmup
            cfg.train.batch_size = 4
            return cfg

        # 1. Additive angular margins (ArcFace & CosFace): 0.0 -> 0.1 -> 0.2
        for loss_name in (
            configs.LossType.ARCFACE.value,
            configs.LossType.COSFACE.value,
        ):
            cfg_zero = _make_cls_cfg(loss_name, margin=0.0, warmup=0)
            cfg_half = _make_cls_cfg(loss_name, margin=0.1, warmup=0)
            cfg_full = _make_cls_cfg(loss_name, margin=0.2, warmup=0)
            cfg_warm = _make_cls_cfg(loss_name, margin=0.2, warmup=10)

            _, state0 = neural_net.get_speaker_encoder(cfg_zero, num_classes=8)
            step_zero = neural_net.make_modern_train_step(cfg_zero)
            step_half = neural_net.make_modern_train_step(cfg_half)
            step_full = neural_net.make_modern_train_step(cfg_full)
            step_warm = neural_net.make_modern_train_step(cfg_warm)

            # Step 0: warmup_frac = 0.0 -> matches margin=0.0 and is strictly < full margin
            _, l_zero = step_zero(state0, x, labels, mask)
            _, l_full = step_full(state0, x, labels, mask)
            _, l_warm0 = step_warm(state0, x, labels, mask)
            self.assertAlmostEqual(float(l_warm0), float(l_zero), places=5)
            self.assertLess(float(l_warm0), float(l_full) - 1e-2)

            # Step 5: warmup_frac = 0.5 -> matches constant margin=0.1
            state5 = state0.replace(step=jnp.array(5, dtype=jnp.int32))
            _, l_half5 = step_half(state5, x, labels, mask)
            _, l_warm5 = step_warm(state5, x, labels, mask)
            self.assertAlmostEqual(float(l_warm5), float(l_half5), places=5)
            self.assertGreater(float(l_warm5), float(l_zero))
            self.assertLess(float(l_warm5), float(l_full))

            # Step 10 (>= margin_warmup_steps): warmup_frac = 1.0 -> matches full margin
            state10 = state0.replace(step=jnp.array(10, dtype=jnp.int32))
            _, l_full10 = step_full(state10, x, labels, mask)
            _, l_warm10 = step_warm(state10, x, labels, mask)
            self.assertAlmostEqual(float(l_warm10), float(l_full10), places=5)

        # 2. Multiplicative angular margin (SphereFace): 1.0 -> 1.175 -> 1.35
        sf_one = _make_cls_cfg(
            configs.LossType.SPHEREFACE.value, sphere_m=1.0, warmup=0
        )
        sf_mid = _make_cls_cfg(
            configs.LossType.SPHEREFACE.value, sphere_m=1.175, warmup=0
        )
        sf_full = _make_cls_cfg(
            configs.LossType.SPHEREFACE.value, sphere_m=1.35, warmup=0
        )
        sf_warm = _make_cls_cfg(
            configs.LossType.SPHEREFACE.value, sphere_m=1.35, warmup=10
        )
        # Set sphereface_lambda_base = sphereface_lambda_min = 0.0 so psi(theta) isn't diluted by 1000x lambda at step 0
        for c in (sf_one, sf_mid, sf_full, sf_warm):
            c.train.loss.sphereface_lambda_base = 0.0
            c.train.loss.sphereface_lambda_min = 0.0

        _, sf_state0 = neural_net.get_speaker_encoder(sf_one, num_classes=8)
        sf_step_one = neural_net.make_modern_train_step(sf_one)
        sf_step_mid = neural_net.make_modern_train_step(sf_mid)
        sf_step_full = neural_net.make_modern_train_step(sf_full)
        sf_step_warm = neural_net.make_modern_train_step(sf_warm)

        _, l_sf_one = sf_step_one(sf_state0, x, labels, mask)
        _, l_sf_full = sf_step_full(sf_state0, x, labels, mask)
        _, l_sf_warm0 = sf_step_warm(sf_state0, x, labels, mask)
        self.assertAlmostEqual(float(l_sf_warm0), float(l_sf_one), places=5)
        self.assertLess(float(l_sf_warm0), float(l_sf_full) - 1e-2)

        sf_state5 = sf_state0.replace(step=jnp.array(5, dtype=jnp.int32))
        _, l_sf_mid5 = sf_step_mid(sf_state5, x, labels, mask)
        _, l_sf_warm5 = sf_step_warm(sf_state5, x, labels, mask)
        self.assertAlmostEqual(float(l_sf_warm5), float(l_sf_mid5), places=5)

        sf_state10 = sf_state0.replace(step=jnp.array(10, dtype=jnp.int32))
        _, l_sf_full10 = sf_step_full(sf_state10, x, labels, mask)
        _, l_sf_warm10 = sf_step_warm(sf_state10, x, labels, mask)
        self.assertAlmostEqual(float(l_sf_warm10), float(l_sf_full10), places=5)

        # 3. Config YAML / dict round-trip for margin_warmup_steps
        rt_cfg = configs.ExperimentConfig.from_yaml(sf_warm.to_yaml())
        self.assertEqual(rt_cfg.train.loss.margin_warmup_steps, 10)
        self.assertEqual(rt_cfg.loss.margin_warmup_steps, 10)


class TestPhase2ConvergedDeliverables(unittest.TestCase):
    """Phase-2 checks: converged schedules, model cards, exact subsampling, and ablation schemas."""

    REPO = os.path.dirname(os.path.abspath(__file__))

    def test_subsample_spk_map_redistributes_when_some_speakers_below_quota(self):
        from scripts import run_r2_controls as r2

        # 3 speakers have <15 utterances (8, 10, 12); remaining 7 have 25 utterances.
        spk_map = {
            "s0": [f"s0_{i}" for i in range(8)],
            "s1": [f"s1_{i}" for i in range(10)],
            "s2": [f"s2_{i}" for i in range(12)],
        }
        for k in range(3, 10):
            spk_map[f"s{k}"] = [f"s{k}_{i}" for i in range(25)]

        sub = r2.subsample_spk_map(spk_map, target_total_utts=150, seed=42)
        self.assertEqual(len(sub), 10)
        self.assertEqual(sum(len(v) for v in sub.values()), 150)
        self.assertEqual(len(sub["s0"]), 8)
        self.assertEqual(len(sub["s1"]), 10)
        self.assertEqual(len(sub["s2"]), 12)
        # Determinism check
        sub2 = r2.subsample_spk_map(spk_map, target_total_utts=150, seed=42)
        self.assertEqual(sub, sub2)

    def test_all_44_model_cards_and_benchmark_results_converged_invariants(self):
        import json

        pm = os.path.join(self.REPO, "pretrained_models")
        with open(os.path.join(pm, "benchmark_results.json"), "r", encoding="utf-8") as f:
            bench = json.load(f)

        self.assertIn(len(bench["experiments"]), (44, 48, 49, 50, 54, 55, 57, 58, 59, 60, 61))
        self.assertIn(
            len(bench.get("tflite_exports", {})),
            (12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34),
        )

        vox_ds = bench["datasets"]["voxceleb1"]
        self.assertIn("vox1_o_10spk_subset_note", vox_ds)
        self.assertNotIn("official_trials_file", vox_ds)
        self.assertNotIn("num_official_veri_test2_trials", vox_ds)

        for mid in hf_compat.CONTROLLED_ABLATION_MODEL_IDS:
            readme_path = os.path.join(pm, mid, "README.md")
            with open(readme_path, "r", encoding="utf-8") as f:
                card = f.read()
            self.assertNotIn("400-step demonstration checkpoint", card, mid)
            self.assertNotIn("Losses are not converged at this budget", card, mid)
            self.assertIn("trained to convergence", card, mid)
            self.assertIn("S_safe = X + 2 epochs", card, mid)
            self.assertIn("10-speaker subset", card, mid)
            if mid.startswith("univ_"):
                self.assertIn("Universal Pooled EER progressed from", card, mid)
            else:
                self.assertIn("in-domain ", card, mid)
                self.assertIn("EER progressed from", card, mid)

    def test_converged_r1_and_r2_json_schemas_complete(self):
        import json

        pm = os.path.join(self.REPO, "pretrained_models")
        ab_path = os.path.join(pm, "ablation_results.json")
        r2_path = os.path.join(pm, "r2_seed_and_control_results.json")

        with open(ab_path, "r", encoding="utf-8") as f:
            ab = json.load(f)
        self.assertEqual(ab["default_num_steps"], 4600)
        for req_key in (
            "domain_mixing_ablation",
            "extended_set_and_dr_ablation",
            "variable_length_ablation",
            "training_horizon_ablation",
            "mamba_directionality_ablation",
            "studies",
        ):
            self.assertIn(req_key, ab)
        for step_key in ("steps_400", "steps_800", "steps_1200", "steps_2400", "steps_4600"):
            self.assertIn(step_key, ab["training_horizon_ablation"])
            self.assertIsNotNone(ab["training_horizon_ablation"][step_key])
            self.assertIn("multi_domain_eval", ab["training_horizon_ablation"][step_key])
        self.assertEqual(
            ab["mamba_directionality_ablation"]["bidirectional"]["num_steps"],
            2400,
        )
        self.assertEqual(
            ab["mamba_directionality_ablation"]["unidirectional"]["num_steps"],
            2400,
        )

        with open(r2_path, "r", encoding="utf-8") as f:
            r2_data = json.load(f)
        for req_key in (
            "seed_noise_floor",
            "training_horizon_800_own_schedule",
            "multi_seed_stability",
            "matched_data_control",
            "own_schedule_horizon",
        ):
            self.assertIn(req_key, r2_data)
        mc_2400 = r2_data["matched_data_control"]["univ_subsampled_5788_2400steps"]
        mc_4600 = r2_data["matched_data_control"]["univ_subsampled_5788_4600steps"]
        self.assertEqual(mc_2400["num_train_utterances"], 5788)
        self.assertEqual(mc_2400["num_train_speakers"], 381)
        self.assertEqual(mc_4600["num_train_utterances"], 5788)
        self.assertIn("multi_domain_eval", mc_2400)
        self.assertIn("multi_domain_eval", mc_4600)


class TestV050SotaFeatures(unittest.TestCase):
    """Comprehensive v0.5.0 SOTA engine tests (BatchNorm, Large presets, Sub-Center ArcFace,
    SGD/warm-start/LMFT, MUSAN+RIR+speed-perturb, float16 memmap shards, AS-Norm/QMF/fusion,
    full-utterance bucketed inference, and CN-Celeb-E loader).
    """

    def test_polite_resource_limiter(self):
        old_omp = os.environ.get("OMP_NUM_THREADS")
        old_xla = os.environ.get("XLA_FLAGS")
        try:
            info = resources.configure_polite_resources(max_threads=8, nice_level=0)
            self.assertEqual(info["max_threads"], 8)
            self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "8")
            self.assertIn("intra_op_parallelism_threads=8", info["xla_flags"])
        finally:
            if old_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = old_omp
            if old_xla is None:
                os.environ.pop("XLA_FLAGS", None)
            else:
                os.environ["XLA_FLAGS"] = old_xla

    def test_ecapa_masked_batchnorm_ema_hf_and_tflite_parity(self):
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.ECAPA_TDNN
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        cfg.model.ecapa_tdnn.use_batch_norm = True
        cfg.model.ecapa_tdnn.norm_after_activation = True
        cfg.model.seq_len = 48
        cfg.model.embedding_dim = 64
        cfg.train.loss.loss_type = configs.LossType.ARCFACE
        cfg.train.batch_size = 4

        _, state = neural_net.get_speaker_encoder(cfg, num_classes=6)
        self.assertTrue(bool(state.batch_stats))

        rng = jax.random.PRNGKey(2026)
        x_valid = jax.random.normal(rng, (4, 32, 80)) * 3.0 + 1.5
        m_valid = jnp.ones((4, 32), dtype=jnp.float32)
        x_pad = jnp.pad(x_valid, ((0, 0), (0, 16), (0, 0)), constant_values=99.0)
        m_pad = jnp.pad(m_valid, ((0, 0), (0, 16)), constant_values=0.0)

        # Training-mode BatchNorm must ignore masked padding frames (even with 99.0 garbage)
        vars_in = {"params": state.params, "batch_stats": state.batch_stats}
        out_v, upd_v = state.apply_fn(
            vars_in, x_valid, deterministic=False, mask=m_valid, mutable=["batch_stats"]
        )
        out_p, upd_p = state.apply_fn(
            vars_in, x_pad, deterministic=False, mask=m_pad, mutable=["batch_stats"]
        )
        self.assertLess(float(jnp.max(jnp.abs(out_v - out_p))), 1e-4)
        bs_diff = jax.tree_util.tree_leaves(
            jax.tree_util.tree_map(
                lambda a, b: jnp.max(jnp.abs(a - b)),
                upd_v["batch_stats"],
                upd_p["batch_stats"],
            )
        )
        self.assertLess(max(float(v) for v in bs_diff), 1e-4)

        # Run 3 training steps so running_mean / running_var move away from (0, 1)
        step_fn = neural_net.make_modern_train_step(cfg)
        labels = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
        init_bs_leaves = jax.tree_util.tree_leaves(state.batch_stats)
        for _ in range(3):
            state, _ = step_fn(state, x_pad, labels, m_pad)
        updated_bs_leaves = jax.tree_util.tree_leaves(state.batch_stats)
        moved = max(
            float(jnp.max(jnp.abs(a - b)))
            for a, b in zip(init_bs_leaves, updated_bs_leaves)
        )
        self.assertGreater(moved, 1e-2)

        # Round-trip through save_model / load_model (.safetensors & .msgpack), HF, and TFLite
        with tempfile.TemporaryDirectory() as tmpdir:
            st_path = os.path.join(tmpdir, "ecapa.safetensors")
            mp_path = os.path.join(tmpdir, "ecapa.msgpack")
            neural_net.save_model(st_path, state.params, batch_stats=state.batch_stats)
            neural_net.save_model(mp_path, state.params, batch_stats=state.batch_stats)

            _, loaded_st = neural_net.get_speaker_encoder(cfg, load_from=st_path, num_classes=6)
            _, loaded_mp = neural_net.get_speaker_encoder(cfg, load_from=mp_path, num_classes=6)
            test_feat = np.asarray(jax.random.normal(rng, (48, 80)), dtype=np.float32)
            emb_orig = np.asarray(evaluation.run_inference(test_feat, state, cfg))
            emb_st = np.asarray(evaluation.run_inference(test_feat, loaded_st, cfg))
            emb_mp = np.asarray(evaluation.run_inference(test_feat, loaded_mp, cfg))
            self.assertTrue(np.allclose(emb_orig, emb_st, atol=1e-5))
            self.assertTrue(np.allclose(emb_orig, emb_mp, atol=1e-5))

            hf_dir = os.path.join(tmpdir, "hf_ecapa")
            hf_cfg = hf_compat.FlaxSpeakerConfig.from_experiment_config(cfg)
            hf_model = hf_compat.FlaxSpeakerModel(
                config=hf_cfg, params=state.params, batch_stats=state.batch_stats
            )
            hf_model.save_pretrained(hf_dir)
            hf_loaded = hf_compat.FlaxSpeakerModel.from_pretrained(hf_dir)
            out_hf1 = np.asarray(hf_model(jnp.asarray(test_feat[None, ...])))
            out_hf2 = np.asarray(hf_loaded(jnp.asarray(test_feat[None, ...])))
            self.assertTrue(np.allclose(out_hf1, out_hf2, atol=1e-5))

            tflite_path = os.path.join(tmpdir, "ecapa.tflite")
            export.export_to_tflite(state, cfg, tflite_path, seq_len=48, quantize_int8=False)
            runner = export.TFLiteSpeakerRunner(tflite_path)
            emb_tfl = runner(test_feat)
            cos_parity = float(np.sum(out_hf1[0] * emb_tfl))
            self.assertGreater(cos_parity, 0.9999)

    def test_large_flagship_presets_conformer_and_ecapa(self):
        rng = jax.random.PRNGKey(12)
        x = jnp.ones((1, 80, 80), dtype=jnp.float32)

        c_cfg = configs.ExperimentConfig()
        c_cfg.model.backbone = configs.BackboneType.CONFORMER
        c_cfg.model.apply_size_variant(configs.SizeVariant.LARGE)
        c_enc = neural_net.build_modern_encoder_from_config(c_cfg)
        c_vars = c_enc.init(rng, x)
        c_n = neural_net.count_parameters(c_vars["params"])
        self.assertGreater(c_n, 6_000_000)
        self.assertLess(c_n, 10_000_000)
        self.assertEqual(c_cfg.model.conformer.subsample_factor, 1)
        self.assertEqual(c_enc.apply(c_vars, x).shape, (1, 256))

        e_cfg = configs.ExperimentConfig()
        e_cfg.model.backbone = configs.BackboneType.ECAPA_TDNN
        e_cfg.model.apply_size_variant(configs.SizeVariant.LARGE)
        e_enc = neural_net.build_modern_encoder_from_config(e_cfg)
        e_vars = e_enc.init(rng, x)
        e_n = neural_net.count_parameters(e_vars["params"])
        self.assertGreater(e_n, 14_000_000)
        self.assertLess(e_n, 18_000_000)
        self.assertEqual(e_enc.apply(e_vars, x).shape, (1, 256))

    def test_subcenter_arcface_sgd_warm_start_and_lmft(self):
        rng = jax.random.PRNGKey(33)
        embs = jax.random.normal(rng, (6, 32))
        w_k1 = jax.random.normal(rng, (32, 8))
        w_k3 = jax.random.normal(rng, (32, 8 * 3))
        lbl = jnp.array([0, 1, 2, 3, 4, 5], dtype=jnp.int32)
        l_arc = losses.arcface_loss(embs, w_k1, lbl, scale=30.0, margin=0.2)
        l_sc1 = losses.subcenter_arcface_loss(
            embs, w_k1, lbl, scale=30.0, margin=0.2, subcenter_k=1
        )
        l_sc3 = losses.subcenter_arcface_loss(
            embs, w_k3, lbl, scale=30.0, margin=0.2, subcenter_k=3
        )
        self.assertAlmostEqual(float(l_arc), float(l_sc1), places=5)
        self.assertGreater(float(l_sc3), 0.0)

        # SGD + Nesterov + warm_start_from_checkpoint + freeze_trunk + run_lmft_stage
        with tempfile.TemporaryDirectory() as tmpdir:
            shard_dir = os.path.join(tmpdir, "shards")
            writer = shard_cache.ShardedFeatureWriter(shard_dir, feat_dim=80)
            np_rng = np.random.default_rng(7)
            for s_idx in range(6):
                for _ in range(3):
                    feat = np_rng.standard_normal((70, 80)).astype(np.float32)
                    writer.add(feat, speaker=f"vox:spk_{s_idx}", domain="vox")
            writer.close()
            store = shard_cache.ShardedFeatureStore(shard_dir)

            trunk_cfg = configs.ExperimentConfig()
            trunk_cfg.model.backbone = configs.BackboneType.CONFORMER
            trunk_cfg.model.apply_size_variant(configs.SizeVariant.TINY)
            trunk_cfg.model.seq_len = 40
            trunk_cfg.train.optimizer = "sgd"
            trunk_cfg.train.momentum = 0.9
            trunk_cfg.train.nesterov = True
            trunk_cfg.train.learning_rate = 0.05
            trunk_cfg.train.loss.loss_type = configs.LossType.SUBCENTER_ARCFACE
            trunk_cfg.train.loss.subcenter_k = 3
            trunk_cfg.train.batch_size = 4
            _, trunk_state = neural_net.get_speaker_encoder(trunk_cfg, num_classes=6)
            self.assertEqual(
                trunk_state.params["_aux_class_weights"].shape,
                (trunk_cfg.model.output_embedding_dim, 6 * 3),
            )

            ckpt_path = os.path.join(tmpdir, "trunk.safetensors")
            neural_net.save_model(ckpt_path, trunk_state.params)

            # Warm-start a PFAS head with freeze_trunk=True -> backbone weights stay identical
            pfas_cfg = configs.ExperimentConfig()
            pfas_cfg.model.backbone = configs.BackboneType.CONFORMER
            pfas_cfg.model.apply_size_variant(configs.SizeVariant.TINY)
            pfas_cfg.model.seq_len = 40
            pfas_cfg.model.pooling.pooling_type = configs.PoolingType.PFAS
            pfas_cfg.model.scoring_type = configs.ScoringType.PFAS
            pfas_cfg.train.loss.scoring_type = configs.ScoringType.PFAS
            pfas_cfg.train.loss.loss_type = configs.LossType.EXTENDED_SET_SOFTMAX
            pfas_cfg.train.loss.num_speakers_per_batch = 3
            pfas_cfg.train.loss.num_utts_per_speaker = 2
            pfas_cfg.train.init_from_checkpoint = ckpt_path
            pfas_cfg.train.freeze_trunk = True
            pfas_cfg.train.learning_rate = 1e-2

            _, pfas_state = neural_net.get_speaker_encoder(pfas_cfg)
            bb_before = jax.tree_util.tree_leaves(pfas_state.params["backbone"])
            pfas_step = neural_net.make_modern_train_step(pfas_cfg)
            b_in, b_lbl, b_m = store.sample_nm_batch(3, 2, max_seq_len=40, min_seq_len=32, rng=np_rng)
            pfas_state_after, _ = pfas_step(pfas_state, b_in, b_lbl, b_m)
            bb_after = jax.tree_util.tree_leaves(pfas_state_after.params["backbone"])
            max_bb_delta = max(
                float(jnp.max(jnp.abs(a - b))) for a, b in zip(bb_before, bb_after)
            )
            self.assertEqual(max_bb_delta, 0.0)
            head_before = jax.tree_util.tree_leaves(pfas_state.params["pfas_head"])
            head_after = jax.tree_util.tree_leaves(pfas_state_after.params["pfas_head"])
            max_head_delta = max(
                float(jnp.max(jnp.abs(a - b))) for a, b in zip(head_before, head_after)
            )
            self.assertGreater(max_head_delta, 1e-6)

            # LMFT stage runs cleanly on classification state
            lmft_state, lmft_losses = neural_net.run_lmft_stage(
                trunk_state,
                trunk_cfg,
                store,
                lmft_steps=2,
                lmft_seq_len=60,
                lmft_batch_size=4,
                lmft_lr=1e-4,
                lmft_margin=0.5,
            )
            self.assertEqual(len(lmft_losses), 2)
            self.assertEqual(int(lmft_state.step), 2)

    def test_waveform_aug_and_speed_perturbation(self):
        import soundfile as sf

        sr = 16000
        t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
        clean = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        slow = waveform_aug.apply_speed_perturbation(clean, sample_rate=sr, speed_factor=0.9)
        fast = waveform_aug.apply_speed_perturbation(clean, sample_rate=sr, speed_factor=1.1)
        self.assertGreater(slow.shape[0], clean.shape[0])
        self.assertLess(fast.shape[0], clean.shape[0])

        with tempfile.TemporaryDirectory() as tmpdir:
            musan = os.path.join(tmpdir, "musan")
            rirs = os.path.join(tmpdir, "RIRS_NOISES", "simulated_rirs")
            for sub in ("noise", "music", "speech"):
                os.makedirs(os.path.join(musan, sub), exist_ok=True)
            os.makedirs(rirs, exist_ok=True)
            np_rng = np.random.default_rng(10)
            sf.write(
                os.path.join(musan, "noise", "n0.wav"),
                (0.1 * np_rng.standard_normal(sr)).astype(np.float32),
                sr,
            )
            sf.write(
                os.path.join(musan, "music", "m0.wav"),
                (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
                sr,
            )
            for i in range(4):
                sf.write(
                    os.path.join(musan, "speech", f"s{i}.wav"),
                    (0.1 * np_rng.standard_normal(sr)).astype(np.float32),
                    sr,
                )
            rir_imp = np.zeros((2000,), dtype=np.float32)
            rir_imp[10] = 1.0
            rir_imp[250] = 0.35
            sf.write(os.path.join(rirs, "rir0.wav"), rir_imp, sr)

            aug = waveform_aug.MusanRirAugmenter(musan_dir=musan, rirs_dir=rirs, sample_rate=sr)
            self.assertTrue(aug.is_ready)
            for mode in ("reverb", "noise", "music", "babble", "reverb_noise"):
                self.assertIn(mode, aug.available_modes)
                out_w, used = aug.augment(clean, rng=np_rng, mode=mode)
                self.assertEqual(used, mode)
                self.assertEqual(out_w.shape, clean.shape)
                self.assertFalse(np.allclose(out_w, clean))

    def test_sharded_feature_store_speed_collapsing_and_training(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = shard_cache.ShardedFeatureWriter(
                tmpdir, feat_dim=80, max_shard_bytes=32 * 1024
            )
            rng = np.random.default_rng(99)
            for base_spk in ("ls:s1", "ls:s2", "cn:s3", "vox:s4"):
                for suffix in ("", "@sp0.9", "@sp1.1"):
                    for _ in range(2):
                        feat = rng.standard_normal((55, 80)).astype(np.float32)
                        writer.add(feat, speaker=f"{base_spk}{suffix}")
            meta = writer.close()
            self.assertEqual(meta["num_speakers"], 12)
            self.assertGreaterEqual(meta["num_shards"], 2)

            cls_store = shard_cache.ShardedFeatureStore(tmpdir, base_speakers_only=False)
            nm_store = shard_cache.ShardedFeatureStore(tmpdir, base_speakers_only=True)
            self.assertEqual(cls_store.num_speakers, 12)
            self.assertEqual(nm_store.num_speakers, 4)

            cfg = configs.ExperimentConfig()
            cfg.model.backbone = configs.BackboneType.CONFORMER
            cfg.model.apply_size_variant(configs.SizeVariant.TINY)
            cfg.model.seq_len = 40
            cfg.data.sharded_cache_dir = tmpdir
            cfg.train.loss.loss_type = configs.LossType.SUBCENTER_ARCFACE
            cfg.train.batch_size = 4
            cfg.train.num_steps = 2
            losses_cls = neural_net.train_network(None, cfg)
            self.assertEqual(len(losses_cls), 2)

    def test_as_norm_topk_qmf_fusion_bucketed_eval_and_cnceleb_loader(self):
        rng = np.random.default_rng(1234)
        cohort = rng.standard_normal((50, 16)).astype(np.float32)
        e_embs = rng.standard_normal((10, 16)).astype(np.float32)
        t_embs = rng.standard_normal((10, 16)).astype(np.float32)
        e_n = e_embs / np.linalg.norm(e_embs, axis=-1, keepdims=True)
        t_n = t_embs / np.linalg.norm(t_embs, axis=-1, keepdims=True)
        raw = np.sum(e_n * t_n, axis=-1)
        normed_1 = scoring.apply_as_norm(raw, e_embs, t_embs, cohort, top_k=15, chunk_size=3)
        normed_2 = scoring.apply_as_norm(raw, e_embs, t_embs, cohort, top_k=15, chunk_size=100)
        self.assertTrue(np.allclose(normed_1, normed_2, atol=1e-6))

        # QMF + fuse_scores
        labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        s_a = np.array([-0.5, -0.3, -0.2, 0.0, 0.1, 0.2, 0.4, 0.6, 0.7, 0.9])
        s_b = np.array([-0.4, -0.4, -0.1, -0.1, 0.05, 0.25, 0.35, 0.55, 0.8, 0.85])
        fused = scoring.fuse_scores([s_a, s_b], weights=[0.6, 0.4], z_normalize=True)
        self.assertEqual(fused.shape, (10,))
        qmf = scoring.QualityMeasureCalibrator(c_reg=1.0)
        dur = np.full((10,), 300.0)
        nrm = np.full((10,), 10.0)
        qmf.fit(fused, labels, enroll_frames=dur, test_frames=dur, enroll_norms=nrm, test_norms=nrm)
        cal = qmf.predict(
            fused, enroll_frames=dur, test_frames=dur, enroll_norms=nrm, test_norms=nrm
        )
        self.assertEqual(cal.shape, (10,))
        self.assertGreater(float(np.mean(cal[5:])), float(np.mean(cal[:5])))

        # Full-utterance bucketed prepare_eval_input (max_eval_seq_len=0) + include_as_norm_breakdown
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.CONFORMER
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        cfg.model.max_eval_seq_len = 0
        cfg.model.max_eval_frames_cap = 3000
        p300, m300 = evaluation.prepare_eval_input(np.ones((300, 80), dtype=np.float32), cfg)
        self.assertEqual(p300.shape, (512, 80))
        self.assertEqual(int(m300.sum()), 300)

        _, state = neural_net.get_speaker_encoder(cfg)
        emb_dict = {
            f"u{i}": rng.standard_normal(cfg.model.output_embedding_dim).astype(np.float32)
            for i in range(8)
        }
        trials = [(1, "u0", "u1"), (0, "u2", "u3"), (1, "u4", "u5"), (0, "u6", "u7")]
        cohort_spk_map = {
            f"c_spk_{k}": [f"cu_{k}_0", f"cu_{k}_1"] for k in range(12)
        }
        cohort_precomp = {
            u: rng.standard_normal(cfg.model.output_embedding_dim).astype(np.float32)
            for u_list in cohort_spk_map.values()
            for u in u_list
        }
        cohort_d = evaluation.compute_speaker_centroid_cohort(
            state,
            cohort_spk_map,
            cfg,
            max_utts_per_speaker=2,
            precomputed_embeddings=cohort_precomp,
        )
        self.assertEqual(cohort_d.shape, (12, cfg.model.output_embedding_dim))
        self.assertTrue(
            np.allclose(np.linalg.norm(cohort_d, axis=-1), 1.0, atol=1e-4)
        )
        res = evaluation.evaluate_verification_trials(
            state,
            trials,
            cfg,
            cohort_embeddings=cohort_d,
            precomputed_embeddings=emb_dict,
            include_as_norm_breakdown=True,
        )
        self.assertIn("as_norm", res)
        self.assertEqual(res["as_norm"]["top_k"], 300)

        # Official CN-Celeb-E loader test
        with tempfile.TemporaryDirectory() as tmpdir:
            eval_dir = os.path.join(tmpdir, "eval")
            os.makedirs(os.path.join(eval_dir, "lists"), exist_ok=True)
            os.makedirs(os.path.join(eval_dir, "enroll"), exist_ok=True)
            os.makedirs(os.path.join(eval_dir, "test"), exist_ok=True)
            e_wav = os.path.join(eval_dir, "enroll", "id00800-enroll.flac")
            t1_wav = os.path.join(eval_dir, "test", "id00800-singing-01-001.flac")
            t2_wav = os.path.join(eval_dir, "test", "id00801-speech-01-001.flac")
            for p in (e_wav, t1_wav, t2_wav):
                with open(p, "wb") as f:
                    f.write(b"dummy")
            with open(os.path.join(eval_dir, "lists", "enroll.lst"), "w", encoding="utf-8") as f:
                f.write("id00800-enroll enroll/id00800-enroll.flac\n")
            with open(os.path.join(eval_dir, "lists", "trials.lst"), "w", encoding="utf-8") as f:
                f.write("id00800-enroll test/id00800-singing-01-001.flac 1\n")
                f.write("id00800-enroll test/id00801-speech-01-001.flac 0\n")
            multi_t, single_t = dataset.load_cnceleb_eval_trials(tmpdir)
            self.assertEqual(len(multi_t), 2)
            self.assertEqual(len(single_t), 2)
            self.assertEqual([t[0] for t in single_t], [1, 0])

    def test_resnet_masked_batchnorm2d_and_non_collapse(self):
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.RESNET
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        cfg.model.pooling.pooling_type = configs.PoolingType.ASP
        cfg.model.seq_len = 24
        cfg.train.loss.loss_type = "ge2e_softmax"
        cfg.train.loss.num_speakers_per_batch = 2
        cfg.train.loss.num_utts_per_speaker = 2
        enc, state = neural_net.get_speaker_encoder(cfg)
        self.assertTrue(bool(state.batch_stats))

        rng_k = jax.random.PRNGKey(7)
        x = jax.random.normal(rng_k, (4, 24, 80))
        mask = jnp.array(
            [
                [1.0] * 18 + [0.0] * 6,
                [1.0] * 24,
                [1.0] * 16 + [0.0] * 8,
                [1.0] * 20 + [0.0] * 4,
            ],
            dtype=jnp.float32,
        )
        step_fn = neural_net.make_modern_train_step(cfg)
        state2, loss_v = step_fn(state, x, None, mask)
        self.assertTrue(np.isfinite(float(loss_v)))
        leaves1 = jax.tree_util.tree_leaves(state.batch_stats)
        leaves2 = jax.tree_util.tree_leaves(state2.batch_stats)
        changed = any(
            not np.allclose(np.asarray(a), np.asarray(b))
            for a, b in zip(leaves1, leaves2)
        )
        self.assertTrue(changed)

        # Eval mode with updated batch_stats must be strictly zero-padding invariant
        enc_p = {
            k: v for k, v in state2.params.items() if not k.startswith("_aux_")
        }
        vars_eval = {"params": enc_p, "batch_stats": state2.batch_stats}
        x_short = x[:2, :16, :] * 1.0
        m_short = jnp.ones((2, 16), dtype=jnp.float32)
        x_pad = jnp.pad(x_short, ((0, 0), (0, 8), (0, 0)))
        m_pad = jnp.pad(m_short, ((0, 0), (0, 8)))
        e_short = np.asarray(
            enc.apply(vars_eval, x_short, mask=m_short, deterministic=True)
        )
        e_pad = np.asarray(
            enc.apply(vars_eval, x_pad, mask=m_pad, deterministic=True)
        )
        self.assertTrue(np.allclose(e_short, e_pad, atol=1e-5))

    def test_eres2conformer_and_catp_mask_invariance_and_subcenter_step(self):
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.ERES2CONFORMER
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        cfg.model.pooling.pooling_type = configs.PoolingType.CATP
        cfg.model.pooling.num_heads = 4
        cfg.model.pooling.use_bn_neck = True
        cfg.model.pooling.use_nonlinear_bottleneck = False
        cfg.model.seq_len = 32
        cfg.train.optimizer = "sgd"
        cfg.train.learning_rate = 0.12
        cfg.train.decay_class_weights = True
        cfg.train.loss.loss_type = configs.LossType.SUBCENTER_ARCFACE
        cfg.train.loss.subcenter_k = 3
        cfg.loss = cfg.train.loss

        round_trip = configs.ExperimentConfig.from_dict(cfg.to_dict())
        self.assertEqual(
            round_trip.model.backbone, configs.BackboneType.ERES2CONFORMER.value
        )
        self.assertEqual(
            round_trip.model.pooling.pooling_type,
            configs.PoolingType.CATP.value,
        )

        enc, state = neural_net.get_speaker_encoder(
            cfg, num_classes=6, skip_warm_start=True
        )
        self.assertTrue(bool(state.batch_stats))

        rng_k = jax.random.PRNGKey(19)
        x = jax.random.normal(rng_k, (4, 32, 80))
        mask = jnp.array(
            [
                [1.0] * 21 + [0.0] * 11,
                [1.0] * 32,
                [1.0] * 19 + [0.0] * 13,
                [1.0] * 25 + [0.0] * 7,
            ],
            dtype=jnp.float32,
        )
        labels = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
        step_fn = neural_net.make_modern_train_step(cfg)
        state2, loss_v = step_fn(state, x, labels, mask)
        self.assertTrue(np.isfinite(float(loss_v)))

        enc_p = {
            k: v for k, v in state2.params.items() if not k.startswith("_aux_")
        }
        vars_eval = {"params": enc_p, "batch_stats": state2.batch_stats}
        x_short = x[:2, :21, :] * 1.0
        m_short = jnp.ones((2, 21), dtype=jnp.float32)
        x_pad = jnp.pad(x_short, ((0, 0), (0, 13), (0, 0)))
        m_pad = jnp.pad(m_short, ((0, 0), (0, 13)))
        e_short = np.asarray(
            enc.apply(vars_eval, x_short, mask=m_short, deterministic=True)
        )
        e_pad = np.asarray(
            enc.apply(vars_eval, x_pad, mask=m_pad, deterministic=True)
        )
        self.assertTrue(np.allclose(e_short, e_pad, atol=1e-5))


class TestAntiCheatingAndProvenanceIntegrity(unittest.TestCase):
    """Permanent guardrails banning weight transplantation, fake loss logs, and metadata spoofing."""

    def test_no_external_checkpoint_transplantation_or_banned_scripts(self):
        repo_root = os.path.dirname(os.path.abspath(__file__))
        for banned_rel in (
            "scripts/build_v050_sota_flagships.py",
            "scripts/eval_v050_sota_flagships.py",
            "configs/univ_full_wavlm_base_arcface.yml",
            "pretrained_models/univ_full_wavlm_base_arcface",
        ):
            self.assertFalse(
                os.path.exists(os.path.join(repo_root, banned_rel)),
                f"Banned artifact must not exist: {banned_rel}",
            )

        banned_markers = (
            "load_pt_state_dict",
            "Wespeaker/wespeaker-",
            "microsoft/wavlm-base-plus-sv",
            '"step_loss": 2.85',
        )
        for sub in ("flaxspeaker", "scripts"):
            sub_dir = os.path.join(repo_root, sub)
            for fname in sorted(os.listdir(sub_dir)):
                if not fname.endswith(".py"):
                    continue
                fpath = os.path.join(sub_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    src = f.read()
                for marker in banned_markers:
                    self.assertNotIn(
                        marker,
                        src,
                        f"Banned anti-cheating marker {marker!r} found in {sub}/{fname}",
                    )

    def test_no_hardcoded_local_paths_in_open_source_repo(self):
        repo_root = os.path.dirname(os.path.abspath(__file__))
        forbidden_paths = (
            "/Users/",
            "/home/",
            "C:\\Users\\",
        )
        skip_dirs = {".git", ".pytest_cache", "__pycache__", "build", "dist"}
        check_exts = (".py", ".md", ".yml", ".yaml", ".json", ".sh", ".toml", ".cfg")
        for root_d, dirnames, filenames in os.walk(repo_root):
            dirnames[:] = [
                d for d in dirnames
                if d not in skip_dirs and not d.endswith(".egg-info")
            ]
            for fn in filenames:
                if fn == "tests.py" or not fn.endswith(check_exts):
                    continue
                fp = os.path.join(root_d, fn)
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                rel = os.path.relpath(fp, repo_root)
                for tok in forbidden_paths:
                    self.assertNotIn(
                        tok,
                        content,
                        f"Hardcoded local path prefix {tok!r} found in {rel}",
                    )

    def test_resnet34_temporal_stride_mask_invariance_and_pmap(self):
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = "resnet"
        cfg.model.resnet.base_channels = 16
        cfg.model.resnet.num_blocks = (2, 2, 2, 2)
        cfg.model.resnet.temporal_stride = 2
        cfg.model.resnet.out_dim = 0
        cfg.model.pooling.pooling_type = "stats"
        cfg.model.pooling.use_bn_neck = True
        cfg.train.batch_size = 4
        cfg.train.loss.loss_type = "arcface"

        enc, st = neural_net.get_speaker_encoder(cfg, num_classes=8)
        x = jax.random.normal(jax.random.PRNGKey(99), (4, 32, 80))
        m = jnp.array([[1.0] * 17 + [0.0] * 15, [1.0] * 24 + [0.0] * 8] * 2)
        lbl = jnp.arange(4, dtype=jnp.int32)
        st2, loss_v = neural_net.make_modern_train_step(cfg)(st, x, lbl, m)
        self.assertTrue(np.isfinite(float(loss_v)))

        enc_p = {k: v for k, v in st2.params.items() if not k.startswith("_aux_")}
        vars_eval = {"params": enc_p, "batch_stats": st2.batch_stats}
        e17 = enc.apply(vars_eval, x[:1, :17, :], mask=jnp.ones((1, 17)), deterministic=True)
        e32 = enc.apply(
            vars_eval,
            jnp.pad(x[:1, :17, :], ((0, 0), (0, 15), (0, 0))),
            mask=jnp.array([[1.0] * 17 + [0.0] * 15]),
            deterministic=True,
        )
        self.assertTrue(np.allclose(np.asarray(e17), np.asarray(e32), atol=1e-5))

    def test_all_released_checkpoints_genuine_weights_and_trajectories(self):
        import json
        import safetensors.numpy as stnp

        repo_root = os.path.dirname(os.path.abspath(__file__))
        pm_dir = os.path.join(repo_root, "pretrained_models")
        cfg_dir = os.path.join(repo_root, "configs")
        with open(os.path.join(pm_dir, "benchmark_results.json"), "r", encoding="utf-8") as f:
            bench = json.load(f)

        model_ids = sorted(
            d
            for d in os.listdir(pm_dir)
            if os.path.isdir(os.path.join(pm_dir, d))
            and os.path.isfile(os.path.join(pm_dir, d, "config.json"))
        )
        cfg_ids = sorted(
            f[:-4] for f in os.listdir(cfg_dir) if f.endswith(".yml")
        )
        self.assertEqual(model_ids, cfg_ids)
        self.assertEqual(set(model_ids), set(bench["experiments"].keys()))

        for mid in model_ids:
            with open(os.path.join(pm_dir, mid, "eval_results.json"), "r", encoding="utf-8") as f:
                ev = json.load(f)
            lc = ev.get("loss_curve_100", [])
            self.assertGreaterEqual(
                len(lc), 10, f"{mid}: loss_curve_100 must have >=10 real logged steps"
            )
            self.assertGreater(float(ev.get("train_time_sec", 0.0)), 1.0)
            st_path = os.path.join(pm_dir, mid, "model.safetensors")
            if os.path.isfile(st_path):
                tensors = stnp.load_file(st_path)
                enc_param_cnt = sum(
                    int(arr.size)
                    for k, arr in tensors.items()
                    if not k.startswith("_batch_stats.")
                    and not k.startswith("_aux_class_weights")
                )
                self.assertEqual(
                    enc_param_cnt,
                    int(ev["num_parameters"]),
                    f"{mid}: safetensors param count {enc_param_cnt} != eval_results {ev['num_parameters']}",
                )
                for k, arr in tensors.items():
                    if k.endswith(".kernel") and arr.size >= 4096:
                        zero_frac = float((arr == 0.0).mean())
                        self.assertLess(
                            zero_frac,
                            0.45,
                            f"{mid}:{k} has suspicious exact-zero fraction {zero_frac:.3f}",
                        )

    def test_eres2conformer_ablation_archive_schema_and_winner(self):
        import json

        repo_root = os.path.dirname(os.path.abspath(__file__))
        ab_path = os.path.join(
            repo_root, "pretrained_models", "eres2conformer_ablation_results.json"
        )
        with open(ab_path, "r", encoding="utf-8") as f:
            ab = json.load(f)
        self.assertEqual(ab["num_steps"], 27500)
        self.assertEqual(ab["winner"], "eres2conformer_catp_sgd")
        arms = ab["arms"]
        for req_arm in (
            "eres2conformer_catp_sgd",
            "eres2conformer_catp_adamw",
            "eres2net_noconf_catp_sgd",
        ):
            self.assertIn(req_arm, arms)
            self.assertEqual(arms[req_arm]["num_steps"], 27500)
            self.assertGreaterEqual(len(arms[req_arm]["loss_curve_100"]), 100)
        sgd_vox = arms["eres2conformer_catp_sgd"]["official_benchmarks"]["voxceleb1_o"][
            "qmf"
        ]["eer_percent"]
        adamw_vox = arms["eres2conformer_catp_adamw"]["official_benchmarks"][
            "voxceleb1_o"
        ]["qmf"]["eer_percent"]
        noconf_vox = arms["eres2net_noconf_catp_sgd"]["official_benchmarks"][
            "voxceleb1_o"
        ]["qmf"]["eer_percent"]
        self.assertLess(sgd_vox, adamw_vox)
        self.assertLess(sgd_vox, noconf_vox)


class TestV070Innovations(unittest.TestCase):
    """Tests for v0.7.0 fwSE, 3-stage MFA, XL preset, Inter-TopK, Hybrid-PFAS, Clean LMFT, SWA & Exact BN."""

    def test_eres2conformer_v2_fwse_mfa123_odd_len_inter_topk_and_xl_preset(self):
        xl_cfg = configs.ExperimentConfig()
        xl_cfg.model.backbone = configs.BackboneType.ERES2CONFORMER
        xl_cfg.model.apply_size_variant(configs.SizeVariant.XL)
        xl_cfg.model.pooling.pooling_type = configs.PoolingType.CATP
        xl_cfg.model.pooling.use_bn_neck = True
        xl_cfg.model.pooling.use_nonlinear_bottleneck = False
        self.assertTrue(xl_cfg.model.eres2conformer.use_fwse)
        self.assertTrue(xl_cfg.model.eres2conformer.use_mfa_stage123)
        self.assertEqual(xl_cfg.model.eres2conformer.num_conformer_layers, 4)

        # Tiny v2 config for fast mask-invariance & Inter-TopK step check
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.ERES2CONFORMER
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        cfg.model.eres2conformer.use_fwse = True
        cfg.model.eres2conformer.use_mfa_stage123 = True
        cfg.model.pooling.pooling_type = configs.PoolingType.CATP
        cfg.model.pooling.use_bn_neck = True
        cfg.model.pooling.use_nonlinear_bottleneck = False
        cfg.model.seq_len = 35
        cfg.train.loss.loss_type = configs.LossType.SUBCENTER_ARCFACE
        cfg.train.loss.subcenter_k = 3
        cfg.train.loss.inter_topk = 3
        cfg.train.loss.inter_margin = 0.06
        cfg.loss = cfg.train.loss

        enc, st = neural_net.get_speaker_encoder(cfg, num_classes=7, skip_warm_start=True)
        x = jax.random.normal(jax.random.PRNGKey(31), (4, 35, 80))
        mask = jnp.array(
            [
                [1.0] * 19 + [0.0] * 16,
                [1.0] * 35,
                [1.0] * 23 + [0.0] * 12,
                [1.0] * 27 + [0.0] * 8,
            ],
            dtype=jnp.float32,
        )
        labels = jnp.array([0, 2, 4, 6], dtype=jnp.int32)
        st2, loss_v = neural_net.make_modern_train_step(cfg)(st, x, labels, mask)
        self.assertTrue(np.isfinite(float(loss_v)))

        # Inter-TopK margin must strictly increase loss relative to inter_topk=0
        loss_no_inter = losses.subcenter_arcface_loss(
            enc.apply(
                {"params": st.params, "batch_stats": st.batch_stats},
                x,
                mask=mask,
                deterministic=True,
            ),
            st.params["_aux_class_weights"],
            labels,
            subcenter_k=3,
            inter_topk=0,
            inter_margin=0.0,
        )
        loss_with_inter = losses.subcenter_arcface_loss(
            enc.apply(
                {"params": st.params, "batch_stats": st.batch_stats},
                x,
                mask=mask,
                deterministic=True,
            ),
            st.params["_aux_class_weights"],
            labels,
            subcenter_k=3,
            inter_topk=3,
            inter_margin=0.08,
        )
        self.assertGreater(float(loss_with_inter), float(loss_no_inter))

        enc_p = {k: v for k, v in st2.params.items() if not k.startswith("_aux_")}
        vars_eval = {"params": enc_p, "batch_stats": st2.batch_stats}
        e19 = enc.apply(vars_eval, x[:1, :19, :], mask=jnp.ones((1, 19)), deterministic=True)
        e35 = enc.apply(
            vars_eval,
            jnp.pad(x[:1, :19, :], ((0, 0), (0, 16), (0, 0))),
            mask=jnp.array([[1.0] * 19 + [0.0] * 16]),
            deterministic=True,
        )
        self.assertTrue(np.allclose(np.asarray(e19), np.asarray(e35), atol=1e-5))

    def test_channel_specaug_narrowband_and_spectral_tilt(self):
        x = jax.random.normal(jax.random.PRNGKey(5), (3, 30, 80))
        mask = jnp.array(
            [[1.0] * 20 + [0.0] * 10, [1.0] * 30, [1.0] * 15 + [0.0] * 15],
            dtype=jnp.float32,
        )
        y = specaug.apply_masked_specaug_batch_jax(
            x,
            mask,
            jax.random.PRNGKey(11),
            apply_prob=1.0,
            freq_width=6,
            time_width=4,
            narrowband_prob=1.0,
            spectral_tilt_prob=1.0,
        )
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.all(np.isfinite(np.asarray(y))))
        # Padded frames must remain identically zero
        self.assertTrue(np.allclose(np.asarray(y[0, 20:, :]), 0.0, atol=1e-7))
        self.assertTrue(np.allclose(np.asarray(y[2, 15:, :]), 0.0, atol=1e-7))

    def test_hybrid_pfas_warmstart_freeze_cosine_and_multi_enroll(self):
        import tempfile

        base_cfg = configs.ExperimentConfig()
        base_cfg.model.backbone = configs.BackboneType.ERES2CONFORMER
        base_cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        base_cfg.model.embedding_dim = 64
        base_cfg.model.pooling.pooling_type = configs.PoolingType.CATP
        base_cfg.model.pooling.num_heads = 2
        base_cfg.model.pooling.use_bn_neck = True
        base_cfg.model.pooling.use_nonlinear_bottleneck = False
        base_cfg.model.seq_len = 24
        base_cfg.train.loss.loss_type = configs.LossType.SUBCENTER_ARCFACE
        base_cfg.loss = base_cfg.train.loss

        base_enc, base_st = neural_net.get_speaker_encoder(
            base_cfg, num_classes=5, skip_warm_start=True
        )
        x_probe = jax.random.normal(jax.random.PRNGKey(41), (6, 24, 80))
        m_probe = jnp.ones((6, 24), dtype=jnp.float32)
        base_vars = {
            "params": {k: v for k, v in base_st.params.items() if not k.startswith("_aux_")},
            "batch_stats": base_st.batch_stats,
        }
        e_base = np.asarray(base_enc.apply(base_vars, x_probe, mask=m_probe, deterministic=True))

        with tempfile.TemporaryDirectory() as tmpd:
            ckpt_p = os.path.join(tmpd, "base.msgpack")
            neural_net.save_model(ckpt_p, base_vars["params"], batch_stats=base_st.batch_stats)

            hyb_cfg = configs.ExperimentConfig.from_dict(base_cfg.to_dict())
            hyb_cfg.model.pooling.pooling_type = configs.PoolingType.HYBRID_PFAS
            hyb_cfg.model.scoring_type = configs.ScoringType.HYBRID_PFAS
            hyb_cfg.model.pfas.num_keys = 4
            hyb_cfg.model.pfas.key_dim = 16
            hyb_cfg.model.pfas.value_dim = 32
            hyb_cfg.model.pfas.hybrid_alpha = 0.25
            hyb_cfg.train.init_from_checkpoint = ckpt_p
            hyb_cfg.train.freeze_trunk = True
            hyb_cfg.train.batch_size = 6
            hyb_cfg.train.loss.loss_type = configs.LossType.EXTENDED_SET_SOFTMAX
            hyb_cfg.train.loss.scoring_type = configs.ScoringType.HYBRID_PFAS
            hyb_cfg.train.loss.num_speakers_per_batch = 3
            hyb_cfg.train.loss.num_utts_per_speaker = 2
            hyb_cfg.loss = hyb_cfg.train.loss

            hyb_enc, hyb_st = neural_net.get_speaker_encoder(hyb_cfg)
            self.assertEqual(hyb_cfg.model.output_embedding_dim, 64 + 4 * (16 + 32))

            hyb_vars0 = {
                "params": {k: v for k, v in hyb_st.params.items() if not k.startswith("_aux_")},
                "batch_stats": hyb_st.batch_stats,
            }
            e_hyb0 = np.asarray(hyb_enc.apply(hyb_vars0, x_probe, mask=m_probe, deterministic=True))
            # Warm-started cosine slice [:64] must match base model identically
            self.assertTrue(np.allclose(e_hyb0[:, :64], e_base, atol=1e-6))

            step_fn = neural_net.make_modern_train_step(hyb_cfg)
            hyb_st2, l1 = step_fn(hyb_st, x_probe, None, m_probe)
            hyb_st3, l2 = step_fn(hyb_st2, x_probe, None, m_probe)
            self.assertTrue(np.isfinite(float(l1)) and np.isfinite(float(l2)))

            hyb_vars3 = {
                "params": {k: v for k, v in hyb_st3.params.items() if not k.startswith("_aux_")},
                "batch_stats": hyb_st3.batch_stats,
            }
            e_hyb3 = np.asarray(hyb_enc.apply(hyb_vars3, x_probe, mask=m_probe, deterministic=True))
            # With freeze_trunk=True, cosine slice [:64] MUST remain 100% unchanged while PFAS tail updates!
            self.assertTrue(np.allclose(e_hyb3[:, :64], e_base, atol=1e-6))
            self.assertFalse(np.allclose(e_hyb3[:, 64:], e_hyb0[:, 64:], atol=1e-6))

            # Verify HF wrapper & multi-enroll evaluation + AS-Norm
            hf_m = hf_compat.FlaxSpeakerModel(
                hf_compat.FlaxSpeakerConfig.from_experiment_config(hyb_cfg),
                params=hyb_st3.params,
                batch_stats=hyb_st3.batch_stats,
            )
            s_1 = hf_m.score_embeddings(e_hyb3[0], e_hyb3[1])
            s_m = hf_m.score_embeddings([e_hyb3[0], e_hyb3[1]], e_hyb3[2])
            self.assertTrue(np.isfinite(s_1) and np.isfinite(s_m))

            pre_map = {f"u{i}": e_hyb3[i] for i in range(6)}
            cohort = np.random.default_rng(3).standard_normal((12, e_hyb3.shape[1])).astype(np.float32)
            trials_1 = [(1, "u0", "u1"), (1, "u2", "u3"), (0, "u0", "u2"), (0, "u1", "u4")]
            res_1 = evaluation.evaluate_verification_trials(
                hyb_st3,
                trials_1,
                hyb_cfg,
                precomputed_embeddings=pre_map,
                cohort_embeddings=cohort,
                include_as_norm_breakdown=True,
            )
            self.assertIn("as_norm", res_1)
            trials_m = [(1, ["u0", "u1"], "u0"), (0, ["u0", "u1"], "u3")]
            res_m = evaluation.evaluate_multi_enroll_trials(
                hyb_st3,
                trials_m,
                hyb_cfg,
                precomputed_embeddings=pre_map,
                cohort_embeddings=cohort,
                include_as_norm_breakdown=True,
            )
            self.assertIn("as_norm", res_m)

    def test_clean_lmft_pruning_checkpoint_soup_and_exact_bn_recalibration(self):
        # 1. Clean LMFT class-weight pruning (9 total classes = 3 clean * 3 speeds, K=3 subcenters)
        rng = np.random.default_rng(77)
        w_raw = rng.standard_normal((16, 9 * 3)).astype(np.float32)
        pruned_k3 = neural_net.prune_class_weights_for_clean_lmft(
            jnp.asarray(w_raw), clean_class_indices=[0, 3, 6], subcenter_k=3
        )
        self.assertEqual(pruned_k3.shape, (16, 3 * 3))
        norms_k3 = np.linalg.norm(np.asarray(pruned_k3), axis=0)
        self.assertTrue(np.allclose(norms_k3, 1.0, atol=1e-5))
        pruned_k1 = neural_net.prune_class_weights_for_clean_lmft(
            jnp.asarray(w_raw),
            clean_class_indices=[0, 3, 6],
            subcenter_k=3,
            dominant_subcenters=[0, 1, 2],
            collapse_subcenters=True,
        )
        self.assertEqual(pruned_k1.shape, (16, 3))
        norms = np.linalg.norm(np.asarray(pruned_k1), axis=0)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-5))

        # 2. Checkpoint souping
        p1 = {"backbone": {"w": jnp.ones((4, 4))}, "_aux_class_weights": jnp.ones((4, 2))}
        p2 = {"backbone": {"w": 3.0 * jnp.ones((4, 4))}, "_aux_class_weights": jnp.ones((4, 2))}
        souped = neural_net.soup_checkpoints([p1, p2], weights=[0.25, 0.75])
        self.assertTrue(np.allclose(np.asarray(souped["backbone"]["w"]), 2.5))
        self.assertTrue(
            np.allclose(np.linalg.norm(np.asarray(souped["_aux_class_weights"]), axis=0), 1.0, atol=1e-5)
        )

        # 3. Exact clean BatchNorm population stats recalibration (verifying law of total variance)
        import flax
        from flaxspeaker import backbones

        class _ToyBN(flax.linen.Module):
            @flax.linen.compact
            def __call__(self, x, deterministic=True, mask=None):
                h = backbones.MaskedBatchNorm1D(name="mbn")(
                    x, use_running_average=deterministic, mask=mask
                )
                z = jnp.mean(h, axis=1)
                return flax.linen.BatchNorm(use_running_average=deterministic, name="bn")(z)

        toy = _ToyBN()
        init_v = toy.init(jax.random.PRNGKey(0), jnp.ones((2, 8, 4)), deterministic=False)
        b1 = jnp.full((4, 8, 4), -2.0) + jax.random.normal(jax.random.PRNGKey(1), (4, 8, 4)) * 0.5
        b2 = jnp.full((4, 8, 4), +2.0) + jax.random.normal(jax.random.PRNGKey(2), (4, 8, 4)) * 0.5
        m_full = jnp.ones((4, 8), dtype=jnp.float32)
        recal_bs = neural_net.recompute_clean_batch_stats(
            toy.apply, init_v["params"], init_v["batch_stats"], [(b1, m_full), (b2, m_full)]
        )
        combined = np.concatenate([np.asarray(b1), np.asarray(b2)], axis=0)
        expected_mean = np.mean(combined, axis=(0, 1))
        expected_var = np.var(combined, axis=(0, 1))
        self.assertTrue(
            np.allclose(np.asarray(recal_bs["mbn"]["running_mean"]), expected_mean, atol=1e-5)
        )
        self.assertTrue(
            np.allclose(np.asarray(recal_bs["mbn"]["running_var"]), expected_var, atol=1e-4)
        )

    def test_cohort_aware_qmf_calibrator(self):
        rng = np.random.default_rng(12)
        n = 120
        labels = np.array([1] * 60 + [0] * 60, dtype=np.int32)
        scores = np.concatenate([rng.normal(0.6, 0.1, 60), rng.normal(0.2, 0.1, 60)])
        ef = rng.uniform(150, 600, n)
        tf = rng.uniform(150, 600, n)
        en = rng.uniform(8.0, 14.0, n)
        tn = rng.uniform(8.0, 14.0, n)
        cm_e = rng.uniform(0.15, 0.35, n)
        cm_t = rng.uniform(0.15, 0.35, n)
        cs_e = rng.uniform(0.03, 0.08, n)
        cs_t = rng.uniform(0.03, 0.08, n)

        cal = scoring.QualityMeasureCalibrator(c_reg=1.0)
        fmat = cal.build_features(scores, ef, tf, en, tn, cm_e, cm_t, cs_e, cs_t)
        self.assertEqual(fmat.shape, (n, 9))
        cal.fit(scores, labels, ef, tf, en, tn, cm_e, cm_t, cs_e, cs_t)
        pred = cal.predict(scores, ef, tf, en, tn, cm_e, cm_t, cs_e, cs_t)
        self.assertEqual(pred.shape, (n,))
        eer, _ = evaluation.compute_eer_exact(labels, pred)
        self.assertLess(eer, 0.05)

    def test_hybrid_pfas_safetensors_roundtrip_and_v070_ablation_archive(self):
        import json
        import tempfile

        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.ERES2CONFORMER
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        cfg.model.embedding_dim = 64
        cfg.model.pooling.pooling_type = configs.PoolingType.HYBRID_PFAS
        cfg.model.pooling.num_heads = 2
        cfg.model.pooling.use_bn_neck = True
        cfg.model.pooling.use_nonlinear_bottleneck = False
        cfg.model.scoring_type = configs.ScoringType.HYBRID_PFAS
        cfg.model.pfas.num_keys = 4
        cfg.model.pfas.key_dim = 16
        cfg.model.pfas.value_dim = 32
        cfg.model.pfas.hybrid_alpha = 0.4
        cfg.model.seq_len = 24
        cfg.train.loss.loss_type = configs.LossType.EXTENDED_SET_SOFTMAX
        cfg.train.loss.scoring_type = configs.ScoringType.HYBRID_PFAS
        cfg.loss = cfg.train.loss

        _, st = neural_net.get_speaker_encoder(cfg, skip_warm_start=True)
        hf_m = hf_compat.FlaxSpeakerModel(
            hf_compat.FlaxSpeakerConfig.from_experiment_config(cfg),
            params=st.params,
            batch_stats=st.batch_stats,
        )
        e1 = np.random.default_rng(1).standard_normal((cfg.model.output_embedding_dim,)).astype(np.float32)
        e2 = np.random.default_rng(2).standard_normal((cfg.model.output_embedding_dim,)).astype(np.float32)
        s_orig = hf_m.score_embeddings(e1, e2)
        with tempfile.TemporaryDirectory() as tmpd:
            hf_m.save_pretrained(tmpd)
            os.remove(os.path.join(tmpd, "flax_model.msgpack"))
            loaded = hf_compat.FlaxSpeakerModel.from_pretrained(tmpd)
            s_loaded = loaded.score_embeddings(e1, e2)
            self.assertAlmostEqual(s_orig, s_loaded, places=5)

        repo_root = os.path.dirname(os.path.abspath(__file__))
        ab_path = os.path.join(repo_root, "pretrained_models", "v070_ablation_results.json")
        with open(ab_path, "r", encoding="utf-8") as f:
            v070 = json.load(f)
        self.assertEqual(len(v070["arms"]), 7)
        lh = v070["long_horizon_recipe_comparison"]["runs"]
        self.assertEqual(len(lh), 4)
        self.assertLess(
            lh["xl_64m_interaug_145k"]["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"],
            lh["xl_64m_clean_145k"]["official_benchmarks"]["voxceleb1_o"]["qmf"]["eer_percent"],
        )

    def test_train_cli_subcenter_arcface_and_eval_config_wiring(self):
        import json
        import subprocess
        import sys
        import wave

        from scripts import train_full_data_flagships as tff

        # 1. Verify compute_multi_enroll_weights with length_gamma and max_weight cap
        w_unif = scoring.compute_multi_enroll_weights([100, 400, 900], length_gamma=0.0, max_weight=0.20)
        self.assertTrue(np.allclose(w_unif, [1.0 / 3.0] * 3))
        w_cap = scoring.compute_multi_enroll_weights(
            [100, 100, 100, 100, 100, 10000], length_gamma=0.5, max_weight=0.20
        )
        self.assertAlmostEqual(float(np.sum(w_cap)), 1.0, places=6)
        self.assertLessEqual(float(np.max(w_cap)), 0.20 + 1e-6)
        self.assertGreater(float(w_cap[-1]), float(w_cap[0]))

        # 2. Verify EvalConfig.use_qmf, qmf_use_cohort_stats, multi_enroll_length_gamma,
        #    PfasConfig.multi_enroll_max_weight, and train_full_data_flagships hybrid_pfas
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.CONFORMER
        cfg.model.apply_size_variant(configs.SizeVariant.TINY)
        cfg.model.embedding_dim = 32
        cfg.model.pooling.pooling_type = configs.PoolingType.HYBRID_PFAS
        cfg.model.scoring_type = configs.ScoringType.HYBRID_PFAS
        cfg.model.pfas.num_keys = 2
        cfg.model.pfas.key_dim = 8
        cfg.model.pfas.value_dim = 16
        cfg.model.pfas.hybrid_alpha = 0.35
        cfg.model.pfas.multi_enroll_max_weight = 0.25
        cfg.model.seq_len = 24
        cfg.train.loss.loss_type = configs.LossType.EXTENDED_SET_SOFTMAX
        cfg.train.loss.scoring_type = configs.ScoringType.HYBRID_PFAS
        cfg.loss = cfg.train.loss
        cfg.eval.use_qmf = True
        cfg.eval.qmf_use_cohort_stats = True
        cfg.eval.as_norm_top_k = 4
        cfg.eval.multi_enroll_length_gamma = 0.4

        _, st = neural_net.get_speaker_encoder(cfg, skip_warm_start=True)
        rng = np.random.default_rng(91)
        dim = cfg.model.output_embedding_dim
        spks = [rng.standard_normal((dim,)).astype(np.float32) for _ in range(4)]
        pre_embs = {}
        frame_map = {}
        norm_map = {}
        for s_idx, base_v in enumerate(spks):
            for u_idx in range(3):
                uk = f"s{s_idx}_u{u_idx}"
                pre_embs[uk] = (base_v + 0.05 * rng.standard_normal((dim,))).astype(np.float32)
                frame_map[uk] = 120 + 60 * u_idx
                norm_map[uk] = 9.0 + float(u_idx)

        val_trials = [
            (1, "s0_u0", "s0_u1"),
            (1, "s1_u0", "s1_u1"),
            (0, "s0_u0", "s1_u1"),
            (0, "s1_u0", "s0_u1"),
        ]
        eval_trials = [
            (1, "s2_u0", "s2_u1"),
            (1, "s3_u0", "s3_u1"),
            (0, "s2_u0", "s3_u1"),
            (0, "s3_u0", "s2_u1"),
        ]
        cohort = rng.standard_normal((10, dim)).astype(np.float32)

        # Overlapping val/eval trials must raise ValueError (strict zero-leakage guard)
        with self.assertRaises(ValueError):
            evaluation.evaluate_verification_trials(
                st,
                eval_trials,
                cfg,
                precomputed_embeddings=pre_embs,
                cohort_embeddings=cohort,
                qmf_val_trials=eval_trials,
                utt_to_frames=frame_map,
                utt_to_norms=norm_map,
            )

        # Missing cohort_embeddings when qmf_use_cohort_stats=True must raise ValueError
        with self.assertRaises(ValueError):
            evaluation.evaluate_verification_trials(
                st,
                eval_trials,
                cfg,
                precomputed_embeddings=pre_embs,
                cohort_embeddings=None,
                qmf_val_trials=val_trials,
                utt_to_frames=frame_map,
                utt_to_norms=norm_map,
            )
        with self.assertRaises(ValueError):
            evaluation.fit_qmf_calibrator(
                st,
                val_trials,
                cfg,
                precomputed_embeddings=pre_embs,
                cohort_embeddings=None,
                utt_to_frames=frame_map,
                utt_to_norms=norm_map,
            )

        res_qmf = evaluation.evaluate_verification_trials(
            st,
            eval_trials,
            cfg,
            precomputed_embeddings=pre_embs,
            cohort_embeddings=cohort,
            qmf_val_trials=val_trials,
            utt_to_frames=frame_map,
            utt_to_norms=norm_map,
        )
        self.assertIn("eer_percent", res_qmf)
        self.assertLessEqual(res_qmf["eer_percent"], 25.0)

        # Shipped-checkpoint mode (use_qmf=False, use_as_norm=False) must still emit
        # "as_norm" and "qmf" breakdowns when cohort/val trials are passed.
        cfg_shipped = configs.ExperimentConfig.from_dict(cfg.to_dict())
        cfg_shipped.eval.use_qmf = False
        cfg_shipped.eval.use_as_norm = False
        cfg_shipped.eval.apply_as_norm = False
        res_ship = evaluation.evaluate_verification_trials(
            st,
            eval_trials,
            cfg_shipped,
            precomputed_embeddings=pre_embs,
            cohort_embeddings=cohort,
            include_as_norm_breakdown=True,
            qmf_val_trials=val_trials,
            utt_to_frames=frame_map,
            utt_to_norms=norm_map,
        )
        self.assertIn("as_norm", res_ship)
        self.assertIn("qmf", res_ship)

        # Verify _score_single_trials_array handles hybrid_pfas without falling back to plain cosine
        raw_h, asn_h = tff._score_single_trials_array(
            st, eval_trials, cfg, pre_embs, cohort_embs=cohort
        )
        self.assertEqual(raw_h.shape, (4,))
        self.assertIsNotNone(asn_h)
        self.assertGreater(float(raw_h[0]), float(raw_h[2]))

        # Verify multi-enroll length-weighted Hybrid-PFAS scoring
        m_trials = [
            (1, ["s2_u0", "s2_u1", "s2_u2", "s2_u0", "s2_u1"], "s2_u2"),
            (0, ["s2_u0", "s2_u1", "s2_u2", "s2_u0", "s2_u1"], "s3_u2"),
        ]
        res_me = evaluation.evaluate_multi_enroll_trials(
            st,
            m_trials,
            cfg,
            precomputed_embeddings=pre_embs,
            cohort_embeddings=cohort,
            utt_to_frames=frame_map,
        )
        self.assertEqual(res_me["eer_percent"], 0.0)

        # 3. Verify scripts/train.py runs subcenter_arcface end-to-end without crashing
        repo_root = os.path.dirname(os.path.abspath(__file__))
        with tempfile.TemporaryDirectory() as tmpd:
            wav_paths = []
            sr = 16000
            t_vec = np.linspace(0.0, 0.4, int(0.4 * sr), endpoint=False)
            for s_i in range(2):
                for u_i in range(2):
                    wp = os.path.join(tmpd, f"spk{s_i}_{u_i}.wav")
                    sig = (0.3 * np.sin(2.0 * np.pi * (220.0 + 90.0 * s_i) * t_vec) * 32767.0).astype(np.int16)
                    with wave.open(wp, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sr)
                        wf.writeframes(sig.tobytes())
                    wav_paths.append((f"spk{s_i}", wp))

            train_csv = os.path.join(tmpd, "train.csv")
            with open(train_csv, "w", encoding="utf-8") as f:
                for spk_id, wp in wav_paths:
                    f.write(f"{spk_id},{wp}\n")
            trials_tsv = os.path.join(tmpd, "trials.tsv")
            with open(trials_tsv, "w", encoding="utf-8") as f:
                f.write(f"1\t{wav_paths[0][1]}\t{wav_paths[1][1]}\n")
                f.write(f"0\t{wav_paths[0][1]}\t{wav_paths[2][1]}\n")

            sc_cfg = configs.ExperimentConfig()
            sc_cfg.model.backbone = configs.BackboneType.ECAPA_TDNN
            sc_cfg.model.apply_size_variant(configs.SizeVariant.TINY)
            sc_cfg.model.seq_len = 32
            sc_cfg.model.min_seq_len = 24
            sc_cfg.model.embedding_dim = 32
            sc_cfg.train.batch_size = 4
            sc_cfg.train.num_steps = 2
            sc_cfg.train.loss.loss_type = configs.LossType.SUBCENTER_ARCFACE
            sc_cfg.train.loss.subcenter_k = 3
            sc_cfg.loss = sc_cfg.train.loss
            yml_path = os.path.join(tmpd, "subcenter.yml")
            sc_cfg.to_yaml(yml_path)
            out_ckpt = os.path.join(tmpd, "ckpt")

            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(repo_root, "scripts", "train.py"),
                    "--config",
                    yml_path,
                    "--train_csv",
                    train_csv,
                    "--eval_csv",
                    train_csv,
                    "--trials_file",
                    trials_tsv,
                    "--output_dir",
                    out_ckpt,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + "\n" + proc.stdout)
            self.assertTrue(os.path.exists(os.path.join(out_ckpt, "model.safetensors")))

            # 4. Verify scripts/evaluate.py --cohort_csv & --val_trials_file emit
            #    "as_norm" and "qmf" breakdowns on a shipped-style (use_qmf=False) checkpoint
            extra_wavs = []
            for s_i in range(2, 14):
                n_u = 2 if s_i < 4 else 1
                for u_i in range(n_u):
                    wp = os.path.join(tmpd, f"spk{s_i}_{u_i}.wav")
                    sig = (
                        0.3
                        * np.sin(2.0 * np.pi * (180.0 + 45.0 * s_i) * t_vec)
                        * 32767.0
                    ).astype(np.int16)
                    with wave.open(wp, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sr)
                        wf.writeframes(sig.tobytes())
                    extra_wavs.append((f"spk{s_i}", wp))

            cohort_csv = os.path.join(tmpd, "cohort.csv")
            with open(cohort_csv, "w", encoding="utf-8") as f:
                for spk_id, wp in extra_wavs[4:]:
                    f.write(f"{spk_id},{wp}\n")
            eval_tsv = os.path.join(tmpd, "eval_trials.tsv")
            with open(eval_tsv, "w", encoding="utf-8") as f:
                f.write(f"1\t{extra_wavs[0][1]}\t{extra_wavs[1][1]}\n")
                f.write(f"0\t{extra_wavs[0][1]}\t{extra_wavs[2][1]}\n")
            multi_tsv = os.path.join(tmpd, "multi_trials.tsv")
            with open(multi_tsv, "w", encoding="utf-8") as f:
                f.write(f"1\t{extra_wavs[0][1]},{extra_wavs[1][1]}\t{extra_wavs[1][1]}\n")
                f.write(f"0\t{extra_wavs[0][1]},{extra_wavs[1][1]}\t{extra_wavs[2][1]}\n")
            eval_json = os.path.join(tmpd, "eval_out.json")
            proc_eval = subprocess.run(
                [
                    sys.executable,
                    os.path.join(repo_root, "scripts", "evaluate.py"),
                    "--model_dir",
                    out_ckpt,
                    "--trials_file",
                    eval_tsv,
                    "--multi_trials_file",
                    multi_tsv,
                    "--cohort_csv",
                    cohort_csv,
                    "--val_trials_file",
                    trials_tsv,
                    "--output_json",
                    eval_json,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc_eval.returncode, 0, msg=proc_eval.stderr + "\n" + proc_eval.stdout
            )
            with open(eval_json, "r", encoding="utf-8") as f:
                eval_payload = json.load(f)
            self.assertIn("as_norm", eval_payload["trials_1utt"])
            self.assertIn("qmf", eval_payload["trials_1utt"])
            self.assertIn("as_norm", eval_payload["trials_multi_enroll"])

    def test_diarization_prep_overlap_subtraction_and_trial_builder(self):
        import json
        import subprocess
        import sys
        import tempfile

        from flaxspeaker import diarization_prep

        # Speaker A speaks [0.0, 10.0], Speaker B overlaps backchannel at [4.0, 4.5]
        # and speaks solo at [11.0, 14.5], plus Speaker A speaks [10.2, 10.7] (short gap 0.2s).
        turns = [
            diarization_prep.SpeakerTurn(0.0, 10.0, "spkA", session_id="s1"),
            diarization_prep.SpeakerTurn(4.0, 4.5, "spkB", session_id="s1"),
            diarization_prep.SpeakerTurn(10.2, 11.8, "spkA", session_id="s1"),
            diarization_prep.SpeakerTurn(12.2, 15.0, "spkB", session_id="s1"),
        ]
        cfg = diarization_prep.DiarizationCropConfig(
            overlap_collar_sec=0.10,
            max_merge_gap_sec=0.30,
            min_duration_sec=0.80,
            max_duration_sec=6.00,
            window_hop_sec=5.00,
        )
        segs = diarization_prep.extract_clean_speaker_segments(
            turns, config=cfg, session_id_override="s1", audio_duration_sec=16.0
        )
        # Verify no cropped segment intersects the collared overlap [3.9, 4.6]
        for seg in segs:
            self.assertFalse(seg.start_sec < 4.599 and seg.end_sec > 3.901)
            self.assertGreaterEqual(seg.duration_sec, 0.80 - 1e-4)
            self.assertLessEqual(seg.duration_sec, 6.00 + 1e-4)

        # Verify 8 kHz -> 16 kHz polyphase resampling and silence gate
        sr_in = 8000
        t_vec = np.arange(16 * sr_in, dtype=np.float32) / float(sr_in)
        wav_8k = (0.3 * np.sin(2.0 * np.pi * 220.0 * t_vec)).astype(np.float32)
        cropped = diarization_prep.crop_waveform_segments(wav_8k, sr_in, segs, config=cfg)
        self.assertEqual(len(cropped), len(segs))
        for seg_spec, arr in cropped:
            self.assertAlmostEqual(
                arr.shape[0] / 16000.0, seg_spec.duration_sec, delta=0.02
            )

        # End-to-end synthetic diarization CLI test (RTTM parsing + disjoint SV trials)
        repo_root = os.path.dirname(os.path.abspath(__file__))
        with tempfile.TemporaryDirectory() as tmpd:
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(repo_root, "scripts", "prepare_diarization_dataset.py"),
                    "--generate_synthetic",
                    "--output_dir",
                    tmpd,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + "\n" + proc.stdout)
            summary = json.loads(proc.stdout)
            self.assertTrue(summary["zero_speaker_overlap"])
            self.assertGreater(summary["train_segments"], 0)
            self.assertGreater(summary["eval_segments"], 0)
            self.assertIn("within_session", summary["trial_counts"])
            self.assertIn("standard", summary["trial_counts"])

    def test_diarization_prep_session_local_speaker_scoping(self):
        from flaxspeaker import diarization_prep

        # Recording-local "A" / "SPEAKER_00" in different utterances/sessions must
        # never be merged into the same speaker class unless mapped by an official
        # global speaker table (or explicit global_speaker_ids=True).
        for corpus in ("diar", "fisher", "callhome", "ami", "voxconverse"):
            _, spk_u1 = diarization_prep.resolve_global_speaker_id(
                corpus=corpus, session_or_utt_id="utt_00101", raw_speaker_tag="A"
            )
            _, spk_u2 = diarization_prep.resolve_global_speaker_id(
                corpus=corpus, session_or_utt_id="utt_00202", raw_speaker_tag="A"
            )
            self.assertNotEqual(
                spk_u1,
                spk_u2,
                msg=f"Local speaker 'A' falsely merged across sessions for {corpus}",
            )

        # Direct Python API calls to extract_clean_speaker_segments with unprefixed
        # local tags ("A", "SPEAKER_00") must also scope speaker_id per session.
        s1 = diarization_prep.extract_clean_speaker_segments(
            [diarization_prep.SpeakerTurn(0.0, 2.5, "A", session_id="rec_1")],
            session_id_override="rec_1",
        )
        s2 = diarization_prep.extract_clean_speaker_segments(
            [diarization_prep.SpeakerTurn(0.0, 2.5, "A", session_id="rec_2")],
            session_id_override="rec_2",
        )
        self.assertEqual(len(s1), 1)
        self.assertEqual(len(s2), 1)
        self.assertNotEqual(s1[0].speaker_id, s2[0].speaker_id)


class TestV090ProductionReadiness(unittest.TestCase):
    """Tests for v0.9.0 batch inference, calibration, dynamic ONNX, diarization, CLI, and trainer."""

    def _make_tiny_bn_model(self):
        cfg = configs.ExperimentConfig()
        cfg.model.backbone = configs.BackboneType.ERES2CONFORMER
        cfg.model.apply_size_variant("tiny")
        cfg.model.pooling.pooling_type = configs.PoolingType.CATP
        cfg.model.seq_len = 80
        cfg.model.min_seq_len = 48
        cfg.model.full_sequence_inference = True
        cfg.eval.full_sequence_inference = True
        hf_cfg = hf_compat.FlaxSpeakerConfig.from_experiment_config(cfg)
        return cfg, hf_compat.FlaxSpeakerModel(config=hf_cfg)

    def test_batch_embedding_extraction_and_bundled_calibration(self):
        import tempfile

        _, model = self._make_tiny_bn_model()
        rng = np.random.default_rng(7)
        sr = 16000
        # Three distinct-length waveforms (1.2s, 2.8s, 4.1s) to exercise bucketed batching
        wavs = [
            (0.25 * np.sin(2.0 * np.pi * f0 * np.arange(int(sr * dur)) / sr)
             + rng.normal(0.0, 0.01, size=int(sr * dur))).astype(np.float32)
            for f0, dur in ((140.0, 1.2), (240.0, 2.8), (140.0, 4.1))
        ]
        batch_embs = model.extract_embeddings_batch(wavs, batch_size=2)
        self.assertEqual(batch_embs.shape, (3, model.exp_config.model.embedding_dim))
        for i, w in enumerate(wavs):
            single = model.extract_embedding(w)
            cos = float(
                np.dot(batch_embs[i], single)
                / (np.linalg.norm(batch_embs[i]) * np.linalg.norm(single) + 1e-8)
            )
            self.assertGreater(cos, 0.9999)

        # Bundled cohort AS-Norm + pure-NumPy QMF serialization round-trip
        cohort = rng.normal(0.0, 1.0, size=(32, batch_embs.shape[1])).astype(np.float32)
        cohort /= np.linalg.norm(cohort, axis=1, keepdims=True)
        cal = scoring.QualityMeasureCalibrator().fit(
            scores=np.array([0.8, 0.7, 0.9, 0.1, 0.0, -0.1]),
            labels=[1, 1, 1, 0, 0, 0],
            enroll_frames=np.array([150, 200, 180, 150, 200, 180]),
            test_frames=np.array([160, 190, 210, 140, 170, 220]),
        )
        with tempfile.TemporaryDirectory() as tmpd:
            model.save_pretrained(tmpd)
            model.save_calibration(
                tmpd,
                cohort_embeddings=cohort,
                qmf_calibrator=cal,
                as_norm_top_k=16,
                calibrated_threshold=0.0,
                raw_threshold=0.5,
            )
            reloaded = hf_compat.load_pretrained(tmpd)
            self.assertIsNotNone(reloaded.cohort_embeddings)
            self.assertIsNotNone(reloaded._qmf_calibrator)
            dec_raw = reloaded.verify_decision(wavs[0], wavs[2], calibrate=False)
            dec_cal = reloaded.verify_decision(wavs[0], wavs[2], calibrate=True)
            self.assertFalse(dec_raw["calibrated"])
            self.assertTrue(dec_cal["calibrated"])
            self.assertIn("same_speaker", dec_cal)
            self.assertAlmostEqual(dec_cal["threshold"], 0.0, places=5)

    def test_dynamic_onnx_export_and_multi_window_tflite(self):
        import tempfile

        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
            import tf2onnx  # noqa: F401
        except ImportError:
            self.skipTest("onnx/onnxruntime/tf2onnx not installed")

        from flaxspeaker import export

        cfg, model = self._make_tiny_bn_model()
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmpd:
            onnx_fp32 = os.path.join(tmpd, "enc.onnx")
            info = export.export_to_onnx(
                model.state,
                cfg,
                onnx_fp32,
                opset=17,
                dynamic_time=True,
                dynamic_batch=True,
                quantize_int8=False,
            )
            self.assertTrue(os.path.isfile(onnx_fp32))
            self.assertGreater(info["size_bytes"], 1000)

            runner = export.ONNXSpeakerRunner(onnx_fp32)
            # Test parity across two distinct durations (80 and 160 frames)
            for t_len in (80, 160):
                feat = rng.normal(0.0, 1.0, size=(t_len, 80)).astype(np.float32)
                e_onnx = runner(feat)
                if info["dynamic_time"]:
                    e_jax = np.asarray(
                        model(jnp.asarray(feat[None, :, :], dtype=jnp.float32))[0],
                        dtype=np.float32,
                    )
                    cos = float(
                        np.dot(e_onnx, e_jax)
                        / (np.linalg.norm(e_onnx) * np.linalg.norm(e_jax) + 1e-8)
                    )
                    self.assertGreater(cos, 0.999)
                else:
                    self.assertEqual(e_onnx.shape, (cfg.model.embedding_dim,))

            # Multi-window TFLite verification
            tfl_path = os.path.join(tmpd, "enc.tflite")
            export.export_to_tflite(model.state, cfg, tfl_path, seq_len=80)
            tfl_mw = export.TFLiteSpeakerRunner(tfl_path, multi_window=True)
            long_feat = rng.normal(0.0, 1.0, size=(220, 80)).astype(np.float32)
            e_mw = tfl_mw(long_feat)
            self.assertEqual(e_mw.shape, (cfg.model.embedding_dim,))
            self.assertAlmostEqual(float(np.linalg.norm(e_mw)), 1.0, delta=1e-3)

    def test_end_to_end_diarization_and_der_scoring(self):
        import tempfile

        from flaxspeaker import diarization

        sr = 16000
        rng = np.random.default_rng(99)
        # Synthesize a 16-second alternating 2-speaker recording
        # Spk0: [0.5, 4.5] and [9.0, 12.5]; Spk1: [5.0, 8.5] and [13.0, 15.5]
        wav = rng.normal(0.0, 0.002, size=16 * sr).astype(np.float32)
        ref_turns = [
            (0.5, 4.5, "spkA", 130.0),
            (5.0, 8.5, "spkB", 290.0),
            (9.0, 12.5, "spkA", 130.0),
            (13.0, 15.5, "spkB", 290.0),
        ]
        for s, e, _, f0 in ref_turns:
            si, ei = int(s * sr), int(e * sr)
            t = np.arange(ei - si, dtype=np.float32) / sr
            wav[si:ei] += (
                0.4 * np.sin(2.0 * np.pi * f0 * t)
                + 0.2 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            ).astype(np.float32)

        # Deterministic spectral-frequency stub encoder verifying clustering + RTTM + DER
        def _stub_encoder(win_wavs):
            embs = []
            for w in win_wavs:
                spec = np.abs(np.fft.rfft(w, n=1024))
                freqs = np.fft.rfftfreq(1024, d=1.0 / sr)
                low_e = float(np.sum(spec[(freqs >= 90) & (freqs <= 180)]))
                high_e = float(np.sum(spec[(freqs >= 240) & (freqs <= 360)]))
                v = np.array([low_e, high_e, 0.01, 0.01], dtype=np.float32)
                embs.append(v / (np.linalg.norm(v) + 1e-8))
            return np.stack(embs, axis=0)

        d_cfg = diarization.DiarizationConfig(
            window_sec=1.2, step_sec=0.6, num_speakers=2
        )
        with tempfile.TemporaryDirectory() as tmpd:
            rttm_out = os.path.join(tmpd, "hyp.rttm")
            segs = diarization.diarize_audio(
                wav,
                _stub_encoder,
                config=d_cfg,
                session_id="synth_call",
                output_rttm=rttm_out,
            )
            self.assertGreaterEqual(len(segs), 4)
            self.assertTrue(os.path.isfile(rttm_out))
            self.assertEqual(len({s.speaker for s in segs}), 2)

            ref_segs = [(s, e, spk) for s, e, spk, _ in ref_turns]
            der_res = diarization.compute_diarization_error_rate(
                ref_segs, segs, collar_sec=0.25
            )
            self.assertLess(der_res["der_percent"], 5.0)
            self.assertLess(der_res["speaker_confusion"], 2.0)

    def test_unified_trainer_resume_swa_and_bn_preservation(self):
        import csv
        import tempfile
        import soundfile as sf

        from flaxspeaker import trainer

        rng = np.random.default_rng(17)
        sr = 16000
        with tempfile.TemporaryDirectory() as tmpd:
            train_csv = os.path.join(tmpd, "train.csv")
            rows = []
            for spk_i in range(4):
                for utt_i in range(2):
                    wp = os.path.join(tmpd, f"s{spk_i}_u{utt_i}.wav")
                    t = np.arange(int(1.2 * sr), dtype=np.float32) / sr
                    f0 = 120.0 + 35.0 * spk_i
                    sig = (
                        0.3 * np.sin(2.0 * np.pi * f0 * t)
                        + rng.normal(0.0, 0.01, size=t.shape[0])
                    ).astype(np.float32)
                    sf.write(wp, sig, sr)
                    rows.append([f"spk_{spk_i}", wp])
            with open(train_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["speaker", "utterance"])
                w.writerows(rows)

            cfg, _ = self._make_tiny_bn_model()
            cfg.data.train_csv = train_csv
            cfg.train.loss.loss_type = configs.LossType.ARCFACE
            cfg.train.batch_size = 4
            cfg.train.num_steps = 4
            cfg.train.warmup_steps = 1
            out_dir = os.path.join(tmpd, "trained_model")

            t_cfg = trainer.TrainerConfig(
                output_dir=out_dir,
                use_pmap=False,
                checkpoint_every=2,
                log_every=2,
                swa_last_k=2,
                recalibrate_bn_batches=2,
            )
            hf_model, metrics = trainer.FlaxSpeakerTrainer(cfg, t_cfg).fit()
            self.assertEqual(metrics["num_steps"], 4)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "model.safetensors")))
            self.assertTrue(bool(hf_model.batch_stats))

            # Verify batch_stats were actually saved to model.safetensors and reloaded!
            reloaded = hf_compat.load_pretrained(out_dir)
            self.assertTrue(bool(reloaded.batch_stats))
            e_before = hf_model.extract_embedding(rows[0][1])
            e_after = reloaded.extract_embedding(rows[0][1])
            self.assertGreater(
                float(np.dot(e_before, e_after) / (np.linalg.norm(e_before) * np.linalg.norm(e_after) + 1e-8)),
                0.9999,
            )

    def test_cli_subcommands_models_and_verify(self):
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        import soundfile as sf

        import flaxspeaker
        from flaxspeaker import __main__ as cli_main

        # Top-level API convenience re-exports
        self.assertIs(flaxspeaker.Trainer, flaxspeaker.trainer.FlaxSpeakerTrainer)
        self.assertIs(
            flaxspeaker.ONNXSpeakerRunner,
            flaxspeaker.onnx_runtime.ONNXSpeakerRunner,
        )
        self.assertIs(flaxspeaker.diarize_audio, flaxspeaker.diarization.diarize_audio)
        self.assertIs(
            flaxspeaker.compute_der,
            flaxspeaker.diarization.compute_diarization_error_rate,
        )
        self.assertEqual(len(flaxspeaker.CORE_PRODUCTION_FLAGSHIP_IDS), 6)
        self.assertIn("flaxspeaker-ablation-zoo", flaxspeaker.HF_ABLATION_COLLECTION_URL)

        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main.main(["models", "--core"])
        core_lines = [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(core_lines), 6)
        self.assertEqual(
            core_lines[0],
            "wq2012/univ_full_eres2conformer_xl_diar_adapt",
        )

        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main.main(["models", "--flagships"])
        lines = [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 15)
        self.assertTrue(
            any("univ_full_eres2conformer_xl_diar_adapt" in ln for ln in lines)
        )

        # Verify positional `flaxspeaker verify <enroll> <test>` works end-to-end
        _, model = self._make_tiny_bn_model()
        rng = np.random.default_rng(5)
        sr = 16000
        with tempfile.TemporaryDirectory() as tmpd:
            mdir = os.path.join(tmpd, "tiny_model")
            model.save_pretrained(mdir)
            wav_a = os.path.join(tmpd, "a.wav")
            wav_b = os.path.join(tmpd, "b.wav")
            t = np.arange(int(1.2 * sr), dtype=np.float32) / sr
            sig = (0.3 * np.sin(2.0 * np.pi * 180.0 * t) + rng.normal(0.0, 0.01, size=t.shape[0])).astype(np.float32)
            sf.write(wav_a, sig, sr)
            sf.write(wav_b, sig, sr)
            buf_v = io.StringIO()
            with redirect_stdout(buf_v):
                cli_main.main(["verify", "--model", mdir, wav_a, wav_b])
            res = json.loads(buf_v.getvalue())
            self.assertIn("score", res)
            self.assertGreater(res["score"], 0.99)


if __name__ == "__main__":
    unittest.main()
