"""FlaxSpeaker: Modernized JAX/Flax Speaker Recognition & Verification Library.

Features:
- Neural Backbones: LSTM, Transformer, Conformer, Mamba (Selective SSM),
  ECAPA-TDNN, SE-ResNet-18 / ResNet-34, SimAM-ERes2Conformer
  (`flaxspeaker.backbones`)
- Temporal Pooling (10 heads): Mean, Last, Stats, SAP, ASP, ATP,
  Context-ATP (`catp`), Cumulative Stats, PFAS, Hybrid-PFAS
  (`flaxspeaker.pooling`)
- Losses & Scoring:
  - Generalized End-to-End Loss (GE2E Softmax & Contrast)
  - Parameter-Free Attentive Scoring (PFAS)
  - Decision Residual Networks & Extended-Set Softmax Loss (Dr-Vectors)
  - ArcFace (AAM-Softmax), Sub-Center ArcFace (K=3), CosFace (AM-Softmax),
    SphereFace (A-Softmax), Softmax, Pairwise, and Triplet Loss
    (`flaxspeaker.losses`, `flaxspeaker.scoring`)
- Audio Frontend, VAD & Corpus MTR: Log-Mel, Whisper-Mel, HuggingFace
  `transformers` `AutoFeatureExtractor` compatibility, MFCC, energy/spectral/hybrid
  VAD, MUSAN + RIRS_NOISES waveform augmentation, and `float16` memmap shards
  (`flaxspeaker.feature_extraction`, `flaxspeaker.vad`, `flaxspeaker.waveform_aug`,
  `flaxspeaker.shard_cache`)
- Model Export & Ecosystem: Dynamic-length `(B, T, 80)` ONNX FP32/INT8 (`ONNXSpeakerRunner`),
  TFLite FP32/INT8 (single & multi-window), TensorFlow SavedModel, SafeTensors,
  bundled zero-Vox1 AS-Norm/QMF calibration, and HuggingFace `PretrainedConfig` /
  `save_pretrained` / `from_pretrained` (`flaxspeaker.export`, `flaxspeaker.onnx_runtime`,
  `flaxspeaker.hf_compat`)
- End-to-End Speaker Diarization & Turn Extraction: Sliding-window embedding
  extraction, adaptive spectral clustering, NIST RTTM/DER scoring (`flaxspeaker.diarization`),
  and overlap-subtracted monologue turn cropping (`flaxspeaker.diarization_prep`)
- 61 Pretrained Models on Hugging Face Hub (`wq2012/<model_id>`):
  - Core Production Flagships (6 models):
    https://huggingface.co/collections/wq2012/flaxspeaker
  - Paper Ablation & Baseline Zoo (55 models):
    https://huggingface.co/collections/wq2012/flaxspeaker-ablation-zoo
"""

from flaxspeaker import backbones
from flaxspeaker import configs
from flaxspeaker import dataset
from flaxspeaker import diarization
from flaxspeaker import diarization_prep
from flaxspeaker import evaluation
from flaxspeaker import export
from flaxspeaker import feature_extraction
from flaxspeaker import generate_csv
from flaxspeaker import hf_compat
from flaxspeaker import losses
from flaxspeaker import neural_net
from flaxspeaker import onnx_runtime
from flaxspeaker import pooling
from flaxspeaker import resources
from flaxspeaker import scoring
from flaxspeaker import shard_cache
from flaxspeaker import specaug
from flaxspeaker import trainer
from flaxspeaker import vad
from flaxspeaker import waveform_aug

__version__ = "0.9.2"

HF_DEFAULT_NAMESPACE = hf_compat.HF_DEFAULT_NAMESPACE
HF_COLLECTION_URL = hf_compat.HF_COLLECTION_URL
HF_ABLATION_COLLECTION_URL = hf_compat.HF_ABLATION_COLLECTION_URL
CORE_PRODUCTION_FLAGSHIP_IDS = hf_compat.CORE_PRODUCTION_FLAGSHIP_IDS
CONTROLLED_ABLATION_MODEL_IDS = hf_compat.CONTROLLED_ABLATION_MODEL_IDS
FULL_DATA_FLAGSHIP_IDS = hf_compat.FULL_DATA_FLAGSHIP_IDS
PRETRAINED_MODEL_IDS = hf_compat.PRETRAINED_MODEL_IDS
HF_MODEL_REGISTRY = hf_compat.HF_MODEL_REGISTRY
FlaxSpeakerConfig = hf_compat.FlaxSpeakerConfig
FlaxSpeakerModel = hf_compat.FlaxSpeakerModel
TrainerConfig = trainer.TrainerConfig
FlaxSpeakerTrainer = trainer.FlaxSpeakerTrainer
Trainer = trainer.FlaxSpeakerTrainer
ONNXSpeakerRunner = onnx_runtime.ONNXSpeakerRunner
TFLiteSpeakerRunner = export.TFLiteSpeakerRunner
DiarizationConfig = diarization.DiarizationConfig
DiarizationSegment = diarization.DiarizationSegment
diarize_audio = diarization.diarize_audio
compute_der = diarization.compute_diarization_error_rate


def load_pretrained(
    model_dir_or_repo: str, **kwargs
) -> hf_compat.FlaxSpeakerModel:
    """Loads a pretrained FlaxSpeaker model from a local directory or Hugging Face repo (`wq2012/<model_id>`)."""
    return hf_compat.FlaxSpeakerModel.from_pretrained(
        model_dir_or_repo, **kwargs
    )


__all__ = [
    "CONTROLLED_ABLATION_MODEL_IDS",
    "CORE_PRODUCTION_FLAGSHIP_IDS",
    "DiarizationConfig",
    "DiarizationSegment",
    "FULL_DATA_FLAGSHIP_IDS",
    "FlaxSpeakerConfig",
    "FlaxSpeakerModel",
    "FlaxSpeakerTrainer",
    "HF_ABLATION_COLLECTION_URL",
    "HF_COLLECTION_URL",
    "HF_DEFAULT_NAMESPACE",
    "HF_MODEL_REGISTRY",
    "ONNXSpeakerRunner",
    "PRETRAINED_MODEL_IDS",
    "TFLiteSpeakerRunner",
    "Trainer",
    "TrainerConfig",
    "backbones",
    "compute_der",
    "configs",
    "dataset",
    "diarization",
    "diarization_prep",
    "diarize_audio",
    "evaluation",
    "export",
    "feature_extraction",
    "generate_csv",
    "hf_compat",
    "load_pretrained",
    "losses",
    "neural_net",
    "onnx_runtime",
    "pooling",
    "resources",
    "scoring",
    "shard_cache",
    "specaug",
    "trainer",
    "vad",
    "waveform_aug",
]
