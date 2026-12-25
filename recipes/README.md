# FlaxSpeaker End-to-End Recipes

Inspired by Kaldi / WeSpeaker, each recipe under `recipes/` provides a clean,
self-contained pipeline covering data preparation, multi-GPU / TPU training
(`flaxspeaker.trainer`), official evaluation (AS-Norm + QMF), dynamic ONNX /
TFLite export, and end-to-end speaker diarization (`flaxspeaker diarize`).

| Recipe | Target Benchmark / Domain | Entry Script |
| :--- | :--- | :--- |
| **`voxceleb`** | VoxCeleb2-dev -> VoxCeleb1-O / E / H | [`recipes/voxceleb/run.sh`](voxceleb/run.sh) |
| **`cnceleb`** | CN-Celeb1/2 -> CN-Celeb-E (1-utt & Multi-Enroll) | [`recipes/cnceleb/run.sh`](cnceleb/run.sh) |
| **`diarization`** | AMI / Fisher / ICSI / CallHome -> Overlap-Free SV & End-to-End Diarization DER | [`recipes/diarization/run.sh`](diarization/run.sh) |
| **`universal_7corpus`** | 7-Corpus (`22.9k–24.1k` speakers) Universal + Telephone/Meeting Flagships | [`recipes/universal_7corpus/run.sh`](universal_7corpus/run.sh) |

All recipes are 100% pure open-source JAX/Flax (`jax.pmap`) and run on single
CPU, single GPU, multi-GPU nodes, or Cloud TPU VMs without any proprietary
dependencies.
