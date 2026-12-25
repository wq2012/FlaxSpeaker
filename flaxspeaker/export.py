"""Production model export to ONNX, TFLite, TensorFlow SavedModel, and SafeTensors.

Provides:
- `export_to_onnx`: Converts a trained Flax speaker encoder to a dynamic-length
  `(B, T, F)` (or fixed-window) `.onnx` graph via `jax2tf` + `tf2onnx`, with
  optional dynamic INT8 quantization via `onnxruntime.quantization`.
- `ONNXSpeakerRunner`: Zero-JAX, zero-TensorFlow production inference wrapper
  powered by `onnxruntime` supporting variable-length audio, batching, and
  verification.
- `export_to_tflite`: Converts a trained Flax speaker encoder to a standalone
  `.tflite` FlatBuffer (with optional 8-bit dynamic-range quantization via
  `tf.lite.Optimize.DEFAULT`).
- `export_to_saved_model`: Exports a TensorFlow `SavedModel` directory.
- `TFLiteSpeakerRunner`: Lightweight production inference wrapper using
  `ai_edge_litert` / `tf.lite.Interpreter` for embedded/on-device deployment,
  with both single-window and full-utterance multi-window aggregation modes.
"""

from __future__ import annotations

import os
from typing import Any, Optional
import warnings

from flax.training import train_state
import jax
import numpy as np

from flaxspeaker import neural_net
from flaxspeaker.onnx_runtime import ONNXSpeakerRunner  # noqa: F401


def _resolve_export_seq_len(
    myconfig: Any, seq_len: Optional[int] = None
) -> int:
    if seq_len is not None and seq_len > 0:
        return int(seq_len)
    # Precedence: explicit argument > `export.sequence_length` (if > 0) > `model.seq_len`.
    # No magic sentinel values: any positive `export.sequence_length` is honoured.
    model_cfg = getattr(myconfig, "model", None)
    export_cfg = getattr(myconfig, "export", None)
    if export_cfg is not None and hasattr(export_cfg, "sequence_length"):
        exp_seq_len = int(getattr(export_cfg, "sequence_length"))
        if exp_seq_len > 0:
            return exp_seq_len
    if model_cfg is not None and hasattr(model_cfg, "seq_len"):
        return int(getattr(model_cfg, "seq_len"))
    return 180


def _make_tf_module(
    state: train_state.TrainState,
    seq_len: int,
    feat_dim: int,
    enable_xla: bool = False,
) -> tuple[Any, Any]:
    """Wrap a Flax `TrainState` forward pass into a traceable `tf.Module`.

    Shared by the SavedModel and TFLite exporters. `enable_xla=True` lets
    `jax2tf` emit XLA ops (needed e.g. for Mamba's `associative_scan`), at the
    price of requiring `SELECT_TF_OPS` in the TFLite converter.
    """
    from jax.experimental import jax2tf
    import tensorflow as tf

    encoder_params = {
        k: v for k, v in state.params.items() if not k.startswith("_aux_")
    }
    batch_stats = getattr(state, "batch_stats", None) or {}
    variables: dict[str, Any] = {"params": encoder_params}
    if batch_stats:
        variables["batch_stats"] = batch_stats

    def _forward_jax(x: jax.Array) -> jax.Array:
        return state.apply_fn(variables, x)

    tf_Module = tf.Module()
    input_spec = tf.TensorSpec(
        shape=[1, seq_len, feat_dim], dtype=tf.float32, name="features"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        tf_fn = jax2tf.convert(
            _forward_jax, with_gradient=False, enable_xla=enable_xla
        )
    tf_Module.f = tf.function(
        tf_fn, autograph=False, input_signature=[input_spec]
    )
    return tf_Module, input_spec


def _convert_tflite(
    tf_mod: Any,
    input_spec: Any,
    quantize_int8: bool,
    lower_tensor_list_ops: bool = True,
    allow_select_tf_ops: bool = False,
) -> bytes:
    import tensorflow as tf

    concrete_fn = tf_mod.f.get_concrete_function(input_spec)
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn])
    if quantize_int8:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if allow_select_tf_ops:
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]
    else:
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
        ]
    if not lower_tensor_list_ops:
        converter._experimental_lower_tensor_list_ops = False
    return converter.convert()


def export_to_tflite(
    state: train_state.TrainState,
    myconfig: Any,
    output_tflite_path: str,
    quantize_int8: bool = False,
    seq_len: Optional[int] = None,
    allow_select_tf_ops: bool = False,
) -> dict[str, Any]:
    """Export a trained Flax speaker encoder to TFLite (`.tflite`).

    Args:
        state: Trained Flax `TrainState`.
        myconfig: `ExperimentConfig` or legacy `Munch` config.
        output_tflite_path: Destination `.tflite` file path.
        quantize_int8: Whether to apply post-training dynamic range quantization.
        seq_len: Optional sequence length override for exported input signature.
        allow_select_tf_ops: Whether to permit `SELECT_TF_OPS` (e.g. XLA
            fallback for Mamba's `associative_scan`). Defaults to `False` so
            standard exports enforce pure `TFLITE_BUILTINS`.

    Returns:
        Dictionary with `tflite_path`, `size_bytes`, `size_kb`, and `quantize_int8`.
    """
    parent = os.path.dirname(os.path.abspath(output_tflite_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    resolved_seq_len = _resolve_export_seq_len(myconfig, seq_len=seq_len)
    feat_dim = neural_net._get_feature_dim(myconfig)

    try:
        tf_mod, input_spec = _make_tf_module(state, resolved_seq_len, feat_dim, enable_xla=False)
        tflite_model = _convert_tflite(
            tf_mod,
            input_spec,
            quantize_int8,
            allow_select_tf_ops=allow_select_tf_ops,
        )
    except Exception as first_exc:  # converter errors are not a single exception type
        if not allow_select_tf_ops:
            raise RuntimeError(
                "Non-XLA pure TFLITE_BUILTINS conversion failed "
                f"({type(first_exc).__name__}: {first_exc}). Pass "
                "`allow_select_tf_ops=True` if exporting an XLA-dependent model."
            ) from first_exc
        warnings.warn(
            "jax2tf conversion without XLA ops failed "
            f"({type(first_exc).__name__}: {first_exc}); retrying with enable_xla=True.",
            RuntimeWarning,
            stacklevel=2,
        )
        tf_mod, input_spec = _make_tf_module(state, resolved_seq_len, feat_dim, enable_xla=True)
        tflite_model = _convert_tflite(
            tf_mod,
            input_spec,
            quantize_int8,
            lower_tensor_list_ops=False,
            allow_select_tf_ops=True,
        )

    with open(output_tflite_path, "wb") as f:
        f.write(tflite_model)

    size_bytes = os.path.getsize(output_tflite_path)
    return {
        "tflite_path": output_tflite_path,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
        "quantize_int8": quantize_int8,
    }


def export_to_saved_model(
    state: train_state.TrainState,
    myconfig: Any,
    saved_model_dir: str,
    seq_len: Optional[int] = None,
) -> str:
    """Export a trained Flax speaker encoder to a TensorFlow `SavedModel` directory."""
    import tensorflow as tf

    os.makedirs(saved_model_dir, exist_ok=True)
    resolved_seq_len = _resolve_export_seq_len(myconfig, seq_len=seq_len)
    feat_dim = neural_net._get_feature_dim(myconfig)
    tf_mod, input_spec = _make_tf_module(state, resolved_seq_len, feat_dim)
    tf.saved_model.save(
        tf_mod,
        saved_model_dir,
        signatures={"serving_default": tf_mod.f.get_concrete_function(input_spec)},
    )
    return saved_model_dir


def export_to_onnx(
    state: train_state.TrainState,
    myconfig: Any,
    output_onnx_path: str,
    *,
    opset: int = 17,
    dynamic_time: bool = True,
    dynamic_batch: bool = True,
    seq_len: Optional[int] = None,
    quantize_int8: bool = False,
) -> dict[str, Any]:
    """Export a trained Flax speaker encoder to ONNX (`.onnx`).

    Attempts polymorphic dynamic-length `(B, T, F)` export via `jax2tf` +
    `tf2onnx` so ONNX Runtime can run full-utterance inference without window
    truncation. If an architecture's TF lowering requires static shape dims,
    falls back cleanly to dynamic-batch / fixed-window export and reports
    `dynamic_time` accurately in the returned metadata dictionary.
    """
    from jax.experimental import jax2tf
    import tensorflow as tf
    import tf2onnx  # pytype: disable=import-error

    parent = os.path.dirname(os.path.abspath(output_onnx_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    resolved_seq_len = _resolve_export_seq_len(myconfig, seq_len=seq_len)
    feat_dim = neural_net._get_feature_dim(myconfig)

    encoder_params = {
        k: v for k, v in state.params.items() if not k.startswith("_aux_")
    }
    batch_stats = getattr(state, "batch_stats", None) or {}
    variables: dict[str, Any] = {"params": encoder_params}
    if batch_stats:
        variables["batch_stats"] = batch_stats

    def _forward_jax(x: jax.Array) -> jax.Array:
        return state.apply_fn(variables, x)

    attempts: list[tuple[bool, bool, Optional[list[str]], tf.TensorSpec]] = []
    if dynamic_time and dynamic_batch:
        attempts.append(
            (
                True,
                True,
                [f"(b, t, {feat_dim})"],
                tf.TensorSpec([None, None, feat_dim], tf.float32, name="features"),
            )
        )
    if dynamic_time:
        attempts.append(
            (
                False,
                True,
                [f"(1, t, {feat_dim})"],
                tf.TensorSpec([1, None, feat_dim], tf.float32, name="features"),
            )
        )
    if dynamic_batch:
        attempts.append(
            (
                True,
                False,
                [f"(b, {resolved_seq_len}, {feat_dim})"],
                tf.TensorSpec(
                    [None, resolved_seq_len, feat_dim],
                    tf.float32,
                    name="features",
                ),
            )
        )
    attempts.append(
        (
            False,
            False,
            None,
            tf.TensorSpec(
                [1, resolved_seq_len, feat_dim], tf.float32, name="features"
            ),
        )
    )

    def _prevent_gradient_handler(ctx: Any, node: Any, name: str, args: Any) -> None:
        del ctx, name, args
        node.type = "Identity"
        node.attr.clear()

    def _rewrite_dilated_same_pad(onnx_file: str) -> None:
        import onnx  # pytype: disable=import-error

        model_proto = onnx.load(onnx_file)
        init_shapes = {
            init.name: list(init.dims) for init in model_proto.graph.initializer
        }
        changed = False
        for node in model_proto.graph.node:
            if node.op_type != "Conv":
                continue
            attrs = {a.name: a for a in node.attribute}
            ap = attrs.get("auto_pad")
            if ap is None or ap.s not in (b"SAME_UPPER", b"SAME_LOWER"):
                continue
            dilations = list(attrs["dilations"].ints) if "dilations" in attrs else []
            if not any(int(d) > 1 for d in dilations):
                continue
            strides = list(attrs["strides"].ints) if "strides" in attrs else [1] * len(dilations)
            if not all(int(s) == 1 for s in strides):
                continue
            if "kernel_shape" in attrs:
                k_shape = list(attrs["kernel_shape"].ints)
            elif len(node.input) >= 2 and node.input[1] in init_shapes:
                k_shape = init_shapes[node.input[1]][2:]
            else:
                continue
            if len(k_shape) != len(dilations):
                continue
            begins: list[int] = []
            ends: list[int] = []
            for k_val, d_val in zip(k_shape, dilations):
                tot = (int(k_val) - 1) * int(d_val)
                if ap.s == b"SAME_UPPER":
                    b_val = tot // 2
                    e_val = tot - b_val
                else:
                    e_val = tot // 2
                    b_val = tot - e_val
                begins.append(b_val)
                ends.append(e_val)
            new_attrs = [
                a for a in node.attribute if a.name not in ("auto_pad", "pads")
            ]
            new_attrs.append(onnx.helper.make_attribute("pads", begins + ends))
            del node.attribute[:]
            node.attribute.extend(new_attrs)
            changed = True
        if changed:
            onnx.save(model_proto, onnx_file)

    last_err: Optional[Exception] = None
    achieved_dyn_batch = False
    achieved_dyn_time = False
    raw_onnx_path = (
        f"{output_onnx_path}.fp32.tmp.onnx"
        if quantize_int8
        else output_onnx_path
    )
    for is_db, is_dt, poly_shapes, spec in attempts:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                if poly_shapes is not None:
                    tf_fn = jax2tf.convert(
                        _forward_jax,
                        with_gradient=False,
                        enable_xla=False,
                        polymorphic_shapes=poly_shapes,
                    )
                else:
                    tf_fn = jax2tf.convert(
                        _forward_jax,
                        with_gradient=False,
                        enable_xla=False,
                    )
            wrapped = tf.function(tf_fn, autograph=False, input_signature=[spec])
            # Smoke-trace concrete function before invoking tf2onnx
            _ = wrapped.get_concrete_function(spec)
            tf2onnx.convert.from_function(
                wrapped,
                input_signature=[spec],
                opset=int(opset),
                custom_op_handlers={
                    "PreventGradient": (_prevent_gradient_handler, []),
                },
                output_path=raw_onnx_path,
            )
            _rewrite_dilated_same_pad(raw_onnx_path)
            # Validate graph loadability and finite execution in ONNX Runtime.
            try:
                import onnxruntime as ort  # pytype: disable=import-error

                sess = ort.InferenceSession(
                    raw_onnx_path, providers=["CPUExecutionProvider"]
                )
                in_name = sess.get_inputs()[0].name
                out_name = sess.get_outputs()[0].name
                smoke = np.zeros(
                    (1, resolved_seq_len, feat_dim), dtype=np.float32
                )
                smoke_out = sess.run([out_name], {in_name: smoke})[0]
                if not np.all(np.isfinite(smoke_out)):
                    raise ValueError("ONNX smoke inference produced non-finite output.")
            except ImportError:
                pass
            achieved_dyn_batch = is_db
            achieved_dyn_time = is_dt
            last_err = None
            break
        except Exception as exc:  # conversion backends raise varied errors
            last_err = exc
            if os.path.exists(raw_onnx_path):
                try:
                    os.remove(raw_onnx_path)
                except OSError:
                    pass

    if last_err is not None:
        raise RuntimeError(
            f"ONNX export failed across all shape modes ({type(last_err).__name__}: {last_err})"
        ) from last_err

    if quantize_int8:
        from onnxruntime.quantization import QuantType  # pytype: disable=import-error
        from onnxruntime.quantization import quantize_dynamic  # pytype: disable=import-error

        quantize_dynamic(
            model_input=raw_onnx_path,
            model_output=output_onnx_path,
            weight_type=QuantType.QUInt8,
        )
        if os.path.exists(raw_onnx_path):
            os.remove(raw_onnx_path)
        try:
            import onnxruntime as ort  # pytype: disable=import-error

            q_sess = ort.InferenceSession(
                output_onnx_path, providers=["CPUExecutionProvider"]
            )
            q_in = q_sess.get_inputs()[0].name
            q_out = q_sess.get_outputs()[0].name
            q_smoke = np.zeros((1, resolved_seq_len, feat_dim), dtype=np.float32)
            q_res = q_sess.run([q_out], {q_in: q_smoke})[0]
            if not np.all(np.isfinite(q_res)):
                raise ValueError("Quantized ONNX smoke inference produced non-finite output.")
        except ImportError:
            pass

    size_bytes = os.path.getsize(output_onnx_path)
    return {
        "onnx_path": output_onnx_path,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
        "opset": int(opset),
        "dynamic_batch": achieved_dyn_batch,
        "dynamic_time": achieved_dyn_time,
        "quantize_int8": bool(quantize_int8),
        "seq_len": None if achieved_dyn_time else resolved_seq_len,
        "feat_dim": feat_dim,
    }


class TFLiteSpeakerRunner:
    """Production TFLite inference runner for exported FlaxSpeaker `.tflite` models."""

    def __init__(
        self,
        tflite_path: str,
        *,
        multi_window: bool = False,
        window_hop_ratio: float = 0.5,
    ):
        self.tflite_path = tflite_path
        self.multi_window = bool(multi_window)
        self.window_hop_ratio = float(window_hop_ratio)
        try:
            from ai_edge_litert import interpreter as litert_interpreter  # pytype: disable=import-error

            self.interpreter = litert_interpreter.Interpreter(model_path=tflite_path)
        except ImportError:
            import tensorflow as tf  # pytype: disable=import-error

            self.interpreter = tf.lite.Interpreter(model_path=tflite_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_shape = tuple(self.input_details[0]["shape"])
        self.seq_len = int(self.input_shape[1])
        self.feat_dim = int(self.input_shape[2])

    def _invoke_window(self, arr_3d: np.ndarray) -> np.ndarray:
        self.interpreter.set_tensor(
            self.input_details[0]["index"],
            np.asarray(arr_3d, dtype=np.float32),
        )
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.output_details[0]["index"])
        return np.asarray(out[0], dtype=np.float32)

    def __call__(
        self,
        features: np.ndarray,
        *,
        multi_window: Optional[bool] = None,
    ) -> np.ndarray:
        """Compute speaker embedding from feature array `(T, F)` or `(1, T, F)`.

        By default (`multi_window=False`), 2-D inputs are centre-cropped (if
        `T >= seq_len`) or tiled (if shorter) to the exported window. Passing
        `multi_window=True` aggregates L2-normalized embeddings across
        overlapping `seq_len` windows covering the full utterance to substantially
        improve accuracy on long speech without re-exporting the `.tflite` model.
        """
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[0] == 0:
                raise ValueError("TFLiteSpeakerRunner: empty feature matrix (0 frames).")
            if arr.shape[1] != self.feat_dim:
                raise ValueError(
                    f"TFLiteSpeakerRunner: expected {self.feat_dim} feature dims, got {arr.shape[1]}."
                )
            use_mw = self.multi_window if multi_window is None else bool(multi_window)
            t = int(arr.shape[0])
            if t < self.seq_len:
                reps = (self.seq_len // max(1, t)) + 1
                crop = np.tile(arr, (reps, 1))[:self.seq_len]
                return self._invoke_window(crop[None, :, :])
            if not use_mw or t <= self.seq_len + 8:
                offset = (t - self.seq_len) // 2
                crop = arr[offset:offset + self.seq_len]
                return self._invoke_window(crop[None, :, :])
            hop = max(1, int(round(self.seq_len * self.window_hop_ratio)))
            starts = list(range(0, max(1, t - self.seq_len + 1), hop))
            if starts[-1] + self.seq_len < t:
                starts.append(t - self.seq_len)
            embs: list[np.ndarray] = []
            for s in starts:
                e = self._invoke_window(arr[s:s + self.seq_len][None, :, :])
                embs.append(e / max(float(np.linalg.norm(e)), 1e-8))
            mean_e = np.mean(np.stack(embs, axis=0), axis=0)
            return np.asarray(
                mean_e / max(float(np.linalg.norm(mean_e)), 1e-8),
                dtype=np.float32,
            )
        elif arr.ndim == 3:
            if tuple(arr.shape) != tuple(self.input_shape):
                raise ValueError(
                    f"TFLiteSpeakerRunner: 3-D input must have shape {tuple(self.input_shape)}, "
                    f"got {tuple(arr.shape)}; pass a 2-D (T, F) matrix to crop/tile automatically."
                )
            return self._invoke_window(arr)
        else:
            raise ValueError(
                f"TFLiteSpeakerRunner: expected a 2-D or 3-D array, got ndim={arr.ndim}."
            )

    def verify(
        self,
        enroll_features: np.ndarray,
        test_features: np.ndarray,
        *,
        multi_window: Optional[bool] = None,
    ) -> float:
        """Compute cosine similarity between two feature sequences using TFLite."""
        e1 = self(enroll_features, multi_window=multi_window)
        e2 = self(test_features, multi_window=multi_window)
        return float(
            np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-6)
        )
