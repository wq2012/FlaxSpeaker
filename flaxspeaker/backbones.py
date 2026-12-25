"""Neural network backbones and unified speaker encoder in Flax Linen.

Supported backbones:
- `LstmBackbone`: Multi-layer uni/bidirectional LSTM with optional projections
- `TransformerBackbone`: Pre-LN Transformer encoder with local conv stem and mask support
- `ConformerBackbone`: Macaron-style Conformer (FFN + MHSA + Depthwise Conv + FFN; Gulati et al. 2020, arXiv:2005.08100)
- `MambaBackbone`: Selective State Space Model (SSM) using `jax.lax.associative_scan`
- `EcapaTdnnBackbone`: Emphasized Channel Attention, Propagation and Aggregation TDNN
  (SE-Res2Net blocks + Multi-layer Feature Aggregation)
- `ResNetBackbone`: 2D Time-Frequency SE-ResNet (WeSpeaker / Thin-ResNet style)
"""

import contextlib
import math
from typing import Any, Iterator, Optional, Sequence
from flax import linen as nn
import jax
import jax.numpy as jnp

from flaxspeaker import pooling

_CURRENT_PMAP_AXIS_NAME: Optional[str] = None


@contextlib.contextmanager
def pmap_batch_norm_axis(axis_name: Optional[str]) -> Iterator[None]:
    """Context manager enabling cross-device BatchNorm statistics under `jax.pmap`."""
    global _CURRENT_PMAP_AXIS_NAME
    prev = _CURRENT_PMAP_AXIS_NAME
    _CURRENT_PMAP_AXIS_NAME = axis_name
    try:
        yield
    finally:
        _CURRENT_PMAP_AXIS_NAME = prev


def sinusoidal_positional_encoding(
    seq_len: int, dim: int, dtype: Any = jnp.float32
) -> jax.Array:
    """Create sinusoidal positional encodings of shape `(1, seq_len, dim)`."""
    position = jnp.arange(seq_len, dtype=dtype)[:, None]
    div_term = jnp.exp(
        jnp.arange(0, dim, 2, dtype=dtype) * (-jnp.log(10000.0) / max(dim, 2))
    )
    pe_even = jnp.sin(position * div_term)
    pe_odd = jnp.cos(position * div_term)
    pe = jnp.zeros((seq_len, dim), dtype=dtype)
    pe = pe.at[:, 0::2].set(pe_even)
    pe = pe.at[:, 1::2].set(pe_odd[:, : pe[:, 1::2].shape[1]])
    return pe[None, :, :]


def _pad_time_to_multiple(
    x: jax.Array, factor: int, mask: Optional[jax.Array]
) -> tuple[jax.Array, Optional[jax.Array]]:
    """Right-pads the time axis of `x` (B, T, ...) and `mask` (B, T) to a multiple of `factor`."""
    seq_len = x.shape[1]
    pad = (-seq_len) % factor
    if pad == 0:
        return x, mask
    x = jnp.pad(x, [(0, 0), (0, pad)] + [(0, 0)] * (x.ndim - 2))
    if mask is not None:
        mask = jnp.pad(mask, [(0, 0), (0, pad)])
    return x, mask


def subsample_mask(mask: Optional[jax.Array], factor: int) -> Optional[jax.Array]:
    """Time-subsamples a binary mask (B, T) by `factor`: a group is valid if any frame is."""
    if mask is None or factor <= 1:
        return mask
    m, _ = _pad_time_to_multiple(mask[..., None], factor, None)
    m = m[..., 0]
    bsz, seq_len = m.shape
    return jnp.max(
        m.reshape(bsz, seq_len // factor, factor), axis=-1
    ).astype(mask.dtype)


def _stack_frames(
    x: jax.Array, factor: int, mask: Optional[jax.Array]
) -> tuple[jax.Array, Optional[jax.Array]]:
    """Stack-by-`factor` time reduction: (B, T, D) -> (B, ceil(T/factor), factor*D)."""
    x, mask = _pad_time_to_multiple(x, factor, mask)
    bsz, seq_len, dim = x.shape
    stacked = x.reshape(bsz, seq_len // factor, factor * dim)
    return stacked, subsample_mask(mask, factor) if mask is not None else None


def _average_frames(x: jax.Array, factor: int) -> jax.Array:
    """Parameter-free time reduction by averaging each group of `factor` frames."""
    x, _ = _pad_time_to_multiple(x, factor, None)
    bsz, seq_len, dim = x.shape
    return jnp.mean(x.reshape(bsz, seq_len // factor, factor, dim), axis=2)


class LstmBackbone(nn.Module):
    """Multi-layer LSTM backbone with optional projection and bidirectionality."""

    hidden_size: int = 256
    num_layers: int = 3
    bidirectional: bool = False
    proj_size: int = 0

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        # x: (B, T, F)
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        # Valid-frame lengths are required so that the *backward* recurrence
        # starts at the last valid frame instead of the zero-padded tail (which
        # would leak padding into every valid frame of a bidirectional LSTM).
        seq_lengths = (
            jnp.sum((mask > 0).astype(jnp.int32), axis=1)
            if mask is not None
            else None
        )
        h = x * mask_f if mask_f is not None else x
        for i in range(self.num_layers):
            fwd_rnn = nn.RNN(
                nn.OptimizedLSTMCell(features=self.hidden_size),
                name=f"lstm_fwd_{i}",
            )
            y_fwd = fwd_rnn(h, seq_lengths=seq_lengths)
            if self.bidirectional:
                # `keep_order=True` flips the backward outputs back into forward
                # time order so they are frame-aligned with `y_fwd`; Flax's default
                # (`keep_order=False`) would return them time-reversed.
                bwd_rnn = nn.RNN(
                    nn.OptimizedLSTMCell(features=self.hidden_size),
                    reverse=True,
                    keep_order=True,
                    name=f"lstm_bwd_{i}",
                )
                y_bwd = bwd_rnn(h, seq_lengths=seq_lengths)
                y = jnp.concatenate([y_fwd, y_bwd], axis=-1)
            else:
                y = y_fwd

            if self.proj_size > 0:
                y = nn.Dense(self.proj_size, name=f"lstm_proj_{i}")(y)

            if h.shape[-1] == y.shape[-1] and i > 0:
                h = nn.LayerNorm(name=f"lstm_ln_{i}")(h + y)
            else:
                h = nn.LayerNorm(name=f"lstm_ln_{i}")(y)
            if mask_f is not None:
                h = h * mask_f
        return h


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer encoder block."""

    dim: int = 256
    num_heads: int = 4
    mlp_dim: int = 512

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        attn_mask = None
        if mask is not None:
            attn_mask = nn.make_attention_mask(
                jnp.ones_like(mask, dtype=jnp.bool_),
                mask > 0,
                dtype=x.dtype,
            )
        h = nn.LayerNorm(name="ln1")(x)
        h = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.dim,
            out_features=self.dim,
            name="mhsa",
        )(h, h, mask=attn_mask)
        x = x + h
        if mask_f is not None:
            x = x * mask_f

        h = nn.LayerNorm(name="ln2")(x)
        h = nn.Dense(self.mlp_dim, name="ffn1")(h)
        h = nn.gelu(h)
        h = nn.Dense(self.dim, name="ffn2")(h)
        x = x + h
        if mask_f is not None:
            x = x * mask_f
        return x


class TransformerBackbone(nn.Module):
    """Transformer encoder backbone for speaker recognition."""

    dim: int = 256
    num_heads: int = 4
    num_layers: int = 4
    mlp_dim: int = 512
    use_positional_encoding: bool = False
    use_conv_stem: bool = True

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        if mask_f is not None:
            x = x * mask_f
        h = nn.Dense(self.dim, name="input_proj")(x)
        if self.use_conv_stem:
            c = nn.Conv(
                features=self.dim,
                kernel_size=(3,),
                padding="SAME",
                name="stem_conv",
            )(x)
            c = nn.silu(nn.LayerNorm(name="stem_ln")(c))
            h = h + c
        if self.use_positional_encoding:
            pe = sinusoidal_positional_encoding(h.shape[1], self.dim, h.dtype)
            h = h + pe
        if mask_f is not None:
            h = h * mask_f
        layer_outs = []
        for i in range(self.num_layers):
            h = TransformerBlock(
                dim=self.dim,
                num_heads=self.num_heads,
                mlp_dim=self.mlp_dim,
                name=f"block_{i}",
            )(h, deterministic=deterministic, mask=mask)
            layer_outs.append(h)
        cat = jnp.concatenate(layer_outs, axis=-1)
        out = nn.Dense(self.dim, name="mfa_proj")(nn.LayerNorm(name="final_ln")(cat))
        if mask_f is not None:
            out = out * mask_f
        return out


class ConformerConvModule(nn.Module):
    """Conformer depthwise separable convolution module with GLU gating and Mask-Aware GroupNorm.

    Uses a mask-aware GroupNorm with 2 groups in place of the BatchNorm of Gulati et al. 2020
    (FlaxSpeaker design choice; not taken from any of the cited speaker papers).
    """

    dim: int = 256
    kernel_size: int = 15
    use_group_norm: bool = True

    @nn.compact
    def __call__(
        self, x: jax.Array, mask: Optional[jax.Array] = None
    ) -> jax.Array:
        bsz, seq_len, _ = x.shape
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        h = nn.LayerNorm(name="ln")(x)
        h = nn.Dense(2 * self.dim, name="pw_conv1")(h)
        # Gated Linear Unit (GLU)
        h_a, h_b = jnp.split(h, 2, axis=-1)
        h = h_a * jax.nn.sigmoid(h_b)
        if mask_f is not None:
            h = h * mask_f
        # 1D Depthwise Convolution
        h = nn.Conv(
            features=self.dim,
            kernel_size=(self.kernel_size,),
            feature_group_count=self.dim,
            padding="SAME",
            name="dw_conv",
        )(h)
        if mask_f is not None:
            h = h * mask_f
        if self.use_group_norm and (self.dim % 2 == 0):
            num_groups = 2
            group_dim = self.dim // num_groups
            h_g = h.reshape(bsz, seq_len, num_groups, group_dim)
            if mask_f is not None:
                m_g = mask_f[..., None]  # (B, T, 1, 1)
                denom = jnp.maximum(
                    jnp.sum(m_g, axis=(1, 3), keepdims=True) * float(group_dim),
                    1.0,
                )
                mean = jnp.sum(h_g * m_g, axis=(1, 3), keepdims=True) / denom
                var = (
                    jnp.sum(jnp.square(h_g - mean) * m_g, axis=(1, 3), keepdims=True)
                    / denom
                )
            else:
                mean = jnp.mean(h_g, axis=(1, 3), keepdims=True)
                var = jnp.mean(
                    jnp.square(h_g - mean), axis=(1, 3), keepdims=True
                )
            h = ((h_g - mean) * jax.lax.rsqrt(var + 1e-5)).reshape(
                bsz, seq_len, self.dim
            )
            gn_scale = self.param(
                "conv_gn_scale", nn.initializers.ones, (self.dim,)
            )
            gn_bias = self.param(
                "conv_gn_bias", nn.initializers.zeros, (self.dim,)
            )
            h = h * gn_scale[None, None, :] + gn_bias[None, None, :]
        else:
            h = nn.LayerNorm(name="conv_ln")(h)
        if mask_f is not None:
            h = h * mask_f
        h = nn.silu(h)
        h = nn.Dense(self.dim, name="pw_conv2")(h)
        if mask_f is not None:
            h = h * mask_f
        return h


class ConformerBlock(nn.Module):
    """Macaron-style Conformer block (FFN/2 + MHSA + Conv + FFN/2 + optional LayerNorm)."""

    dim: int = 256
    num_heads: int = 4
    ffn_dim: int = 512
    conv_kernel_size: int = 15
    use_group_norm: bool = True
    normalize_output: bool = True
    layer_order: str = "mhsa_before_conv"

    def _mhsa(self, x: jax.Array, mask: Optional[jax.Array], mask_f: Optional[jax.Array]) -> jax.Array:
        attn_mask = None
        if mask is not None:
            attn_mask = nn.make_attention_mask(
                jnp.ones_like(mask, dtype=jnp.bool_),
                mask > 0,
                dtype=x.dtype,
            )
        h = nn.LayerNorm(name="mhsa_ln")(x)
        h = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.dim,
            out_features=self.dim,
            name="mhsa",
        )(h, h, mask=attn_mask)
        x = x + h
        if mask_f is not None:
            x = x * mask_f
        return x

    def _conv(self, x: jax.Array, mask: Optional[jax.Array], mask_f: Optional[jax.Array]) -> jax.Array:
        x = x + ConformerConvModule(
            dim=self.dim,
            kernel_size=self.conv_kernel_size,
            use_group_norm=self.use_group_norm,
            name="conv_mod",
        )(x, mask=mask)
        if mask_f is not None:
            x = x * mask_f
        return x

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        order = self.layer_order.lower()
        if order not in ("mhsa_before_conv", "conv_before_mhsa"):
            raise ValueError(f"Unknown Conformer layer_order: {self.layer_order}")
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        # 1. First half-step FFN
        h = nn.LayerNorm(name="ffn1_ln")(x)
        h = nn.Dense(self.ffn_dim, name="ffn1_up")(h)
        h = nn.silu(h)
        h = nn.Dense(self.dim, name="ffn1_down")(h)
        x = x + 0.5 * h
        if mask_f is not None:
            x = x * mask_f

        # 2./3. Multi-Head Self-Attention and Convolution module (configurable order)
        if order == "mhsa_before_conv":
            x = self._mhsa(x, mask, mask_f)
            x = self._conv(x, mask, mask_f)
        else:
            x = self._conv(x, mask, mask_f)
            x = self._mhsa(x, mask, mask_f)

        # 4. Second half-step FFN
        h = nn.LayerNorm(name="ffn2_ln")(x)
        h = nn.Dense(self.ffn_dim, name="ffn2_up")(h)
        h = nn.silu(h)
        h = nn.Dense(self.dim, name="ffn2_down")(h)
        x = x + 0.5 * h
        if mask_f is not None:
            x = x * mask_f

        if self.normalize_output:
            x = nn.LayerNorm(name="out_ln")(x)
            if mask_f is not None:
                x = x * mask_f
        return x


class ConformerBackbone(nn.Module):
    """Conformer encoder backbone for speaker representation learning (Gulati et al. 2020).

    Key speaker recognition design choices:
    - Shift-invariant self-attention (`use_positional_encoding=False` by default)
      so randomly cropped segments and variable-length utterances do not suffer
      from absolute frame-index bias.
    - Local 1D convolutional input stem (`use_conv_stem=True`) for immediate
      short-range time-frequency context.
    - Mask-aware `GroupNorm(num_groups=2)` inside the depthwise convolution module.
    - `normalize_output=False` before Attentive Temporal Pooling (`MEAN_STD`) so
      frame-to-frame magnitude variations are preserved for sigmoid frame weighting
      and standard deviation computation.
    """

    dim: int = 256
    num_heads: int = 4
    num_layers: int = 4
    ffn_dim: int = 512
    conv_kernel_size: int = 15
    use_positional_encoding: bool = False
    normalize_output: bool = False
    use_conv_stem: bool = True
    use_group_norm: bool = True
    layer_order: str = "mhsa_before_conv"
    subsample_factor: int = 1
    subsample_after_layer: int = 3

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        """Returns frame representations `(B, T', D)`.

        `T' = T` unless `subsample_factor > 1`, in which case stack-by-`subsample_factor`
        time reduction is applied after `min(subsample_after_layer, num_layers)` blocks and
        `T' = ceil(T / subsample_factor)`; callers must then use
        `subsample_mask(mask, subsample_factor)` for downstream pooling.
        """
        factor = max(1, int(self.subsample_factor))
        sub_after = min(max(0, int(self.subsample_after_layer)), self.num_layers)
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        if mask_f is not None:
            x = x * mask_f
        h = nn.Dense(self.dim, name="input_proj")(x)
        if self.use_conv_stem:
            c = nn.Conv(
                features=self.dim,
                kernel_size=(3,),
                padding="SAME",
                name="stem_conv",
            )(x)
            c = nn.silu(nn.LayerNorm(name="stem_ln")(c))
            h = h + c
        if self.use_positional_encoding:
            pe = sinusoidal_positional_encoding(h.shape[1], self.dim, h.dtype)
            h = h + pe
        if mask_f is not None:
            h = h * mask_f
        layer_outs = []
        cur_mask = mask
        for i in range(self.num_layers):
            if factor > 1 and i == sub_after:
                # Stack-by-`factor` time reduction + linear projection back to `dim`.
                h, cur_mask = _stack_frames(h, factor, cur_mask)
                h = nn.Dense(self.dim, name="subsample_proj")(h)
                mask_f = (
                    (cur_mask > 0).astype(h.dtype)[..., None]
                    if cur_mask is not None
                    else None
                )
                if mask_f is not None:
                    h = h * mask_f
                # Earlier layer outputs are time-reduced parameter-free (group mean)
                # so Multi-Layer Feature Aggregation can concatenate them.
                layer_outs = [_average_frames(lo, factor) for lo in layer_outs]
            h = ConformerBlock(
                dim=self.dim,
                num_heads=self.num_heads,
                ffn_dim=self.ffn_dim,
                conv_kernel_size=self.conv_kernel_size,
                use_group_norm=self.use_group_norm,
                normalize_output=False,
                layer_order=self.layer_order,
                name=f"conformer_{i}",
            )(h, deterministic=deterministic, mask=cur_mask)
            layer_outs.append(h)
        if factor > 1 and sub_after >= self.num_layers:
            h, cur_mask = _stack_frames(h, factor, cur_mask)
            h = nn.Dense(self.dim, name="subsample_proj")(h)
            mask_f = (
                (cur_mask > 0).astype(h.dtype)[..., None]
                if cur_mask is not None
                else None
            )
            if mask_f is not None:
                h = h * mask_f
            layer_outs = [_average_frames(lo, factor) for lo in layer_outs[:-1]] + [h]
        cat = jnp.concatenate(layer_outs, axis=-1)
        out = nn.Dense(self.dim, name="mfa_proj")(nn.LayerNorm(name="mfa_ln")(cat))
        if self.normalize_output:
            out = nn.LayerNorm(name="out_ln")(out)
        if mask_f is not None:
            out = out * mask_f
        return out


def _selective_ssm_scan(
    u: jax.Array,
    delta: jax.Array,
    A: jax.Array,
    B: jax.Array,
    C: jax.Array,
    D: jax.Array,
) -> jax.Array:
    """Parallel Selective State Space scan using `jax.lax.associative_scan`."""
    # Discretize: A_bar = exp(delta * A) -> (B, T, d_inner, d_state)
    a_bar = jnp.exp(jnp.einsum("btd,dn->btdn", delta, A))
    # B_bar * u = delta * u * B -> (B, T, d_inner, d_state)
    bu_bar = jnp.einsum("btd,btn->btdn", delta * u, B)

    def _binary_assoc(
        left: tuple[jax.Array, jax.Array], right: tuple[jax.Array, jax.Array]
    ):
        a_l, b_l = left
        a_r, b_r = right
        return a_r * a_l, a_r * b_l + b_r

    _, h_states = jax.lax.associative_scan(
        _binary_assoc, (a_bar, bu_bar), axis=1
    )
    y = jnp.einsum("btdn,btn->btd", h_states, C) + u * D[None, None, :]
    return y


def _reverse_valid_frames(
    arr: jax.Array, mask: Optional[jax.Array] = None
) -> jax.Array:
    """Reverses only the valid prefix frames `[0 .. L_b - 1]` along `axis=1`."""
    if mask is None:
        return jnp.flip(arr, axis=1)
    seq_len = arr.shape[1]
    valid_len = jnp.maximum(
        jnp.sum((mask > 0).astype(jnp.int32), axis=1, keepdims=True), 1
    )
    t_idx = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    rev_idx = jnp.where(t_idx < valid_len, valid_len - 1 - t_idx, t_idx)
    return jnp.take_along_axis(arr, rev_idx[:, :, None], axis=1)


class MambaBlock(nn.Module):
    """Selective State Space Model (Mamba) block (Gu & Dao, 2023)."""

    dim: int = 256
    d_state: int = 16
    d_conv: int = 4
    expand_factor: int = 2
    dt_rank: int = 16
    bidirectional: bool = False

    @nn.compact
    def __call__(
        self, x: jax.Array, mask: Optional[jax.Array] = None
    ) -> jax.Array:
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        d_inner = self.dim * self.expand_factor
        h = nn.LayerNorm(name="ln")(x)
        xz = nn.Dense(2 * d_inner, use_bias=False, name="in_proj")(h)
        u, z = jnp.split(xz, 2, axis=-1)
        if mask_f is not None:
            u = u * mask_f
            z = z * mask_f

        # Depthwise 1D convolution over u
        u_conv = nn.Conv(
            features=d_inner,
            kernel_size=(self.d_conv,),
            feature_group_count=d_inner,
            padding="SAME",
            name="conv1d",
        )(u)
        u_act = nn.silu(u_conv)
        if mask_f is not None:
            u_act = u_act * mask_f

        # Selective parameters (dt_raw, B, C) from u_act
        dbc = nn.Dense(
            self.dt_rank + 2 * self.d_state, use_bias=False, name="x_proj"
        )(u_act)
        dt_raw, B_mat, C_mat = jnp.split(
            dbc, [self.dt_rank, self.dt_rank + self.d_state], axis=-1
        )
        delta = jax.nn.softplus(nn.Dense(d_inner, name="dt_proj")(dt_raw))

        # Diagonal state matrix A initialized with log(1..d_state) (HiPPO-inspired)
        def _a_log_init(
            rng: jax.Array, shape: tuple[int, int], dtype: Any = jnp.float32
        ):
            base = jnp.log(jnp.arange(1, shape[1] + 1, dtype=dtype))
            return jnp.broadcast_to(base[None, :], shape)

        a_log = self.param("A_log", _a_log_init, (d_inner, self.d_state))
        A = -jnp.exp(a_log)
        D = self.param("D", nn.initializers.ones, (d_inner,))

        y = _selective_ssm_scan(u_act, delta, A, B_mat, C_mat, D)
        if self.bidirectional:
            u_rev = _reverse_valid_frames(u_act, mask)
            d_rev = _reverse_valid_frames(delta, mask)
            b_rev = _reverse_valid_frames(B_mat, mask)
            c_rev = _reverse_valid_frames(C_mat, mask)
            y_rev = _selective_ssm_scan(u_rev, d_rev, A, b_rev, c_rev, D)
            y = 0.5 * (y + _reverse_valid_frames(y_rev, mask))
        y = y * nn.silu(z)
        out = nn.Dense(self.dim, use_bias=False, name="out_proj")(y)
        res = x + out
        if mask_f is not None:
            res = res * mask_f
        return res


class MambaBackbone(nn.Module):
    """Stacked Mamba (Selective SSM) backbone for speaker recognition."""

    dim: int = 256
    num_layers: int = 4
    d_state: int = 16
    d_conv: int = 4
    expand_factor: int = 2
    dt_rank: int = 16
    bidirectional: bool = False

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        if mask_f is not None:
            x = x * mask_f
        h = nn.Dense(self.dim, name="input_proj")(x)
        if mask_f is not None:
            h = h * mask_f
        for i in range(self.num_layers):
            h = MambaBlock(
                dim=self.dim,
                d_state=self.d_state,
                d_conv=self.d_conv,
                expand_factor=self.expand_factor,
                dt_rank=self.dt_rank,
                bidirectional=self.bidirectional,
                name=f"mamba_{i}",
            )(h, mask=mask)
        out = nn.LayerNorm(name="final_ln")(h)
        if mask_f is not None:
            out = out * mask_f
        return out


class SqueezeExcitation1D(nn.Module):
    """1D Squeeze-and-Excitation channel attention block."""

    channels: int
    bottleneck_dim: int = 64

    @nn.compact
    def __call__(
        self, x: jax.Array, mask: Optional[jax.Array] = None
    ) -> jax.Array:
        # x: (B, T, C)
        if mask is not None:
            mask_f = (mask > 0).astype(x.dtype)[..., None]
            denom = jnp.maximum(jnp.sum(mask_f, axis=1, keepdims=True), 1.0)
            s = jnp.sum(x * mask_f, axis=1, keepdims=True) / denom
        else:
            s = jnp.mean(x, axis=1, keepdims=True)  # (B, 1, C)
        s = nn.relu(nn.Dense(self.bottleneck_dim, name="se_fc1")(s))
        s = jax.nn.sigmoid(nn.Dense(self.channels, name="se_fc2")(s))
        out = x * s
        if mask is not None:
            out = out * (mask > 0).astype(x.dtype)[..., None]
        return out


class MaskedBatchNorm1D(nn.Module):
    """Mask-aware 1D Batch Normalization over `(B, T, C)` frame representations.

    Computes batch mean and variance strictly over valid (`mask > 0`) frames during
    training (`use_running_average=False`) while updating EMA `running_mean` and
    `running_var` in the `"batch_stats"` collection, and applies `running_mean` /
    `running_var` during inference (`use_running_average=True`), guaranteeing exact
    zero-padding invariance in both training and evaluation.
    """

    momentum: float = 0.9
    epsilon: float = 1e-5
    use_bias: bool = True

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        use_running_average: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        features = x.shape[-1]
        scale = self.param("scale", nn.initializers.ones, (features,))
        bias = (
            self.param("bias", nn.initializers.zeros, (features,))
            if self.use_bias
            else None
        )
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )

        has_bs = self.has_variable(
            "batch_stats", "running_mean"
        ) or self.is_mutable_collection("batch_stats")
        if has_bs:
            ra_mean = self.variable(
                "batch_stats",
                "running_mean",
                lambda s: jnp.zeros(s, dtype=jnp.float32),
                (features,),
            )
            ra_var = self.variable(
                "batch_stats",
                "running_var",
                lambda s: jnp.ones(s, dtype=jnp.float32),
                (features,),
            )
        else:
            ra_mean = None
            ra_var = None

        if use_running_average:
            mean = (
                ra_mean.value.astype(x.dtype)
                if ra_mean is not None
                else jnp.zeros((features,), dtype=x.dtype)
            )
            var = (
                ra_var.value.astype(x.dtype)
                if ra_var is not None
                else jnp.ones((features,), dtype=x.dtype)
            )
        else:
            x_f32 = x.astype(jnp.float32)
            axis_n = _CURRENT_PMAP_AXIS_NAME
            if mask_f is not None:
                m_f32 = mask_f.astype(jnp.float32)
                raw_cnt = jnp.sum(m_f32)
                sum_x = jnp.sum(x_f32 * m_f32, axis=(0, 1))
                if axis_n is not None:
                    raw_cnt = jax.lax.psum(raw_cnt, axis_name=axis_n)
                    sum_x = jax.lax.psum(sum_x, axis_name=axis_n)
                denom = jnp.maximum(raw_cnt, 1.0)
                mean_f32 = sum_x / denom
                diff = (x_f32 - mean_f32[None, None, :]) * m_f32
                sum_sq = jnp.sum(jnp.square(diff), axis=(0, 1))
                if axis_n is not None:
                    sum_sq = jax.lax.psum(sum_sq, axis_name=axis_n)
                var_f32 = sum_sq / denom
            else:
                mean_f32 = jnp.mean(x_f32, axis=(0, 1))
                if axis_n is not None:
                    mean_f32 = jax.lax.pmean(mean_f32, axis_name=axis_n)
                var_f32 = jnp.mean(
                    jnp.square(x_f32 - mean_f32[None, None, :]), axis=(0, 1)
                )
                if axis_n is not None:
                    var_f32 = jax.lax.pmean(var_f32, axis_name=axis_n)
            if (
                ra_mean is not None
                and ra_var is not None
                and not self.is_initializing()
                and self.is_mutable_collection("batch_stats")
            ):
                ra_mean.value = (
                    self.momentum * ra_mean.value
                    + (1.0 - self.momentum) * mean_f32
                )
                ra_var.value = (
                    self.momentum * ra_var.value
                    + (1.0 - self.momentum) * var_f32
                )
            mean = mean_f32.astype(x.dtype)
            var = var_f32.astype(x.dtype)

        inv = jax.lax.rsqrt(var + self.epsilon)
        y = (x - mean[None, None, :]) * (inv * scale.astype(x.dtype))[
            None, None, :
        ]
        if bias is not None:
            y = y + bias.astype(x.dtype)[None, None, :]
        if mask_f is not None:
            y = y * mask_f
        return y


class SERes2Block(nn.Module):
    """ECAPA-TDNN Squeeze-and-Excitation Res2Net block."""

    channels: int = 256
    kernel_size: int = 3
    dilation: int = 2
    scale: int = 4
    se_bottleneck_dim: int = 64
    use_batch_norm: bool = True
    norm_after_activation: bool = True

    def _norm(
        self,
        h: jax.Array,
        name: str,
        use_running_average: bool,
        mask: Optional[jax.Array],
    ) -> jax.Array:
        if self.use_batch_norm:
            return MaskedBatchNorm1D(name=name)(
                h, use_running_average=use_running_average, mask=mask
            )
        return nn.LayerNorm(name=name)(h)

    def _norm_act(
        self,
        h: jax.Array,
        name: str,
        use_running_average: bool,
        mask: Optional[jax.Array],
    ) -> jax.Array:
        if self.norm_after_activation:
            return self._norm(nn.relu(h), name, use_running_average, mask)
        return nn.relu(self._norm(h, name, use_running_average, mask))

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        use_running_average: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        if mask_f is not None:
            x = x * mask_f
        residual = x
        norm_tag = "bn" if self.use_batch_norm else "ln"
        h = self._norm_act(
            nn.Dense(self.channels, name="pw1")(x),
            f"{norm_tag}1",
            use_running_average,
            mask,
        )
        if mask_f is not None:
            h = h * mask_f

        # Split channels into `scale` sub-bands for hierarchical multi-scale conv
        width = self.channels // self.scale
        splits = jnp.split(h, self.scale, axis=-1)
        outs = [splits[0]]
        prev = None
        for s_idx in range(1, self.scale):
            cur = splits[s_idx] if prev is None else splits[s_idx] + prev
            if mask_f is not None:
                cur = cur * mask_f
            cur = nn.Conv(
                features=width,
                kernel_size=(self.kernel_size,),
                kernel_dilation=(self.dilation,),
                padding="SAME",
                name=f"res2_conv_{s_idx}",
            )(cur)
            cur = self._norm_act(
                cur, f"res2_{norm_tag}_{s_idx}", use_running_average, mask
            )
            if mask_f is not None:
                cur = cur * mask_f
            outs.append(cur)
            prev = cur

        h = jnp.concatenate(outs, axis=-1)
        h = self._norm_act(
            nn.Dense(self.channels, name="pw2")(h),
            f"{norm_tag}2",
            use_running_average,
            mask,
        )
        h = SqueezeExcitation1D(
            channels=self.channels,
            bottleneck_dim=self.se_bottleneck_dim,
            name="se",
        )(h, mask=mask)
        res = residual + h
        if mask_f is not None:
            res = res * mask_f
        return res


class EcapaTdnnBackbone(nn.Module):
    """ECAPA-TDNN backbone (Desplanques et al., Interspeech 2020).

    Combines an initial 1D TDNN layer, multiple SE-Res2Net blocks with increasing
    dilations, mask-aware post-activation BatchNorm (`use_batch_norm=True,
    norm_after_activation=True`), and Multi-layer Feature Aggregation (MFA).
    """

    channels: int = 256
    scale: int = 4
    kernel_sizes: Sequence[int] = (5, 3, 3, 3)
    dilations: Sequence[int] = (1, 2, 3, 4)
    mfa_dim: int = 512
    se_bottleneck_dim: int = 64
    use_batch_norm: bool = True
    norm_after_activation: bool = True

    def _norm(
        self,
        h: jax.Array,
        name: str,
        use_running_average: bool,
        mask: Optional[jax.Array],
    ) -> jax.Array:
        if self.use_batch_norm:
            return MaskedBatchNorm1D(name=name)(
                h, use_running_average=use_running_average, mask=mask
            )
        return nn.LayerNorm(name=name)(h)

    def _norm_act(
        self,
        h: jax.Array,
        name: str,
        use_running_average: bool,
        mask: Optional[jax.Array],
    ) -> jax.Array:
        if self.norm_after_activation:
            return self._norm(nn.relu(h), name, use_running_average, mask)
        return nn.relu(self._norm(h, name, use_running_average, mask))

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        mask: Optional[jax.Array] = None,
        use_running_average: Optional[bool] = None,
    ) -> jax.Array:
        use_ra = deterministic if use_running_average is None else bool(use_running_average)
        norm_tag = "bn" if self.use_batch_norm else "ln"
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        if mask_f is not None:
            x = x * mask_f
        # Stem 1D Conv
        h = nn.Conv(
            features=self.channels,
            kernel_size=(self.kernel_sizes[0],),
            padding="SAME",
            name="stem_conv",
        )(x)
        h = self._norm_act(h, f"stem_{norm_tag}", use_ra, mask)
        if mask_f is not None:
            h = h * mask_f

        block_outputs = []
        num_blocks = min(len(self.kernel_sizes) - 1, len(self.dilations) - 1)
        for i in range(max(1, num_blocks)):
            k_size = self.kernel_sizes[min(i + 1, len(self.kernel_sizes) - 1)]
            dil = self.dilations[min(i + 1, len(self.dilations) - 1)]
            h = SERes2Block(
                channels=self.channels,
                kernel_size=k_size,
                dilation=dil,
                scale=self.scale,
                se_bottleneck_dim=self.se_bottleneck_dim,
                use_batch_norm=self.use_batch_norm,
                norm_after_activation=self.norm_after_activation,
                name=f"se_res2_{i}",
            )(h, use_running_average=use_ra, mask=mask)
            block_outputs.append(h)

        # Multi-layer Feature Aggregation (MFA)
        cat = jnp.concatenate(block_outputs, axis=-1)
        out = self._norm_act(
            nn.Dense(self.mfa_dim, name="mfa_proj")(cat),
            f"mfa_{norm_tag}",
            use_ra,
            mask,
        )
        if mask_f is not None:
            out = out * mask_f
        return out


class MaskedBatchNorm2D(nn.Module):
    """Mask-aware 2D Batch Normalization over `(B, T, F, C)` time-frequency maps.

    Computes per-channel batch mean and variance strictly over valid (`mask > 0`)
    time-frequency positions during training (`use_running_average=False`) while
    updating EMA `running_mean` and `running_var` in `"batch_stats"`, and applies
    `running_mean` / `running_var` during inference (`use_running_average=True`).
    Preserves cross-frequency formant energy structure while guaranteeing exact
    zero-padding invariance in both training and evaluation.
    """

    momentum: float = 0.9
    epsilon: float = 1e-5

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        use_running_average: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        features = x.shape[-1]
        scale = self.param("scale", nn.initializers.ones, (features,))
        bias = self.param("bias", nn.initializers.zeros, (features,))
        mask_f = (
            (mask > 0).astype(x.dtype)[:, :, None, None]
            if mask is not None
            else None
        )

        has_bs = self.has_variable(
            "batch_stats", "running_mean"
        ) or self.is_mutable_collection("batch_stats")
        if has_bs:
            ra_mean = self.variable(
                "batch_stats",
                "running_mean",
                lambda s: jnp.zeros(s, dtype=jnp.float32),
                (features,),
            )
            ra_var = self.variable(
                "batch_stats",
                "running_var",
                lambda s: jnp.ones(s, dtype=jnp.float32),
                (features,),
            )
        else:
            ra_mean = None
            ra_var = None

        if use_running_average:
            mean = (
                ra_mean.value.astype(x.dtype)
                if ra_mean is not None
                else jnp.zeros((features,), dtype=x.dtype)
            )
            var = (
                ra_var.value.astype(x.dtype)
                if ra_var is not None
                else jnp.ones((features,), dtype=x.dtype)
            )
        else:
            x_f32 = x.astype(jnp.float32)
            axis_n = _CURRENT_PMAP_AXIS_NAME
            if mask_f is not None:
                m_f32 = mask_f.astype(jnp.float32)
                raw_cnt = jnp.sum(m_f32) * float(x_f32.shape[2])
                sum_x = jnp.sum(x_f32 * m_f32, axis=(0, 1, 2))
                if axis_n is not None:
                    raw_cnt = jax.lax.psum(raw_cnt, axis_name=axis_n)
                    sum_x = jax.lax.psum(sum_x, axis_name=axis_n)
                denom = jnp.maximum(raw_cnt, 1.0)
                mean_f32 = sum_x / denom
                diff = (x_f32 - mean_f32[None, None, None, :]) * m_f32
                sum_sq = jnp.sum(jnp.square(diff), axis=(0, 1, 2))
                if axis_n is not None:
                    sum_sq = jax.lax.psum(sum_sq, axis_name=axis_n)
                var_f32 = sum_sq / denom
            else:
                mean_f32 = jnp.mean(x_f32, axis=(0, 1, 2))
                if axis_n is not None:
                    mean_f32 = jax.lax.pmean(mean_f32, axis_name=axis_n)
                var_f32 = jnp.mean(
                    jnp.square(x_f32 - mean_f32[None, None, None, :]),
                    axis=(0, 1, 2),
                )
                if axis_n is not None:
                    var_f32 = jax.lax.pmean(var_f32, axis_name=axis_n)
            if (
                ra_mean is not None
                and ra_var is not None
                and not self.is_initializing()
                and self.is_mutable_collection("batch_stats")
            ):
                ra_mean.value = (
                    self.momentum * ra_mean.value
                    + (1.0 - self.momentum) * mean_f32
                )
                ra_var.value = (
                    self.momentum * ra_var.value
                    + (1.0 - self.momentum) * var_f32
                )
            mean = mean_f32.astype(x.dtype)
            var = var_f32.astype(x.dtype)

        inv = jax.lax.rsqrt(var + self.epsilon)
        y = (x - mean[None, None, None, :]) * (
            inv * scale.astype(x.dtype)
        )[None, None, None, :] + bias.astype(x.dtype)[None, None, None, :]
        if mask_f is not None:
            y = y * mask_f
        return y


class ResNetBasicBlock2D(nn.Module):
    """2D Residual Block with mask-aware 2D BatchNorm and optional Squeeze-and-Excitation."""

    channels: int
    stride: tuple[int, int] = (1, 1)
    use_se: bool = True
    use_batch_norm: bool = True

    def _norm(
        self,
        h: jax.Array,
        name: str,
        use_running_average: bool,
        mask: Optional[jax.Array],
    ) -> jax.Array:
        if self.use_batch_norm:
            return MaskedBatchNorm2D(name=name)(
                h, use_running_average=use_running_average, mask=mask
            )
        return nn.LayerNorm(reduction_axes=(-2, -1), name=name)(h)

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        use_running_average: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        in_mask_f = (
            (mask > 0).astype(x.dtype)[:, :, None, None]
            if mask is not None
            else None
        )
        if in_mask_f is not None:
            x = x * in_mask_f
        out_mask = (
            subsample_mask(mask, self.stride[0])
            if (mask is not None and self.stride[0] > 1)
            else mask
        )
        mask_f = (
            (out_mask > 0).astype(x.dtype)[:, :, None, None]
            if out_mask is not None
            else None
        )
        conv_pad: Any = (
            ((1, 1), (1, 1)) if self.stride[0] > 1 else "SAME"
        )
        down_pad: Any = (
            ((0, 0), (0, 0)) if self.stride[0] > 1 else "SAME"
        )
        residual = x
        norm_tag = "bn" if self.use_batch_norm else "ln"
        h = nn.Conv(
            features=self.channels,
            kernel_size=(3, 3),
            strides=self.stride,
            padding=conv_pad,
            use_bias=False,
            name="conv1",
        )(x)
        h = nn.relu(self._norm(h, f"{norm_tag}1", use_running_average, out_mask))
        if mask_f is not None:
            h = h * mask_f
        h = nn.Conv(
            features=self.channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="SAME",
            use_bias=False,
            name="conv2",
        )(h)
        h = self._norm(h, f"{norm_tag}2", use_running_average, out_mask)
        if mask_f is not None:
            h = h * mask_f

        if self.use_se:
            if mask_f is not None:
                denom = jnp.maximum(
                    jnp.sum(mask_f, axis=(1, 2)) * float(h.shape[2]),
                    1.0,
                )
                se = jnp.sum(h * mask_f, axis=(1, 2)) / denom
            else:
                se = jnp.mean(h, axis=(1, 2))
            bottleneck = max(8, self.channels // 4)
            se = nn.relu(nn.Dense(bottleneck, name="se1")(se))
            se = jax.nn.sigmoid(nn.Dense(self.channels, name="se2")(se))
            h = h * se[:, None, None, :]

        if residual.shape != h.shape:
            residual = nn.Conv(
                features=self.channels,
                kernel_size=(1, 1),
                strides=self.stride,
                padding=down_pad,
                use_bias=False,
                name="downsample",
            )(residual)
            residual = self._norm(
                residual, f"downsample_{norm_tag}", use_running_average, out_mask
            )

        out = nn.relu(residual + h)
        if mask_f is not None:
            out = out * mask_f
        return out


class ResNetBackbone(nn.Module):
    """2D Time-Frequency SE-ResNet backbone (Thin-ResNet / r-vector style)."""

    base_channels: int = 32
    num_blocks: Sequence[int] = (2, 2, 2, 2)
    use_se: bool = True
    out_dim: int = 256
    use_batch_norm: bool = True
    temporal_stride: int = 1

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        mask: Optional[jax.Array] = None,
        use_running_average: Optional[bool] = None,
    ) -> jax.Array:
        use_ra = (
            deterministic
            if use_running_average is None
            else bool(use_running_average)
        )
        norm_tag = "bn" if self.use_batch_norm else "ln"
        cur_mask = mask
        mask_f = (
            (cur_mask > 0).astype(x.dtype)[..., None]
            if cur_mask is not None
            else None
        )
        if mask_f is not None:
            x = x * mask_f
        # x: (B, T, F) -> (B, T, F, 1)
        h = x[..., None]
        h = nn.Conv(
            features=self.base_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="SAME",
            use_bias=False,
            name="stem_conv",
        )(h)
        if self.use_batch_norm:
            h = nn.relu(
                MaskedBatchNorm2D(name=f"stem_{norm_tag}")(
                    h, use_running_average=use_ra, mask=cur_mask
                )
            )
        else:
            h = nn.relu(
                nn.LayerNorm(reduction_axes=(-2, -1), name=f"stem_{norm_tag}")(
                    h
                )
            )
        if mask_f is not None:
            h = h * mask_f[..., None]

        t_stride = max(1, int(self.temporal_stride))
        for stage_idx, n_blocks in enumerate(self.num_blocks):
            ch = self.base_channels * (2 ** stage_idx)
            for b_idx in range(n_blocks):
                stride = (
                    (t_stride, 2) if (stage_idx > 0 and b_idx == 0) else (1, 1)
                )
                h = ResNetBasicBlock2D(
                    channels=ch,
                    stride=stride,
                    use_se=self.use_se,
                    use_batch_norm=self.use_batch_norm,
                    name=f"stage{stage_idx}_block{b_idx}",
                )(h, use_running_average=use_ra, mask=cur_mask)
                if stride[0] > 1 and cur_mask is not None:
                    cur_mask = subsample_mask(cur_mask, stride[0])

        # Collapse frequency & channel dimensions: (B, T', F', C) -> (B, T', F'*C)
        bsz, seq_len, freq_bins, ch = h.shape
        h = h.reshape(bsz, seq_len, freq_bins * ch)
        out_mask_f = (
            (cur_mask > 0).astype(x.dtype)[..., None]
            if cur_mask is not None
            else None
        )
        if self.out_dim > 0:
            h = nn.relu(nn.Dense(self.out_dim, name="out_proj")(h))
            if self.use_batch_norm:
                h = MaskedBatchNorm1D(name=f"out_{norm_tag}")(
                    h, use_running_average=use_ra, mask=cur_mask
                )
            else:
                h = nn.LayerNorm(name=f"out_{norm_tag}")(h)
        if out_mask_f is not None:
            h = h * out_mask_f
        return h


def _apply_simam_2d(
    h: jax.Array,
    mask_f: Optional[jax.Array] = None,
    eps: float = 1e-4,
) -> jax.Array:
    """Parameter-free 3D neuron energy attention (SimAM, Yang et al. ICML 2021; Qin et al. 2022)."""
    if mask_f is not None:
        denom = jnp.maximum(
            jnp.sum(mask_f, axis=(1, 2), keepdims=True) * float(h.shape[2]),
            1.0,
        )
        mu = jnp.sum(h * mask_f, axis=(1, 2), keepdims=True) / denom
        diff_sq = jnp.square(h - mu) * mask_f
        var = jnp.sum(diff_sq, axis=(1, 2), keepdims=True) / denom
    else:
        mu = jnp.mean(h, axis=(1, 2), keepdims=True)
        diff_sq = jnp.square(h - mu)
        var = jnp.mean(diff_sq, axis=(1, 2), keepdims=True)
    energy_inv = diff_sq / (4.0 * (var + eps)) + 0.5
    out = h * jax.nn.sigmoid(energy_inv)
    if mask_f is not None:
        out = out * mask_f
    return out


class SimAMSERes2Block2D(nn.Module):
    """Multi-scale 2D ERes2Net bottleneck block with SimAM, SE / fwSE, and AFF."""

    channels: int
    stride: tuple[int, int] = (1, 1)
    scale: int = 4
    width_mult: float = 2.0
    use_simam: bool = True
    use_se: bool = True
    use_fwse: bool = False
    use_aff: bool = True
    use_batch_norm: bool = True

    def _norm(
        self,
        h: jax.Array,
        name: str,
        use_running_average: bool,
        mask: Optional[jax.Array],
    ) -> jax.Array:
        if self.use_batch_norm:
            return MaskedBatchNorm2D(name=name)(
                h, use_running_average=use_running_average, mask=mask
            )
        return nn.LayerNorm(reduction_axes=(-2, -1), name=name)(h)

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        use_running_average: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        in_mask_f = (
            (mask > 0).astype(x.dtype)[:, :, None, None]
            if mask is not None
            else None
        )
        if in_mask_f is not None:
            x = x * in_mask_f
        out_mask = (
            subsample_mask(mask, self.stride[0])
            if (mask is not None and self.stride[0] > 1)
            else mask
        )
        mask_f = (
            (out_mask > 0).astype(x.dtype)[:, :, None, None]
            if out_mask is not None
            else None
        )
        is_strided = self.stride[0] > 1 or self.stride[1] > 1
        conv3_pad: Any = ((1, 1), (1, 1)) if is_strided else "SAME"
        conv1_pad: Any = ((0, 0), (0, 0)) if is_strided else "SAME"
        norm_tag = "bn" if self.use_batch_norm else "ln"

        s_cnt = max(2, int(self.scale))
        grp_w = max(8, int(round(self.channels * float(self.width_mult) / s_cnt)))
        inner_ch = s_cnt * grp_w
        residual = x

        h = nn.Conv(
            features=inner_ch,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="SAME",
            use_bias=False,
            name="pw1",
        )(x)
        h = nn.relu(self._norm(h, f"pw1_{norm_tag}", use_running_average, mask))
        if in_mask_f is not None:
            h = h * in_mask_f

        splits = jnp.split(h, s_cnt, axis=-1)
        outs = []
        if is_strided:
            for s_idx in range(s_cnt):
                yk = nn.Conv(
                    features=grp_w,
                    kernel_size=(3, 3),
                    strides=self.stride,
                    padding=conv3_pad,
                    use_bias=False,
                    name=f"res2_conv_{s_idx}",
                )(splits[s_idx])
                yk = nn.relu(
                    self._norm(
                        yk,
                        f"res2_{norm_tag}_{s_idx}",
                        use_running_average,
                        out_mask,
                    )
                )
                if mask_f is not None:
                    yk = yk * mask_f
                outs.append(yk)
        else:
            outs.append(splits[0])
            prev = splits[0]
            for s_idx in range(1, s_cnt):
                cur_in = splits[s_idx]
                if s_idx == 1:
                    fused = cur_in
                elif self.use_aff:
                    sum_xy = cur_in + prev
                    if mask_f is not None:
                        denom = jnp.maximum(
                            jnp.sum(mask_f, axis=(1, 2)) * float(sum_xy.shape[2]),
                            1.0,
                        )
                        g_ctx = jnp.sum(sum_xy * mask_f, axis=(1, 2)) / denom
                    else:
                        g_ctx = jnp.mean(sum_xy, axis=(1, 2))
                    aff_b = max(8, grp_w // 2)
                    gate = nn.relu(
                        nn.Dense(aff_b, name=f"aff1_{s_idx}")(g_ctx)
                    )
                    gate = jax.nn.sigmoid(
                        nn.Dense(grp_w, name=f"aff2_{s_idx}")(gate)
                    )[:, None, None, :]
                    fused = gate * cur_in + (1.0 - gate) * prev
                else:
                    fused = cur_in + prev
                yk = nn.Conv(
                    features=grp_w,
                    kernel_size=(3, 3),
                    strides=(1, 1),
                    padding="SAME",
                    use_bias=False,
                    name=f"res2_conv_{s_idx}",
                )(fused)
                yk = nn.relu(
                    self._norm(
                        yk,
                        f"res2_{norm_tag}_{s_idx}",
                        use_running_average,
                        out_mask,
                    )
                )
                if mask_f is not None:
                    yk = yk * mask_f
                outs.append(yk)
                prev = yk

        h = jnp.concatenate(outs, axis=-1)
        h = nn.Conv(
            features=self.channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="SAME",
            use_bias=False,
            name="pw2",
        )(h)
        h = self._norm(h, f"pw2_{norm_tag}", use_running_average, out_mask)
        if mask_f is not None:
            h = h * mask_f

        if self.use_simam:
            h = _apply_simam_2d(h, mask_f=mask_f)
        if self.use_fwse:
            # 2D Frequency-Channel Coordinate Squeeze-and-Excitation (fwSE):
            # Pools strictly across valid time frames T -> (B, F', C), preserving
            # harmonic/formant frequency position alongside channel specificity.
            freq_bins = h.shape[2]
            if mask_f is not None:
                denom_t = jnp.maximum(jnp.sum(mask_f, axis=1), 1.0)
                h_fc = jnp.sum(h * mask_f, axis=1) / denom_t  # (B, F', C)
            else:
                h_fc = jnp.mean(h, axis=1)  # (B, F', C)
            f_desc = jnp.mean(h_fc, axis=-1)  # (B, F')
            c_desc = jnp.mean(h_fc, axis=-2)  # (B, C)
            fc_cat = jnp.concatenate([f_desc, c_desc], axis=-1)
            fc_bot = max(16, (freq_bins + self.channels) // 4)
            fc_hid = nn.relu(nn.Dense(fc_bot, name="fwse_fc1")(fc_cat))
            gate_f = jax.nn.sigmoid(
                nn.Dense(freq_bins, name="fwse_f_out")(fc_hid)
            )[:, None, :, None]
            gate_c = jax.nn.sigmoid(
                nn.Dense(self.channels, name="fwse_c_out")(fc_hid)
            )[:, None, None, :]
            h = h * gate_f * gate_c
        elif self.use_se:
            if mask_f is not None:
                denom = jnp.maximum(
                    jnp.sum(mask_f, axis=(1, 2)) * float(h.shape[2]),
                    1.0,
                )
                se = jnp.sum(h * mask_f, axis=(1, 2)) / denom
            else:
                se = jnp.mean(h, axis=(1, 2))
            bottleneck = max(16, self.channels // 4)
            se = nn.relu(nn.Dense(bottleneck, name="se1")(se))
            se = jax.nn.sigmoid(nn.Dense(self.channels, name="se2")(se))
            h = h * se[:, None, None, :]

        if residual.shape != h.shape:
            residual = nn.Conv(
                features=self.channels,
                kernel_size=(1, 1),
                strides=self.stride,
                padding=conv1_pad,
                use_bias=False,
                name="downsample",
            )(residual)
            residual = self._norm(
                residual, f"downsample_{norm_tag}", use_running_average, out_mask
            )

        out = nn.relu(residual + h)
        if mask_f is not None:
            out = out * mask_f
        return out


def _apply_rope_4d(x: jax.Array) -> jax.Array:
    """Applies shift-invariant Rotary Positional Embedding (RoPE) to `(B, T, H, D_h)`."""
    seq_len = x.shape[1]
    head_dim = x.shape[-1]
    half = head_dim // 2
    if half <= 0:
        return x
    inv_freq = 1.0 / (
        10000.0 ** (jnp.arange(0, half, dtype=jnp.float32) / float(half))
    )
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    angles = pos[:, None] * inv_freq[None, :]
    cos_a = jnp.cos(angles)[None, :, None, :].astype(x.dtype)
    sin_a = jnp.sin(angles)[None, :, None, :].astype(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:2 * half]
    rot = jnp.concatenate(
        [x1 * cos_a - x2 * sin_a, x1 * sin_a + x2 * cos_a], axis=-1
    )
    if 2 * half < head_dim:
        rot = jnp.concatenate([rot, x[..., 2 * half:]], axis=-1)
    return rot


class RoPEBatchNormConformerBlock(nn.Module):
    """SGD- & AdamW-stable Conformer block with RoPE, QK-Norm, BatchNorm, and LayerScale."""

    dim: int = 512
    num_heads: int = 8
    conv_kernel_size: int = 15
    layer_scale_init: float = 0.2
    use_batch_norm: bool = True

    def _norm1d(
        self,
        h: jax.Array,
        name: str,
        use_running_average: bool,
        mask: Optional[jax.Array],
    ) -> jax.Array:
        if self.use_batch_norm:
            return MaskedBatchNorm1D(name=name)(
                h, use_running_average=use_running_average, mask=mask
            )
        return nn.LayerNorm(name=name)(h)

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        use_running_average: bool = True,
        mask: Optional[jax.Array] = None,
    ) -> jax.Array:
        bsz, seq_len, _ = x.shape
        mask_f = (
            (mask > 0).astype(x.dtype)[..., None] if mask is not None else None
        )
        ffn_dim = 2 * self.dim
        ls_init = nn.initializers.constant(float(self.layer_scale_init))

        # 1. Macaron FFN 1
        h = self._norm1d(x, "ffn1_norm", use_running_average, mask)
        h = nn.silu(nn.Dense(ffn_dim, name="ffn1_up")(h))
        h = nn.Dense(self.dim, name="ffn1_down")(h)
        ls1 = self.param("ls_ffn1", ls_init, (self.dim,))
        x = x + (0.5 * ls1[None, None, :]) * h
        if mask_f is not None:
            x = x * mask_f

        # 2. Shift-invariant RoPE + QK-Norm Multi-Head Self-Attention
        n_heads = max(1, int(self.num_heads))
        head_dim = max(2, self.dim // n_heads)
        inner_d = n_heads * head_dim
        h = self._norm1d(x, "mhsa_norm", use_running_average, mask)
        qkv = nn.Dense(3 * inner_d, use_bias=False, name="qkv_proj")(h)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape(bsz, seq_len, n_heads, head_dim)
        k = k.reshape(bsz, seq_len, n_heads, head_dim)
        v = v.reshape(bsz, seq_len, n_heads, head_dim)

        q = q * jax.lax.rsqrt(
            jnp.mean(jnp.square(q), axis=-1, keepdims=True) + 1e-6
        )
        k = k * jax.lax.rsqrt(
            jnp.mean(jnp.square(k), axis=-1, keepdims=True) + 1e-6
        )
        q = _apply_rope_4d(q)
        k = _apply_rope_4d(k)

        log_temp = self.param(
            "qk_log_scale",
            nn.initializers.constant(math.log(float(head_dim) ** 0.5)),
            (n_heads, 1, 1),
        )
        temp = jnp.minimum(jnp.exp(log_temp), 50.0).astype(x.dtype)
        q_t = jnp.transpose(q, (0, 2, 1, 3))
        k_t = jnp.transpose(k, (0, 2, 3, 1))
        v_t = jnp.transpose(v, (0, 2, 1, 3))
        attn_logits = jnp.matmul(q_t, k_t) * temp[None, :, :, :]
        if mask is not None:
            key_mask = (mask > 0)[:, None, None, :]
            attn_logits = jnp.where(key_mask, attn_logits, -1e9)
        attn_weights = jax.nn.softmax(attn_logits, axis=-1)
        ctx = jnp.matmul(attn_weights, v_t)
        ctx = jnp.transpose(ctx, (0, 2, 1, 3)).reshape(bsz, seq_len, inner_d)
        h_attn = nn.Dense(self.dim, name="mhsa_out")(ctx)
        ls_a = self.param("ls_mhsa", ls_init, (self.dim,))
        x = x + ls_a[None, None, :] * h_attn
        if mask_f is not None:
            x = x * mask_f

        # 3. BatchNorm Depthwise Convolution Module
        h = self._norm1d(x, "conv_pre_norm", use_running_average, mask)
        h = nn.Dense(2 * self.dim, name="conv_pw1")(h)
        h_a, h_b = jnp.split(h, 2, axis=-1)
        h = h_a * jax.nn.sigmoid(h_b)
        if mask_f is not None:
            h = h * mask_f
        h = nn.Conv(
            features=self.dim,
            kernel_size=(self.conv_kernel_size,),
            feature_group_count=self.dim,
            padding="SAME",
            use_bias=False,
            name="conv_dw",
        )(h)
        h = nn.silu(self._norm1d(h, "conv_bn", use_running_average, mask))
        h = nn.Dense(self.dim, name="conv_pw2")(h)
        ls_c = self.param("ls_conv", ls_init, (self.dim,))
        x = x + ls_c[None, None, :] * h
        if mask_f is not None:
            x = x * mask_f

        # 4. Macaron FFN 2
        h = self._norm1d(x, "ffn2_norm", use_running_average, mask)
        h = nn.silu(nn.Dense(ffn_dim, name="ffn2_up")(h))
        h = nn.Dense(self.dim, name="ffn2_down")(h)
        ls2 = self.param("ls_ffn2", ls_init, (self.dim,))
        x = x + (0.5 * ls2[None, None, :]) * h
        if mask_f is not None:
            x = x * mask_f
        return x


class ERes2ConformerBackbone(nn.Module):
    """Unified Spectro-Temporal Hybrid Backbone (`SimAM-ERes2Conformer`).

    Synthesizes:
    1. 2D Multi-Scale `SimAM-SERes2Net` stages (`ERes2NetV2` + `SimAM` + `SE`/`fwSE` + `AFF`)
       with mask-aware `BatchNorm2D` preserving 2D formant/harmonic shift equivariance.
    2. Multi-stage spectro-temporal feature aggregation (`MFA`, fusing Stage-3 & Stage-4
       or Stage-2, Stage-3 & Stage-4 2D representations without premature compression).
    3. Global-local `RoPE + QK-Norm + LayerScale + BatchNorm` Conformer blocks concatenated
       alongside the wide 2D spectro-temporal highway (`[z_local, h_conf]`).
    """

    base_channels: int = 64
    num_blocks: Sequence[int] = (3, 4, 6, 3)
    scale: int = 4
    width_mult: float = 2.0
    use_simam: bool = True
    use_se: bool = True
    use_fwse: bool = False
    use_aff: bool = True
    use_mfa_stage23: bool = True
    use_mfa_stage123: bool = False
    conformer_dim: int = 512
    num_conformer_layers: int = 2
    num_heads: int = 8
    conv_kernel_size: int = 15
    layer_scale_init: float = 0.2
    use_batch_norm: bool = True
    temporal_strides: Sequence[int] = (1, 1, 2, 2)

    def _norm2d(
        self,
        h: jax.Array,
        name: str,
        use_running_average: bool,
        mask: Optional[jax.Array],
    ) -> jax.Array:
        if self.use_batch_norm:
            return MaskedBatchNorm2D(name=name)(
                h, use_running_average=use_running_average, mask=mask
            )
        return nn.LayerNorm(reduction_axes=(-2, -1), name=name)(h)

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        mask: Optional[jax.Array] = None,
        use_running_average: Optional[bool] = None,
    ) -> jax.Array:
        use_ra = (
            deterministic
            if use_running_average is None
            else bool(use_running_average)
        )
        norm_tag = "bn" if self.use_batch_norm else "ln"
        cur_mask = mask
        mask_f = (
            (cur_mask > 0).astype(x.dtype)[..., None]
            if cur_mask is not None
            else None
        )
        if mask_f is not None:
            x = x * mask_f

        h = x[..., None]
        h = nn.Conv(
            features=self.base_channels,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="SAME",
            use_bias=False,
            name="stem_conv",
        )(h)
        h = nn.relu(self._norm2d(h, f"stem_{norm_tag}", use_ra, cur_mask))
        if mask_f is not None:
            h = h * mask_f[..., None]

        stage_outs = []
        stage_masks = []
        n_stages = len(self.num_blocks)
        for stage_idx, n_blk in enumerate(self.num_blocks):
            ch = self.base_channels * (2 ** stage_idx)
            s_t = (
                int(self.temporal_strides[stage_idx])
                if stage_idx < len(self.temporal_strides)
                else 1
            )
            s_t = max(1, s_t)
            s_f = 2 if stage_idx > 0 else 1
            for b_idx in range(n_blk):
                stride = (s_t, s_f) if b_idx == 0 else (1, 1)
                h = SimAMSERes2Block2D(
                    channels=ch,
                    stride=stride,
                    scale=self.scale,
                    width_mult=self.width_mult,
                    use_simam=self.use_simam,
                    use_se=self.use_se,
                    use_fwse=self.use_fwse,
                    use_aff=self.use_aff,
                    use_batch_norm=self.use_batch_norm,
                    name=f"stage{stage_idx}_block{b_idx}",
                )(h, use_running_average=use_ra, mask=cur_mask)
                if stride[0] > 1 and cur_mask is not None:
                    cur_mask = subsample_mask(cur_mask, stride[0])
            stage_outs.append(h)
            stage_masks.append(cur_mask)

        if self.use_mfa_stage123 and n_stages >= 3:
            s_t2 = (
                max(1, int(self.temporal_strides[n_stages - 2]))
                if (n_stages - 2) < len(self.temporal_strides)
                else 1
            )
            s_f2 = 2 if (n_stages - 2) > 0 else 1
            pad2: Any = ((1, 1), (1, 1)) if (s_t2 > 1 or s_f2 > 1) else "SAME"
            s1_h = stage_outs[-3]
            s1_to_s2 = nn.Conv(
                features=s1_h.shape[-1],
                kernel_size=(3, 3),
                strides=(s_t2, s_f2),
                padding=pad2,
                use_bias=False,
                name="mfa_stage12_align",
            )(s1_h)
            s1_to_s2 = nn.relu(
                self._norm2d(
                    s1_to_s2, f"mfa_align12_{norm_tag}", use_ra, stage_masks[-2]
                )
            )
            if stage_masks[-2] is not None:
                s1_to_s2 = (
                    s1_to_s2
                    * (stage_masks[-2] > 0).astype(x.dtype)[:, :, None, None]
                )
            prev_h = jnp.concatenate([s1_to_s2, stage_outs[-2]], axis=-1)
        elif self.use_mfa_stage23 and n_stages >= 2:
            prev_h = stage_outs[-2]
        else:
            prev_h = None

        if prev_h is not None:
            last_s_t = (
                max(1, int(self.temporal_strides[n_stages - 1]))
                if (n_stages - 1) < len(self.temporal_strides)
                else 1
            )
            last_s_f = 2 if (n_stages - 1) > 0 else 1
            align_pad: Any = (
                ((1, 1), (1, 1))
                if (last_s_t > 1 or last_s_f > 1)
                else "SAME"
            )
            prev_aligned = nn.Conv(
                features=stage_outs[-2].shape[-1],
                kernel_size=(3, 3),
                strides=(last_s_t, last_s_f),
                padding=align_pad,
                use_bias=False,
                name="mfa_stage_align",
            )(prev_h)
            prev_aligned = nn.relu(
                self._norm2d(prev_aligned, f"mfa_align_{norm_tag}", use_ra, cur_mask)
            )
            cat_2d = jnp.concatenate([prev_aligned, h], axis=-1)
            h = nn.Conv(
                features=h.shape[-1],
                kernel_size=(1, 1),
                strides=(1, 1),
                padding="SAME",
                use_bias=False,
                name="mfa_2d_fuse",
            )(cat_2d)
            h = nn.relu(
                self._norm2d(h, f"mfa_fuse_{norm_tag}", use_ra, cur_mask)
            )

        out_mask_f = (
            (cur_mask > 0).astype(x.dtype)[..., None]
            if cur_mask is not None
            else None
        )
        if out_mask_f is not None:
            h = h * out_mask_f[..., None]

        bsz, seq_len, freq_bins, ch = h.shape
        z_local = h.reshape(bsz, seq_len, freq_bins * ch)
        if self.num_conformer_layers <= 0 or self.conformer_dim <= 0:
            return z_local

        h_conf = nn.Dense(
            self.conformer_dim, use_bias=False, name="conf_in_proj"
        )(z_local)
        if self.use_batch_norm:
            h_conf = nn.silu(
                MaskedBatchNorm1D(name="conf_in_bn")(
                    h_conf, use_running_average=use_ra, mask=cur_mask
                )
            )
        else:
            h_conf = nn.silu(nn.LayerNorm(name="conf_in_ln")(h_conf))
        if out_mask_f is not None:
            h_conf = h_conf * out_mask_f

        for c_idx in range(self.num_conformer_layers):
            h_conf = RoPEBatchNormConformerBlock(
                dim=self.conformer_dim,
                num_heads=self.num_heads,
                conv_kernel_size=self.conv_kernel_size,
                layer_scale_init=self.layer_scale_init,
                use_batch_norm=self.use_batch_norm,
                name=f"rope_conformer_{c_idx}",
            )(h_conf, use_running_average=use_ra, mask=cur_mask)

        out = jnp.concatenate([z_local, h_conf], axis=-1)
        if out_mask_f is not None:
            out = out * out_mask_f
        return out


class ModernSpeakerEncoder(nn.Module):
    """Unified configurable speaker encoder supporting all backbones and pooling heads.

    Architecture flow (backbone -> pooling -> bottleneck -> embedding, cf. arXiv:2203.05642 Sec. 3):
    `Input (B, T, F) -> Backbone -> Temporal Pooling -> Bottleneck FFN (ReLU) -> Linear Proj -> Output (B, D)`
    (When `pooling_type == "pfas"`, the output is the packed Key-Value representation;
    when `pooling_type == "hybrid_pfas"`, the output is `[e_cos (D), keys, values]`.)
    """

    backbone_type: str = "conformer"
    pooling_type: str = "atp"
    embedding_dim: int = 192
    normalize_embedding: bool = True
    backbone_kwargs: Optional[dict[str, Any]] = None
    pooling_kwargs: Optional[dict[str, Any]] = None

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = True,
        mask: Optional[jax.Array] = None,
        use_running_average: Optional[bool] = None,
    ) -> jax.Array:
        use_ra = (
            deterministic
            if use_running_average is None
            else bool(use_running_average)
        )
        b_kwargs = dict(self.backbone_kwargs or {})
        p_kwargs = dict(self.pooling_kwargs or {})
        b_type = self.backbone_type.lower()

        if b_type == "lstm":
            frames = LstmBackbone(**b_kwargs, name="backbone")(
                x, deterministic=deterministic, mask=mask
            )
        elif b_type == "transformer":
            frames = TransformerBackbone(**b_kwargs, name="backbone")(
                x, deterministic=deterministic, mask=mask
            )
        elif b_type == "conformer":
            frames = ConformerBackbone(**b_kwargs, name="backbone")(
                x, deterministic=deterministic, mask=mask
            )
            mask = subsample_mask(mask, int(b_kwargs.get("subsample_factor", 1)))
        elif b_type == "mamba":
            frames = MambaBackbone(**b_kwargs, name="backbone")(
                x, deterministic=deterministic, mask=mask
            )
        elif b_type == "ecapa_tdnn":
            frames = EcapaTdnnBackbone(**b_kwargs, name="backbone")(
                x,
                deterministic=deterministic,
                mask=mask,
                use_running_average=use_running_average,
            )
        elif b_type == "resnet":
            frames = ResNetBackbone(**b_kwargs, name="backbone")(
                x,
                deterministic=deterministic,
                mask=mask,
                use_running_average=use_running_average,
            )
            t_stride = max(1, int(b_kwargs.get("temporal_stride", 1)))
            if t_stride > 1 and mask is not None:
                n_stages = len(b_kwargs.get("num_blocks", (2, 2, 2, 2)))
                for _ in range(max(0, n_stages - 1)):
                    mask = subsample_mask(mask, t_stride)
        elif b_type == "eres2conformer":
            frames = ERes2ConformerBackbone(**b_kwargs, name="backbone")(
                x,
                deterministic=deterministic,
                mask=mask,
                use_running_average=use_running_average,
            )
            if mask is not None:
                n_stages = len(b_kwargs.get("num_blocks", (3, 4, 6, 3)))
                t_strides = tuple(
                    b_kwargs.get("temporal_strides", (1, 1, 2, 2))
                )
                for st_i in range(n_stages):
                    s_val = (
                        max(1, int(t_strides[st_i]))
                        if st_i < len(t_strides)
                        else 1
                    )
                    if s_val > 1:
                        mask = subsample_mask(mask, s_val)
        else:
            raise ValueError(
                f"Unsupported backbone_type: {self.backbone_type}"
            )

        p_type = self.pooling_type.lower()
        pfas_sub_kwargs = p_kwargs.pop("pfas_kwargs", None)
        if p_type == "pfas":
            return pooling.PfasRepresentationHead(
                **p_kwargs, name="pfas_head"
            )(frames, mask=mask)
        elif p_type == "atp":
            pooled = pooling.AttentiveTemporalPooling(
                num_heads=int(p_kwargs.get("num_heads", 4)),
                attention_dim=int(p_kwargs.get("attention_dim", 128)),
                pooling_stats=str(p_kwargs.get("pooling_stats", "mean_std")),
                subspace_heads=bool(p_kwargs.get("subspace_heads", True)),
                eps=float(p_kwargs.get("eps", 1e-4)),
                name="pool",
            )(frames, mask=mask)
        elif p_type in ("catp", "hybrid_pfas"):
            pooled = pooling.ContextAttentiveTemporalPooling(
                num_heads=int(p_kwargs.get("num_heads", 16)),
                attention_dim=int(p_kwargs.get("attention_dim", 128)),
                pooling_stats=str(p_kwargs.get("pooling_stats", "mean_std")),
                subspace_heads=bool(p_kwargs.get("subspace_heads", True)),
                use_global_context=bool(
                    p_kwargs.get("use_global_context", True)
                ),
                eps=float(p_kwargs.get("eps", 1e-4)),
                name="pool",
            )(frames, mask=mask)
        elif p_type == "mean":
            pooled = pooling.MeanPooling(name="pool")(frames, mask=mask)
        elif p_type == "last":
            pooled = pooling.LastFramePooling(name="pool")(frames, mask=mask)
        elif p_type == "stats":
            pooled = pooling.StatsPooling(name="pool")(frames, mask=mask)
        elif p_type == "sap":
            pooled = pooling.SelfAttentivePooling(
                attention_dim=int(p_kwargs.get("attention_dim", 128)),
                name="pool",
            )(frames, mask=mask)
        elif p_type == "asp":
            pooled = pooling.AttentiveStatsPooling(
                attention_dim=int(p_kwargs.get("attention_dim", 128)),
                use_global_context=bool(
                    p_kwargs.get("use_global_context", True)
                ),
                name="pool",
            )(frames, mask=mask)
        elif p_type == "cumulative_stats":
            pooled = pooling.CumulativeStatsPooling(name="pool")(
                frames, mask=mask
            )
        else:
            raise ValueError(f"Unsupported pooling_type: {self.pooling_type}")

        # Post-pooling bottleneck / BN-Neck:
        use_bn_neck = bool(p_kwargs.get("use_bn_neck", False))
        if use_bn_neck:
            emb_in = MaskedBatchNorm1D(name="neck_bn1")(
                pooled[:, None, :], use_running_average=use_ra
            )[:, 0, :]
            emb = nn.Dense(
                self.embedding_dim, use_bias=False, name="embedding_proj"
            )(emb_in)
            emb = MaskedBatchNorm1D(use_bias=False, name="neck_bn2")(
                emb[:, None, :], use_running_average=use_ra
            )[:, 0, :]
        else:
            emb = nn.LayerNorm(name="bottleneck_ln")(pooled)
            use_nonlinear = bool(p_kwargs.get("use_nonlinear_bottleneck", True))
            if use_nonlinear:
                bottleneck_dim = int(p_kwargs.get("bottleneck_dim", 256))
                emb = nn.Dense(bottleneck_dim, name="bottleneck_fc")(emb)
                emb = nn.LayerNorm(name="bottleneck_act_ln")(emb)
                emb = nn.relu(emb)
            emb = nn.Dense(self.embedding_dim, name="embedding_proj")(emb)
        if self.normalize_embedding:
            emb = emb / (jnp.linalg.norm(emb, axis=-1, keepdims=True) + 1e-6)
        if p_type == "hybrid_pfas":
            pfas_out = pooling.PfasRepresentationHead(
                **(pfas_sub_kwargs or {}), name="pfas_head"
            )(frames, mask=mask)
            return jnp.concatenate([emb, pfas_out], axis=-1)
        return emb
