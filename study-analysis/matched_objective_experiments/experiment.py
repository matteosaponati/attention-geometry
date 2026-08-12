"""Self-contained model, data, training, and evaluation logic for the sweep.

The code intentionally uses only NumPy.  It supports the minimal one-layer,
one-head transformer used by the preceding controls, an otherwise matched
version with one feed-forward/MLP block, a direct-WQK version whose only
trainable attention matrix is the bilinear form used to compute attention
scores, and an otherwise matched direct-WQK version that uses the raw
bilinear scores without an attention softmax. A parameter-matched multi-head
direct-WQK version partitions the columns of the same square matrix across
heads while leaving the key and value channel slices unprojected. A matched
extension adds learned value and attention-output projections while retaining
the direct score matrix and the same head partition. The standard multi-head
variants instead use factorized query/key projections together with learned
value and output projections and per-head attention softmax, optionally
followed by a pre-normalized GELU MLP block. The deepest variant stacks two
identically structured attention-plus-MLP blocks.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


Array = np.ndarray
DATASETS = ("reciprocal_two_cycle", "irreversible")
OBJECTIVES = ("uniform_mlm", "target_only_ar")


@dataclass(frozen=True)
class ExperimentConfig:
    steps: int = 1000
    batch_size: int = 32
    sequence_length: int = 16
    vocabulary_size: int = 256
    hidden_bits: int = 1
    uniform_mask_probability: float = 0.15
    target_ar_probability: float = 0.30
    learning_rate: float = 1e-3
    warmup_steps: int = 50
    learning_rate_schedule: str = "warmup_linear_decay"
    validation_batches: int = 64
    curve_validation_batches: int = 16
    curve_every: int = 50
    architecture: str = "attention_only"
    mlp_expansion: int = 4
    target_head_dimension: int = 16
    minimum_head_dimension: int = 8

    def validate(self) -> None:
        if self.sequence_length <= 0:
            raise ValueError("sequence length must be positive")
        if self.vocabulary_size != 256:
            raise ValueError("the matched experiment requires vocabulary size 256")
        if self.sequence_length % 2:
            raise ValueError("sequence length must be even")
        if self.vocabulary_size % (1 << self.hidden_bits):
            raise ValueError("vocabulary size must be divisible by 2**hidden_bits")
        if self.steps <= 0 or self.batch_size <= 0:
            raise ValueError("steps and batch size must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning rate must be positive")
        if not 0 <= self.warmup_steps < self.steps:
            raise ValueError("warmup steps must lie in [0, steps)")
        if self.learning_rate_schedule not in {
            "warmup_linear_decay",
            "warmup_constant",
            "constant",
        }:
            raise ValueError(
                "learning rate schedule must be warmup_linear_decay, "
                "warmup_constant, or constant"
            )
        if self.architecture not in {
            "attention_only",
            "attention_mlp",
            "direct_wqk",
            "direct_wqk_no_softmax",
            "direct_wqk_multihead",
            "direct_wqk_multihead_wv_wo",
            "direct_wqk_multihead_wv_wo_no_softmax",
            "standard_multihead",
            "standard_multihead_mlp",
            "standard_multihead_2layer_mlp",
        }:
            raise ValueError(
                "architecture must be attention_only, attention_mlp, "
                "direct_wqk, direct_wqk_no_softmax, or "
                "direct_wqk_multihead, direct_wqk_multihead_wv_wo, or "
                "direct_wqk_multihead_wv_wo_no_softmax, standard_multihead, "
                "standard_multihead_mlp, or standard_multihead_2layer_mlp"
            )
        if self.mlp_expansion <= 0:
            raise ValueError("MLP expansion must be positive")
        if self.minimum_head_dimension <= 0:
            raise ValueError("minimum head dimension must be positive")
        if self.target_head_dimension < self.minimum_head_dimension:
            raise ValueError(
                "target head dimension must be at least the minimum"
            )
        if not 0.0 < self.uniform_mask_probability <= 1.0:
            raise ValueError("uniform mask probability must lie in (0, 1]")
        if not 0.0 < self.target_ar_probability <= 1.0:
            raise ValueError("target AR probability must lie in (0, 1]")
        uniform_budget = self.sequence_length * self.uniform_mask_probability
        target_budget = self.sequence_length / 2 * self.target_ar_probability
        if not math.isclose(uniform_budget, target_budget):
            raise ValueError(
                "the two objectives must have the same expected token budget"
            )


@dataclass
class Model:
    token_embedding: Array
    position_embedding: Array
    wq: Array | None
    wk: Array | None
    wv: Array | None
    wqk: Array | None
    wo: Array | None
    output: Array
    output_bias: Array
    mlp_up: Array | None = None
    mlp_up_bias: Array | None = None
    mlp_down: Array | None = None
    mlp_down_bias: Array | None = None
    attention_softmax: bool = True
    attention_heads: int = 1
    second_layer: Model | None = None

    def layer_parameters(self) -> dict[str, Array]:
        """Return parameters belonging to this transformer block only."""
        optional = {
            "wq": self.wq,
            "wk": self.wk,
            "wv": self.wv,
            "wqk": self.wqk,
            "wo": self.wo,
            "mlp_up": self.mlp_up,
            "mlp_up_bias": self.mlp_up_bias,
            "mlp_down": self.mlp_down,
            "mlp_down_bias": self.mlp_down_bias,
        }
        return {
            name: value for name, value in optional.items() if value is not None
        }

    def parameters(self) -> dict[str, Array]:
        parameters = {
            "token_embedding": self.token_embedding,
            "position_embedding": self.position_embedding,
            "output": self.output,
            "output_bias": self.output_bias,
        }
        parameters.update(self.layer_parameters())
        if self.second_layer is not None:
            if self.second_layer.second_layer is not None:
                raise ValueError("only two transformer layers are supported")
            parameters.update(
                {
                    f"layer2_{name}": value
                    for name, value in self.second_layer.layer_parameters().items()
                }
            )
        return parameters

    @property
    def num_layers(self) -> int:
        return 2 if self.second_layer is not None else 1

    @property
    def dimension(self) -> int:
        return int(self.position_embedding.shape[1])

    @property
    def has_direct_wqk(self) -> bool:
        if self.wqk is not None:
            if self.wq is not None or self.wk is not None:
                raise ValueError("direct WQK cannot coexist with WQ or WK")
            if (self.wv is None) != (self.wo is None):
                raise ValueError(
                    "direct WQK value and output projections must be both "
                    "present or both absent"
                )
            if self.has_mlp:
                raise ValueError("direct WQK does not include an MLP")
            if self.attention_heads <= 0 or self.dimension % self.attention_heads:
                raise ValueError(
                    "attention head count must be positive and divide the width"
                )
            return True
        if self.wq is None or self.wk is None or self.wv is None:
            raise ValueError(
                "factorized attention requires WQ, WK, and WV"
            )
        if self.attention_heads <= 0 or self.dimension % self.attention_heads:
            raise ValueError(
                "attention head count must be positive and divide the width"
            )
        return False

    @property
    def head_dimension(self) -> int:
        if self.dimension % self.attention_heads:
            raise ValueError("attention head count must divide the model width")
        return self.dimension // self.attention_heads

    @property
    def has_mlp(self) -> bool:
        values = (
            self.mlp_up,
            self.mlp_up_bias,
            self.mlp_down,
            self.mlp_down_bias,
        )
        if any(value is None for value in values):
            if not all(value is None for value in values):
                raise ValueError("MLP parameters must be all present or all absent")
            return False
        return True


class AdamW:
    """AdamW with the exact settings used in the earlier controls."""

    def __init__(
        self,
        parameters: dict[str, Array],
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.m = {name: np.zeros_like(value) for name, value in parameters.items()}
        self.v = {name: np.zeros_like(value) for name, value in parameters.items()}
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.step_number = 0

    def step(
        self,
        parameters: dict[str, Array],
        gradients: dict[str, Array],
        learning_rate: float,
    ) -> None:
        self.step_number += 1
        correction1 = 1.0 - self.beta1**self.step_number
        correction2 = 1.0 - self.beta2**self.step_number
        decayed = {
            "wq",
            "wk",
            "wv",
            "wqk",
            "wo",
            "output",
            "mlp_up",
            "mlp_down",
        }
        for name, parameter in parameters.items():
            gradient = gradients[name]
            self.m[name] *= self.beta1
            self.m[name] += (1.0 - self.beta1) * gradient
            self.v[name] *= self.beta2
            self.v[name] += (1.0 - self.beta2) * gradient * gradient
            update = (self.m[name] / correction1) / (
                np.sqrt(self.v[name] / correction2) + self.epsilon
            )
            canonical_name = (
                name[len("layer2_") :] if name.startswith("layer2_") else name
            )
            if canonical_name in decayed:
                update += self.weight_decay * parameter
            parameter -= learning_rate * update


def recommended_attention_heads(
    dimension: int,
    target_head_dimension: int = 16,
    minimum_head_dimension: int = 8,
) -> int:
    """Choose an exact divisor whose head width is closest to the target."""
    if dimension <= 0:
        raise ValueError("model width must be positive")
    if minimum_head_dimension <= 0:
        raise ValueError("minimum head dimension must be positive")
    if target_head_dimension < minimum_head_dimension:
        raise ValueError("target head dimension must be at least the minimum")
    candidates = [
        heads
        for heads in range(1, dimension + 1)
        if dimension % heads == 0
        and dimension // heads >= minimum_head_dimension
    ]
    if not candidates:
        return 1
    return min(
        candidates,
        key=lambda heads: (
            abs(dimension // heads - target_head_dimension),
            heads,
        ),
    )


def initialize_model(
    rng: np.random.Generator,
    vocabulary_size: int,
    sequence_length: int,
    dimension: int,
    architecture: str = "attention_only",
    mlp_expansion: int = 4,
    target_head_dimension: int = 16,
    minimum_head_dimension: int = 8,
) -> Model:
    if architecture not in {
        "attention_only",
        "attention_mlp",
        "direct_wqk",
        "direct_wqk_no_softmax",
        "direct_wqk_multihead",
        "direct_wqk_multihead_wv_wo",
        "direct_wqk_multihead_wv_wo_no_softmax",
        "standard_multihead",
        "standard_multihead_mlp",
        "standard_multihead_2layer_mlp",
    }:
        raise ValueError(f"unknown architecture: {architecture}")
    if mlp_expansion <= 0:
        raise ValueError("MLP expansion must be positive")
    dtype = np.float32
    xavier = 1.0 / math.sqrt(dimension)
    # Draw every baseline parameter first and in the original order.  This
    # keeps the attention-only parameters bit-identical across the paired
    # architectures; MLP-specific draws are appended afterwards.
    token_embedding = rng.normal(
        0.0, 0.02, size=(vocabulary_size + 1, dimension)
    ).astype(dtype)
    position_embedding = rng.normal(
        0.0, 0.02, size=(sequence_length, dimension)
    ).astype(dtype)
    initial_wq = (
        rng.standard_normal((dimension, dimension), dtype=dtype) * xavier
    )
    initial_wk = (
        rng.standard_normal((dimension, dimension), dtype=dtype) * xavier
    )
    initial_wv = (
        rng.standard_normal((dimension, dimension), dtype=dtype) * xavier
    )
    output = (
        rng.standard_normal((dimension, vocabulary_size), dtype=dtype) * xavier
    )
    if architecture in {
        "direct_wqk",
        "direct_wqk_no_softmax",
        "direct_wqk_multihead",
        "direct_wqk_multihead_wv_wo",
        "direct_wqk_multihead_wv_wo_no_softmax",
    }:
        # Initialize the direct parameter to the exact WQ @ WK.T that the
        # paired factorized model would have had, then discard the factors.
        # Shared embeddings and the vocabulary readout remain bit-identical.
        wq = None
        wk = None
        wv = (
            initial_wv
            if architecture in {
                "direct_wqk_multihead_wv_wo",
                "direct_wqk_multihead_wv_wo_no_softmax",
            }
            else None
        )
        wqk = (initial_wq @ initial_wk.T).astype(dtype, copy=False)
    else:
        wq = initial_wq
        wk = initial_wk
        wv = initial_wv
        wqk = None
    wo = (
        rng.standard_normal((dimension, dimension), dtype=dtype) * xavier
        if architecture in {
            "direct_wqk_multihead_wv_wo",
            "direct_wqk_multihead_wv_wo_no_softmax",
            "standard_multihead",
            "standard_multihead_mlp",
            "standard_multihead_2layer_mlp",
        }
        else None
    )
    model = Model(
        token_embedding=token_embedding,
        position_embedding=position_embedding,
        wq=wq,
        wk=wk,
        wv=wv,
        wqk=wqk,
        wo=wo,
        output=output,
        output_bias=np.zeros(vocabulary_size, dtype=dtype),
        attention_softmax=architecture not in {
            "direct_wqk_no_softmax",
            "direct_wqk_multihead_wv_wo_no_softmax",
        },
        attention_heads=(
            recommended_attention_heads(
                dimension,
                target_head_dimension,
                minimum_head_dimension,
            )
            if architecture in {
                "direct_wqk_multihead",
                "direct_wqk_multihead_wv_wo",
                "direct_wqk_multihead_wv_wo_no_softmax",
                "standard_multihead",
                "standard_multihead_mlp",
                "standard_multihead_2layer_mlp",
            }
            else 1
        ),
    )
    if architecture in {
        "attention_mlp",
        "standard_multihead_mlp",
        "standard_multihead_2layer_mlp",
    }:
        mlp_dimension = dimension * mlp_expansion
        model.mlp_up = (
            rng.standard_normal((dimension, mlp_dimension), dtype=dtype)
            / math.sqrt(dimension)
        )
        model.mlp_up_bias = np.zeros(mlp_dimension, dtype=dtype)
        model.mlp_down = (
            rng.standard_normal((mlp_dimension, dimension), dtype=dtype)
            / math.sqrt(mlp_dimension)
        )
        model.mlp_down_bias = np.zeros(dimension, dtype=dtype)
    if architecture == "standard_multihead_2layer_mlp":
        second_layer = Model(
            token_embedding=model.token_embedding,
            position_embedding=model.position_embedding,
            wq=(
                rng.standard_normal((dimension, dimension), dtype=dtype)
                * xavier
            ),
            wk=(
                rng.standard_normal((dimension, dimension), dtype=dtype)
                * xavier
            ),
            wv=(
                rng.standard_normal((dimension, dimension), dtype=dtype)
                * xavier
            ),
            wqk=None,
            wo=(
                rng.standard_normal((dimension, dimension), dtype=dtype)
                * xavier
            ),
            output=model.output,
            output_bias=model.output_bias,
            attention_softmax=True,
            attention_heads=model.attention_heads,
        )
        mlp_dimension = dimension * mlp_expansion
        second_layer.mlp_up = (
            rng.standard_normal((dimension, mlp_dimension), dtype=dtype)
            / math.sqrt(dimension)
        )
        second_layer.mlp_up_bias = np.zeros(mlp_dimension, dtype=dtype)
        second_layer.mlp_down = (
            rng.standard_normal((mlp_dimension, dimension), dtype=dtype)
            / math.sqrt(mlp_dimension)
        )
        second_layer.mlp_down_bias = np.zeros(dimension, dtype=dtype)
        model.second_layer = second_layer
    return model


def build_reciprocal_two_cycles(vocabulary_size: int, seed: int) -> Array:
    """Return a fixed-point-free involution made from directed 2-cycles."""
    if vocabulary_size % 2:
        raise ValueError("vocabulary size must be even")
    order = np.random.default_rng(seed).permutation(vocabulary_size)
    pairs = order.reshape(-1, 2)
    mapping = np.empty(vocabulary_size, dtype=np.int64)
    mapping[pairs[:, 0]] = pairs[:, 1]
    mapping[pairs[:, 1]] = pairs[:, 0]
    if not np.array_equal(mapping[mapping], np.arange(vocabulary_size)):
        raise AssertionError("the reciprocal mapping is not an involution")
    if np.any(mapping == np.arange(vocabulary_size)):
        raise AssertionError("the reciprocal mapping contains a fixed point")
    return mapping


def make_sequences(
    sources: Array,
    dataset: str,
    reciprocal_mapping: Array,
    vocabulary_size: int,
    hidden_bits: int,
) -> Array:
    """Build eight sources followed by eight reversed right-hand targets."""
    if dataset == "reciprocal_two_cycle":
        right = reciprocal_mapping[sources]
    elif dataset == "irreversible":
        retained_cardinality = vocabulary_size >> hidden_bits
        retained = sources >> hidden_bits
        bit_mask = (1 << hidden_bits) - 1
        neighbor_bits = np.roll(retained, -1, axis=1) & bit_mask
        right = retained + retained_cardinality * neighbor_bits
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    return np.concatenate([sources, right[:, ::-1]], axis=1)


def sample_sources(
    rng: np.random.Generator,
    batch_size: int,
    sequence_length: int,
    vocabulary_size: int,
) -> Array:
    return rng.integers(
        0,
        vocabulary_size,
        size=(batch_size, sequence_length // 2),
        dtype=np.int64,
    )


def sample_uniform_mask(
    rng: np.random.Generator,
    batch_size: int,
    sequence_length: int,
    probability: float,
) -> Array:
    mask = rng.random((batch_size, sequence_length)) < probability
    if not mask.any():
        mask[
            rng.integers(0, batch_size), rng.integers(0, sequence_length)
        ] = True
    return mask


def sample_target_ar_mask(
    rng: np.random.Generator,
    batch_size: int,
    sequence_length: int,
    probability: float,
) -> Array:
    """Select next-token losses whose predicted tokens lie in the RHS."""
    half = sequence_length // 2
    mask = np.zeros((batch_size, sequence_length - 1), dtype=bool)
    mask[:, half - 1 :] = rng.random((batch_size, half)) < probability
    if not mask.any():
        mask[
            rng.integers(0, batch_size),
            rng.integers(half - 1, sequence_length - 1),
        ] = True
    return mask


def layer_norm_forward(
    x: Array, epsilon: float = 1e-5
) -> tuple[Array, tuple[Array, Array]]:
    centered = x - x.mean(axis=-1, keepdims=True)
    inverse_std = 1.0 / np.sqrt(
        np.mean(centered * centered, axis=-1, keepdims=True) + epsilon
    )
    normalized = centered * inverse_std
    return normalized, (normalized, inverse_std)


def layer_norm_backward(gradient: Array, cache: tuple[Array, Array]) -> Array:
    normalized, inverse_std = cache
    dimension = gradient.shape[-1]
    return (inverse_std / dimension) * (
        dimension * gradient
        - gradient.sum(axis=-1, keepdims=True)
        - normalized * (gradient * normalized).sum(axis=-1, keepdims=True)
    )


def gelu_forward(x: Array) -> tuple[Array, tuple[Array, Array]]:
    """Tanh-approximate GELU and the values needed for its exact derivative."""
    coefficient = math.sqrt(2.0 / math.pi)
    transformed = coefficient * (x + 0.044715 * x * x * x)
    tanh_transformed = np.tanh(transformed)
    return 0.5 * x * (1.0 + tanh_transformed), (x, tanh_transformed)


def gelu_backward(gradient: Array, cache: tuple[Array, Array]) -> Array:
    x, tanh_transformed = cache
    coefficient = math.sqrt(2.0 / math.pi)
    derivative = 0.5 * (1.0 + tanh_transformed) + 0.5 * x * (
        1.0 - tanh_transformed * tanh_transformed
    ) * coefficient * (1.0 + 3.0 * 0.044715 * x * x)
    return gradient * derivative


def _block_forward(
    model: Model, x: Array, causal: bool
) -> tuple[Array, tuple[Any, ...]]:
    batch_size, sequence_length, _ = x.shape
    dimension = model.dimension
    normalized, norm_cache = layer_norm_forward(x)
    if model.has_direct_wqk:
        assert model.wqk is not None
        if model.attention_heads > 1:
            heads = model.attention_heads
            head_dimension = model.head_dimension
            q = (normalized @ model.wqk).reshape(
                batch_size, sequence_length, heads, head_dimension
            ).transpose(0, 2, 1, 3)
            k = normalized.reshape(
                batch_size, sequence_length, heads, head_dimension
            ).transpose(0, 2, 1, 3)
            if model.wv is None:
                v = k
            else:
                v = (normalized @ model.wv).reshape(
                    batch_size, sequence_length, heads, head_dimension
                ).transpose(0, 2, 1, 3)
            attention_logits = (
                q @ k.swapaxes(-1, -2)
            ) / math.sqrt(head_dimension)
        else:
            q = None
            k = None
            v = (
                normalized
                if model.wv is None
                else normalized @ model.wv
            )
            attention_logits = (
                (normalized @ model.wqk) @ normalized.swapaxes(1, 2)
            ) / math.sqrt(dimension)
    else:
        assert model.wq is not None
        assert model.wk is not None
        assert model.wv is not None
        q = normalized @ model.wq
        k = normalized @ model.wk
        v = normalized @ model.wv
        if model.attention_heads > 1:
            heads = model.attention_heads
            head_dimension = model.head_dimension
            q = q.reshape(
                batch_size, sequence_length, heads, head_dimension
            ).transpose(0, 2, 1, 3)
            k = k.reshape(
                batch_size, sequence_length, heads, head_dimension
            ).transpose(0, 2, 1, 3)
            v = v.reshape(
                batch_size, sequence_length, heads, head_dimension
            ).transpose(0, 2, 1, 3)
            attention_logits = (
                q @ k.swapaxes(-1, -2)
            ) / math.sqrt(head_dimension)
        else:
            attention_logits = (q @ k.swapaxes(1, 2)) / math.sqrt(dimension)
    if causal:
        future = np.triu(
            np.ones((sequence_length, sequence_length), dtype=bool), k=1
        )
        if model.attention_heads > 1:
            attention_logits[:, :, future] = (
                -1e9 if model.attention_softmax else 0.0
            )
        else:
            attention_logits[:, future] = (
                -1e9 if model.attention_softmax else 0.0
            )
    if model.attention_softmax:
        attention_logits -= attention_logits.max(axis=-1, keepdims=True)
        attention = np.exp(attention_logits)
        attention /= attention.sum(axis=-1, keepdims=True)
    else:
        attention = attention_logits
    attention_output = attention @ v
    if model.attention_heads > 1:
        attention_output = attention_output.transpose(0, 2, 1, 3).reshape(
            batch_size, sequence_length, dimension
        )
    projected_attention_output = (
        attention_output
        if model.wo is None
        else attention_output @ model.wo
    )
    attention_hidden = normalized + projected_attention_output
    attention_cache = (
        normalized,
        norm_cache,
        q,
        k,
        v,
        attention,
        causal,
        attention_output,
    )
    mlp_cache = None
    hidden = attention_hidden
    if model.has_mlp:
        assert model.mlp_up is not None
        assert model.mlp_up_bias is not None
        assert model.mlp_down is not None
        assert model.mlp_down_bias is not None
        mlp_normalized, mlp_norm_cache = layer_norm_forward(attention_hidden)
        mlp_pre_activation = mlp_normalized @ model.mlp_up + model.mlp_up_bias
        mlp_activation, gelu_cache = gelu_forward(mlp_pre_activation)
        hidden = (
            attention_hidden
            + mlp_activation @ model.mlp_down
            + model.mlp_down_bias
        )
        mlp_cache = (
            mlp_normalized,
            mlp_norm_cache,
            mlp_activation,
            gelu_cache,
        )
    cache = (attention_cache, mlp_cache)
    return hidden, cache


def _attention_forward(
    model: Model, token_ids: Array, causal: bool
) -> tuple[Array, tuple[Any, ...]]:
    _, sequence_length = token_ids.shape
    positions = np.arange(sequence_length)
    x = (
        model.token_embedding[token_ids]
        + model.position_embedding[positions][None, :, :]
    )
    hidden, first_cache = _block_forward(model, x, causal)
    second_cache = None
    if model.second_layer is not None:
        hidden, second_cache = _block_forward(
            model.second_layer, hidden, causal
        )
    return hidden, (token_ids, first_cache, second_cache)


def _block_backward(
    model: Model, dhidden: Array, cache: tuple[Any, ...]
) -> tuple[dict[str, Array], Array]:
    attention_cache, mlp_cache = cache
    gradients: dict[str, Array] = {}
    dattn_hidden = dhidden
    if mlp_cache is not None:
        assert model.mlp_up is not None
        assert model.mlp_down is not None
        mlp_normalized, mlp_norm_cache, mlp_activation, gelu_cache = mlp_cache
        dimension = model.dimension
        mlp_dimension = model.mlp_down.shape[0]
        flat_gradient = dhidden.reshape(-1, dimension)
        flat_activation = mlp_activation.reshape(-1, mlp_dimension)
        gradients["mlp_down"] = flat_activation.T @ flat_gradient
        gradients["mlp_down_bias"] = flat_gradient.sum(axis=0)
        dactivation = dhidden @ model.mlp_down.T
        dpre_activation = gelu_backward(dactivation, gelu_cache)
        flat_normalized = mlp_normalized.reshape(-1, dimension)
        flat_pre_gradient = dpre_activation.reshape(-1, mlp_dimension)
        gradients["mlp_up"] = flat_normalized.T @ flat_pre_gradient
        gradients["mlp_up_bias"] = flat_pre_gradient.sum(axis=0)
        dmlp_normalized = dpre_activation @ model.mlp_up.T
        dattn_hidden = dhidden + layer_norm_backward(
            dmlp_normalized, mlp_norm_cache
        )

    (
        normalized,
        norm_cache,
        q,
        k,
        v,
        attention,
        causal,
        attention_output,
    ) = attention_cache
    dimension = model.dimension
    dnormalized = dattn_hidden.copy()
    dattn_output = dattn_hidden
    if model.wo is not None:
        flat_attention_output = attention_output.reshape(-1, dimension)
        flat_dattn_hidden = dattn_hidden.reshape(-1, dimension)
        gradients["wo"] = flat_attention_output.T @ flat_dattn_hidden
        dattn_output = dattn_hidden @ model.wo.T
    if model.attention_heads > 1:
        assert q is not None
        assert k is not None
        batch_size, sequence_length = normalized.shape[:2]
        heads = model.attention_heads
        head_dimension = model.head_dimension
        dattn_heads = dattn_output.reshape(
            batch_size, sequence_length, heads, head_dimension
        ).transpose(0, 2, 1, 3)
        dattention = dattn_heads @ v.swapaxes(-1, -2)
        dv = attention.swapaxes(-1, -2) @ dattn_heads
        if model.attention_softmax:
            dattention_logits = attention * (
                dattention
                - (dattention * attention).sum(axis=-1, keepdims=True)
            )
        else:
            dattention_logits = dattention
            if causal:
                future = np.triu(
                    np.ones(attention.shape[-2:], dtype=bool), k=1
                )
                dattention_logits[:, :, future] = 0.0
        scale = 1.0 / math.sqrt(head_dimension)
        dq = (dattention_logits @ k) * scale
        dk = (dattention_logits.swapaxes(-1, -2) @ q) * scale
        dq_full = dq.transpose(0, 2, 1, 3).reshape(
            batch_size, sequence_length, dimension
        )
        dk_full = dk.transpose(0, 2, 1, 3).reshape(
            batch_size, sequence_length, dimension
        )
        dv_full = dv.transpose(0, 2, 1, 3).reshape(
            batch_size, sequence_length, dimension
        )
        flat_normalized = normalized.reshape(-1, dimension)
        if model.has_direct_wqk:
            assert model.wqk is not None
            gradients["wqk"] = (
                flat_normalized.T @ dq_full.reshape(-1, dimension)
            )
            dnormalized += dq_full @ model.wqk.T + dk_full
            if model.wv is None:
                dnormalized += dv_full
            else:
                gradients["wv"] = (
                    flat_normalized.T @ dv_full.reshape(-1, dimension)
                )
                dnormalized += dv_full @ model.wv.T
        else:
            assert model.wq is not None
            assert model.wk is not None
            assert model.wv is not None
            gradients.update(
                wq=flat_normalized.T @ dq_full.reshape(-1, dimension),
                wk=flat_normalized.T @ dk_full.reshape(-1, dimension),
                wv=flat_normalized.T @ dv_full.reshape(-1, dimension),
            )
            dnormalized += (
                dq_full @ model.wq.T
                + dk_full @ model.wk.T
                + dv_full @ model.wv.T
            )
    else:
        dattention = dattn_output @ v.swapaxes(1, 2)
        dv = attention.swapaxes(1, 2) @ dattn_output
        if model.attention_softmax:
            dattention_logits = attention * (
                dattention - (dattention * attention).sum(axis=-1, keepdims=True)
            )
        else:
            dattention_logits = dattention
            if causal:
                future = np.triu(
                    np.ones(attention.shape[-2:], dtype=bool), k=1
                )
                dattention_logits[:, future] = 0.0
        scale = 1.0 / math.sqrt(dimension)
        if model.has_direct_wqk:
            assert model.wqk is not None
            normalized_transposed = normalized.swapaxes(1, 2)
            gradients["wqk"] = (
                (
                    normalized_transposed
                    @ dattention_logits
                    @ normalized
                ).sum(axis=0)
                * scale
            )
            if model.wv is None:
                dnormalized += dv
            else:
                flat_normalized = normalized.reshape(-1, dimension)
                gradients["wv"] = (
                    flat_normalized.T @ dv.reshape(-1, dimension)
                )
                dnormalized += dv @ model.wv.T
            dnormalized += (
                (dattention_logits @ normalized) @ model.wqk.T
                + (dattention_logits.swapaxes(1, 2) @ normalized) @ model.wqk
            ) * scale
        else:
            assert q is not None
            assert k is not None
            assert model.wq is not None
            assert model.wk is not None
            assert model.wv is not None
            dq = (dattention_logits @ k) * scale
            dk = (dattention_logits.swapaxes(1, 2) @ q) * scale
            flat_normalized = normalized.reshape(-1, dimension)
            gradients.update(
                wq=flat_normalized.T @ dq.reshape(-1, dimension),
                wk=flat_normalized.T @ dk.reshape(-1, dimension),
                wv=flat_normalized.T @ dv.reshape(-1, dimension),
            )
            dnormalized += (
                dq @ model.wq.T + dk @ model.wk.T + dv @ model.wv.T
            )
    dx = layer_norm_backward(dnormalized, norm_cache)
    return gradients, dx


def _attention_backward(
    model: Model, dhidden: Array, cache: tuple[Any, ...]
) -> dict[str, Array]:
    token_ids, first_cache, second_cache = cache
    gradients: dict[str, Array] = {}
    if model.second_layer is not None:
        if second_cache is None:
            raise ValueError("missing second-layer forward cache")
        second_gradients, dhidden = _block_backward(
            model.second_layer, dhidden, second_cache
        )
        gradients.update(
            {
                f"layer2_{name}": value
                for name, value in second_gradients.items()
            }
        )
    first_gradients, dx = _block_backward(model, dhidden, first_cache)
    gradients.update(first_gradients)
    dimension = model.dimension
    gradients["token_embedding"] = np.zeros_like(model.token_embedding)
    np.add.at(
        gradients["token_embedding"],
        token_ids.ravel(),
        dx.reshape(-1, dimension),
    )
    gradients["position_embedding"] = dx.sum(axis=0)
    return gradients


def _selected_output(
    model: Model, selected_hidden: Array, selected_targets: Array
) -> tuple[float, float, Array]:
    logits = selected_hidden @ model.output + model.output_bias
    logits -= logits.max(axis=-1, keepdims=True)
    exponentials = np.exp(logits)
    normalizers = exponentials.sum(axis=-1, keepdims=True)
    probabilities = exponentials / normalizers
    count = len(selected_targets)
    if count == 0:
        raise ValueError("at least one prediction must be selected")
    # Compute cross-entropy from log-sum-exp instead of clipping probabilities.
    # Raw (non-softmax) attention can produce large vocabulary-logit gaps, for
    # which probability clipping would make the reported loss inconsistent
    # with the standard softmax-cross-entropy gradient below.
    loss = -float(
        (
            logits[np.arange(count), selected_targets]
            - np.log(normalizers[:, 0])
        ).mean()
    )
    accuracy = float((probabilities.argmax(axis=-1) == selected_targets).mean())
    dlogits = probabilities
    dlogits[np.arange(count), selected_targets] -= 1.0
    dlogits /= count
    return loss, accuracy, dlogits


def mlm_forward_backward(
    model: Model, inputs: Array, targets: Array, mask: Array
) -> tuple[float, float, dict[str, Array]]:
    hidden, cache = _attention_forward(model, inputs, causal=False)
    selected_hidden = hidden[mask]
    selected_targets = targets[mask]
    loss, accuracy, dlogits = _selected_output(
        model, selected_hidden, selected_targets
    )
    gradients: dict[str, Array] = {
        "output": selected_hidden.T @ dlogits,
        "output_bias": dlogits.sum(axis=0),
    }
    dhidden = np.zeros_like(hidden)
    dhidden[mask] = dlogits @ model.output.T
    gradients.update(_attention_backward(model, dhidden, cache))
    return loss, accuracy, gradients


def mlm_forward_only(
    model: Model, inputs: Array, targets: Array, mask: Array
) -> tuple[float, float]:
    hidden, _ = _attention_forward(model, inputs, causal=False)
    selected_hidden = hidden[mask]
    selected_targets = targets[mask]
    loss, accuracy, _ = _selected_output(model, selected_hidden, selected_targets)
    return loss, accuracy


def ar_forward_backward(
    model: Model, tokens: Array, loss_mask: Array
) -> tuple[float, float, dict[str, Array]]:
    hidden, cache = _attention_forward(model, tokens, causal=True)
    selected_hidden = hidden[:, :-1, :][loss_mask]
    selected_targets = tokens[:, 1:][loss_mask]
    loss, accuracy, dlogits = _selected_output(
        model, selected_hidden, selected_targets
    )
    gradients: dict[str, Array] = {
        "output": selected_hidden.T @ dlogits,
        "output_bias": dlogits.sum(axis=0),
    }
    dhidden = np.zeros_like(hidden)
    selected_batch, selected_position = np.nonzero(loss_mask)
    dhidden[selected_batch, selected_position] = dlogits @ model.output.T
    gradients.update(_attention_backward(model, dhidden, cache))
    return loss, accuracy, gradients


def ar_forward_only(
    model: Model, tokens: Array, loss_mask: Array
) -> tuple[float, float]:
    hidden, _ = _attention_forward(model, tokens, causal=True)
    selected_hidden = hidden[:, :-1, :][loss_mask]
    selected_targets = tokens[:, 1:][loss_mask]
    loss, accuracy, _ = _selected_output(model, selected_hidden, selected_targets)
    return loss, accuracy


def _effective_wqk_one_layer(model: Model) -> Array:
    if model.has_direct_wqk:
        assert model.wqk is not None
        return model.wqk
    assert model.wq is not None
    assert model.wk is not None
    return model.wq @ model.wk.T


def effective_wqk(model: Model) -> Array:
    """Return the sum of effective score matrices over all heads and layers."""
    result = _effective_wqk_one_layer(model)
    if model.second_layer is not None:
        result = result + _effective_wqk_one_layer(model.second_layer)
    return result


def _effective_wqk_components_one_layer(model: Model) -> Array:
    if model.has_direct_wqk or model.attention_heads == 1:
        return _effective_wqk_one_layer(model)[None, :, :]
    assert model.wq is not None
    assert model.wk is not None
    head_dimension = model.head_dimension
    return np.stack(
        [
            model.wq[:, start : start + head_dimension]
            @ model.wk[:, start : start + head_dimension].T
            for start in range(0, model.dimension, head_dimension)
        ],
        axis=0,
    )


def effective_wqk_components(model: Model) -> Array:
    """Return per-head score matrices stacked over all transformer layers."""
    components = [_effective_wqk_components_one_layer(model)]
    if model.second_layer is not None:
        components.append(
            _effective_wqk_components_one_layer(model.second_layer)
        )
    return np.concatenate(components, axis=0)


def factorized_layer_matrices(model: Model, name: str) -> Array | None:
    """Stack a factorized attention matrix over the present layers."""
    if name not in {"wq", "wk", "wv", "wo"}:
        raise ValueError(f"unsupported factorized matrix: {name}")
    first = getattr(model, name)
    if first is None:
        return None
    matrices = [first]
    if model.second_layer is not None:
        second = getattr(model.second_layer, name)
        if second is None:
            raise ValueError(f"second layer is missing {name}")
        matrices.append(second)
    return np.stack(matrices, axis=0)


def symmetry_score(matrix: Array) -> float:
    """Energy-weighted Frobenius symmetry over one matrix or a stack."""
    matrix = np.asarray(matrix)
    if matrix.ndim not in {2, 3} or matrix.shape[-2] != matrix.shape[-1]:
        raise ValueError("symmetry requires square matrices")
    energy = float(np.sum(matrix * matrix, dtype=np.float64))
    if energy == 0.0:
        raise ValueError("symmetry is undefined for the zero matrix")
    numerator = float(
        np.sum(matrix * matrix.swapaxes(-1, -2), dtype=np.float64)
    )
    return float(np.clip(numerator / energy, -1.0, 1.0))


def directionality_score(matrix: Array, gamma: float = 1.0) -> float:
    """Return row-versus-column outlier-mass directionality in [-1, 1].

    Rows and columns are outliers when their L2 norm is greater than their
    respective mean plus ``gamma`` standard deviations. Positive values denote
    row dominance and negative values denote column dominance.
    """
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("directionality requires a nonempty square matrix")
    row_norms = np.linalg.norm(matrix, axis=1).astype(np.float64)
    column_norms = np.linalg.norm(matrix, axis=0).astype(np.float64)
    row_threshold = float(row_norms.mean() + gamma * row_norms.std(ddof=0))
    column_threshold = float(
        column_norms.mean() + gamma * column_norms.std(ddof=0)
    )
    row_mass = float(row_norms[row_norms > row_threshold].sum())
    column_mass = float(column_norms[column_norms > column_threshold].sum())
    denominator = row_mass + column_mass
    if denominator == 0.0:
        return 0.0
    return float(np.clip((row_mass - column_mass) / denominator, -1.0, 1.0))


def scheduled_learning_rate(
    step: int,
    steps: int,
    warmup_steps: int,
    peak: float,
    schedule: str = "warmup_linear_decay",
) -> float:
    if schedule == "constant":
        return peak
    if schedule not in {"warmup_linear_decay", "warmup_constant"}:
        raise ValueError(f"unknown learning rate schedule: {schedule}")
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    if schedule == "warmup_constant":
        return peak
    progress = (step - warmup_steps) / max(1, steps - warmup_steps)
    return peak * max(0.0, 1.0 - progress)


def diagnostic_mlm_evaluation(
    model: Model,
    source_seed: np.random.SeedSequence,
    mask_seed: np.random.SeedSequence,
    batches: int,
    config: ExperimentConfig,
    dataset: str,
    reciprocal_mapping: Array,
) -> dict[str, float]:
    """Apply one common, uniform-mask, bidirectional MLM probe to all models.

    For an AR-trained model this is deliberately an out-of-objective transfer
    diagnostic.  It makes forward and reverse masked-token behavior directly
    comparable across the two training objectives.
    """
    source_rng = np.random.default_rng(source_seed)
    mask_rng = np.random.default_rng(mask_seed)
    half = config.sequence_length // 2
    weighted_loss = 0.0
    correct = {"overall": 0.0, "source": 0.0, "target": 0.0}
    counts = {"overall": 0, "source": 0, "target": 0}
    for _ in range(batches):
        sources = sample_sources(
            source_rng,
            config.batch_size,
            config.sequence_length,
            config.vocabulary_size,
        )
        targets = make_sequences(
            sources,
            dataset,
            reciprocal_mapping,
            config.vocabulary_size,
            config.hidden_bits,
        )
        mask = sample_uniform_mask(
            mask_rng,
            config.batch_size,
            config.sequence_length,
            config.uniform_mask_probability,
        )
        inputs = targets.copy()
        inputs[mask] = config.vocabulary_size
        loss, accuracy = mlm_forward_only(model, inputs, targets, mask)
        count = int(mask.sum())
        weighted_loss += loss * count
        correct["overall"] += accuracy * count
        counts["overall"] += count

        source_mask = mask.copy()
        source_mask[:, half:] = False
        target_mask = mask.copy()
        target_mask[:, :half] = False
        for name, selected_mask in (
            ("source", source_mask),
            ("target", target_mask),
        ):
            selected_count = int(selected_mask.sum())
            if selected_count:
                _, selected_accuracy = mlm_forward_only(
                    model, inputs, targets, selected_mask
                )
                correct[name] += selected_accuracy * selected_count
                counts[name] += selected_count
    return {
        "diagnostic_mlm_loss": weighted_loss / counts["overall"],
        "diagnostic_mlm_accuracy": correct["overall"] / counts["overall"],
        "diagnostic_source_accuracy": correct["source"] / counts["source"],
        "diagnostic_target_accuracy": correct["target"] / counts["target"],
    }


def causal_evaluation(
    model: Model,
    source_seed: np.random.SeedSequence,
    batches: int,
    config: ExperimentConfig,
    dataset: str,
    reciprocal_mapping: Array,
) -> dict[str, float]:
    source_rng = np.random.default_rng(source_seed)
    half = config.sequence_length // 2
    totals = {"all": 0.0, "source": 0.0, "target": 0.0}
    counts = {"all": 0, "source": 0, "target": 0}
    for _ in range(batches):
        sources = sample_sources(
            source_rng,
            config.batch_size,
            config.sequence_length,
            config.vocabulary_size,
        )
        tokens = make_sequences(
            sources,
            dataset,
            reciprocal_mapping,
            config.vocabulary_size,
            config.hidden_bits,
        )
        masks = {
            "all": np.ones(
                (config.batch_size, config.sequence_length - 1), dtype=bool
            ),
            "source": np.zeros(
                (config.batch_size, config.sequence_length - 1), dtype=bool
            ),
            "target": np.zeros(
                (config.batch_size, config.sequence_length - 1), dtype=bool
            ),
        }
        masks["source"][:, : half - 1] = True
        masks["target"][:, half - 1 :] = True
        for name, loss_mask in masks.items():
            _, accuracy = ar_forward_only(model, tokens, loss_mask)
            count = int(loss_mask.sum())
            totals[name] += accuracy * count
            counts[name] += count
    return {
        "causal_all_accuracy": totals["all"] / counts["all"],
        "causal_source_accuracy": totals["source"] / counts["source"],
        "causal_target_accuracy": totals["target"] / counts["target"],
    }


def causal_target_evaluation(
    model: Model,
    source_seed: np.random.SeedSequence,
    batches: int,
    config: ExperimentConfig,
    dataset: str,
    reciprocal_mapping: Array,
) -> float:
    """Evaluate native causal next-token accuracy on the eight RHS targets."""
    source_rng = np.random.default_rng(source_seed)
    half = config.sequence_length // 2
    total_correct = 0.0
    total_count = 0
    for _ in range(batches):
        sources = sample_sources(
            source_rng,
            config.batch_size,
            config.sequence_length,
            config.vocabulary_size,
        )
        tokens = make_sequences(
            sources,
            dataset,
            reciprocal_mapping,
            config.vocabulary_size,
            config.hidden_bits,
        )
        target_mask = np.zeros(
            (config.batch_size, config.sequence_length - 1), dtype=bool
        )
        target_mask[:, half - 1 :] = True
        _, accuracy = ar_forward_only(model, tokens, target_mask)
        count = int(target_mask.sum())
        total_correct += accuracy * count
        total_count += count
    return total_correct / total_count


def causal_backward_source_evaluation(
    model: Model,
    source_seed: np.random.SeedSequence,
    batches: int,
    config: ExperimentConfig,
    dataset: str,
    reciprocal_mapping: Array,
) -> float:
    """Evaluate causal right-to-left generation of the original sources.

    Reversing the complete sequence turns the eight right-hand targets into
    the causal prefix and the eight original sources into next-token targets.
    This is the exact directional counterpart of native left-to-right target
    evaluation and uses neither MLM masks nor token-aligned reconstruction.
    """
    source_rng = np.random.default_rng(source_seed)
    half = config.sequence_length // 2
    total_correct = 0.0
    total_count = 0
    for _ in range(batches):
        sources = sample_sources(
            source_rng,
            config.batch_size,
            config.sequence_length,
            config.vocabulary_size,
        )
        forward_tokens = make_sequences(
            sources,
            dataset,
            reciprocal_mapping,
            config.vocabulary_size,
            config.hidden_bits,
        )
        backward_tokens = forward_tokens[:, ::-1].copy()
        source_mask = np.zeros(
            (config.batch_size, config.sequence_length - 1), dtype=bool
        )
        source_mask[:, half - 1 :] = True
        _, accuracy = ar_forward_only(model, backward_tokens, source_mask)
        count = int(source_mask.sum())
        total_correct += accuracy * count
        total_count += count
    return total_correct / total_count


def _checkpoint_metrics(
    model: Model,
    initial_wqk: Array,
    step: int,
    source_seed: np.random.SeedSequence,
    mask_seed: np.random.SeedSequence,
    causal_source_seed: np.random.SeedSequence,
    config: ExperimentConfig,
    dataset: str,
    objective: str,
    reciprocal_mapping: Array,
) -> dict[str, float]:
    metrics = diagnostic_mlm_evaluation(
        model,
        source_seed,
        mask_seed,
        config.curve_validation_batches,
        config,
        dataset,
        reciprocal_mapping,
    )
    current_wqk = effective_wqk_components(model)
    update_wqk = current_wqk - initial_wqk
    initial_energy = float(
        np.sum(initial_wqk * initial_wqk, dtype=np.float64)
    )
    update_energy = float(np.sum(update_wqk * update_wqk, dtype=np.float64))
    metrics.update(
        step=float(step),
        wqk_symmetry=symmetry_score(current_wqk),
        wqk_directionality_score=directionality_score(
            effective_wqk(model), gamma=1.0
        ),
        wqk_aggregate_symmetry=symmetry_score(effective_wqk(model)),
        wqk_update_symmetry=(
            float("nan")
            if step == 0
            else symmetry_score(update_wqk)
        ),
        relative_update_energy_lambda=update_energy / initial_energy,
    )
    if model.second_layer is not None:
        heads = model.attention_heads
        for layer_index, layer in enumerate(
            (model, model.second_layer), start=1
        ):
            start = (layer_index - 1) * heads
            stop = layer_index * heads
            layer_initial = initial_wqk[start:stop]
            layer_current = _effective_wqk_components_one_layer(layer)
            layer_update = layer_current - layer_initial
            layer_initial_energy = float(
                np.sum(layer_initial * layer_initial, dtype=np.float64)
            )
            layer_update_energy = float(
                np.sum(layer_update * layer_update, dtype=np.float64)
            )
            metrics.update(
                {
                    f"layer{layer_index}_wqk_symmetry": symmetry_score(
                        layer_current
                    ),
                    f"layer{layer_index}_wqk_update_symmetry": (
                        float("nan")
                        if step == 0
                        else symmetry_score(layer_update)
                    ),
                    f"layer{layer_index}_relative_update_energy_lambda": (
                        layer_update_energy / layer_initial_energy
                    ),
                }
            )
    metrics["native_target_accuracy"] = (
        metrics["diagnostic_target_accuracy"]
        if objective == "uniform_mlm"
        else causal_target_evaluation(
            model,
            causal_source_seed,
            config.curve_validation_batches,
            config,
            dataset,
            reciprocal_mapping,
        )
    )
    return metrics


def train_run(
    dimension: int,
    seed: int,
    dataset: str,
    objective: str,
    config: ExperimentConfig,
    reciprocal_mapping: Array,
    collect_history: bool,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Train one paired condition and return final and checkpoint metrics."""
    config.validate()
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset: {dataset}")
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective: {objective}")

    spawned = np.random.SeedSequence(seed).spawn(6)
    model_rng = np.random.default_rng(spawned[0])
    train_source_rng = np.random.default_rng(spawned[1])
    selection_rng = np.random.default_rng(spawned[2])
    diagnostic_source_seed = spawned[3]
    diagnostic_mask_seed = spawned[4]
    causal_source_seed = spawned[5]
    model = initialize_model(
        model_rng,
        config.vocabulary_size,
        config.sequence_length,
        dimension,
        config.architecture,
        config.mlp_expansion,
        config.target_head_dimension,
        config.minimum_head_dimension,
    )
    initial_wq = factorized_layer_matrices(model, "wq")
    initial_wk = factorized_layer_matrices(model, "wk")
    initial_wv = factorized_layer_matrices(model, "wv")
    initial_wo = factorized_layer_matrices(model, "wo")
    initial_wq = None if initial_wq is None else initial_wq.copy()
    initial_wk = None if initial_wk is None else initial_wk.copy()
    initial_wv = None if initial_wv is None else initial_wv.copy()
    initial_wo = None if initial_wo is None else initial_wo.copy()
    initial_wqk = effective_wqk_components(model).copy()
    optimizer = AdamW(model.parameters())
    selected_tokens = 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    if collect_history:
        history.append(
            _checkpoint_metrics(
                model,
                initial_wqk,
                0,
                diagnostic_source_seed,
                diagnostic_mask_seed,
                causal_source_seed,
                config,
                dataset,
                objective,
                reciprocal_mapping,
            )
        )

    checkpoint_steps = set(range(config.curve_every, config.steps + 1, config.curve_every))
    checkpoint_steps.add(config.steps)
    last_train_loss = float("nan")
    last_train_accuracy = float("nan")
    for step in range(config.steps):
        sources = sample_sources(
            train_source_rng,
            config.batch_size,
            config.sequence_length,
            config.vocabulary_size,
        )
        tokens = make_sequences(
            sources,
            dataset,
            reciprocal_mapping,
            config.vocabulary_size,
            config.hidden_bits,
        )
        if objective == "uniform_mlm":
            selection_mask = sample_uniform_mask(
                selection_rng,
                config.batch_size,
                config.sequence_length,
                config.uniform_mask_probability,
            )
            inputs = tokens.copy()
            inputs[selection_mask] = config.vocabulary_size
            last_train_loss, last_train_accuracy, gradients = mlm_forward_backward(
                model, inputs, tokens, selection_mask
            )
        else:
            selection_mask = sample_target_ar_mask(
                selection_rng,
                config.batch_size,
                config.sequence_length,
                config.target_ar_probability,
            )
            last_train_loss, last_train_accuracy, gradients = ar_forward_backward(
                model, tokens, selection_mask
            )
        selected_tokens += int(selection_mask.sum())
        learning_rate = scheduled_learning_rate(
            step,
            config.steps,
            config.warmup_steps,
            config.learning_rate,
            config.learning_rate_schedule,
        )
        optimizer.step(model.parameters(), gradients, learning_rate)
        completed_step = step + 1
        if collect_history and completed_step in checkpoint_steps:
            checkpoint = _checkpoint_metrics(
                model,
                initial_wqk,
                completed_step,
                diagnostic_source_seed,
                diagnostic_mask_seed,
                causal_source_seed,
                config,
                dataset,
                objective,
                reciprocal_mapping,
            )
            checkpoint["training_loss"] = last_train_loss
            checkpoint["training_accuracy"] = last_train_accuracy
            history.append(checkpoint)

    final_wqk = effective_wqk_components(model).copy()
    update_wqk = final_wqk - initial_wqk
    initial_energy = float(np.sum(initial_wqk * initial_wqk, dtype=np.float64))
    update_energy = float(np.sum(update_wqk * update_wqk, dtype=np.float64))
    metrics = diagnostic_mlm_evaluation(
        model,
        diagnostic_source_seed,
        diagnostic_mask_seed,
        config.validation_batches,
        config,
        dataset,
        reciprocal_mapping,
    )
    metrics.update(
        causal_evaluation(
            model,
            causal_source_seed,
            config.validation_batches,
            config,
            dataset,
            reciprocal_mapping,
        )
    )
    metrics["causal_backward_source_accuracy"] = (
        causal_backward_source_evaluation(
            model,
            causal_source_seed,
            config.validation_batches,
            config,
            dataset,
            reciprocal_mapping,
        )
    )
    metrics.update(
        wqk_initial_symmetry=symmetry_score(initial_wqk),
        wqk_final_symmetry=symmetry_score(final_wqk),
        wqk_final_directionality_score=directionality_score(
            effective_wqk(model), gamma=1.0
        ),
        wqk_aggregate_initial_symmetry=symmetry_score(
            initial_wqk.sum(axis=0)
        ),
        wqk_aggregate_final_symmetry=symmetry_score(effective_wqk(model)),
        wqk_update_symmetry=symmetry_score(update_wqk),
        relative_update_energy_lambda=update_energy / initial_energy,
        selected_tokens_per_sequence=(
            selected_tokens / (config.steps * config.batch_size)
        ),
        expected_selected_tokens_per_sequence=(
            config.sequence_length * config.uniform_mask_probability
        ),
        parameter_count=float(
            sum(parameter.size for parameter in model.parameters().values())
        ),
        attention_heads=float(model.attention_heads),
        head_dimension=float(model.head_dimension),
        final_training_loss=last_train_loss,
        final_training_accuracy=last_train_accuracy,
        elapsed_seconds=time.perf_counter() - started,
    )
    if model.second_layer is not None:
        heads = model.attention_heads
        for layer_index, layer in enumerate(
            (model, model.second_layer), start=1
        ):
            start = (layer_index - 1) * heads
            stop = layer_index * heads
            layer_initial = initial_wqk[start:stop]
            layer_final = _effective_wqk_components_one_layer(layer)
            layer_update = layer_final - layer_initial
            layer_initial_energy = float(
                np.sum(layer_initial * layer_initial, dtype=np.float64)
            )
            layer_update_energy = float(
                np.sum(layer_update * layer_update, dtype=np.float64)
            )
            metrics.update(
                {
                    f"layer{layer_index}_wqk_initial_symmetry": symmetry_score(
                        layer_initial
                    ),
                    f"layer{layer_index}_wqk_final_symmetry": symmetry_score(
                        layer_final
                    ),
                    f"layer{layer_index}_wqk_update_symmetry": symmetry_score(
                        layer_update
                    ),
                    f"layer{layer_index}_wqk_aggregate_initial_symmetry": (
                        symmetry_score(layer_initial.sum(axis=0))
                    ),
                    f"layer{layer_index}_wqk_aggregate_final_symmetry": (
                        symmetry_score(_effective_wqk_one_layer(layer))
                    ),
                    f"layer{layer_index}_relative_update_energy_lambda": (
                        layer_update_energy / layer_initial_energy
                    ),
                }
            )
    if not model.has_direct_wqk:
        assert initial_wq is not None
        assert initial_wk is not None
        final_wq = factorized_layer_matrices(model, "wq")
        final_wk = factorized_layer_matrices(model, "wk")
        assert final_wq is not None
        assert final_wk is not None
        metrics.update(
            wq_initial_symmetry=symmetry_score(initial_wq),
            wq_final_symmetry=symmetry_score(final_wq),
            wk_initial_symmetry=symmetry_score(initial_wk),
            wk_final_symmetry=symmetry_score(final_wk),
        )
    final_wv = factorized_layer_matrices(model, "wv")
    if initial_wv is not None and final_wv is not None:
        metrics.update(
            wv_initial_symmetry=symmetry_score(initial_wv),
            wv_final_symmetry=symmetry_score(final_wv),
        )
    final_wo = factorized_layer_matrices(model, "wo")
    if initial_wo is not None and final_wo is not None:
        metrics.update(
            wo_initial_symmetry=symmetry_score(initial_wo),
            wo_final_symmetry=symmetry_score(final_wo),
        )
    return metrics, history
