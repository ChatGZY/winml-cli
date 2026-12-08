# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Whisper HuggingFace Model Configuration.

Provides encoder/decoder export wrappers and OnnxConfig registrations for
Whisper speech sequence-to-sequence models with a static KV cache, following
the Marian/T5 composite pattern.

Export Strategy (split by task):
- WhisperEncoderWrapper + WhisperEncoderIOConfig: ``feature-extraction`` task
  → encoder-only ONNX (input_features → encoder_hidden_states). The log-Mel
  frame count is fixed by the architecture: ``max_source_positions`` encoder
  positions times the stem's temporal downsampling.
- WhisperDecoderWrapper + WhisperDecoderIOConfig: ``text2text-generation`` task
  → decoder ONNX with a static cache buffer input (``max_target_positions``
  slots) + single-token KV output.

``cache_position`` is an explicit ONNX input used both for the static cache
write (ScatterND) and as the decoder's learned absolute position index, so
``buffer_position == sequence_position``.

Composite registration:
``WinMLWhisperModel`` is registered for ``automatic-speech-recognition`` — the
task Optimum detects for ``WhisperForConditionalGeneration`` — so
``winml config`` / ``build`` / ``perf`` fan out to the encoder/decoder pair
without an explicit ``--task``.

Models: openai/whisper-tiny, whisper-base, whisper-small, whisper-medium,
whisper-large*, and their ``.en`` variants (all shapes derived from config).

Usage:
    winml config -m openai/whisper-tiny                                → encoder + decoder
    winml config -m openai/whisper-tiny --task feature-extraction      → encoder
    winml config -m openai/whisper-tiny --task text2text-generation    → decoder
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import torch.nn as nn
from optimum.exporters.onnx import OnnxConfig
from optimum.utils import NormalizedConfig
from optimum.utils.input_generators import DummyAudioInputGenerator
from transformers import WhisperForConditionalGeneration
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from ...export import register_onnx_overwrite
from ..winml.composite_model import register_composite_model
from ..winml.encoder_decoder import EncoderDecoderInputGenerator, WinMLEncoderDecoderModel
from ..winml.kv_cache import PastKeyValueInputGenerator, WinMLStaticCache


if TYPE_CHECKING:
    from transformers import GenerationConfig, PretrainedConfig

logger = logging.getLogger(__name__)


# The Whisper audio stem is two Conv1d layers with strides 1 and 2, so the
# encoder consumes ``max_source_positions * 2`` log-Mel frames. This is a fixed
# property of the Whisper architecture (not of a checkpoint); every checkpoint
# scale differs only in config values such as ``max_source_positions``.
_ENCODER_FRAMES_PER_POSITION = 2


def whisper_encoder_frames(config: Any) -> int:
    """Return the fixed log-Mel frame count the Whisper encoder accepts."""
    return int(config.max_source_positions) * _ENCODER_FRAMES_PER_POSITION


# =============================================================================
# Wrapper nn.Modules (with from_pretrained, matching Marian/T5 pattern)
# =============================================================================


class WhisperEncoderWrapper(nn.Module):
    """Wraps the Whisper audio encoder for standalone ONNX export.

    Loads the full ``WhisperForConditionalGeneration`` and extracts the encoder.
    """

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, **kwargs: Any) -> WhisperEncoderWrapper:
        """Load full WhisperForConditionalGeneration, extract encoder."""
        full_model = WhisperForConditionalGeneration.from_pretrained(model_name_or_path, **kwargs)
        wrapper = cls(full_model.get_encoder())
        wrapper.eval()
        return wrapper

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """Return encoder last hidden state."""
        # self.encoder is a torch submodule (untyped __call__ -> Any).
        return cast(
            "torch.Tensor",
            self.encoder(input_features=input_features).last_hidden_state,
        )


class WhisperDecoderWrapper(nn.Module):
    """Wraps ``WhisperForConditionalGeneration`` with static KV cache I/O.

    Input: full buffer ``[batch, heads, max_target_positions, head_dim]`` per
    layer. Output: only the new token's KV ``[batch, heads, 1, head_dim]``.

    ``cache_position`` is an explicit ONNX input used for both the static
    cache write and Whisper's learned absolute decoder position.
    """

    def __init__(self, model: nn.Module, num_layers: int) -> None:
        super().__init__()
        self.model = model
        self.num_layers = num_layers
        # model is typed nn.Module, so torch's __getattr__ types .config as
        # Tensor | Module; it is really the model's PretrainedConfig.
        self.config: PretrainedConfig = cast("PretrainedConfig", model.config)

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, **kwargs: Any) -> WhisperDecoderWrapper:
        """Load full WhisperForConditionalGeneration and wrap it with a static cache."""
        full_model = WhisperForConditionalGeneration.from_pretrained(model_name_or_path, **kwargs)
        wrapper = cls(full_model, full_model.config.decoder_layers)
        wrapper.eval()
        return wrapper

    def get_export_args(self, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Convert dict inputs to positional args for torch.onnx.export."""
        return tuple(inputs.values())

    def forward(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run decoder with static KV cache.

        Positional args (order matches ``WhisperDecoderIOConfig.inputs``):
            decoder_input_ids, encoder_hidden_states, decoder_attention_mask,
            cache_position, past_0_key, past_0_value, past_1_key, ...

        Returns:
            (logits, present_0_key, present_0_value, ...) where each present
            KV is ``[batch, heads, 1, head_dim]`` — the new token only.
        """
        decoder_input_ids = args[0]
        encoder_hidden_states = args[1]
        decoder_attention_mask = args[2]
        cache_position = args[3]
        kv_start = 4

        max_cache_len = args[kv_start].size(2)
        self_attn_cache = WinMLStaticCache(self.config, max_cache_len=max_cache_len)
        self_attn_cache.early_initialization(
            batch_size=decoder_input_ids.size(0),
            num_heads=args[kv_start].size(1),
            head_dim=args[kv_start].size(3),
            dtype=args[kv_start].dtype,
            device=decoder_input_ids.device,
        )
        for i in range(self.num_layers):
            self_attn_cache._layer(i).keys = args[kv_start + i * 2]
            self_attn_cache._layer(i).values = args[kv_start + i * 2 + 1]
        self_attn_cache.set_trace_position(cache_position)

        # Cross-attention recomputes K/V from encoder_hidden_states each step;
        # an empty DynamicCache keeps that path stateless during export.
        cache = EncoderDecoderCache(self_attn_cache, DynamicCache())

        model = cast("WhisperForConditionalGeneration", self.model)
        out = model(
            encoder_outputs=(encoder_hidden_states,),
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_position,
        )

        result: list[torch.Tensor] = [out.logits]
        for i in range(self.num_layers):
            k, v = self_attn_cache.captured[i]
            result.extend([k, v])
        return tuple(result)


# =============================================================================
# Dummy input generator + NormalizedConfigs
# =============================================================================


class WhisperAudioInputGenerator(DummyAudioInputGenerator):  # type: ignore[misc]  # optimum base is untyped
    """Audio dummy generator whose frame count is derived from the model config.

    Optimum's ``DummyAudioInputGenerator`` defaults ``nb_max_frames`` to a
    global constant; the Whisper encoder instead rejects any frame count other
    than ``max_source_positions * 2``. Read both dimensions from config.
    """

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedConfig,
        batch_size: int = 1,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("nb_max_frames", None)
        super().__init__(
            task,
            normalized_config,
            batch_size=batch_size,
            nb_max_frames=whisper_encoder_frames(normalized_config),
            **kwargs,
        )


class _WhisperEncoderNormalizedConfig(NormalizedConfig):  # type: ignore[misc]  # optimum base is untyped
    """Maps encoder-side Whisper config attributes."""

    FEATURE_SIZE = "num_mel_bins"
    MAX_SOURCE_POSITIONS = "max_source_positions"


class _WhisperDecoderNormalizedConfig(NormalizedConfig):  # type: ignore[misc]  # optimum base is untyped
    """Maps decoder-side Whisper config attributes.

    ``sequence_length`` is the encoder output length (cross-attention source),
    ``max_cache_len`` the decoder's learned-position capacity.
    """

    VOCAB_SIZE = "vocab_size"
    HIDDEN_SIZE = "d_model"
    NUM_LAYERS = "decoder_layers"
    NUM_ATTENTION_HEADS = "decoder_attention_heads"
    MAX_CACHE_LEN = "max_target_positions"
    SEQUENCE_LENGTH = "max_source_positions"

    @property
    def head_dim(self) -> int:
        # hidden_size / num_attention_heads come from the untyped NormalizedConfig base.
        return cast("int", self.hidden_size // self.num_attention_heads)


# =============================================================================
# OnnxConfig Registrations
# =============================================================================


@register_onnx_overwrite("whisper", "feature-extraction", library_name="transformers")
class WhisperEncoderIOConfig(OnnxConfig):  # type: ignore[misc]  # optimum base is untyped
    """ONNX config for the Whisper encoder (feature-extraction task).

    Inputs:  input_features ``[batch, num_mel_bins, 2 * max_source_positions]``
    Outputs: encoder_hidden_states ``[batch, max_source_positions, d_model]``
    """

    NORMALIZED_CONFIG_CLASS = _WhisperEncoderNormalizedConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (WhisperAudioInputGenerator,)

    @property
    def inputs(self) -> dict[str, dict[int, str]]:  # noqa: D102
        return {"input_features": {0: "batch_size"}}

    @property
    def outputs(self) -> dict[str, dict[int, str]]:  # noqa: D102
        return {"encoder_hidden_states": {0: "batch_size"}}


@register_onnx_overwrite("whisper", "text2text-generation", library_name="transformers")
class WhisperDecoderIOConfig(OnnxConfig):  # type: ignore[misc]  # optimum base is untyped
    """ONNX config for the Whisper decoder with static KV cache.

    Inputs:  decoder_input_ids, encoder_hidden_states, decoder_attention_mask,
             cache_position, past_{i}_key/value
    Outputs: logits, present_{i}_key/value

    Input past KV: full buffer ``[batch, heads, max_target_positions, head_dim]``.
    Output present KV: new token only ``[batch, heads, 1, head_dim]``.
    """

    NORMALIZED_CONFIG_CLASS = _WhisperDecoderNormalizedConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (
        EncoderDecoderInputGenerator,
        PastKeyValueInputGenerator,
    )

    @property
    def inputs(self) -> dict[str, dict[int, str]]:  # noqa: D102
        result: dict[str, dict[int, str]] = {
            "decoder_input_ids": {0: "batch_size"},
            "encoder_hidden_states": {0: "batch_size"},
            "decoder_attention_mask": {0: "batch_size"},
            "cache_position": {},
        }
        for i in range(self._normalized_config.num_layers):
            result[f"past_{i}_key"] = {0: "batch_size"}
            result[f"past_{i}_value"] = {0: "batch_size"}
        return result

    @property
    def outputs(self) -> dict[str, dict[int, str]]:  # noqa: D102
        result: dict[str, dict[int, str]] = {"logits": {0: "batch_size"}}
        for i in range(self._normalized_config.num_layers):
            result[f"present_{i}_key"] = {0: "batch_size"}
            result[f"present_{i}_value"] = {0: "batch_size"}
        return result


# =============================================================================
# Model Class Mapping
# =============================================================================

MODEL_CLASS_MAPPING: dict[tuple[str, str], type] = {
    ("whisper", "feature-extraction"): WhisperEncoderWrapper,
    ("whisper", "text2text-generation"): WhisperDecoderWrapper,
}


# =============================================================================
# WinMLWhisperModel — inference wrapper (registered as composite model)
# =============================================================================


@register_composite_model("whisper", "automatic-speech-recognition")
class WinMLWhisperModel(WinMLEncoderDecoderModel):
    """Whisper encoder-decoder model for automatic speech recognition.

    Declares the Whisper sub-component tasks, the audio main input, and
    generation-config defaults. All encoder-decoder forward/cache logic lives in
    ``WinMLEncoderDecoderModel``; ``WinMLStaticCache`` matches the decoder's
    exported ``cache_position`` semantics.
    """

    main_input_name = "input_features"

    _SUB_MODEL_CONFIG: ClassVar[dict[str, str]] = {
        "encoder": "feature-extraction",
        "decoder": "text2text-generation",
    }

    # Generation-control fields copied from the HF model config when present.
    _GENERATION_CONFIG_ATTRS: ClassVar[tuple[str, ...]] = (
        "decoder_start_token_id",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "suppress_tokens",
        "begin_suppress_tokens",
    )

    @classmethod
    def get_cache_class(cls) -> type:
        """Use the same static cache semantics as the exported decoder."""
        return WinMLStaticCache

    @property
    def generation_config(self) -> GenerationConfig:  # noqa: D102
        if not hasattr(self, "_generation_config"):
            from transformers import GenerationConfig

            gc_kw: dict[str, Any] = {}
            if self.config is not None:
                for attr in self._GENERATION_CONFIG_ATTRS:
                    val = getattr(self.config, attr, None)
                    if val is not None:
                        gc_kw[attr] = val
            gc_kw.setdefault("max_new_tokens", self._max_dec - 1)
            gc_kw.setdefault("num_beams", 1)
            gc_kw.setdefault("do_sample", False)
            self._generation_config = GenerationConfig(**gc_kw)
        return self._generation_config

    @generation_config.setter
    def generation_config(self, value: Any) -> None:
        self._generation_config = value


__all__ = [
    "MODEL_CLASS_MAPPING",
    "WhisperAudioInputGenerator",
    "WhisperDecoderIOConfig",
    "WhisperDecoderWrapper",
    "WhisperEncoderIOConfig",
    "WhisperEncoderWrapper",
    "WinMLWhisperModel",
    "whisper_encoder_frames",
]
