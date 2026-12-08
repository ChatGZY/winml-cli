# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for the Whisper split encoder / cached decoder export and composite.

All configs are synthetic, small, and deliberately not the shapes of any real
checkpoint, so shape assertions prove values are derived from config.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from optimum.exporters.tasks import TasksManager
from transformers import Wav2Vec2Config, WhisperConfig, WhisperForConditionalGeneration

from winml.modelkit.loader import resolve_composite
from winml.modelkit.loader.resolution import resolve_task

# Import triggers registration
from winml.modelkit.models.hf.whisper import (
    MODEL_CLASS_MAPPING,
    WhisperAudioInputGenerator,
    WhisperDecoderIOConfig,
    WhisperDecoderWrapper,
    WhisperEncoderIOConfig,
    WhisperEncoderWrapper,
    WinMLWhisperModel,
    whisper_encoder_frames,
)
from winml.modelkit.models.winml.composite_model import COMPOSITE_MODEL_REGISTRY
from winml.modelkit.models.winml.encoder_decoder import EncoderDecoderInputGenerator
from winml.modelkit.models.winml.kv_cache import PastKeyValueInputGenerator, WinMLStaticCache


if TYPE_CHECKING:
    from pathlib import Path


# =============================================================================
# Test Constants (asymmetric on purpose: encoder != decoder depth/heads)
# =============================================================================

D_MODEL = 24
ENCODER_LAYERS = 3
DECODER_LAYERS = 2
ENCODER_HEADS = 2
DECODER_HEADS = 3
HEAD_DIM = D_MODEL // DECODER_HEADS  # 8
NUM_MEL_BINS = 10
MAX_SOURCE_POSITIONS = 6
MAX_TARGET_POSITIONS = 7
VOCAB_SIZE = 50


@pytest.fixture(scope="module")
def whisper_config() -> WhisperConfig:
    """Synthetic WhisperConfig — small dims, no network."""
    return WhisperConfig(
        d_model=D_MODEL,
        encoder_layers=ENCODER_LAYERS,
        decoder_layers=DECODER_LAYERS,
        encoder_attention_heads=ENCODER_HEADS,
        decoder_attention_heads=DECODER_HEADS,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        num_mel_bins=NUM_MEL_BINS,
        max_source_positions=MAX_SOURCE_POSITIONS,
        max_target_positions=MAX_TARGET_POSITIONS,
        vocab_size=VOCAB_SIZE,
        pad_token_id=1,
        bos_token_id=1,
        eos_token_id=1,
        decoder_start_token_id=2,
        suppress_tokens=[],
        begin_suppress_tokens=[3],
        architectures=["WhisperForConditionalGeneration"],
    )


@pytest.fixture(scope="module")
def whisper_model(whisper_config: WhisperConfig) -> WhisperForConditionalGeneration:
    torch.manual_seed(0)
    config = WhisperConfig.from_dict(whisper_config.to_dict())
    config._attn_implementation = "eager"
    return WhisperForConditionalGeneration(config).eval()


def _empty_cache() -> list[torch.Tensor]:
    shape = (1, DECODER_HEADS, MAX_TARGET_POSITIONS, HEAD_DIM)
    return [torch.zeros(shape) for _ in range(DECODER_LAYERS * 2)]


def _decoder_step_args(
    token: int, step: int, encoder_hidden_states: torch.Tensor, cache: list[torch.Tensor]
) -> list[torch.Tensor]:
    mask = torch.zeros(1, MAX_TARGET_POSITIONS, dtype=torch.int64)
    mask[0, : step + 1] = 1
    return [
        torch.tensor([[token]], dtype=torch.int64),
        encoder_hidden_states,
        mask,
        torch.tensor([step], dtype=torch.int64),
        *cache,
    ]


# =============================================================================
# Registration
# =============================================================================


class TestRegistration:
    def test_onnx_configs_registered(self) -> None:
        encoder = TasksManager.get_exporter_config_constructor(
            "onnx", model_type="whisper", task="feature-extraction", library_name="transformers"
        )
        decoder = TasksManager.get_exporter_config_constructor(
            "onnx", model_type="whisper", task="text2text-generation", library_name="transformers"
        )
        assert encoder.func is WhisperEncoderIOConfig
        assert decoder.func is WhisperDecoderIOConfig

    def test_model_class_mapping(self) -> None:
        assert MODEL_CLASS_MAPPING[("whisper", "feature-extraction")] is WhisperEncoderWrapper
        assert MODEL_CLASS_MAPPING[("whisper", "text2text-generation")] is WhisperDecoderWrapper

    def test_composite_registration(self) -> None:
        assert COMPOSITE_MODEL_REGISTRY[("whisper", "automatic-speech-recognition")] is (
            WinMLWhisperModel
        )
        assert WinMLWhisperModel._SUB_MODEL_CONFIG == {
            "encoder": "feature-extraction",
            "decoder": "text2text-generation",
        }
        assert WinMLWhisperModel.get_cache_class() is WinMLStaticCache
        assert WinMLWhisperModel.main_input_name == "input_features"


class TestTaskResolution:
    def test_detected_asr_task_tags_composite(self, whisper_config) -> None:
        resolution = resolve_task(whisper_config)
        assert resolution.task == "automatic-speech-recognition"
        assert resolution.composite == WinMLWhisperModel._SUB_MODEL_CONFIG

    def test_explicit_asr_task_tags_composite(self, whisper_config) -> None:
        resolution = resolve_task(whisper_config, task="automatic-speech-recognition")
        assert resolution.composite == WinMLWhisperModel._SUB_MODEL_CONFIG
        assert resolve_composite("whisper", "automatic-speech-recognition") == (
            WinMLWhisperModel._SUB_MODEL_CONFIG
        )

    def test_explicit_component_tasks_stay_single_graph(self, whisper_config) -> None:
        encoder = resolve_task(whisper_config, task="feature-extraction")
        decoder = resolve_task(whisper_config, task="text2text-generation")
        assert encoder.composite is None
        assert encoder.model_class is WhisperEncoderWrapper
        assert decoder.composite is None
        assert decoder.model_class is WhisperDecoderWrapper

    def test_ctc_asr_model_is_not_composite(self) -> None:
        config = Wav2Vec2Config(architectures=["Wav2Vec2ForCTC"])
        resolution = resolve_task(config)
        assert resolution.task == "automatic-speech-recognition"
        assert resolution.composite is None
        assert resolution.model_class.__name__.endswith("ForCTC")


# =============================================================================
# OnnxConfig shapes (derived from config)
# =============================================================================


class TestEncoderIOConfig:
    def test_frames_derived_from_max_source_positions(self, whisper_config) -> None:
        assert whisper_encoder_frames(whisper_config) == MAX_SOURCE_POSITIONS * 2

    def test_inputs_outputs(self, whisper_config) -> None:
        onnx_config = WhisperEncoderIOConfig(whisper_config, task="feature-extraction")
        assert list(onnx_config.inputs) == ["input_features"]
        assert list(onnx_config.outputs) == ["encoder_hidden_states"]
        assert (WhisperAudioInputGenerator,) == onnx_config.DUMMY_INPUT_GENERATOR_CLASSES

    def test_dummy_input_shape(self, whisper_config) -> None:
        onnx_config = WhisperEncoderIOConfig(whisper_config, task="feature-extraction")
        dummy = onnx_config.generate_dummy_inputs(framework="pt", batch_size=1)
        assert tuple(dummy["input_features"].shape) == (
            1,
            NUM_MEL_BINS,
            MAX_SOURCE_POSITIONS * 2,
        )

    def test_wrapper_matches_hf_encoder(self, whisper_model) -> None:
        wrapper = WhisperEncoderWrapper(whisper_model.get_encoder()).eval()
        features = torch.randn(1, NUM_MEL_BINS, MAX_SOURCE_POSITIONS * 2)
        with torch.no_grad():
            expected = whisper_model.get_encoder()(input_features=features).last_hidden_state
            actual = wrapper(features)
        assert actual.shape == (1, MAX_SOURCE_POSITIONS, D_MODEL)
        torch.testing.assert_close(actual, expected)


class TestDecoderIOConfig:
    def test_normalized_config_uses_decoder_side_attrs(self, whisper_config) -> None:
        normalized = WhisperDecoderIOConfig(
            whisper_config, task="text2text-generation"
        )._normalized_config
        assert normalized.num_layers == DECODER_LAYERS
        assert normalized.num_attention_heads == DECODER_HEADS
        assert normalized.head_dim == HEAD_DIM
        assert normalized.max_cache_len == MAX_TARGET_POSITIONS
        assert normalized.sequence_length == MAX_SOURCE_POSITIONS

    def test_inputs_and_outputs(self, whisper_config) -> None:
        onnx_config = WhisperDecoderIOConfig(whisper_config, task="text2text-generation")
        kv_in = [f"past_{i}_{kv}" for i in range(DECODER_LAYERS) for kv in ("key", "value")]
        kv_out = [f"present_{i}_{kv}" for i in range(DECODER_LAYERS) for kv in ("key", "value")]
        assert list(onnx_config.inputs) == [
            "decoder_input_ids",
            "encoder_hidden_states",
            "decoder_attention_mask",
            "cache_position",
            *kv_in,
        ]
        assert list(onnx_config.outputs) == ["logits", *kv_out]
        assert (
            EncoderDecoderInputGenerator,
            PastKeyValueInputGenerator,
        ) == onnx_config.DUMMY_INPUT_GENERATOR_CLASSES

    def test_dummy_input_shapes(self, whisper_config) -> None:
        onnx_config = WhisperDecoderIOConfig(whisper_config, task="text2text-generation")
        dummy = onnx_config.generate_dummy_inputs(framework="pt", batch_size=1)
        assert tuple(dummy["decoder_input_ids"].shape) == (1, 1)
        assert tuple(dummy["encoder_hidden_states"].shape) == (1, MAX_SOURCE_POSITIONS, D_MODEL)
        assert tuple(dummy["decoder_attention_mask"].shape) == (1, MAX_TARGET_POSITIONS)
        assert tuple(dummy["cache_position"].shape) == (1,)
        assert tuple(dummy["past_0_key"].shape) == (
            1,
            DECODER_HEADS,
            MAX_TARGET_POSITIONS,
            HEAD_DIM,
        )


# =============================================================================
# Static-cache decoder numerics
# =============================================================================


class TestDecoderWrapper:
    def test_cached_steps_match_uncached_reference(self, whisper_model) -> None:
        """Token-by-token static-cache logits equal one uncached full-prefix forward."""
        wrapper = WhisperDecoderWrapper(whisper_model, DECODER_LAYERS).eval()
        torch.manual_seed(1)
        encoder_hidden_states = torch.randn(1, MAX_SOURCE_POSITIONS, D_MODEL)
        tokens = [2, 5, 9, 4]

        with torch.no_grad():
            reference = whisper_model(
                encoder_outputs=(encoder_hidden_states,),
                decoder_input_ids=torch.tensor([tokens]),
                use_cache=False,
            ).logits

            cache = _empty_cache()
            for step, token in enumerate(tokens):
                outputs = wrapper(*_decoder_step_args(token, step, encoder_hidden_states, cache))
                assert outputs[0].shape == (1, 1, VOCAB_SIZE)
                for slot, present in enumerate(outputs[1:]):
                    assert present.shape == (1, DECODER_HEADS, 1, HEAD_DIM)
                    cache[slot] = cache[slot].clone()
                    cache[slot][:, :, step, :] = present[:, :, 0, :]
                torch.testing.assert_close(
                    outputs[0][0, 0], reference[0, step], rtol=1e-4, atol=1e-4
                )

    def test_exported_decoder_matches_wrapper(self, whisper_config, whisper_model, tmp_path: Path):
        """The traced ONNX decoder consumes cache_position and matches PyTorch."""
        wrapper = WhisperDecoderWrapper(whisper_model, DECODER_LAYERS).eval()
        onnx_config = WhisperDecoderIOConfig(whisper_config, task="text2text-generation")
        torch.manual_seed(2)
        encoder_hidden_states = torch.randn(1, MAX_SOURCE_POSITIONS, D_MODEL)
        cache = [torch.randn_like(t) for t in _empty_cache()]
        args = _decoder_step_args(7, 3, encoder_hidden_states, cache)
        output_path = tmp_path / "whisper_decoder.onnx"

        with torch.no_grad():
            expected = wrapper(*args)
            with onnx_config.patch_model_for_export(wrapper):
                torch.onnx.export(
                    wrapper,
                    tuple(args),
                    output_path,
                    input_names=list(onnx_config.inputs),
                    output_names=list(onnx_config.outputs),
                    opset_version=17,
                    dynamo=False,
                )

        model = onnx.load(output_path, load_external_data=False)
        assert [i.name for i in model.graph.input] == list(onnx_config.inputs)
        assert any(node.op_type == "ScatterND" for node in model.graph.node)

        session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        feeds = {name: t.numpy() for name, t in zip(onnx_config.inputs, args, strict=True)}
        actual = session.run(None, feeds)
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_allclose(got, want.numpy(), rtol=1e-4, atol=1e-4)


# =============================================================================
# Composite generation config
# =============================================================================


class TestWinMLWhisperModel:
    def _bare_model(self, config: WhisperConfig) -> WinMLWhisperModel:
        model = WinMLWhisperModel.__new__(WinMLWhisperModel)
        model.config = config
        model._max_dec = MAX_TARGET_POSITIONS
        return model

    def test_generation_config_from_model_config(self, whisper_config) -> None:
        gc = self._bare_model(whisper_config).generation_config
        assert gc.decoder_start_token_id == whisper_config.decoder_start_token_id
        assert gc.eos_token_id == whisper_config.eos_token_id
        assert gc.begin_suppress_tokens == whisper_config.begin_suppress_tokens
        assert gc.max_new_tokens == MAX_TARGET_POSITIONS - 1
        assert gc.num_beams == 1
        assert gc.do_sample is False


# =============================================================================
# Intentional-change pin (charter r3): user-facing `winml config` outcome
# =============================================================================


class TestComponentTaskConfigPin:
    """Pin the user-accepted whisper component-task behavior change.

    Before this contribution, ``winml config --task feature-extraction`` on a
    whisper checkpoint exported Optimum's full encoder-decoder graph (with a
    ``decoder_input_ids`` input) and ``--task text2text-generation`` failed as
    unsupported. Now ``feature-extraction`` is the encoder-only export and
    ``text2text-generation`` is the static-cache decoder, matching the
    bart/marian/t5 component-task semantics. A synthetic, non-checkpoint config
    is written to disk so every expected shape is derived from that config.
    """

    @pytest.fixture()
    def model_dir(self, whisper_config: WhisperConfig, tmp_path: Path) -> Path:
        path = tmp_path / "whisper-synthetic"
        whisper_config.save_pretrained(path)
        return path

    @staticmethod
    def _run_config(model_dir: Path, output: Path, *task: str) -> None:
        from click.testing import CliRunner

        from winml.modelkit.commands.config import config as config_command

        args = ["-m", str(model_dir), *task, "--ep", "cpu", "--device", "cpu", "-p", "fp32"]
        result = CliRunner().invoke(config_command, [*args, "-o", str(output)])
        assert result.exit_code == 0, result.output

    @staticmethod
    def _load(path: Path) -> dict:
        import json

        return json.loads(path.read_text(encoding="utf-8"))

    def test_feature_extraction_exports_encoder_only(
        self, model_dir: Path, tmp_path: Path, whisper_config: WhisperConfig, monkeypatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        output = tmp_path / "encoder.json"
        self._run_config(model_dir, output, "--task", "feature-extraction")

        recipe = self._load(output)
        assert recipe["loader"]["task"] == "feature-extraction"
        assert recipe["loader"]["model_class"] == WhisperEncoderWrapper.__name__
        inputs = {t["name"]: t["shape"] for t in recipe["export"]["input_tensors"]}
        outputs = [t["name"] for t in recipe["export"]["output_tensors"]]
        assert inputs == {
            "input_features": [
                1,
                whisper_config.num_mel_bins,
                whisper_encoder_frames(whisper_config),
            ]
        }
        assert "decoder_input_ids" not in inputs
        assert outputs == list(
            WhisperEncoderIOConfig(whisper_config, task="feature-extraction").outputs
        )

    def test_text2text_generation_exports_cached_decoder(
        self, model_dir: Path, tmp_path: Path, whisper_config: WhisperConfig, monkeypatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        output = tmp_path / "decoder.json"
        self._run_config(model_dir, output, "--task", "text2text-generation")

        recipe = self._load(output)
        assert recipe["loader"]["task"] == "text2text-generation"
        assert recipe["loader"]["model_class"] == WhisperDecoderWrapper.__name__
        onnx_config = WhisperDecoderIOConfig(whisper_config, task="text2text-generation")
        inputs = {t["name"]: t["shape"] for t in recipe["export"]["input_tensors"]}
        outputs = [t["name"] for t in recipe["export"]["output_tensors"]]
        assert list(inputs) == list(onnx_config.inputs)
        assert outputs == list(onnx_config.outputs)

        head_dim = whisper_config.d_model // whisper_config.decoder_attention_heads
        kv_shape = [
            1,
            whisper_config.decoder_attention_heads,
            whisper_config.max_target_positions,
            head_dim,
        ]
        assert inputs["decoder_input_ids"] == [1, 1]
        assert inputs["encoder_hidden_states"] == [
            1,
            whisper_config.max_source_positions,
            whisper_config.d_model,
        ]
        assert inputs["decoder_attention_mask"] == [1, whisper_config.max_target_positions]
        kv_inputs = [name for name in inputs if name.startswith("past_")]
        assert len(kv_inputs) == 2 * whisper_config.decoder_layers
        assert all(inputs[name] == kv_shape for name in kv_inputs)

    def test_no_task_fans_out_to_encoder_and_decoder(
        self, model_dir: Path, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        self._run_config(model_dir, tmp_path / "asr.json")

        for component, sub_task in WinMLWhisperModel._SUB_MODEL_CONFIG.items():
            recipe = self._load(tmp_path / f"asr_{component}.json")
            assert recipe["loader"]["task"] == sub_task
        assert not (tmp_path / "asr.json").exists()
