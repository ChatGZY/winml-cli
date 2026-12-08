# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Unit tests for the automatic-speech-recognition evaluator and WER metric."""

from __future__ import annotations

import io
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile  # optional 'audio' extra; CI installs all extras
import torch

from winml.modelkit.eval import (
    DatasetConfig,
    WinMLAutomaticSpeechRecognitionEvaluator,
    WinMLEvaluationConfig,
    WinMLEvaluator,
    WordErrorRateMetric,
    get_evaluator_class,
)
from winml.modelkit.eval.automatic_speech_recognition_evaluator import (
    decode_audio,
    select_decoding_mode,
    to_mono_resampled,
)
from winml.modelkit.eval.evaluate import _DEFAULT_DATASETS, _EVALUATOR_REGISTRY
from winml.modelkit.eval.metrics.word_error_rate import normalize_transcript, word_edit_counts
from winml.modelkit.utils.eval_utils import TASK_SCHEMAS, DatasetValidationError


TASK = "automatic-speech-recognition"
RATE = 16000


def _tone(seconds: float, rate: int = RATE, channels: int = 1) -> np.ndarray:
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    mono = (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    return np.stack([mono] * channels, axis=1) if channels > 1 else mono


def _encode(waveform: np.ndarray, rate: int = RATE, fmt: str = "FLAC") -> dict[str, Any]:
    buffer = io.BytesIO()
    soundfile.write(buffer, waveform, rate, format=fmt)
    return {"bytes": buffer.getvalue(), "path": f"sample.{fmt.lower()}"}


# =============================================================================
# WER metric
# =============================================================================


class TestWordErrorRate:
    def test_normalizer_folds_case_and_punctuation(self) -> None:
        assert normalize_transcript("  Hello, WORLD!  It's  fine. ") == "hello world it's fine"
        assert normalize_transcript(None) == ""

    def test_edit_counts(self) -> None:
        ref = ["the", "cat", "sat", "on", "the", "mat"]
        hyp = ["the", "bat", "sat", "the", "mat", "today"]
        assert word_edit_counts(ref, hyp) == (1, 1, 1)

    def test_identical_after_normalization_is_zero(self) -> None:
        metric = WordErrorRateMetric()
        metric.update("hello world", "Hello, World.")
        result = metric.compute()
        assert result["wer"] == 0.0
        assert result["reference_words"] == 2
        assert result["normalizer"]

    def test_empty_hypothesis_is_all_deletions(self) -> None:
        metric = WordErrorRateMetric()
        metric.update("", "one two three")
        result = metric.compute()
        assert result["wer"] == 1.0
        assert result["deletions"] == 3

    def test_corpus_aggregation_weights_by_reference_words(self) -> None:
        metric = WordErrorRateMetric()
        metric.update("a", "a b c d")  # 3 deletions / 4 words
        metric.update("x", "y")  # 1 substitution / 1 word
        result = metric.compute()
        assert result["wer"] == pytest.approx(4 / 5)
        assert result["n_samples"] == 2

    def test_no_reference_words_is_undefined(self) -> None:
        metric = WordErrorRateMetric()
        metric.update("words", "")
        assert metric.compute()["wer"] is None


# =============================================================================
# Audio helpers
# =============================================================================


class TestAudioDecoding:
    def test_raw_flac_bytes_roundtrip(self) -> None:
        source = _tone(0.25)
        waveform, rate = decode_audio(_encode(source))
        assert rate == RATE
        assert waveform.dtype == np.float32
        np.testing.assert_allclose(waveform, source, atol=1e-4)

    def test_decoded_array_passthrough(self) -> None:
        waveform, rate = decode_audio({"array": [0.0, 0.5], "sampling_rate": 8000})
        assert rate == 8000
        np.testing.assert_array_equal(waveform, np.array([0.0, 0.5], dtype=np.float32))

    def test_value_without_audio_raises(self) -> None:
        with pytest.raises(ValueError, match="neither bytes nor path"):
            decode_audio({"bytes": None, "path": None})

    def test_missing_soundfile_is_actionable(self) -> None:
        with (
            patch.dict(sys.modules, {"soundfile": None}),
            pytest.raises(ImportError, match="audio extra"),
        ):
            decode_audio(_encode(_tone(0.1)))

    def test_stereo_to_mono_and_resample(self) -> None:
        stereo, rate = decode_audio(_encode(_tone(0.5, rate=8000, channels=2), rate=8000))
        assert stereo.shape[1] == 2
        mono = to_mono_resampled(stereo, rate, RATE)
        assert mono.ndim == 1
        assert mono.shape[0] == stereo.shape[0] * 2

    def test_same_rate_is_not_resampled(self) -> None:
        source = _tone(0.1)
        np.testing.assert_array_equal(to_mono_resampled(source, RATE, RATE), source)


class TestDecodingMode:
    def test_generating_encoder_decoder_is_seq2seq(self) -> None:
        model = SimpleNamespace(
            config=SimpleNamespace(is_encoder_decoder=True), generate=lambda **_: None
        )
        assert select_decoding_mode(model) == "seq2seq"

    def test_encoder_only_is_ctc(self) -> None:
        model = SimpleNamespace(config=SimpleNamespace(is_encoder_decoder=False))
        assert select_decoding_mode(model) == "ctc"

    def test_encoder_decoder_without_generate_is_ctc(self) -> None:
        model = SimpleNamespace(config=SimpleNamespace(is_encoder_decoder=True))
        assert select_decoding_mode(model) == "ctc"


# =============================================================================
# Registry, defaults, schema
# =============================================================================


class TestRegistration:
    def test_registry_entry(self) -> None:
        config = WinMLEvaluationConfig(task=TASK, model_id="org/model")
        assert get_evaluator_class(config) is WinMLAutomaticSpeechRecognitionEvaluator
        assert TASK in _EVALUATOR_REGISTRY

    def test_existing_tasks_unchanged(self) -> None:
        config = WinMLEvaluationConfig(task="image-to-text", model_id="org/model")
        assert get_evaluator_class(config).__name__ == "WinMLImageToTextEvaluator"

    def test_default_dataset_is_pinned_and_deterministic(self) -> None:
        default = _DEFAULT_DATASETS[TASK]
        assert default["revision"]
        assert default["shuffle"] is False
        assert default["streaming"] is True
        schema = TASK_SCHEMAS[TASK]
        defaults = {item.name: item.default for item in (*schema.columns, *schema.params)}
        assert default["columns_mapping"] == {
            "input_column": defaults["input_column"],
            "label_column": defaults["label_column"],
        }
        assert schema.roles == ("encoder", "decoder")


class TestPrepareSourceDatasetHook:
    def test_base_hook_runs_before_sampling(self) -> None:
        calls: list[str] = []
        loaded = MagicMock()
        adjusted = MagicMock()
        adjusted.__len__ = lambda self: 0
        adjusted.select.side_effect = lambda _: calls.append("select") or adjusted
        adjusted.column_names = ["image", "label"]

        class _Probe(WinMLEvaluator):
            def prepare_source_dataset(self, dataset: Any) -> Any:
                calls.append("hook")
                assert dataset is loaded
                return adjusted

            def prepare_pipeline(self) -> Any:
                return None

        config = WinMLEvaluationConfig(
            task="image-classification",
            model_id="org/model",
            dataset=DatasetConfig(path="org/data", shuffle=False),
        )
        model = MagicMock()
        model.config.label2id = None
        with patch("datasets.load_dataset", return_value=loaded):
            _Probe(config, model)
        assert calls == ["hook", "select"]

    def test_audio_column_cast_to_raw_struct(self) -> None:
        from datasets import Audio, Value

        evaluator = _bare_evaluator(model=MagicMock(), processor=MagicMock(), data=[])
        dataset = MagicMock()
        dataset.features = {"audio": Audio(), "text": Value("string")}
        evaluator.prepare_source_dataset(dataset)
        dataset.cast_column.assert_called_once_with(
            "audio", {"bytes": Value("binary"), "path": Value("string")}
        )

    def test_non_audio_column_untouched(self) -> None:
        from datasets import Value

        evaluator = _bare_evaluator(model=MagicMock(), processor=MagicMock(), data=[])
        dataset = MagicMock()
        dataset.features = {"audio": {"bytes": Value("binary")}}
        assert evaluator.prepare_source_dataset(dataset) is dataset
        dataset.cast_column.assert_not_called()


# =============================================================================
# compute() with fakes
# =============================================================================


class _FakeFeatureExtractor:
    sampling_rate = RATE

    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, waveform: np.ndarray, sampling_rate: int, return_tensors: str):
        assert sampling_rate == RATE
        self.calls.append(len(waveform))
        return {"input_features": torch.zeros(1, 2, 3), "input_values": torch.zeros(1, 4)}


def _fake_processor(texts: list[str]) -> SimpleNamespace:
    remaining = list(texts)
    tokenizer = SimpleNamespace(
        decode=lambda ids, skip_special_tokens: remaining.pop(0),
        batch_decode=lambda ids: [remaining.pop(0)],
    )
    return SimpleNamespace(
        feature_extractor=_FakeFeatureExtractor(),
        tokenizer=tokenizer,
        get_decoder_prompt_ids=lambda language, task, no_timestamps: [(2, 11), (1, 10)],
    )


def _bare_evaluator(
    *, model: Any, processor: Any, data: list[dict[str, Any]], columns: dict | None = None
) -> WinMLAutomaticSpeechRecognitionEvaluator:
    config = WinMLEvaluationConfig(
        task=TASK,
        model_id="org/model",
        dataset=DatasetConfig(path="org/data", columns_mapping=columns or {}),
    )
    with (
        patch.object(WinMLAutomaticSpeechRecognitionEvaluator, "prepare_data", return_value=data),
        patch.object(
            WinMLAutomaticSpeechRecognitionEvaluator, "prepare_pipeline", return_value=processor
        ),
    ):
        return WinMLAutomaticSpeechRecognitionEvaluator(config, model)


class _Seq2SeqModel:
    main_input_name = "input_features"

    def __init__(self) -> None:
        self.config = SimpleNamespace(is_encoder_decoder=True, decoder_start_token_id=7)
        self.generation_config = SimpleNamespace(decoder_start_token_id=7)
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.calls.append(kwargs)
        return torch.tensor([[7, 10, 11, 42]])


class TestComputeSeq2Seq:
    def test_prompt_generation_and_accounting(self) -> None:
        model = _Seq2SeqModel()
        processor = _fake_processor(["Hello world.", ""])
        data = [
            {"audio": _encode(_tone(0.2)), "text": "HELLO WORLD"},
            {"audio": _encode(_tone(0.2, rate=8000), rate=8000), "text": "two words"},
            {"audio": _encode(_tone(1.5)), "text": "too long"},
            {"audio": None, "text": "missing audio"},
            {"audio": {"bytes": b"not audio", "path": None}, "text": "broken"},
        ]
        evaluator = _bare_evaluator(
            model=model,
            processor=processor,
            data=data,
            columns={"max_audio_seconds": "1", "max_new_tokens": "5"},
        )

        result = evaluator.compute()

        assert result["mode"] == "seq2seq"
        assert result["requested"] == 5
        assert result["processed"] == 2
        assert result["skipped"] == 3
        assert result["skipped_reasons"] == {"missing": 1, "undecodable": 1, "too_long": 1}
        # Second utterance decodes to "" -> 2 deletions over 4 reference words.
        assert result["wer"] == pytest.approx(2 / 4)
        assert result["deletions"] == 2

        assert len(model.calls) == 2
        first = model.calls[0]
        assert first["decoder_input_ids"].tolist() == [[7, 10, 11]]
        assert first["max_new_tokens"] == 5
        assert first["num_beams"] == 1
        assert first["do_sample"] is False
        assert set(first) >= {"input_features"}
        assert "input_values" not in first
        # 8 kHz clip resampled to the feature extractor rate before featurizing.
        assert processor.feature_extractor.calls[1] == int(0.2 * RATE)

    def test_no_usable_samples_raises(self) -> None:
        evaluator = _bare_evaluator(
            model=_Seq2SeqModel(),
            processor=_fake_processor([]),
            data=[{"audio": None, "text": "x"}],
        )
        with pytest.raises(DatasetValidationError, match="no usable audio samples"):
            evaluator.compute()

    def test_invalid_parameters_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_new_tokens"):
            _bare_evaluator(
                model=_Seq2SeqModel(),
                processor=_fake_processor([]),
                data=[],
                columns={"max_new_tokens": "0"},
            )


class TestComputeCTC:
    def test_argmax_and_processor_decode(self) -> None:
        class _CTCModel:
            main_input_name = "input_values"
            config = SimpleNamespace(is_encoder_decoder=False)

            def __init__(self) -> None:
                self.inputs: list[set[str]] = []

            def __call__(self, **kwargs: Any) -> dict[str, torch.Tensor]:
                self.inputs.append(set(kwargs))
                return {"logits": torch.tensor([[[0.1, 0.9], [0.8, 0.2]]])}

        model = _CTCModel()
        processor = _fake_processor(["hello world"])
        processor.batch_decode = MagicMock(return_value=["hello world"])
        evaluator = _bare_evaluator(
            model=model,
            processor=processor,
            data=[{"audio": _encode(_tone(0.2)), "text": "hello there world"}],
        )

        result = evaluator.compute()

        assert result["mode"] == "ctc"
        assert result["wer"] == pytest.approx(1 / 3)
        assert model.inputs == [{"input_values"}]
        ids = processor.batch_decode.call_args.args[0]
        assert ids.tolist() == [[1, 0]]
