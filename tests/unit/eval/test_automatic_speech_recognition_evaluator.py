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
    bounded_shuffle_select,
    decode_audio,
    get_evaluator_class,
    media_key,
    normalize_transcript,
    select_decoding_mode,
    to_mono_resampled,
    word_edit_counts,
)
from winml.modelkit.eval.automatic_speech_recognition_evaluator import SOURCE_INDEX_COLUMN
from winml.modelkit.eval.evaluate import _DEFAULT_DATASETS, _EVALUATOR_REGISTRY

# eval_utils is a deliberately light leaf module that winml.modelkit.utils does not
# re-export (importing the package would pull heavier dependencies); existing eval
# tests import it the same way.
from winml.modelkit.utils.eval_utils import TASK_SCHEMAS, DatasetValidationError


TASK = "automatic-speech-recognition"
RATE = 16000


def _tone(seconds: float, rate: int = RATE, channels: int = 1) -> np.ndarray:
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    mono = (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    return np.stack([mono] * channels, axis=1) if channels > 1 else mono


def _encode(
    waveform: np.ndarray, rate: int = RATE, fmt: str = "FLAC", name: str | None = None
) -> dict[str, Any]:
    buffer = io.BytesIO()
    soundfile.write(buffer, waveform, rate, format=fmt)
    return {"bytes": buffer.getvalue(), "path": name or f"sample.{fmt.lower()}"}


def _row(index: Any, text: Any, *, audio: Any = None, row_id: Any = "default") -> dict[str, Any]:
    """A selected row as the evaluator sees it after sampling."""
    if audio is None:
        audio = _encode(_tone(0.2), name=f"clip-{index}.flac")
    return {
        SOURCE_INDEX_COLUMN: index,
        "id": f"utt-{index}" if row_id == "default" else row_id,
        "audio": audio,
        "text": text,
    }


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
            "id_column": defaults["id_column"],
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
        dataset.column_names = ["audio"]
        evaluator.prepare_source_dataset(dataset)
        dataset.cast_column.assert_not_called()
        assert dataset.map.call_args.kwargs == {"with_indices": True}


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
    *,
    model: Any,
    processor: Any,
    data: list[dict[str, Any]],
    columns: dict | None = None,
    samples: int = 100,
) -> WinMLAutomaticSpeechRecognitionEvaluator:
    config = WinMLEvaluationConfig(
        task=TASK,
        model_id="org/model",
        dataset=DatasetConfig(path="org/data", columns_mapping=columns or {}, samples=samples),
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
            _row(0, "HELLO WORLD"),
            _row(1, "two words", audio=_encode(_tone(0.2, rate=8000), 8000, name="b.flac")),
            _row(2, "too long", audio=_encode(_tone(1.5), name="c.flac")),
            _row(3, None),
            _row(4, "broken", audio={"bytes": b"not audio", "path": "e.flac"}),
        ]
        evaluator = _bare_evaluator(
            model=model,
            processor=processor,
            data=data,
            columns={"max_audio_seconds": "1", "max_new_tokens": "5"},
            samples=6,
        )

        result = evaluator.compute()

        assert result["mode"] == "seq2seq"
        assert result["requested"] == 6
        assert result["selected"] == 5
        assert result["processed"] == 2
        assert result["rejected"] == 2
        assert result["rejected_reasons"] == {"missing_reference": 1, "undecodable": 1}
        assert result["skipped"] == 1
        assert result["skipped_reasons"] == {"too_long": 1}
        assert [r["status"] for r in result["selected_rows"]] == [
            "processed",
            "processed",
            "skipped:too_long",
            "rejected:missing_reference",
            "rejected:undecodable",
        ]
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
            data=[_row(0, None)],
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
            data=[_row(0, "hello there world")],
        )

        result = evaluator.compute()

        assert result["mode"] == "ctc"
        assert result["wer"] == pytest.approx(1 / 3)
        assert model.inputs == [{"input_values"}]
        ids = processor.batch_decode.call_args.args[0]
        assert ids.tolist() == [[1, 0]]


# =============================================================================
# Selected-row identity (_meta-117)
# =============================================================================


class TestMediaKey:
    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("2277-149896-0000.flac", "2277-149896-0000.flac"),
            ("/home/user/cache/Sub/A.FLAC", "a.flac"),
            ("C:\\Users\\me\\cache\\B.flac", "b.flac"),
        ],
    )
    def test_basename_only_and_normalized(self, path: str, expected: str) -> None:
        assert media_key({"path": path}) == expected

    @pytest.mark.parametrize("audio", [None, {}, {"path": None}, {"path": "  "}, {"path": "dir/"}])
    def test_missing_media_key_raises(self, audio: Any) -> None:
        with pytest.raises(ValueError, match=r"media key|basename"):
            media_key(audio)


class TestSelectedRowIdentity:
    def test_identity_emitted_for_every_selected_row(self) -> None:
        data = [
            _row(7, "a b", audio=_encode(_tone(0.2), name="/abs/dir/One.flac"), row_id=11),
            _row(3, "c d", audio=_encode(_tone(0.2), name="C:\\tmp\\two.flac"), row_id="x"),
        ]
        evaluator = _bare_evaluator(
            model=_Seq2SeqModel(), processor=_fake_processor(["a b", "c d"]), data=data, samples=2
        )
        rows = evaluator.compute()["selected_rows"]
        assert rows == [
            {"source_index": 7, "id": 11, "media_key": "one.flac", "status": "processed"},
            {"source_index": 3, "id": "x", "media_key": "two.flac", "status": "processed"},
        ]
        assert all("/" not in r["media_key"] and "\\" not in r["media_key"] for r in rows)

    def test_duplicate_semantic_ids_preserved(self) -> None:
        data = [_row(0, "a", row_id="shared"), _row(1, "b", row_id="shared")]
        model = _Seq2SeqModel()
        evaluator = _bare_evaluator(model=model, processor=_fake_processor(["a", "b"]), data=data)
        result = evaluator.compute()
        assert [r["id"] for r in result["selected_rows"]] == ["shared", "shared"]
        assert result["processed"] == 2

    @pytest.mark.parametrize(
        ("rows", "message"),
        [
            ([_row(None, "a")], "invalid source index"),
            ([_row(-1, "a")], "invalid source index"),
            ([_row(True, "a")], "invalid source index"),
            ([_row(0, "a"), _row(0, "b")], "duplicate source index"),
            ([_row(0, "a", row_id=None)], "invalid dataset id"),
            ([_row(0, "a", row_id="")], "invalid dataset id"),
            ([_row(0, "a", row_id=False)], "invalid dataset id"),
            ([_row(0, "a", row_id=float("nan"))], "invalid dataset id"),
            ([_row(0, "a", row_id=["x"])], "invalid dataset id"),
            ([_row(0, "a", audio={"bytes": b"x", "path": None})], "media key"),
            ([_row(0, "a", audio={"bytes": None, "path": None})], "media key"),
            ([_row(0, "a") | {"audio": None}, _row(0, "b")], "duplicate source index"),
            ([_row(0, "a", row_id=None) | {"audio": None}], "invalid dataset id"),
            ([_row(0, "a") | {"audio": None}], "null audio, missing media key"),
            (
                [
                    _row(0, "a", audio=_encode(_tone(0.1), name="d1/Clip.flac")),
                    _row(1, "b", audio=_encode(_tone(0.1), name="d2\\clip.FLAC")),
                ],
                "duplicate media key",
            ),
        ],
    )
    def test_invalid_identity_fails_with_zero_inference(
        self, rows: list[dict[str, Any]], message: str
    ) -> None:
        model = _Seq2SeqModel()
        processor = _fake_processor(["unused"] * len(rows))
        evaluator = _bare_evaluator(model=model, processor=processor, data=rows)
        with pytest.raises(DatasetValidationError, match=message):
            evaluator.compute()
        assert model.calls == []
        assert processor.feature_extractor.calls == []

    def test_null_audio_fails_before_inference_naming_the_row(self) -> None:
        model = _Seq2SeqModel()
        processor = _fake_processor(["a", "b"])
        data = [_row(0, "a"), _row(7, "b", row_id="utt-x") | {"audio": None}]
        evaluator = _bare_evaluator(model=model, processor=processor, data=data)
        with pytest.raises(
            DatasetValidationError,
            match=r"row 1 \(source index 7, id 'utt-x'\): null audio, missing media key",
        ):
            evaluator.compute()
        assert model.calls == []
        assert processor.feature_extractor.calls == []

    def test_all_null_audio_fails_identity_not_usable_count(self) -> None:
        model = _Seq2SeqModel()
        processor = _fake_processor([])
        evaluator = _bare_evaluator(
            model=model, processor=processor, data=[_row(0, "a") | {"audio": None}]
        )
        with pytest.raises(DatasetValidationError, match="identity check failed before inference"):
            evaluator.compute()
        assert model.calls == []
        assert processor.feature_extractor.calls == []

    def test_skipped_reasons_schema_has_only_too_long(self) -> None:
        evaluator = _bare_evaluator(
            model=_Seq2SeqModel(), processor=_fake_processor(["a"]), data=[_row(0, "a")]
        )
        result = evaluator.compute()
        assert result["skipped_reasons"] == {"too_long": 0}
        assert result["rejected_reasons"] == {"missing_reference": 0, "undecodable": 0}

    def test_ctc_invalid_identity_fails_with_zero_inference(self) -> None:
        model = MagicMock()
        model.config = SimpleNamespace(is_encoder_decoder=False)
        evaluator = _bare_evaluator(
            model=model, processor=_fake_processor([]), data=[_row(0, "a"), _row(0, "b")]
        )
        with pytest.raises(DatasetValidationError, match="duplicate source index"):
            evaluator.compute()
        model.assert_not_called()


def _source_dataset(n: int, *, id_column: str = "id"):
    from datasets import Dataset

    return Dataset.from_dict(
        {
            "audio": [_encode(_tone(0.05), name=f"/src/clip-{i}.flac") for i in range(n)],
            "text": [f"t{i}" for i in range(n)],
            id_column: [f"utt-{n - i}" for i in range(n)],
        }
    )


def _prepared(
    source: Any, *, streaming: bool, shuffle: bool, samples: int, columns: dict | None = None
) -> list[dict[str, Any]]:
    """Run the real evaluator data path (load -> hook -> shuffle/sample -> validate)."""
    config = WinMLEvaluationConfig(
        task=TASK,
        model_id="org/model",
        dataset=DatasetConfig(
            path="org/data",
            streaming=streaming,
            shuffle=shuffle,
            samples=samples,
            columns_mapping=columns or {},
        ),
    )
    loaded = source.to_iterable_dataset() if streaming else source
    with (
        patch("datasets.load_dataset", return_value=loaded),
        patch.object(
            WinMLAutomaticSpeechRecognitionEvaluator,
            "prepare_pipeline",
            return_value=_fake_processor([]),
        ),
    ):
        evaluator = WinMLAutomaticSpeechRecognitionEvaluator(config, _Seq2SeqModel())
    return list(evaluator.data)


class TestSourceIndexDataPath:
    def test_streaming_and_non_streaming_select_same_first_n(self) -> None:
        source = _source_dataset(6)
        eager = _prepared(source, streaming=False, shuffle=False, samples=3)
        streamed = _prepared(source, streaming=True, shuffle=False, samples=3)
        assert [r[SOURCE_INDEX_COLUMN] for r in eager] == [0, 1, 2]
        assert [r[SOURCE_INDEX_COLUMN] for r in streamed] == [0, 1, 2]
        assert [r["id"] for r in eager] == [r["id"] for r in streamed]

    @pytest.mark.parametrize("streaming", [False, True])
    def test_source_index_attached_before_shuffle(self, streaming: bool) -> None:
        source = _source_dataset(8)
        original = {row["id"]: position for position, row in enumerate(source)}
        rows = _prepared(source, streaming=streaming, shuffle=True, samples=4)
        assert len(rows) == 4
        assert all(r[SOURCE_INDEX_COLUMN] == original[r["id"]] for r in rows)

    def test_missing_id_column_fails_before_inference(self) -> None:
        with pytest.raises(DatasetValidationError, match="id_column"):
            _prepared(
                _source_dataset(2, id_column="utt"), streaming=False, shuffle=False, samples=2
            )

    def test_id_column_is_configurable(self) -> None:
        rows = _prepared(
            _source_dataset(2, id_column="utt"),
            streaming=False,
            shuffle=False,
            samples=2,
            columns={"id_column": "utt"},
        )
        assert [r["utt"] for r in rows] == ["utt-2", "utt-1"]

    def test_existing_internal_column_is_rejected(self) -> None:
        source = _source_dataset(2).add_column(SOURCE_INDEX_COLUMN, [5, 6])
        with pytest.raises(DatasetValidationError, match=SOURCE_INDEX_COLUMN):
            _prepared(source, streaming=False, shuffle=False, samples=2)


class _CountingSource:
    """Unbounded source that records how many rows were read."""

    def __init__(self) -> None:
        self.reads = 0

    def __iter__(self):
        index = 0
        while True:
            self.reads += 1
            yield index
            index += 1


class TestBoundedShuffleSelect:
    def test_fixed_seed_is_reproducible(self) -> None:
        first = bounded_shuffle_select(range(50), count=10, buffer_size=8, seed=3)
        second = bounded_shuffle_select(range(50), count=10, buffer_size=8, seed=3)
        other = bounded_shuffle_select(range(50), count=10, buffer_size=8, seed=4)
        assert first == second
        assert first != other
        assert len(set(first)) == 10
        assert first != list(range(10))

    def test_source_larger_than_buffer_reaches_past_buffer(self) -> None:
        picked = bounded_shuffle_select(range(1000), count=20, buffer_size=4, seed=0)
        assert len(set(picked)) == 20
        assert max(picked) >= 4
        assert all(0 <= value < 4 + 20 for value in picked)

    @pytest.mark.parametrize(("buffer_size", "count"), [(1, 1), (4, 3), (16, 5), (5, 16)])
    def test_unbounded_source_read_only_through_buffer_plus_prefix(
        self, buffer_size: int, count: int
    ) -> None:
        source = _CountingSource()
        picked = bounded_shuffle_select(source, count=count, buffer_size=buffer_size, seed=1)
        assert len(picked) == count
        assert source.reads <= buffer_size + count

    def test_short_source_returns_seeded_permutation(self) -> None:
        picked = bounded_shuffle_select(range(5), count=9, buffer_size=8, seed=2)
        assert sorted(picked) == [0, 1, 2, 3, 4]
        assert picked == bounded_shuffle_select(range(5), count=9, buffer_size=8, seed=2)

    def test_content_independent(self) -> None:
        indices = bounded_shuffle_select(range(30), count=6, buffer_size=5, seed=9)
        rows = bounded_shuffle_select(({"i": i} for i in range(30)), count=6, buffer_size=5, seed=9)
        assert [row["i"] for row in rows] == indices

    @pytest.mark.parametrize(("count", "buffer_size"), [(-1, 4), (3, 0)])
    def test_invalid_arguments(self, count: int, buffer_size: int) -> None:
        with pytest.raises(ValueError, match="buffer_size"):
            bounded_shuffle_select(range(3), count=count, buffer_size=buffer_size, seed=0)


class TestShuffledSelection:
    @pytest.mark.parametrize(("size", "buffer", "samples"), [(40, 8, 5), (6, 8, 4), (12, 3, 12)])
    def test_streaming_and_non_streaming_select_same_source_indices(
        self, size: int, buffer: int, samples: int
    ) -> None:
        source = _source_dataset(size)
        columns = {"shuffle_buffer_size": str(buffer)}
        eager = _prepared(source, streaming=False, shuffle=True, samples=samples, columns=columns)
        streamed = _prepared(source, streaming=True, shuffle=True, samples=samples, columns=columns)
        eager_indices = [r[SOURCE_INDEX_COLUMN] for r in eager]
        assert eager_indices == [r[SOURCE_INDEX_COLUMN] for r in streamed]
        assert [r["id"] for r in eager] == [r["id"] for r in streamed]
        expected = bounded_shuffle_select(
            range(size), count=samples, buffer_size=buffer, seed=DatasetConfig().seed
        )
        assert eager_indices == expected
        assert len(eager_indices) == min(size, samples)

    def test_fixed_seed_reproducible_and_source_larger_than_buffer(self) -> None:
        source = _source_dataset(40)
        columns = {"shuffle_buffer_size": "4"}
        runs = [
            [
                r[SOURCE_INDEX_COLUMN]
                for r in _prepared(
                    source, streaming=streaming, shuffle=True, samples=6, columns=columns
                )
            ]
            for streaming in (True, True, False, False)
        ]
        assert all(run == runs[0] for run in runs)
        assert max(runs[0]) >= 4  # rows beyond the buffer were reachable
        assert runs[0] != list(range(6))

    def test_unbounded_streaming_source_is_read_only_through_buffer_plus_prefix(self) -> None:
        from datasets import IterableDataset

        reads = {"n": 0}
        clip = _encode(_tone(0.02), name="clip.flac")

        def unbounded():
            index = 0
            while True:
                reads["n"] += 1
                yield {
                    "audio": {"bytes": clip["bytes"], "path": f"/src/clip-{index}.flac"},
                    "text": f"t{index}",
                    "id": f"utt-{index}",
                }
                index += 1

        config = WinMLEvaluationConfig(
            task=TASK,
            model_id="org/model",
            dataset=DatasetConfig(
                path="org/data",
                streaming=True,
                shuffle=True,
                samples=3,
                columns_mapping={"shuffle_buffer_size": "5"},
            ),
        )
        with (
            patch("datasets.load_dataset", return_value=IterableDataset.from_generator(unbounded)),
            patch.object(
                WinMLAutomaticSpeechRecognitionEvaluator,
                "prepare_pipeline",
                return_value=_fake_processor([]),
            ),
        ):
            evaluator = WinMLAutomaticSpeechRecognitionEvaluator(config, _Seq2SeqModel())
        indices = [row[SOURCE_INDEX_COLUMN] for row in evaluator.data]
        assert indices == bounded_shuffle_select(range(8), count=3, buffer_size=5, seed=42)
        assert reads["n"] <= 5 + 3

    def test_shuffle_does_not_use_datasets_shuffle(self) -> None:
        from datasets import Dataset, IterableDataset

        source = _source_dataset(6)
        with (
            patch.object(Dataset, "shuffle", side_effect=AssertionError("full shuffle")),
            patch.object(IterableDataset, "shuffle", side_effect=AssertionError("hf buffer")),
        ):
            for streaming in (False, True):
                assert len(_prepared(source, streaming=streaming, shuffle=True, samples=3)) == 3

    def test_invalid_buffer_size_rejected(self) -> None:
        with pytest.raises(ValueError, match="shuffle_buffer_size"):
            _bare_evaluator(
                model=_Seq2SeqModel(),
                processor=_fake_processor([]),
                data=[],
                columns={"shuffle_buffer_size": "0"},
            )
