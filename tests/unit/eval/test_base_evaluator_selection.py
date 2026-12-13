# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Regression tests: the shared ``WinMLEvaluator.select_samples`` default is unchanged."""

from __future__ import annotations

import importlib
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from winml.modelkit.eval import (
    DatasetConfig,
    WinMLAutomaticSpeechRecognitionEvaluator,
    WinMLEvaluationConfig,
    WinMLEvaluator,
)
from winml.modelkit.eval.evaluate import _EVALUATOR_REGISTRY


def _source(n: int):
    from datasets import Dataset

    return Dataset.from_dict(
        {"text": [f"t{i}" for i in range(n)], "label": [i % 2 for i in range(n)]}
    )


class _Probe(WinMLEvaluator):
    def prepare_pipeline(self) -> Any:
        return None

    def align_labels(self, dataset: Any, ds_config: DatasetConfig) -> Any:
        return dataset


def _selected(source: Any, *, streaming: bool, shuffle: bool, samples: int) -> list[str]:
    config = WinMLEvaluationConfig(
        task="text-classification",
        model_id="org/model",
        dataset=DatasetConfig(
            path="org/data", streaming=streaming, shuffle=shuffle, samples=samples, seed=7
        ),
    )
    loaded = source.to_iterable_dataset() if streaming else source
    model = MagicMock()
    model.config.label2id = None
    with patch("datasets.load_dataset", return_value=loaded):
        return list(_Probe(config, model).data["text"])


class TestBaseSelectionUnchanged:
    def test_non_streaming_full_shuffle_then_first_n(self) -> None:
        source = _source(30)
        expected = list(source.shuffle(seed=7).select(range(5))["text"])
        assert _selected(source, streaming=False, shuffle=True, samples=5) == expected

    def test_streaming_datasets_buffer_shuffle_then_take(self) -> None:
        source = _source(30)
        expected = [r["text"] for r in source.to_iterable_dataset().shuffle(seed=7).take(5)]
        assert _selected(source, streaming=True, shuffle=True, samples=5) == expected

    @pytest.mark.parametrize("streaming", [False, True])
    def test_no_shuffle_is_first_n(self, streaming: bool) -> None:
        assert _selected(_source(10), streaming=streaming, shuffle=False, samples=3) == [
            "t0",
            "t1",
            "t2",
        ]

    def test_non_streaming_caps_at_dataset_size(self) -> None:
        assert len(_selected(_source(4), streaming=False, shuffle=True, samples=10)) == 4

    def test_only_asr_overrides_selection(self) -> None:
        overriding = set()
        for task, spec in _EVALUATOR_REGISTRY.items():
            module_path, class_name = spec.rsplit(":", 1)
            cls = getattr(importlib.import_module(module_path), class_name)
            inherits_base = issubclass(cls, WinMLEvaluator)
            if inherits_base and cls.select_samples is not WinMLEvaluator.select_samples:
                overriding.add(task)
        assert overriding == {"automatic-speech-recognition"}
        assert (
            WinMLAutomaticSpeechRecognitionEvaluator.select_samples
            is not WinMLEvaluator.select_samples
        )
