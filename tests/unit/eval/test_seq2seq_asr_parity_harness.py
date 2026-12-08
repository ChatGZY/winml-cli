# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Offline checks for the seq2seq ASR parity e2e harness helpers.

The parity test itself (``tests/e2e/test_seq2seq_asr_parity_e2e.py``) needs a
real model and dataset. These tests exercise its graph-driven decoder feeding
and its configuration policy without network access, using tiny synthetic ONNX
graphs built in-process.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from tests.e2e.test_seq2seq_asr_parity_e2e import (
    _PREFIX,
    _REQUIRED,
    _OnnxCachedDecoder,
    _require_configuration,
)
from winml.modelkit.models.winml.encoder_decoder import EncoderDecoderInputGenerator


if TYPE_CHECKING:
    from pathlib import Path


ENC_SEQ = 3
D_MODEL = 4
MAX_LEN = 5
HEADS = 1
HEAD_DIM = 2

_BASE_INPUT_SPECS = {
    "decoder_input_ids": (TensorProto.INT64, [1, 1]),
    "encoder_hidden_states": (TensorProto.FLOAT, [1, ENC_SEQ, D_MODEL]),
    "attention_mask": (TensorProto.INT64, [1, ENC_SEQ]),
    "decoder_attention_mask": (TensorProto.INT64, [1, MAX_LEN]),
    "cache_position": (TensorProto.INT64, [1]),
    "position_id": (TensorProto.INT64, [1]),
}


def _decoder_graph(path: Path, base_inputs: list[str]) -> Path:
    """Tiny static-cache decoder: logits = sum(encoder states) + token id.

    Every declared base input feeds a node, so ORT keeps it as a graph input;
    present KV is a one-slot slice of the past buffer.
    """
    kv_shape = [1, HEADS, MAX_LEN, HEAD_DIM]
    inputs = [helper.make_tensor_value_info(n, *_BASE_INPUT_SPECS[n]) for n in base_inputs]
    inputs.append(helper.make_tensor_value_info("past_0_key", TensorProto.FLOAT, kv_shape))
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, D_MODEL]),
        helper.make_tensor_value_info("present_0_key", TensorProto.FLOAT, [1, HEADS, 1, HEAD_DIM]),
    ]
    initializers = [
        helper.make_tensor("axes1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("start", TensorProto.INT64, [1], [0]),
        helper.make_tensor("end", TensorProto.INT64, [1], [1]),
        helper.make_tensor("axes2", TensorProto.INT64, [1], [2]),
    ]
    nodes = [
        helper.make_node("ReduceSum", ["encoder_hidden_states", "axes1"], ["enc_sum"]),
        helper.make_node("Slice", ["past_0_key", "start", "end", "axes2"], ["present_0_key"]),
    ]
    acc = "enc_sum"
    for name in base_inputs:
        if name == "encoder_hidden_states":
            continue
        # Fold each extra int input in as ReduceSum(cast(x)) * 0 so it is consumed.
        nodes += [
            helper.make_node("Cast", [name], [f"{name}_f"], to=TensorProto.FLOAT),
            helper.make_node("ReduceSum", [f"{name}_f"], [f"{name}_s"], keepdims=0),
            helper.make_node("Add", [acc, f"{name}_s"], [f"{name}_acc"]),
        ]
        acc = f"{name}_acc"
    nodes.append(helper.make_node("Identity", [acc], ["logits"]))
    graph = helper.make_graph(nodes, "decoder", inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    out = path / "decoder.onnx"
    onnx.save(model, out)
    return out


class TestBaseFeedsFollowGraph:
    def test_graph_without_cache_position_runs(self, tmp_path: Path) -> None:
        present = ["decoder_input_ids", "encoder_hidden_states", "decoder_attention_mask"]
        decoder = _OnnxCachedDecoder(_decoder_graph(tmp_path, present))
        states = np.ones((1, ENC_SEQ, D_MODEL), dtype=np.float32)

        feeds = decoder.base_feeds(token=2, position=1, encoder_states=states)
        assert set(feeds) == set(present)
        np.testing.assert_array_equal(feeds["decoder_attention_mask"], [[1, 1, 0, 0, 0]])

        tokens, logits = decoder.run(states, prompt=[0, 1], eos_ids={-1}, max_new=2)
        assert len(tokens) == 4
        assert len(logits) == 2

    def test_every_shared_role_is_built_when_declared(self, tmp_path: Path) -> None:
        roles = list(EncoderDecoderInputGenerator.SUPPORTED_INPUT_NAMES)
        decoder = _OnnxCachedDecoder(_decoder_graph(tmp_path, roles))
        states = np.zeros((1, ENC_SEQ, D_MODEL), dtype=np.float32)

        feeds = decoder.base_feeds(token=7, position=3, encoder_states=states)

        assert set(feeds) == set(roles)
        assert feeds["decoder_input_ids"].dtype == np.int64
        assert feeds["cache_position"].tolist() == [3]
        assert feeds["position_id"].tolist() == [3]
        assert feeds["attention_mask"].shape == (1, ENC_SEQ)
        decoder.run(states, prompt=[0], eos_ids={-1}, max_new=1)


class TestConfigurationPolicy:
    @pytest.fixture(autouse=True)
    def _clear_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in _REQUIRED:
            monkeypatch.delenv(_PREFIX + name, raising=False)

    def test_fully_configured_proceeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in _REQUIRED:
            monkeypatch.setenv(_PREFIX + name, "x")
        _require_configuration()

    def test_unconfigured_skips(self) -> None:
        with pytest.raises(pytest.skip.Exception, match="not configured"):
            _require_configuration()

    def test_partially_configured_fails_listing_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        configured, *missing = _REQUIRED
        monkeypatch.setenv(_PREFIX + configured, "x")
        with pytest.raises(pytest.fail.Exception) as excinfo:
            _require_configuration()
        message = str(excinfo.value)
        assert "partially configured" in message
        assert all(_PREFIX + name in message for name in missing)
        assert _PREFIX + configured not in message
