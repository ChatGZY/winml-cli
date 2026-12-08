# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""E2E numerical parity: split seq2seq speech-recognition ONNX vs PyTorch.

Compares a built encoder ONNX and static-KV-cache decoder ONNX (the
``automatic-speech-recognition`` composite emitted by ``winml config`` /
``winml build``) against the PyTorch reference checkpoint on real audio rows:

1. Encoder: per-row cosine and scale-relative max-abs
   (``max|onnx - ref| / max|ref|``) of the encoder hidden states.
2. Decoder (teacher-forced on the PyTorch encoder state and PyTorch greedy
   tokens): per-step logits cosine and absolute max-abs.
3. End-to-end greedy: ONNX encoder -> ONNX cached decoder token sequence must
   equal the PyTorch greedy sequence exactly, on every row.
4. Diversity: rows must produce distinct encoder states and distinct reference
   sequences, so parity is not shown on degenerate inputs.

Nothing model-specific is hardcoded. Model, artifacts, dataset, and bounds come
from environment variables; ONNX tensor roles are derived from the graph using
the shared WinML composite naming convention (decoder base inputs from
``EncoderDecoderInputGenerator`` and ``past_*`` -> ``present_*`` KV pairing);
the decoder prompt, generation cap, and audio handling reuse the
``automatic-speech-recognition`` evaluator's helpers and schema defaults.

Configuration (environment variables):
    WINML_ASR_PARITY_MODEL_ID        HF model id (required)
    WINML_ASR_PARITY_MODEL_REVISION  HF model revision (optional)
    WINML_ASR_PARITY_LABELS          comma-separated artifact labels, e.g. ``fp32,fp16``
    WINML_ASR_PARITY_ENCODER         encoder ONNX path template containing ``{label}``
    WINML_ASR_PARITY_DECODER         decoder ONNX path template containing ``{label}``
    WINML_ASR_PARITY_BOUNDS          JSON bounds file (required)
    WINML_ASR_PARITY_BOUNDS_POINTER  JSON pointer to the bounds object, leading ``/``
                                     optional (e.g. ``l2``; default: document root)
    WINML_ASR_PARITY_DATASET         dataset id (required)
    WINML_ASR_PARITY_DATASET_CONFIG  dataset config name (optional)
    WINML_ASR_PARITY_DATASET_SPLIT   dataset split (required)
    WINML_ASR_PARITY_DATASET_REVISION dataset revision (optional)
    WINML_ASR_PARITY_AUDIO_COLUMN    audio column (default: evaluator schema default)
    WINML_ASR_PARITY_SAMPLES         first-N source rows, at least 2 (default: 2)
    WINML_ASR_PARITY_MAX_NEW_TOKENS  greedy cap (default: evaluator schema default)
    WINML_ASR_PARITY_LANGUAGE        decoder prompt language (default: schema default)
    WINML_ASR_PARITY_GENERATION_TASK decoder prompt task (default: schema default)
    WINML_ASR_PARITY_RESULTS         optional path to write per-row results JSON

Bounds object schema (per label)::

    {"encoder": {"<label>": {"cosine_min": f, "relative_max_abs_max": f}},
     "decoder_step_logits": {"<label>": {"cosine_min": f, "max_abs_max": f}},
     "diversity_between_row_cosine_max": f}

``diversity_between_row_cosine_max`` may instead be supplied with the
``WINML_ASR_PARITY_DIVERSITY_COSINE_MAX`` environment variable.

When selected but not configured at all, the test is skipped and names the
variables to set; a partially configured run (some required variables set,
others missing) fails and lists the missing ones. Markers:
    e2e: Auto-skipped unless ``pytest -m e2e`` is passed.
"""

from __future__ import annotations

import json
import os
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest


pytestmark = [pytest.mark.e2e]

_PREFIX = "WINML_ASR_PARITY_"
_TASK = "automatic-speech-recognition"
_REQUIRED = (
    "MODEL_ID",
    "LABELS",
    "ENCODER",
    "DECODER",
    "BOUNDS",
    "DATASET",
    "DATASET_SPLIT",
)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(_PREFIX + name, "").strip()
    return value or default


def _schema_default(name: str) -> str | None:
    from winml.modelkit.utils.eval_utils import get_default

    return get_default(_TASK, name)


def _labels() -> list[str]:
    raw = _env("LABELS") or ""
    return [label.strip() for label in raw.split(",") if label.strip()] or ["unconfigured"]


def _require_configuration() -> None:
    """Skip when wholly unconfigured; fail when only partially configured."""
    missing = [_PREFIX + name for name in _REQUIRED if _env(name) is None]
    if not missing:
        return
    if len(missing) == len(_REQUIRED):
        pytest.skip(f"Seq2seq ASR parity not configured; set: {', '.join(missing)}")
    pytest.fail(
        f"Seq2seq ASR parity is partially configured; missing: {', '.join(missing)}",
        pytrace=False,
    )


def _json_pointer(document: Any, pointer: str | None) -> Any:
    if not pointer:
        return document
    node = document
    for token in pointer.lstrip("/").split("/"):
        node = node[token.replace("~1", "/").replace("~0", "~")]
    return node


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    return float(a64 @ b64 / (np.linalg.norm(a64) * np.linalg.norm(b64)))


_ORT_TO_NUMPY = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(bool)": np.bool_,
}


# ---------------------------------------------------------------------------
# Reference context (model, processor, rows) — loaded once per session
# ---------------------------------------------------------------------------


@cache
def _context() -> dict[str, Any]:
    import torch
    from datasets import Audio, Value, load_dataset
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    from winml.modelkit.eval.automatic_speech_recognition_evaluator import (
        decode_audio,
        to_mono_resampled,
    )

    model_id = _env("MODEL_ID")
    revision = _env("MODEL_REVISION")
    samples = int(_env("SAMPLES", "2") or 2)
    if samples < 2:
        raise ValueError("WINML_ASR_PARITY_SAMPLES must be at least 2 (diversity check)")
    audio_col = _env("AUDIO_COLUMN", _schema_default("input_column"))

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, revision=revision, attn_implementation="eager"
    ).eval()
    feature_extractor = getattr(processor, "feature_extractor", processor)
    target_rate = int(feature_extractor.sampling_rate)
    feature_name = model.main_input_name

    dataset = load_dataset(
        _env("DATASET"),
        name=_env("DATASET_CONFIG"),
        split=_env("DATASET_SPLIT"),
        revision=_env("DATASET_REVISION"),
        streaming=True,
    )
    if isinstance(dataset.features.get(audio_col), Audio):
        dataset = dataset.cast_column(
            audio_col, {"bytes": Value("binary"), "path": Value("string")}
        )

    rows: list[dict[str, Any]] = []
    for index, row in enumerate(dataset.take(samples)):
        waveform, rate = decode_audio(row[audio_col])
        waveform = to_mono_resampled(waveform, rate, target_rate)
        features = feature_extractor(waveform, sampling_rate=target_rate, return_tensors="np")
        rows.append(
            {
                "source_index": index,
                "features": np.asarray(features[feature_name], dtype=np.float32),
            }
        )
    assert len(rows) == samples, f"dataset yielded {len(rows)} of {samples} rows"

    start = model.generation_config.decoder_start_token_id
    if start is None:
        start = model.config.decoder_start_token_id
    prompt = [int(start)]
    tokenizer = getattr(processor, "tokenizer", processor)
    get_prompt = getattr(processor, "get_decoder_prompt_ids", None) or getattr(
        tokenizer, "get_decoder_prompt_ids", None
    )
    if callable(get_prompt):
        forced = get_prompt(
            language=_env("LANGUAGE", _schema_default("language")),
            task=_env("GENERATION_TASK", _schema_default("generation_task")),
            no_timestamps=True,
        )
        prompt.extend(int(token) for _, token in sorted(forced or []))

    eos = model.generation_config.eos_token_id
    eos_ids = {int(e) for e in (eos if isinstance(eos, list) else [eos]) if e is not None}
    max_new = int(_env("MAX_NEW_TOKENS", _schema_default("max_new_tokens")) or 0)

    encoder = model.get_encoder()
    for row in rows:
        with torch.no_grad():
            row["ref_encoder"] = encoder(
                **{feature_name: torch.from_numpy(row["features"])}
            ).last_hidden_state.numpy()
        row["ref_ids"], row["ref_logits"] = _torch_greedy(
            model, row["ref_encoder"], prompt, eos_ids, max_new
        )

    return {
        "model_id": model_id,
        "rows": rows,
        "prompt": prompt,
        "eos_ids": eos_ids,
        "max_new": max_new,
    }


def _torch_greedy(
    model: Any, encoder_states: np.ndarray, prompt: list[int], eos_ids: set[int], max_new: int
) -> tuple[list[int], list[np.ndarray]]:
    """Uncached PyTorch greedy decode; returns ids and per-generated-step logits."""
    import torch

    ids = list(prompt)
    step_logits: list[np.ndarray] = []
    enc = torch.from_numpy(encoder_states)
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(
                encoder_outputs=(enc,),
                decoder_input_ids=torch.tensor([ids]),
                use_cache=False,
            ).logits[0, -1]
            step_logits.append(logits.numpy())
            token = int(logits.argmax())
            ids.append(token)
            if token in eos_ids:
                break
    return ids, step_logits


# ---------------------------------------------------------------------------
# ONNX static-cache decoder driven by graph metadata
# ---------------------------------------------------------------------------


class _OnnxCachedDecoder:
    """Run an exported static-KV-cache decoder one token at a time."""

    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        from winml.modelkit.models.winml.encoder_decoder import EncoderDecoderInputGenerator

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inputs = {i.name: i for i in self.session.get_inputs()}
        self.output_names = [o.name for o in self.session.get_outputs()]
        base = set(EncoderDecoderInputGenerator.SUPPORTED_INPUT_NAMES)
        self.past_names = [name for name in self.inputs if name not in base]
        self.present_for = {name: name.replace("past_", "present_", 1) for name in self.past_names}
        missing = [p for p in self.present_for.values() if p not in self.output_names]
        assert not missing, f"decoder outputs lack present KV for {missing}"
        logits = [n for n in self.output_names if n not in set(self.present_for.values())]
        assert len(logits) == 1, f"expected one logits output, found {logits}"
        self.logits_name = logits[0]
        self.max_len = int(self.inputs[self.past_names[0]].shape[2])

    def _dtype(self, name: str) -> Any:
        return _ORT_TO_NUMPY[self.inputs[name].type]

    def base_feeds(
        self, token: int, position: int, encoder_states: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Build the shared decoder base inputs that this graph actually declares.

        Roles follow ``EncoderDecoderInputGenerator.SUPPORTED_INPUT_NAMES``; a
        role is built (and its dtype looked up) only when the ONNX graph has
        that input, so graphs omitting e.g. ``cache_position`` still run.
        """
        builders: dict[str, Any] = {
            "decoder_input_ids": lambda dt: np.array([[token]], dtype=dt),
            "encoder_hidden_states": lambda dt: encoder_states.astype(dt),
            "attention_mask": lambda dt: np.ones(encoder_states.shape[:2], dtype=dt),
            "decoder_attention_mask": lambda dt: (
                np.arange(self.max_len)[None, :] <= position
            ).astype(dt),
            "cache_position": lambda dt: np.array([position], dtype=dt),
            "position_id": lambda dt: np.array([position], dtype=dt),
        }
        return {
            name: build(self._dtype(name))
            for name, build in builders.items()
            if name in self.inputs
        }

    def run(
        self,
        encoder_states: np.ndarray,
        prompt: list[int],
        eos_ids: set[int],
        max_new: int,
        teacher: list[int] | None = None,
    ) -> tuple[list[int], list[np.ndarray]]:
        """Greedy decode, or teacher-force ``teacher`` and return its step logits."""
        cache = {n: np.zeros(self.inputs[n].shape, dtype=self._dtype(n)) for n in self.past_names}
        tokens = list(teacher if teacher is not None else prompt)
        step_logits: list[np.ndarray] = []
        position = 0
        while position < len(tokens):
            if teacher is not None and position >= len(tokens) - 1:
                break
            feeds = {**self.base_feeds(tokens[position], position, encoder_states), **cache}
            outputs = dict(zip(self.output_names, self.session.run(None, feeds), strict=True))
            for past, present in self.present_for.items():
                cache[past][:, :, position : position + 1, :] = outputs[present]
            logits = outputs[self.logits_name][0, -1]
            position += 1
            if position < len(prompt):
                continue
            step_logits.append(logits)
            if teacher is None:
                token = int(logits.argmax())
                tokens.append(token)
                if token in eos_ids or len(tokens) - len(prompt) >= max_new:
                    break
        return tokens, step_logits


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


def _bounds(label: str) -> tuple[dict[str, float], dict[str, float], float]:
    path = Path(_env("BOUNDS") or "")
    bounds = _json_pointer(json.loads(path.read_text(encoding="utf-8")), _env("BOUNDS_POINTER"))
    diversity = _env("DIVERSITY_COSINE_MAX") or bounds.get("diversity_between_row_cosine_max")
    assert diversity is not None, (
        "no diversity bound: add diversity_between_row_cosine_max to the bounds object "
        "or set WINML_ASR_PARITY_DIVERSITY_COSINE_MAX"
    )
    return bounds["encoder"][label], bounds["decoder_step_logits"][label], float(diversity)


@pytest.mark.parametrize("label", _labels())
def test_seq2seq_asr_onnx_matches_pytorch(label: str) -> None:
    _require_configuration()
    import onnxruntime as ort

    enc_bounds, dec_bounds, diversity_max = _bounds(label)
    ctx = _context()
    encoder_path = Path((_env("ENCODER") or "").format(label=label))
    decoder_path = Path((_env("DECODER") or "").format(label=label))

    encoder = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
    encoder_inputs = encoder.get_inputs()
    assert len(encoder_inputs) == 1, [i.name for i in encoder_inputs]
    feature_input = encoder_inputs[0]
    decoder = _OnnxCachedDecoder(decoder_path)

    results: list[dict[str, Any]] = []
    failures: list[str] = []
    for row in ctx["rows"]:
        tag = f"{label} row{row['source_index']}"
        onnx_enc = encoder.run(
            None, {feature_input.name: row["features"].astype(_ORT_TO_NUMPY[feature_input.type])}
        )[0].astype(np.float32)
        ref_enc = row["ref_encoder"]
        enc_cos = _cosine(onnx_enc, ref_enc)
        enc_rel = float(np.abs(onnx_enc - ref_enc).max() / np.abs(ref_enc).max())

        _, forced = decoder.run(
            ref_enc, ctx["prompt"], ctx["eos_ids"], ctx["max_new"], teacher=row["ref_ids"]
        )
        steps = min(len(forced), len(row["ref_logits"]))
        assert steps > 0, f"{tag}: no teacher-forced decoder steps"
        step_cos = min(_cosine(forced[i], row["ref_logits"][i]) for i in range(steps))
        step_max = max(
            float(np.abs(forced[i].astype(np.float64) - row["ref_logits"][i]).max())
            for i in range(steps)
        )

        onnx_ids, _ = decoder.run(onnx_enc, ctx["prompt"], ctx["eos_ids"], ctx["max_new"])
        results.append(
            {
                "source_index": row["source_index"],
                "encoder_cosine": enc_cos,
                "encoder_relative_max_abs": enc_rel,
                "decoder_steps": steps,
                "decoder_logits_cosine_min": step_cos,
                "decoder_logits_max_abs_max": step_max,
                "reference_ids": row["ref_ids"],
                "onnx_ids": onnx_ids,
            }
        )
        if enc_cos < enc_bounds["cosine_min"]:
            failures.append(f"{tag}: encoder cosine {enc_cos} < {enc_bounds['cosine_min']}")
        if enc_rel > enc_bounds["relative_max_abs_max"]:
            failures.append(
                f"{tag}: encoder relative max-abs {enc_rel} > {enc_bounds['relative_max_abs_max']}"
            )
        if step_cos < dec_bounds["cosine_min"]:
            failures.append(f"{tag}: decoder logits cosine {step_cos} < {dec_bounds['cosine_min']}")
        if step_max > dec_bounds["max_abs_max"]:
            failures.append(
                f"{tag}: decoder logits max-abs {step_max} > {dec_bounds['max_abs_max']}"
            )
        if onnx_ids != row["ref_ids"]:
            failures.append(f"{tag}: greedy sequence differs from PyTorch")

    rows = ctx["rows"]
    between = max(
        _cosine(rows[i]["ref_encoder"], rows[j]["ref_encoder"])
        for i in range(len(rows))
        for j in range(i + 1, len(rows))
    )
    distinct_refs = len({tuple(r["ref_ids"]) for r in rows}) == len(rows)
    if between >= diversity_max:
        failures.append(f"{label}: rows not distinct (encoder cosine {between} >= {diversity_max})")
    if not distinct_refs:
        failures.append(f"{label}: reference sequences are not distinct across rows")

    results_path = _env("RESULTS")
    if results_path:
        out = Path(results_path.format(label=label))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "label": label,
                    "model_id": ctx["model_id"],
                    "prompt": ctx["prompt"],
                    "max_new_tokens": ctx["max_new"],
                    "between_row_encoder_cosine_max": between,
                    "reference_sequences_distinct": distinct_refs,
                    "rows": results,
                    "failures": failures,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    assert not failures, failures
