# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Automatic speech recognition (ASR) evaluator. Reports corpus WER.

Pipeline per sample:

1. **Audio decoding is owned here.** An ``Audio`` column is cast to a raw
   ``{"bytes", "path"}`` struct before any row is materialized, so the
   dataset yields raw encoded bytes; they are decoded with ``soundfile`` (optional
   ``audio`` extra). This avoids depending on the ``datasets`` audio backend.
2. Multi-channel audio is averaged to mono and resampled to the checkpoint
   feature extractor's ``sampling_rate``. Clips longer than
   ``max_audio_seconds`` are skipped and counted, never truncated.
3. Decoding mode is selected from the loaded model, not from a model name:

   - ``seq2seq``: the model is an encoder-decoder that can generate
     (``config.is_encoder_decoder`` and a ``generate`` method). Greedy,
     single-beam generation bounded by ``max_new_tokens``; the decoder prompt
     is ``decoder_start_token_id`` plus any language/task prompt ids the
     checkpoint processor exposes via ``get_decoder_prompt_ids``.
   - ``ctc``: anything else. One forward pass, argmax over ``logits``, and
     the processor's CTC-aware ``batch_decode``.

4. Transcripts are decoded with special tokens skipped and scored with
   :class:`~winml.modelkit.eval.metrics.word_error_rate.WordErrorRateMetric`.
   An empty hypothesis scores as all deletions.

Selected-row identity: before any row is shuffled or sampled, each source row
gets its original source index. After sampling and before any inference call,
every selected row must carry a nonnegative source index, a JSON-stable scalar
dataset id (from the ``id_column`` mapping), and a redacted media key (the
basename of the audio ``path``; never a local directory). Missing or malformed
identity, duplicate source indices, or duplicate normalized media keys fail the
run with zero inference calls. Duplicate dataset ids are allowed when the
source index and media key differ. A row whose audio cell is null (no media at
all) keeps its source index and dataset id, reports ``media_key`` as null, and
is counted as ``skipped:missing_audio`` without inference; a present audio
value that cannot be keyed still fails the run.

Selection: with ``shuffle=false`` the first ``samples`` source rows are kept.
With ``shuffle=true`` both streaming and in-memory datasets go through the same
seeded, bounded buffer shuffle (:func:`bounded_shuffle_select`, buffer size from
the ``shuffle_buffer_size`` param). The selection depends only on source order,
seed, buffer size, and ``samples``, so both modes pick the same original source
indices, and at most ``shuffle_buffer_size + samples`` source rows are read.

Reported metrics: ``wer`` plus edit counts, ``normalizer``, ``mode``,
``requested`` / ``selected`` / ``processed`` / ``rejected`` / ``skipped``
accounting, and ``selected_rows`` (per-row identity and status).
"""

from __future__ import annotations

import io
import logging
import math
import random
from itertools import islice
from math import gcd
from pathlib import PureWindowsPath
from typing import TYPE_CHECKING, Any, TypeVar, cast

from ..utils.eval_utils import DatasetValidationError, get_default
from .base_evaluator import WinMLEvaluator


if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np
    from datasets import Dataset

    from .config import DatasetConfig, WinMLEvaluationConfig


logger = logging.getLogger(__name__)

_T = TypeVar("_T")

_TASK = "automatic-speech-recognition"

# Internal column attached by this evaluator (not a dataset column name).
SOURCE_INDEX_COLUMN = "__winml_source_index__"

AUDIO_EXTRA_HINT = (
    "Decoding raw audio requires the optional 'soundfile' package. "
    "Install the audio extra (for example 'uv sync --extra audio')."
)


def _param(mapping: dict[str, str], name: str) -> str | None:
    """Return a configured parameter, falling back to the task schema default."""
    value = mapping.get(name, get_default(_TASK, name))
    return value if value not in (None, "") else None


def decode_audio(value: Any) -> tuple[np.ndarray, int]:
    """Decode one dataset audio value to ``(float32 waveform, sampling_rate)``.

    Accepts the raw ``Audio(decode=False)`` form ``{"bytes", "path"}`` (decoded
    with ``soundfile``) and the already-decoded ``{"array", "sampling_rate"}``
    form. Multi-channel audio is returned as ``[frames, channels]``.

    Raises:
        ImportError: ``soundfile`` is needed but not installed.
        ValueError: the value carries no decodable audio.
    """
    import numpy as np

    if isinstance(value, dict) and value.get("array") is not None:
        rate = value.get("sampling_rate")
        if rate is None:
            raise ValueError("decoded audio value has no sampling_rate")
        return np.asarray(value["array"], dtype=np.float32), int(rate)

    raw = value.get("bytes") if isinstance(value, dict) else None
    path = value.get("path") if isinstance(value, dict) else None
    if raw is None and not path:
        raise ValueError(f"audio value has neither bytes nor path: {type(value).__name__}")

    try:
        import soundfile
    except ImportError as error:
        raise ImportError(AUDIO_EXTRA_HINT) from error

    source = io.BytesIO(raw) if raw is not None else path
    data, rate = soundfile.read(source, dtype="float32")
    return np.asarray(data, dtype=np.float32), int(rate)


def to_mono_resampled(waveform: np.ndarray, rate: int, target_rate: int) -> np.ndarray:
    """Average channels to mono and polyphase-resample to ``target_rate``."""
    import numpy as np

    mono = waveform.mean(axis=1) if waveform.ndim == 2 else waveform
    mono = np.asarray(mono, dtype=np.float32).reshape(-1)
    if rate == target_rate:
        return mono
    from scipy.signal import resample_poly

    divisor = gcd(rate, target_rate)
    resampled = resample_poly(mono, target_rate // divisor, rate // divisor)
    return np.asarray(resampled, dtype=np.float32)


def media_key(audio: Any) -> str:
    """Return the redacted, normalized media key for one audio value.

    Only the basename of the audio ``path`` is kept (forward and back slashes are
    treated as separators), so no local directory is ever exposed. Raises
    ``ValueError`` when no non-empty basename is available.
    """
    path = audio.get("path") if isinstance(audio, dict) else None
    if not isinstance(path, str) or not path.strip():
        raise ValueError("audio value has no path to derive a media key from")
    stripped = path.strip()
    name = PureWindowsPath(stripped).name
    if not name or stripped.endswith(("/", "\\")):
        raise ValueError(f"audio path {path!r} has no basename")
    return name.casefold()


def bounded_shuffle_select(
    source: Iterable[_T], *, count: int, buffer_size: int, seed: int | None
) -> list[_T]:
    """Pick ``count`` items from ``source`` with a seeded, bounded buffer shuffle.

    The buffer is filled with the first ``buffer_size`` items; each further item
    evicts a seeded-random slot, and the evicted item is selected. When the
    source ends first, the remaining buffer is shuffled with the same generator
    and the needed items are appended. The result depends only on item order,
    ``seed``, ``buffer_size`` and ``count``, never on item content, and at most
    ``buffer_size + count`` items are read from ``source`` (so an unbounded
    source is safe).
    """
    if count < 0 or buffer_size < 1:
        raise ValueError("count must be >= 0 and buffer_size must be >= 1")
    selected: list[_T] = []
    if count == 0:
        return selected
    rng = random.Random(seed)
    buffer: list[_T] = []
    for item in islice(source, buffer_size + count):
        if len(buffer) < buffer_size:
            buffer.append(item)
            continue
        slot = rng.randrange(buffer_size)
        selected.append(buffer[slot])
        buffer[slot] = item
        if len(selected) == count:
            return selected
    rng.shuffle(buffer)
    selected.extend(buffer[: count - len(selected)])
    return selected


def _valid_dataset_id(value: Any) -> bool:
    """JSON-stable scalar: non-empty str, int (not bool), or finite float."""
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def select_decoding_mode(model: Any) -> str:
    """Return ``"seq2seq"`` for generating encoder-decoders, else ``"ctc"``."""
    config = getattr(model, "config", None)
    is_encoder_decoder = bool(getattr(config, "is_encoder_decoder", False))
    if is_encoder_decoder and callable(getattr(model, "generate", None)):
        return "seq2seq"
    return "ctc"


class WinMLAutomaticSpeechRecognitionEvaluator(WinMLEvaluator):
    """ASR evaluator. Decodes raw audio, transcribes, and reports corpus WER."""

    def __init__(self, config: WinMLEvaluationConfig, model: Any) -> None:
        mapping = dict(config.dataset.columns_mapping or {})
        self._audio_col = cast("str", _param(mapping, "input_column"))
        self._label_col = cast("str", _param(mapping, "label_column"))
        self._id_col = cast("str", _param(mapping, "id_column"))
        self._language = _param(mapping, "language")
        self._generation_task = _param(mapping, "generation_task")
        self._max_new_tokens = int(cast("str", _param(mapping, "max_new_tokens")))
        self._max_audio_seconds = float(cast("str", _param(mapping, "max_audio_seconds")))
        self._shuffle_buffer_size = int(cast("str", _param(mapping, "shuffle_buffer_size")))
        if self._shuffle_buffer_size < 1:
            raise ValueError("shuffle_buffer_size must be at least 1")
        if self._max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if self._max_audio_seconds <= 0:
            raise ValueError("max_audio_seconds must be positive")
        super().__init__(config, model)

    # ----- dataset -----

    def prepare_source_dataset(self, dataset: Any) -> Any:
        """Keep the audio column as raw encoded bytes; decode it here instead.

        The column is cast to a plain ``{"bytes", "path"}`` struct rather than
        ``Audio(decode=False)``: re-materializing sampled rows with an
        ``Audio`` feature still routes through the ``datasets`` audio encoder
        backend, which may not be installed.
        """
        from datasets import Audio, Value

        features = getattr(dataset, "features", None) or {}
        if isinstance(features.get(self._audio_col), Audio):
            dataset = dataset.cast_column(
                self._audio_col,
                {"bytes": Value("binary"), "path": Value("string")},
            )
        return self._attach_source_index(dataset)

    def select_samples(self, dataset: Any, ds: DatasetConfig) -> Dataset:
        """Select rows identically for streaming and in-memory datasets.

        ``shuffle=false`` keeps the base first-N behavior. ``shuffle=true`` uses
        :func:`bounded_shuffle_select` in both modes instead of the ``datasets``
        shuffles (whose streaming and in-memory orders differ), so the same
        original source indices are selected and streaming reads at most
        ``shuffle_buffer_size + samples`` rows.
        """
        if not ds.shuffle:
            return super().select_samples(dataset, ds)
        from datasets import Dataset

        options = {"count": ds.samples, "buffer_size": self._shuffle_buffer_size, "seed": ds.seed}
        if isinstance(dataset, Dataset):
            positions = bounded_shuffle_select(range(len(dataset)), **options)
            selected = dataset.select(positions)
        else:
            rows = bounded_shuffle_select(iter(dataset), **options)
            selected = Dataset.from_list(rows, features=dataset.features)
        if len(selected) < ds.samples:
            logger.warning(
                "Requested %d samples but dataset has %d. Using all.", ds.samples, len(selected)
            )
        return selected

    @staticmethod
    def _attach_source_index(dataset: Any) -> Any:
        """Record each row's original position before any shuffle or sampling."""
        from datasets import Dataset

        columns = getattr(dataset, "column_names", None) or []
        if SOURCE_INDEX_COLUMN in columns:
            raise DatasetValidationError(
                f"dataset already has a column named {SOURCE_INDEX_COLUMN!r}"
            )
        if isinstance(dataset, Dataset):
            return dataset.add_column(SOURCE_INDEX_COLUMN, list(range(len(dataset))))
        # Streaming: indices are assigned lazily in source order.
        return dataset.map(
            lambda _row, index: {SOURCE_INDEX_COLUMN: index},
            with_indices=True,
        )

    def _selected_identities(self) -> list[dict[str, Any]]:
        """Validate identity for every selected row; raise before any inference."""
        identities: list[dict[str, Any]] = []
        problems: list[str] = []
        seen_index: dict[int, int] = {}
        seen_media: dict[str, int] = {}
        for position, sample in enumerate(self.data):
            index = sample.get(SOURCE_INDEX_COLUMN)
            row_id = sample.get(self._id_col)
            audio = sample.get(self._audio_col)
            key: str | None = None
            if audio is not None:  # null audio is skipped later, not an identity defect
                try:
                    key = media_key(audio)
                except ValueError as error:
                    problems.append(f"row {position}: {error}")
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                problems.append(f"row {position}: invalid source index {index!r}")
            elif index in seen_index:
                problems.append(
                    f"row {position}: duplicate source index {index} (also row {seen_index[index]})"
                )
            else:
                seen_index[index] = position
            if not _valid_dataset_id(row_id):
                problems.append(
                    f"row {position}: invalid dataset id {row_id!r} in column {self._id_col!r}"
                )
            if key is not None:
                if key in seen_media:
                    problems.append(
                        f"row {position}: duplicate media key {key!r} (also row {seen_media[key]})"
                    )
                else:
                    seen_media[key] = position
            identities.append({"source_index": index, "id": row_id, "media_key": key})
        if problems:
            raise DatasetValidationError(
                "selected-row identity check failed before inference: " + "; ".join(problems)
            )
        return identities

    def align_labels(self, dataset: Dataset, ds_config: DatasetConfig) -> Dataset:
        """No-op: free-text transcripts need no ClassLabel alignment."""
        return dataset

    # ----- processor -----

    def prepare_pipeline(self) -> Any:
        """Load the checkpoint processor (feature extractor + tokenizer)."""
        from transformers import AutoProcessor

        if not self.config.model_id:
            raise ValueError(
                "automatic-speech-recognition evaluation needs --model-id to load "
                "the checkpoint processor."
            )
        return AutoProcessor.from_pretrained(
            self.config.model_id,
            trust_remote_code=self.config.trust_remote_code,
        )

    @property
    def _feature_extractor(self) -> Any:
        return getattr(self.pipe, "feature_extractor", self.pipe)

    @property
    def _tokenizer(self) -> Any:
        return getattr(self.pipe, "tokenizer", self.pipe)

    def _decoder_prompt(self) -> list[int]:
        """``decoder_start_token_id`` plus processor-exposed prompt ids, in order."""
        generation_config = getattr(self.model, "generation_config", None)
        start = getattr(generation_config, "decoder_start_token_id", None)
        if start is None:
            start = getattr(getattr(self.model, "config", None), "decoder_start_token_id", None)
        prompt: list[int] = [int(start)] if start is not None else []

        get_prompt = getattr(self.pipe, "get_decoder_prompt_ids", None) or getattr(
            self._tokenizer, "get_decoder_prompt_ids", None
        )
        if callable(get_prompt):
            forced = get_prompt(
                language=self._language,
                task=self._generation_task,
                no_timestamps=True,
            )
            prompt.extend(int(token) for _, token in sorted(forced or []))
        return prompt

    # ----- transcription -----

    def _transcribe_seq2seq(self, waveform: np.ndarray, rate: int, prompt: list[int]) -> str:
        import torch

        features = self._feature_extractor(waveform, sampling_rate=rate, return_tensors="pt")
        main_input = getattr(self.model, "main_input_name", None) or next(iter(features))
        gen_kwargs: dict[str, Any] = {
            main_input: features[main_input],
            "max_new_tokens": self._max_new_tokens,
            "num_beams": 1,
            "do_sample": False,
            "num_return_sequences": 1,
        }
        if prompt:
            gen_kwargs["decoder_input_ids"] = torch.tensor([prompt], dtype=torch.long)
        sequences = self.model.generate(**gen_kwargs)
        return cast("str", self._tokenizer.decode(sequences[0], skip_special_tokens=True))

    def _transcribe_ctc(self, waveform: np.ndarray, rate: int) -> str:
        features = self._feature_extractor(waveform, sampling_rate=rate, return_tensors="pt")
        main_input = getattr(self.model, "main_input_name", None) or next(iter(features))
        outputs = self.model(**{main_input: features[main_input]})
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        import torch

        token_ids = torch.as_tensor(logits).argmax(dim=-1)
        decoder = getattr(self.pipe, "batch_decode", None) or self._tokenizer.batch_decode
        return cast("str", decoder(token_ids)[0])

    def compute(self) -> dict[str, Any]:
        """Transcribe each sample and return WER with sample accounting."""
        from tqdm.auto import tqdm

        from .metrics.word_error_rate import WordErrorRateMetric

        identities = self._selected_identities()
        mode = select_decoding_mode(self.model)
        target_rate = int(getattr(self._feature_extractor, "sampling_rate", 16000))
        prompt = self._decoder_prompt() if mode == "seq2seq" else []
        metric = WordErrorRateMetric()
        processed = 0
        rejected: dict[str, int] = {"missing_reference": 0, "undecodable": 0}
        skipped: dict[str, int] = {"missing_audio": 0, "too_long": 0}

        for sample, identity in tqdm(
            zip(self.data, identities, strict=True),
            total=len(identities),
            desc="Evaluating",
            unit="sample",
        ):
            reference = sample.get(self._label_col)
            if reference is None:
                rejected["missing_reference"] += 1
                identity["status"] = "rejected:missing_reference"
                continue
            if sample.get(self._audio_col) is None:
                skipped["missing_audio"] += 1
                identity["status"] = "skipped:missing_audio"
                continue
            try:
                waveform, rate = decode_audio(sample.get(self._audio_col))
            except ImportError:
                raise
            except Exception as error:
                logger.warning("Audio decode failed (rejecting): %s", error)
                rejected["undecodable"] += 1
                identity["status"] = "rejected:undecodable"
                continue
            duration = waveform.shape[0] / rate if rate else float("inf")
            if duration > self._max_audio_seconds:
                skipped["too_long"] += 1
                identity["status"] = "skipped:too_long"
                continue

            waveform = to_mono_resampled(waveform, rate, target_rate)
            if mode == "seq2seq":
                prediction = self._transcribe_seq2seq(waveform, target_rate, prompt)
            else:
                prediction = self._transcribe_ctc(waveform, target_rate)
            metric.update(prediction.strip(), str(reference))
            identity["status"] = "processed"
            processed += 1

        selected = len(identities)
        if processed == 0:
            raise DatasetValidationError(
                f"no usable audio samples out of {selected} selected "
                f"(rejected: {rejected}, skipped: {skipped})"
            )

        result = metric.compute()
        result.update(
            {
                "mode": mode,
                "requested": self.config.dataset.samples,
                "selected": selected,
                "processed": processed,
                "rejected": sum(rejected.values()),
                "rejected_reasons": rejected,
                "skipped": sum(skipped.values()),
                "skipped_reasons": skipped,
                "max_new_tokens": self._max_new_tokens,
                "selected_rows": identities,
            }
        )
        return result
