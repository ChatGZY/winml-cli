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

Reported metrics: ``wer`` plus edit counts, ``normalizer``, ``mode``, and
``requested`` / ``processed`` / ``skipped`` sample accounting.
"""

from __future__ import annotations

import io
import logging
from math import gcd
from typing import TYPE_CHECKING, Any, cast

from ..utils.eval_utils import DatasetValidationError, get_default
from .base_evaluator import WinMLEvaluator


if TYPE_CHECKING:
    import numpy as np
    from datasets import Dataset

    from .config import DatasetConfig, WinMLEvaluationConfig


logger = logging.getLogger(__name__)

_TASK = "automatic-speech-recognition"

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
        self._language = _param(mapping, "language")
        self._generation_task = _param(mapping, "generation_task")
        self._max_new_tokens = int(cast("str", _param(mapping, "max_new_tokens")))
        self._max_audio_seconds = float(cast("str", _param(mapping, "max_audio_seconds")))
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
        return dataset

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

        mode = select_decoding_mode(self.model)
        target_rate = int(getattr(self._feature_extractor, "sampling_rate", 16000))
        prompt = self._decoder_prompt() if mode == "seq2seq" else []
        metric = WordErrorRateMetric()
        requested = processed = 0
        skipped: dict[str, int] = {"missing": 0, "undecodable": 0, "too_long": 0}

        for sample in tqdm(self.data, desc="Evaluating", unit="sample"):
            requested += 1
            audio = sample.get(self._audio_col)
            reference = sample.get(self._label_col)
            if audio is None or reference is None:
                skipped["missing"] += 1
                continue
            try:
                waveform, rate = decode_audio(audio)
            except ImportError:
                raise
            except Exception as error:
                logger.warning("Audio decode failed (skipping): %s", error)
                skipped["undecodable"] += 1
                continue
            duration = waveform.shape[0] / rate if rate else float("inf")
            if duration > self._max_audio_seconds:
                skipped["too_long"] += 1
                continue

            waveform = to_mono_resampled(waveform, rate, target_rate)
            if mode == "seq2seq":
                prediction = self._transcribe_seq2seq(waveform, target_rate, prompt)
            else:
                prediction = self._transcribe_ctc(waveform, target_rate)
            metric.update(prediction.strip(), str(reference))
            processed += 1

        if processed == 0:
            raise DatasetValidationError(
                f"no usable audio samples out of {requested} requested (skipped: {skipped})"
            )

        result = metric.compute()
        result.update(
            {
                "mode": mode,
                "requested": requested,
                "processed": processed,
                "skipped": sum(skipped.values()),
                "skipped_reasons": skipped,
                "max_new_tokens": self._max_new_tokens,
            }
        )
        return result
