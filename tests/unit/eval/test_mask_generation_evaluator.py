# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Tests for the mask-generation evaluator (pure helpers + validation).

End-to-end tests that exercise a real ORT session require the SAM 3 ONNX
files cached and are run only in the integration suite -- see
``scripts/sam3_smoke_eval.py`` for the script form.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from winml.modelkit.eval.config import DatasetConfig, WinMLEvaluationConfig
from winml.modelkit.eval.mask_generation_evaluator import (
    _TARGET_SIZE,
    WinMLMaskGenerationEvaluator,
    _build_decoder_inputs,
    _build_providers,
    _postprocess_mask,
    _preprocess_image,
)


# ----------------------------------------------------------------------
# _preprocess_image
# ----------------------------------------------------------------------


class TestPreprocessImage:
    def test_shape_and_dtype(self) -> None:
        img = Image.new("RGB", (640, 480), color=(127, 127, 127))
        pv, _scale_x, _scale_y = _preprocess_image(img)
        assert pv.shape == (1, 3, _TARGET_SIZE, _TARGET_SIZE)
        assert pv.dtype == np.float32

    def test_scale_for_landscape(self) -> None:
        # SAM 3 image processor does a direct resize to 1008x1008; the per-
        # axis scale factors are TARGET / orig_dim independently of aspect.
        img = Image.new("RGB", (800, 400), color=(128, 128, 128))
        _, scale_x, scale_y = _preprocess_image(img)
        assert scale_x == pytest.approx(_TARGET_SIZE / 800)
        assert scale_y == pytest.approx(_TARGET_SIZE / 400)

    def test_no_padding_full_target_filled(self) -> None:
        # Direct resize means every pixel in the output corresponds to a
        # real input pixel -- there is no zero-padded border region.
        img = Image.new("RGB", (200, 100), color=(255, 0, 0))
        pv, _, _ = _preprocess_image(img)
        # Red channel after rescale + (x - 0.5)/0.5 normalization == 1.0
        # everywhere; no zero border.
        assert np.allclose(pv[0, 0], 1.0)

    def test_normalization_applied(self) -> None:
        # SAM 3 normalization: (pixel/255 - 0.5) / 0.5
        # Black input -> (0 - 0.5) / 0.5 == -1.0
        img = Image.new("RGB", (100, 100), color=(0, 0, 0))
        pv, _, _ = _preprocess_image(img)
        center_r = pv[0, 0, _TARGET_SIZE // 2, _TARGET_SIZE // 2]
        assert center_r == pytest.approx(-1.0, abs=1e-4)


# ----------------------------------------------------------------------
# _postprocess_mask
# ----------------------------------------------------------------------


class TestPostprocessMask:
    def test_recovers_original_shape(self) -> None:
        # Low-res mask (256x256) -> original 480x640. With direct-resize
        # preprocessing the low-res mask maps 1:1 to the full original
        # image regardless of aspect ratio.
        low = np.random.RandomState(0).rand(256, 256).astype(np.float32) - 0.5
        out = _postprocess_mask(low, orig_h=480, orig_w=640)
        assert out.shape == (480, 640)
        assert out.dtype == bool

    def test_thresholding_at_zero(self) -> None:
        # All-positive logits -> all-True mask
        low = np.ones((256, 256), dtype=np.float32) * 5.0
        out = _postprocess_mask(low, orig_h=100, orig_w=100)
        assert out.all()

        low_neg = -low
        out_neg = _postprocess_mask(low_neg, orig_h=100, orig_w=100)
        assert not out_neg.any()


# ----------------------------------------------------------------------
# _build_decoder_inputs
# ----------------------------------------------------------------------


def _fake_emb() -> dict[str, np.ndarray]:
    return {
        "image_embeddings.0": np.zeros((1, 32, 288, 288), dtype=np.float32),
        "image_embeddings.1": np.zeros((1, 64, 144, 144), dtype=np.float32),
        "image_embeddings.2": np.zeros((1, 256, 72, 72), dtype=np.float32),
    }


class TestBuildDecoderInputsBbox:
    def test_bbox_shape_and_scale(self) -> None:
        prompt = {"bbox": [10, 20, 30, 40]}
        feed = _build_decoder_inputs(
            prompt=prompt,
            prompt_mode="bbox",
            scale_x=2.0,
            scale_y=3.0,
            emb=_fake_emb(),
        )
        # boxes: (1, 1, 4) -- x scaled by 2, y scaled by 3
        assert feed["input_boxes"].shape == (1, 1, 4)
        np.testing.assert_array_almost_equal(
            feed["input_boxes"][0, 0],
            [20.0, 60.0, 60.0, 120.0],
        )
        # points / labels are empty for bbox mode
        assert feed["input_points"].shape == (1, 1, 0, 2)
        assert feed["input_labels"].shape == (1, 1, 0)
        assert feed["input_labels"].dtype == np.int64

    def test_includes_all_three_embeddings(self) -> None:
        prompt = {"bbox": [0, 0, 10, 10]}
        feed = _build_decoder_inputs(
            prompt=prompt,
            prompt_mode="bbox",
            scale_x=1.0,
            scale_y=1.0,
            emb=_fake_emb(),
        )
        for k in ("image_embeddings.0", "image_embeddings.1", "image_embeddings.2"):
            assert k in feed

    def test_uses_embedding_names_requested_by_decoder(self) -> None:
        prompt = {"bbox": [0, 0, 10, 10]}
        embedding = np.zeros((1, 8, 4, 4), dtype=np.float32)
        feed = _build_decoder_inputs(
            prompt=prompt,
            prompt_mode="bbox",
            scale_x=1.0,
            scale_y=1.0,
            emb={"encoder_feature": embedding},
            required_embed_names=("encoder_feature",),
        )

        assert feed["encoder_feature"] is embedding
        assert "image_embeddings.0" not in feed


class TestBuildDecoderInputsPoint:
    def test_point_shape_and_scale(self) -> None:
        prompt = {"point": [15, 25], "label": 1}
        feed = _build_decoder_inputs(
            prompt=prompt,
            prompt_mode="point",
            scale_x=2.0,
            scale_y=3.0,
            emb=_fake_emb(),
        )
        assert feed["input_points"].shape == (1, 1, 1, 2)
        np.testing.assert_array_almost_equal(feed["input_points"][0, 0, 0], [30.0, 75.0])
        # labels = foreground (1)
        assert feed["input_labels"].shape == (1, 1, 1)
        assert feed["input_labels"][0, 0, 0] == 1
        # boxes empty
        assert feed["input_boxes"].shape == (1, 0, 4)


class TestBuildDecoderInputsInvalidMode:
    def test_text_mode_rejected_with_helpful_message(self) -> None:
        with pytest.raises(ValueError, match="Text-prompt"):
            _build_decoder_inputs(
                prompt={"text": "person"},
                prompt_mode="text",
                scale_x=1.0,
                scale_y=1.0,
                emb=_fake_emb(),
            )


# ----------------------------------------------------------------------
# _build_providers
# ----------------------------------------------------------------------


class TestBuildProviders:
    def test_cpu_always_works(self) -> None:
        providers, opts = _build_providers("cpu")
        assert providers == ["CPUExecutionProvider"]
        assert opts == [{}]

    def test_full_provider_name_is_honored(self, monkeypatch) -> None:
        import onnxruntime as ort

        monkeypatch.setattr(
            ort,
            "get_available_providers",
            lambda: ["QNNExecutionProvider", "CPUExecutionProvider"],
        )

        providers, opts = _build_providers("QNNExecutionProvider")

        assert providers == ["QNNExecutionProvider", "CPUExecutionProvider"]
        assert opts == [{}, {}]

    def test_unavailable_requested_ep_raises(self, monkeypatch) -> None:
        import onnxruntime as ort

        monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])

        with pytest.raises(ValueError, match=r"QNNExecutionProvider.*not available"):
            _build_providers("qnn")

    def test_device_without_ep_uses_resolved_device_ep(self, monkeypatch) -> None:
        import onnxruntime as ort

        monkeypatch.setattr(
            "winml.modelkit.session.available_eps_for_device",
            lambda device: ["QNNExecutionProvider"] if device == "npu" else [],
        )
        monkeypatch.setattr(
            ort,
            "get_available_providers",
            lambda: ["QNNExecutionProvider", "CPUExecutionProvider"],
        )

        providers, _opts = _build_providers(None, device="npu")

        assert providers[0] == "QNNExecutionProvider"


# ----------------------------------------------------------------------
# Evaluator constructor validation
# ----------------------------------------------------------------------


def _make_config(model_path) -> WinMLEvaluationConfig:
    ds = DatasetConfig(path="mattmdjaga/human_parsing_dataset", split="train", samples=2)
    return WinMLEvaluationConfig(
        model_id="onnx-community/sam3-tracker-ONNX",
        task="mask-generation",
        model_path=model_path,
        dataset=ds,
        device="cpu",
        ep="cpu",
    )


class TestEvaluatorValidation:
    def test_rejects_single_model_path(self) -> None:
        cfg = _make_config("some/path.onnx")
        with pytest.raises(TypeError, match="role=path"):
            WinMLMaskGenerationEvaluator(cfg, model=None)

    def test_rejects_missing_decoder_role(self) -> None:
        cfg = _make_config({"image-encoder": "enc.onnx"})
        with pytest.raises(ValueError, match="prompt-decoder"):
            WinMLMaskGenerationEvaluator(cfg, model=None)

    def test_rejects_missing_encoder_role(self) -> None:
        cfg = _make_config({"prompt-decoder": "dec.onnx"})
        with pytest.raises(ValueError, match="image-encoder"):
            WinMLMaskGenerationEvaluator(cfg, model=None)


class _NoValidSamples:
    def __len__(self) -> int:
        return 0

    def iter_valid(self, max_samples: int | None = None):
        return iter(())


class TestComputeFailures:
    def test_raises_when_no_samples_are_evaluated(self) -> None:
        evaluator = object.__new__(WinMLMaskGenerationEvaluator)
        evaluator.config = _make_config({"image-encoder": "enc.onnx", "prompt-decoder": "dec.onnx"})
        evaluator.data = _NoValidSamples()

        with pytest.raises(RuntimeError, match="processed 0 valid samples"):
            evaluator.compute()


# ----------------------------------------------------------------------
# Registry wiring
# ----------------------------------------------------------------------


class TestEvaluatorRegistered:
    def test_task_resolves_to_evaluator(self) -> None:
        from winml.modelkit.eval import WinMLEvaluationConfig
        from winml.modelkit.eval.evaluate import get_evaluator_class

        cls = get_evaluator_class(WinMLEvaluationConfig(task="mask-generation"))
        assert cls is WinMLMaskGenerationEvaluator

    def test_keypoint_detection_remains_registered(self) -> None:
        from winml.modelkit.eval import WinMLEvaluationConfig
        from winml.modelkit.eval.evaluate import _DEFAULT_DATASETS, get_evaluator_class
        from winml.modelkit.eval.keypoint_detection_evaluator import (
            WinMLKeypointDetectionEvaluator,
        )
        from winml.modelkit.utils.eval_utils import TASK_SCHEMAS

        cls = get_evaluator_class(WinMLEvaluationConfig(task="keypoint-detection"))

        assert cls is WinMLKeypointDetectionEvaluator
        assert "keypoint-detection" in TASK_SCHEMAS
        assert (
            _DEFAULT_DATASETS["keypoint-detection"]["columns_mapping"]["keypoints_key"]
            == "keypoints"
        )

    def test_default_dataset_registered(self) -> None:
        from winml.modelkit.eval.evaluate import _DEFAULT_DATASETS

        default = _DEFAULT_DATASETS["mask-generation"]
        assert default["path"] == "mattmdjaga/human_parsing_dataset"
        assert default["split"] == "train"


# ----------------------------------------------------------------------
# Profile-aware preprocessing / postprocessing (SAM 2 family)
# ----------------------------------------------------------------------


from winml.modelkit.eval.mask_generation_evaluator import (  # noqa: E402
    SAM2_PROFILE,
    SAM3_PROFILE,
    _postprocess_for_profile,
    _preprocess_for_profile,
    _resolve_profile,
)


class TestPreprocessForProfileSam2:
    def test_shape_and_dtype(self) -> None:
        img = Image.new("RGB", (640, 480), color=(128, 128, 128))
        pv, sx, sy, new_h, new_w = _preprocess_for_profile(SAM2_PROFILE, img)
        # SAM 2 target is 1024x1024
        assert pv.shape == (1, 3, 1024, 1024)
        assert pv.dtype == np.float32
        # uniform longest-side scale (single factor used for both axes)
        assert sx == pytest.approx(sy)
        # 640 is the longer side -> scale = 1024 / 640 = 1.6
        assert sx == pytest.approx(1024 / 640)
        # post-resize content dims, pre-pad: w fills target, h shorter
        assert new_w == 1024
        assert new_h == round(480 * 1024 / 640)

    def test_zero_padding_present_in_letterbox_region(self) -> None:
        # ImageNet mean ~0.485; with letterbox padding using zero in the
        # raw pixel domain, post-normalization the pad region equals
        # (0 - mean) / std ~ -2.1 for R channel; the content region is
        # bounded.  We just check that the bottom rows are equal across
        # x (a constant value indicating a uniform pad) and != to the
        # content rows.
        img = Image.new("RGB", (640, 320), color=(255, 255, 255))
        pv, _sx, _sy, new_h, _new_w = _preprocess_for_profile(SAM2_PROFILE, img)
        assert new_h < 1024  # there IS a pad region
        pad_row = pv[0, 0, -1, :]
        content_row = pv[0, 0, new_h // 2, :]
        # pad row is uniform (single value across x); content row is uniform
        # too because input is white, so distinguish by VALUE not constancy.
        assert not np.allclose(pad_row, content_row)

    def test_imagenet_normalization(self) -> None:
        # White input: (1.0 - 0.485) / 0.229 ~ 2.248 for R channel.
        img = Image.new("RGB", (1024, 1024), color=(255, 255, 255))
        pv, _, _, _, _ = _preprocess_for_profile(SAM2_PROFILE, img)
        center_r = pv[0, 0, 512, 512]
        assert center_r == pytest.approx((1.0 - 0.485) / 0.229, abs=1e-3)


class TestPostprocessForProfileSam2:
    def test_recovers_original_shape_with_crop_then_resize(self) -> None:
        # Letterbox-padded encoder input was 1024x1024; content region
        # was 768x1024 (i.e. shorter side padded).  Postprocess should
        # crop low-res back to that content aspect, then resize to the
        # original 600x800 image.
        low = np.random.RandomState(0).rand(256, 256).astype(np.float32) - 0.5
        out = _postprocess_for_profile(
            SAM2_PROFILE,
            low,
            orig_h=600,
            orig_w=800,
            new_h=768,
            new_w=1024,
        )
        assert out.shape == (600, 800)
        assert out.dtype == bool

    def test_thresholding_at_zero(self) -> None:
        low = np.ones((256, 256), dtype=np.float32) * 5.0
        out = _postprocess_for_profile(
            SAM2_PROFILE,
            low,
            orig_h=100,
            orig_w=100,
            new_h=1024,
            new_w=1024,
        )
        assert out.all()
        out_neg = _postprocess_for_profile(
            SAM2_PROFILE,
            -low,
            orig_h=100,
            orig_w=100,
            new_h=1024,
            new_w=1024,
        )
        assert not out_neg.any()


# ----------------------------------------------------------------------
# _resolve_profile -- dispatch logic
# ----------------------------------------------------------------------


class _StubInput:
    def __init__(self, shape):
        self.shape = shape


class _StubSession:
    def __init__(self, shape):
        self._shape = shape

    def get_inputs(self):
        return [_StubInput(self._shape)]


def _cfg(model_id: str) -> WinMLEvaluationConfig:
    ds = DatasetConfig(path="mattmdjaga/human_parsing_dataset", split="train", samples=2)
    return WinMLEvaluationConfig(
        model_id=model_id,
        task="mask-generation",
        model_path={"image-encoder": "enc.onnx", "prompt-decoder": "dec.onnx"},
        dataset=ds,
        device="cpu",
        ep="cpu",
    )


class TestResolveProfile:
    def test_shape_signal_picks_sam2(self) -> None:
        sess = _StubSession([1, 3, 1024, 1024])
        prof = _resolve_profile(_cfg("ambiguous/name"), sess)
        assert prof is SAM2_PROFILE

    def test_shape_signal_picks_sam3(self) -> None:
        sess = _StubSession([1, 3, 1008, 1008])
        prof = _resolve_profile(_cfg("ambiguous/name"), sess)
        assert prof is SAM3_PROFILE

    def test_falls_back_to_model_id_sam2(self) -> None:
        # Dynamic shape (strings) -> fall through to model_id matching
        sess = _StubSession([1, 3, "H", "W"])
        prof = _resolve_profile(
            _cfg("onnx-community/sam2.1-hiera-small-ONNX"),
            sess,
        )
        assert prof is SAM2_PROFILE

    def test_falls_back_to_model_id_sam3(self) -> None:
        sess = _StubSession([1, 3, "H", "W"])
        prof = _resolve_profile(
            _cfg("onnx-community/sam3-tracker-ONNX"),
            sess,
        )
        assert prof is SAM3_PROFILE

    def test_default_is_sam3(self) -> None:
        sess = _StubSession([1, 3, "H", "W"])
        prof = _resolve_profile(_cfg("unknown/family"), sess)
        assert prof is SAM3_PROFILE


# ----------------------------------------------------------------------
# Decoder prompt I/O derived from the graph (point-only decoders)
# ----------------------------------------------------------------------


from winml.modelkit.eval.mask_generation_evaluator import (  # noqa: E402
    _fit_point_prompt,
    _input_np_dtype,
    _PromptInputSpec,
    _resolve_embedding_input_names,
    _resolve_prompt_input_specs,
)


class _Node:
    def __init__(self, name: str, shape, ort_type: str = "tensor(float)") -> None:
        self.name = name
        self.shape = shape
        self.type = ort_type


class _IOSession:
    """ORT-session stand-in exposing declared inputs/outputs and recording feeds."""

    def __init__(self, inputs, outputs=(), results=None) -> None:
        self._inputs = list(inputs)
        self._outputs = list(outputs)
        self._results = results
        self.feeds: list[dict[str, np.ndarray]] = []

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def run(self, output_names, feed):
        self.feeds.append(feed)
        return self._results(feed)


_EMB = (1, 256, 64, 64)


def _point_only_decoder_inputs():
    """Point-only split decoder: static prompt dims, int32 labels, no input_boxes."""
    return [
        _Node("input_points", [1, 3, 2, 2]),
        _Node("input_labels", [1, 3, 2], "tensor(int32)"),
        _Node("image_embeddings", list(_EMB)),
        _Node("image_positional_embeddings", list(_EMB)),
    ]


def _box_decoder_inputs():
    """SAM 2/3-style decoder: dynamic prompt dims, int64 labels, input_boxes port."""
    return [
        _Node("input_points", ["b", "p", "n", 2]),
        _Node("input_labels", ["b", "p", "n"], "tensor(int64)"),
        _Node("input_boxes", ["b", "nb", 4]),
        _Node("image_embeddings.0", ["b", 32, 288, 288]),
    ]


class TestResolveEmbeddingInputNamesPromptMode:
    _ENC_OUT = ("image_embeddings", "image_positional_embeddings")

    def test_point_mode_accepts_decoder_without_input_boxes(self) -> None:
        names = _resolve_embedding_input_names(
            _IOSession(_point_only_decoder_inputs()), self._ENC_OUT, prompt_mode="point"
        )
        assert names == ("image_embeddings", "image_positional_embeddings")

    def test_bbox_mode_still_requires_input_boxes(self) -> None:
        with pytest.raises(ValueError, match="input_boxes"):
            _resolve_embedding_input_names(
                _IOSession(_point_only_decoder_inputs()), self._ENC_OUT, prompt_mode="bbox"
            )

    def test_default_mode_requires_input_boxes(self) -> None:
        with pytest.raises(ValueError, match="input_boxes"):
            _resolve_embedding_input_names(_IOSession(_point_only_decoder_inputs()), self._ENC_OUT)

    @pytest.mark.parametrize("mode", ["bbox", "point"])
    def test_box_decoders_unchanged(self, mode: str) -> None:
        names = _resolve_embedding_input_names(
            _IOSession(_box_decoder_inputs()), ("image_embeddings.0",), prompt_mode=mode
        )
        assert names == ("image_embeddings.0",)

    def test_points_and_labels_always_required(self) -> None:
        inputs = [n for n in _point_only_decoder_inputs() if n.name != "input_labels"]
        with pytest.raises(ValueError, match="input_labels"):
            _resolve_embedding_input_names(_IOSession(inputs), self._ENC_OUT, prompt_mode="point")


class TestResolvePromptInputSpecs:
    def test_only_declared_prompt_ports(self) -> None:
        specs = _resolve_prompt_input_specs(_IOSession(_point_only_decoder_inputs()))
        assert set(specs) == {"input_points", "input_labels"}
        assert specs["input_points"].shape == (1, 3, 2, 2)
        assert specs["input_points"].dtype == np.float32
        assert specs["input_labels"].dtype == np.int32

    def test_box_decoder_specs(self) -> None:
        specs = _resolve_prompt_input_specs(_IOSession(_box_decoder_inputs()))
        assert set(specs) == {"input_points", "input_labels", "input_boxes"}
        assert specs["input_labels"].dtype == np.int64

    def test_input_np_dtype(self) -> None:
        sess = _IOSession([_Node("pixel_values", [1, 3, 8, 8], "tensor(float16)")])
        assert _input_np_dtype(sess, "pixel_values") == np.float16
        assert _input_np_dtype(sess, "absent") == np.float32


class TestFitPointPrompt:
    def _prompt(self):
        points = np.array([[[[3.0, 4.0]]]], dtype=np.float32)
        labels = np.ones((1, 1, 1), dtype=np.int64)
        return points, labels

    def test_pads_points_and_repeats_prompt_batch(self) -> None:
        spec = _PromptInputSpec(shape=(1, 3, 2, 2), dtype=np.dtype(np.float32))
        points, labels = _fit_point_prompt(*self._prompt(), spec)
        assert points.shape == (1, 3, 2, 2)
        assert labels.shape == (1, 3, 2)
        for row in range(3):
            np.testing.assert_array_equal(points[0, row], [[3.0, 4.0], [0.0, 0.0]])
            np.testing.assert_array_equal(labels[0, row], [1, -1])

    def test_dynamic_dims_untouched(self) -> None:
        spec = _PromptInputSpec(shape=("b", "p", "n", 2), dtype=np.dtype(np.float32))
        points, labels = _fit_point_prompt(*self._prompt(), spec)
        assert points.shape == (1, 1, 1, 2)
        assert labels.shape == (1, 1, 1)

    def test_no_spec_untouched(self) -> None:
        points, _labels = _fit_point_prompt(*self._prompt(), None)
        assert points.shape == (1, 1, 1, 2)

    def test_rejects_more_points_than_graph_accepts(self) -> None:
        spec = _PromptInputSpec(shape=(1, 1, 1, 2), dtype=np.dtype(np.float32))
        points = np.zeros((1, 1, 2, 2), dtype=np.float32)
        labels = np.ones((1, 1, 2), dtype=np.int64)
        with pytest.raises(ValueError, match="accepts 1 point"):
            _fit_point_prompt(points, labels, spec)


def _point_only_emb() -> dict[str, np.ndarray]:
    return {
        "image_embeddings": np.zeros(_EMB, dtype=np.float32),
        "image_positional_embeddings": np.ones(_EMB, dtype=np.float32),
    }


class TestBuildDecoderInputsWithSpecs:
    def test_point_only_decoder_feed(self) -> None:
        specs = _resolve_prompt_input_specs(_IOSession(_point_only_decoder_inputs()))
        feed = _build_decoder_inputs(
            prompt={"point": [15, 25]},
            prompt_mode="point",
            scale_x=2.0,
            scale_y=2.0,
            emb=_point_only_emb(),
            required_embed_names=("image_embeddings", "image_positional_embeddings"),
            prompt_input_specs=specs,
        )
        assert set(feed) == {
            "input_points",
            "input_labels",
            "image_embeddings",
            "image_positional_embeddings",
        }
        assert feed["input_points"].shape == (1, 3, 2, 2)
        np.testing.assert_array_almost_equal(feed["input_points"][0, 0, 0], [30.0, 50.0])
        assert feed["input_labels"].dtype == np.int32
        np.testing.assert_array_equal(feed["input_labels"][0, 0], [1, -1])

    def test_box_decoder_feed_matches_legacy(self) -> None:
        specs = _resolve_prompt_input_specs(_IOSession(_box_decoder_inputs()))
        for mode, prompt in (("point", {"point": [15, 25]}), ("bbox", {"bbox": [1, 2, 3, 4]})):
            kwargs = {
                "prompt": prompt,
                "prompt_mode": mode,
                "scale_x": 2.0,
                "scale_y": 3.0,
                "emb": _fake_emb(),
                "required_embed_names": ("image_embeddings.0",),
            }
            legacy = _build_decoder_inputs(**kwargs)
            derived = _build_decoder_inputs(**kwargs, prompt_input_specs=specs)
            assert set(derived) == set(legacy)
            for name, value in legacy.items():
                assert derived[name].dtype == value.dtype
                np.testing.assert_array_equal(derived[name], value)

    def test_bbox_prompt_rejected_without_box_port(self) -> None:
        specs = _resolve_prompt_input_specs(_IOSession(_point_only_decoder_inputs()))
        with pytest.raises(ValueError, match="input_boxes"):
            _build_decoder_inputs(
                prompt={"bbox": [0, 0, 1, 1]},
                prompt_mode="bbox",
                scale_x=1.0,
                scale_y=1.0,
                emb=_point_only_emb(),
                required_embed_names=("image_embeddings", "image_positional_embeddings"),
                prompt_input_specs=specs,
            )


class TestPredictWithPointOnlyDecoder:
    """``_predict`` wires graph-derived prompt specs and encoder input dtype."""

    def test_predict_feeds_declared_contract(self) -> None:
        enc = _IOSession(
            [_Node("pixel_values", [1, 3, 1024, 1024])],
            [
                _Node("image_embeddings", list(_EMB)),
                _Node("image_positional_embeddings", list(_EMB)),
            ],
            results=lambda feed: [np.zeros(_EMB, np.float32), np.ones(_EMB, np.float32)],
        )
        low_res = np.full((1, 3, 3, 256, 256), -1.0, dtype=np.float32)
        low_res[0, 0, 1] = 1.0  # best-IoU mask is all foreground
        dec = _IOSession(
            _point_only_decoder_inputs(),
            [_Node("iou_scores", [1, 3, 3]), _Node("pred_masks", [1, 3, 3, 256, 256])],
            results=lambda feed: [
                np.array([[[0.1, 0.9, 0.2]] * 3], dtype=np.float32),
                low_res,
            ],
        )
        evaluator = object.__new__(WinMLMaskGenerationEvaluator)
        evaluator._enc_sess = enc
        evaluator._dec_sess = dec
        evaluator._prompt_mode = "point"
        evaluator._profile = SAM2_PROFILE
        evaluator._encoder_input_name = "pixel_values"
        evaluator._encoder_output_names = ("image_embeddings", "image_positional_embeddings")
        evaluator._encoder_input_dtype = _input_np_dtype(enc, "pixel_values")
        evaluator._decoder_output_names = ("iou_scores", "pred_masks")
        evaluator._embedding_input_names = _resolve_embedding_input_names(
            dec, ("image_embeddings", "image_positional_embeddings"), prompt_mode="point"
        )
        evaluator._decoder_prompt_specs = _resolve_prompt_input_specs(dec)

        sample = {
            "image": Image.new("RGB", (40, 20)),
            "gt_mask": np.ones((20, 40), dtype=bool),
            "prompt": {"point": [10, 5]},
        }
        pred = evaluator._predict(sample)

        assert pred.shape == (20, 40)
        assert pred.all()
        (feed,) = dec.feeds
        assert "input_boxes" not in feed
        assert feed["input_points"].shape == (1, 3, 2, 2)
        assert feed["input_labels"].dtype == np.int32
