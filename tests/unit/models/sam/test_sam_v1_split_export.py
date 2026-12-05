# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for the SAM v1 split export ({image-encoder, prompt-decoder}).

The image encoder (``--task image-feature-extraction``) is the
``SamImageEncoder`` wrapper exported through ``SamImageEncoderIOConfig``; the
prompt decoder (``--task feature-extraction``) stays on Optimum's
``SamOnnxConfig`` split half. Both graphs pair by the shared
``image_embeddings`` / ``image_positional_embeddings`` tensor names.

Everything here builds tiny random SAM v1 configs (no network, no weights).
"""

from __future__ import annotations

import onnx
import pytest
import torch
from optimum.exporters.tasks import TasksManager
from transformers import (
    SamConfig,
    SamMaskDecoderConfig,
    SamModel,
    SamPromptEncoderConfig,
    SamVisionConfig,
)

from winml.modelkit.export import InputTensorSpec, OutputTensorSpec, WinMLExportConfig
from winml.modelkit.loader import resolve_loader_config, resolve_task
from winml.modelkit.loader.resolution import resolve_composite_components
from winml.modelkit.models.hf import MODEL_CLASS_MAPPING
from winml.modelkit.models.hf.sam import (
    SamImageEncoder,
    SamImageEncoderIOConfig,
    SAMMaskGeneration,
    SamMaskGenerationIOConfig,
)


_IMAGE_SIZE = 64
_PATCH_SIZE = 16
_EMBED_DIM = 16


def _tiny_sam_config(*, empty_vision_model_type: bool = False) -> SamConfig:
    """Tiny SAM v1 config whose shapes are mutually consistent."""
    vision = SamVisionConfig(
        hidden_size=32,
        output_channels=_EMBED_DIM,
        num_hidden_layers=2,
        num_attention_heads=2,
        mlp_dim=64,
        image_size=_IMAGE_SIZE,
        patch_size=_PATCH_SIZE,
        window_size=2,
        global_attn_indexes=[1],
        num_pos_feats=_EMBED_DIM // 2,
    )
    prompt = SamPromptEncoderConfig(
        hidden_size=_EMBED_DIM,
        image_size=_IMAGE_SIZE,
        patch_size=_PATCH_SIZE,
        mask_input_channels=4,
    )
    decoder = SamMaskDecoderConfig(
        hidden_size=_EMBED_DIM,
        num_hidden_layers=2,
        num_attention_heads=2,
        mlp_dim=32,
        iou_head_hidden_dim=16,
    )
    config = SamConfig(
        vision_config=vision.to_dict(),
        prompt_encoder_config=prompt.to_dict(),
        mask_decoder_config=decoder.to_dict(),
    )
    config.architectures = ["SamModel"]
    if empty_vision_model_type:
        # Some published checkpoints serialize ``"vision_config": {"model_type": ""}``.
        config.vision_config.model_type = ""
    return config


@pytest.fixture(scope="module")
def sam_model() -> SamModel:
    torch.manual_seed(0)
    return SamModel(_tiny_sam_config()).eval()


# =============================================================================
# Registration / routing
# =============================================================================


class TestSamV1SplitRegistration:
    def test_encoder_registered_for_sam_vision_model(self) -> None:
        ctor = TasksManager.get_exporter_config_constructor(
            model_type="sam_vision_model",
            exporter="onnx",
            task="feature-extraction",
            library_name="transformers",
        )
        assert ctor.func.__name__ == SamImageEncoderIOConfig.__name__

    def test_sam_feature_extraction_stays_vendor_prompt_decoder(self) -> None:
        """The vendor split prompt-decoder config is not overwritten."""
        ctor = TasksManager.get_exporter_config_constructor(
            model_type="sam",
            exporter="onnx",
            task="feature-extraction",
            library_name="transformers",
        )
        onnx_config = ctor(_tiny_sam_config(), task="feature-extraction")
        assert type(onnx_config).__name__ == "SamOnnxConfig"
        assert list(onnx_config.inputs) == [
            "image_positional_embeddings",
            "image_embeddings",
            "input_points",
            "input_labels",
        ]
        assert list(onnx_config.outputs) == ["iou_scores", "pred_masks"]

    def test_sam_mask_generation_config_unchanged(self) -> None:
        ctor = TasksManager.get_exporter_config_constructor(
            model_type="sam",
            exporter="onnx",
            task="mask-generation",
            library_name="transformers",
        )
        assert ctor.func.__name__ == SamMaskGenerationIOConfig.__name__

    def test_model_class_mapping_entries(self) -> None:
        assert MODEL_CLASS_MAPPING[("sam", None)] is SAMMaskGeneration
        assert MODEL_CLASS_MAPPING[("sam", "mask-generation")] is SAMMaskGeneration
        assert MODEL_CLASS_MAPPING[("sam", "image-feature-extraction")] is SamImageEncoder
        assert (
            MODEL_CLASS_MAPPING[("sam-vision-model", "image-feature-extraction")] is SamImageEncoder
        )
        assert ("sam", "feature-extraction") not in MODEL_CLASS_MAPPING


class TestSamV1TaskResolution:
    def test_default_task_stays_mask_generation_single_model(self) -> None:
        resolution = resolve_task(_tiny_sam_config())
        assert resolution.task == "mask-generation"
        assert resolution.model_class is SAMMaskGeneration
        assert resolution.composite is None

    def test_no_composite_components_for_default_build(self) -> None:
        assert resolve_composite_components(None, model_type="sam") is None
        assert resolve_composite_components(None, task="mask-generation", model_type="sam") is None

    def test_image_feature_extraction_resolves_encoder(self) -> None:
        resolution = resolve_task(_tiny_sam_config(), task="image-feature-extraction")
        assert resolution.model_class is SamImageEncoder

    def test_feature_extraction_keeps_vendor_auto_model(self) -> None:
        from transformers import AutoModel

        resolution = resolve_task(_tiny_sam_config(), task="feature-extraction")
        assert resolution.model_class is AutoModel

    @pytest.mark.parametrize("empty_vision_model_type", [False, True])
    def test_encoder_loader_config_uses_vision_sub_model_type(
        self, empty_vision_model_type: bool
    ) -> None:
        loader_config, hf_config, resolved_class, _ = resolve_loader_config(
            hf_config=_tiny_sam_config(empty_vision_model_type=empty_vision_model_type),
            task="image-feature-extraction",
        )
        assert resolved_class is SamImageEncoder
        assert isinstance(hf_config, SamVisionConfig)
        assert loader_config.model_type == "sam_vision_model"
        assert loader_config.model_class == "SamImageEncoder"

    def test_recipe_round_trip_resolves_encoder_wrapper(self) -> None:
        """A recipe records model_type sam_vision_model + model_class SamImageEncoder."""
        resolution = resolve_task(
            _tiny_sam_config(),
            task="image-feature-extraction",
            model_class="SamImageEncoder",
            model_type_override="sam_vision_model",
        )
        assert resolution.model_class is SamImageEncoder


# =============================================================================
# I/O contracts derived from config
# =============================================================================


class TestSamV1IOContracts:
    def test_encoder_io_specs_from_config(self) -> None:
        from winml.modelkit.export.io import resolve_io_specs

        specs = resolve_io_specs(
            "sam_vision_model",
            "image-feature-extraction",
            _tiny_sam_config().vision_config,
        )
        assert specs["input_names"] == ["pixel_values"]
        assert specs["input_shapes"] == [(1, 3, _IMAGE_SIZE, _IMAGE_SIZE)]
        assert specs["output_names"] == ["image_embeddings", "image_positional_embeddings"]

    def test_default_mask_generation_io_specs_unchanged(self) -> None:
        from winml.modelkit.export.io import resolve_io_specs

        specs = resolve_io_specs("sam", "mask-generation", _tiny_sam_config())
        assert specs["input_names"] == [
            "input_points",
            "input_labels",
            "image_embeddings",
            "mask_input",
            "use_mask_input",
        ]
        assert specs["output_names"] == ["masks", "iou_scores", "low_res_masks"]


# =============================================================================
# SamImageEncoder wrapper behaviour
# =============================================================================


class TestSamImageEncoder:
    def test_outputs_match_sam_model(self, sam_model: SamModel) -> None:
        encoder = SamImageEncoder(sam_model).eval()
        pixel_values = torch.randn(2, 3, _IMAGE_SIZE, _IMAGE_SIZE)

        with torch.no_grad():
            out = encoder(pixel_values)
            expected_embeddings = sam_model.get_image_embeddings(pixel_values)
            expected_positional = sam_model.get_image_wide_positional_embeddings().repeat(
                2, 1, 1, 1
            )

        assert list(out) == ["image_embeddings", "image_positional_embeddings"]
        torch.testing.assert_close(out["image_embeddings"], expected_embeddings)
        torch.testing.assert_close(out["image_positional_embeddings"], expected_positional)

    def test_encoder_outputs_drive_sam_decoder(self, sam_model: SamModel) -> None:
        """Encoder outputs reproduce SamModel(pixel_values, ...) through the decoder."""
        encoder = SamImageEncoder(sam_model).eval()
        pixel_values = torch.randn(1, 3, _IMAGE_SIZE, _IMAGE_SIZE)
        points = torch.tensor([[[[20.0, 30.0]]]])
        labels = torch.tensor([[[1]]])

        with torch.no_grad():
            reference = sam_model(
                pixel_values=pixel_values, input_points=points, input_labels=labels
            )
            embeddings = encoder(pixel_values)["image_embeddings"]
            split = sam_model(image_embeddings=embeddings, input_points=points, input_labels=labels)

        torch.testing.assert_close(split.pred_masks, reference.pred_masks)
        torch.testing.assert_close(split.iou_scores, reference.iou_scores)

    def test_config_is_vision_sub_config(self, sam_model: SamModel) -> None:
        encoder = SamImageEncoder(sam_model)
        assert encoder.config is sam_model.config.vision_config
        assert SamImageEncoder.config_class is SamVisionConfig

    def test_from_pretrained_ignores_narrowed_config(self, sam_model: SamModel, tmp_path) -> None:
        """The loader passes the narrowed SamVisionConfig; the full SamModel still loads."""
        sam_model.save_pretrained(tmp_path)
        encoder = SamImageEncoder.from_pretrained(
            str(tmp_path), config=sam_model.config.vision_config
        )
        torch.testing.assert_close(
            encoder.vision_encoder.patch_embed.projection.weight,
            sam_model.vision_encoder.patch_embed.projection.weight,
        )


# =============================================================================
# Export: encoder and vendor split prompt decoder bind names to tensors
# =============================================================================


def _input_bindings(path) -> dict[str, tuple[str, tuple[int, ...]]]:
    model = onnx.load(str(path))
    return {
        tensor.name: (
            onnx.TensorProto.DataType.Name(tensor.type.tensor_type.elem_type),
            tuple(dim.dim_value for dim in tensor.type.tensor_type.shape.dim),
        )
        for tensor in model.graph.input
    }


class TestSamV1SplitExport:
    def test_encoder_export_contract(self, sam_model: SamModel, tmp_path) -> None:
        from winml.modelkit.export import export_pytorch

        config = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(
                    name="pixel_values",
                    dtype="float32",
                    shape=(1, 3, _IMAGE_SIZE, _IMAGE_SIZE),
                )
            ],
            output_tensors=[
                OutputTensorSpec(name="image_embeddings"),
                OutputTensorSpec(name="image_positional_embeddings"),
            ],
            dynamo=False,
        )
        path = tmp_path / "encoder.onnx"
        export_pytorch(SamImageEncoder(sam_model).eval(), path, config)

        model = onnx.load(str(path))
        assert [o.name for o in model.graph.output] == [
            "image_embeddings",
            "image_positional_embeddings",
        ]
        assert _input_bindings(path) == {
            "pixel_values": ("FLOAT", (1, 3, _IMAGE_SIZE, _IMAGE_SIZE)),
        }

    def test_prompt_decoder_export_binds_names_to_patched_forward(
        self, sam_model: SamModel, tmp_path
    ) -> None:
        """Vendor split decoder: config order differs from the patched forward order.

        Optimum's SAM patcher replaces forward() with an explicit signature
        (input_points, input_labels, image_embeddings, image_positional_embeddings);
        every ONNX input name must still bind to the tensor of that name.
        """
        from winml.modelkit.export import export_pytorch

        emb_shape = (1, _EMBED_DIM, _IMAGE_SIZE // _PATCH_SIZE, _IMAGE_SIZE // _PATCH_SIZE)
        config = WinMLExportConfig(
            input_tensors=[
                InputTensorSpec(
                    name="image_positional_embeddings", dtype="float32", shape=emb_shape
                ),
                InputTensorSpec(name="image_embeddings", dtype="float32", shape=emb_shape),
                InputTensorSpec(name="input_points", dtype="float32", shape=(1, 3, 2, 2)),
                InputTensorSpec(name="input_labels", dtype="int32", shape=(1, 3, 2)),
            ],
            dynamo=False,
        )
        path = tmp_path / "decoder.onnx"
        export_pytorch(sam_model, path, config, task="feature-extraction")

        assert _input_bindings(path) == {
            "image_positional_embeddings": ("FLOAT", emb_shape),
            "image_embeddings": ("FLOAT", emb_shape),
            "input_points": ("FLOAT", (1, 3, 2, 2)),
            "input_labels": ("INT32", (1, 3, 2)),
        }
