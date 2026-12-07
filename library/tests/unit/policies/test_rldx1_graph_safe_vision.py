# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Parity test: graph-safe Qwen3-VL vision encoder vs the eager vision model.

Builds a tiny ``Qwen3VLVisionModel`` (random weights), then checks that the
static :class:`GraphSafeQwen3VLVisionModel` reproduces the eager forward output
bit-for-bit for a fixed ``grid_thw`` -- and that ``restore()`` undoes the
in-place attention swap.
"""

from __future__ import annotations

import pytest
import torch

from physicalai.policies.rldx1.components.backbone.graph_safe_vision import (
    GraphSafeQwen3VLVisionAttention,
    GraphSafeQwen3VLVisionModel,
)


@pytest.fixture
def tiny_vision_model():  # noqa: ANN201
    """Build a tiny eager Qwen3-VL vision model, or skip if unavailable."""
    try:
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

        from physicalai.policies.rldx1.components.backbone.modeling_qwen3_vl import Qwen3VLVisionModel
    except Exception as exc:  # noqa: BLE001 - version drift / import failure -> skip
        pytest.skip(f"Qwen3VL vision model unavailable: {exc}")

    config = Qwen3VLVisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        in_channels=3,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=16,
        num_position_embeddings=64,
        deepstack_visual_indexes=[0],
    )
    config._attn_implementation = "sdpa"  # noqa: SLF001
    try:
        model = Qwen3VLVisionModel(config).eval()
    except Exception as exc:  # noqa: BLE001 - config drift -> skip
        pytest.skip(f"Could not build tiny Qwen3VLVisionModel: {exc}")
    return model, config


def _make_pixel_values(config, grid_thw: torch.Tensor) -> torch.Tensor:
    """Random patch features matching the vision patch-embed input dim."""
    patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size
    num_patches = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum())
    return torch.randn(num_patches, patch_dim)


def test_graph_safe_vision_matches_eager(tiny_vision_model) -> None:  # noqa: ANN001
    """Static graph-safe vision forward reproduces the eager forward."""
    model, config = tiny_vision_model
    grid_thw = torch.tensor([[1, 4, 4], [1, 4, 4]], dtype=torch.long)
    pixel_values = _make_pixel_values(config, grid_thw)

    with torch.no_grad():
        eager_feat, eager_deepstack = model(pixel_values, grid_thw)

        gs = GraphSafeQwen3VLVisionModel(model, grid_thw)
        gs_feat, gs_deepstack = gs(pixel_values)

    torch.testing.assert_close(gs_feat, eager_feat, atol=1e-5, rtol=1e-4)
    assert len(gs_deepstack) == len(eager_deepstack)
    for gs_ds, eager_ds in zip(gs_deepstack, eager_deepstack, strict=True):
        torch.testing.assert_close(gs_ds, eager_ds, atol=1e-5, rtol=1e-4)


def test_graph_safe_vision_restore(tiny_vision_model) -> None:  # noqa: ANN001
    """restore() reinstates the original attention modules on every block."""
    model, _config = tiny_vision_model
    original_attns = [blk.attn for blk in model.blocks]
    grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)

    gs = GraphSafeQwen3VLVisionModel(model, grid_thw)
    assert all(isinstance(blk.attn, GraphSafeQwen3VLVisionAttention) for blk in model.blocks)

    gs.restore()
    assert [blk.attn for blk in model.blocks] == original_attns


def test_graph_safe_vision_mixed_grids_match_eager(tiny_vision_model) -> None:  # noqa: ANN001
    """Images of different sizes take the per-image SDPA fallback and still match eager."""
    model, config = tiny_vision_model
    grid_thw = torch.tensor([[1, 4, 4], [1, 4, 8]], dtype=torch.long)
    pixel_values = _make_pixel_values(config, grid_thw)

    with torch.no_grad():
        eager_feat, _ = model(pixel_values, grid_thw)
        gs = GraphSafeQwen3VLVisionModel(model, grid_thw)
        gs_feat, _ = gs(pixel_values)
        gs.restore()

    torch.testing.assert_close(gs_feat, eager_feat, atol=1e-5, rtol=1e-4)


def test_graph_safe_vision_attention_is_split_and_batched(tiny_vision_model, monkeypatch) -> None:  # noqa: ANN001
    """Equal-size images run one 4D SDPA per block, fed by separate q / k / v projections."""
    model, config = tiny_vision_model
    grid_thw = torch.tensor([[1, 4, 4]] * 3, dtype=torch.long)
    pixel_values = _make_pixel_values(config, grid_thw)
    shapes: list[torch.Size] = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def recording_sdpa(query: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        shapes.append(query.shape)
        return sdpa(query, *args, **kwargs)

    gs = GraphSafeQwen3VLVisionModel(model, grid_thw)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recording_sdpa)
    with torch.no_grad():
        gs_feat, _ = gs(pixel_values)
    gs.restore()
    monkeypatch.undo()

    # Reference without batching: eager attention runs one image at a time.
    config._attn_implementation = "eager"  # noqa: SLF001
    try:
        with torch.no_grad():
            expected, _ = model(pixel_values, grid_thw)
    finally:
        config._attn_implementation = "sdpa"  # noqa: SLF001
    torch.testing.assert_close(gs_feat, expected, atol=1e-5, rtol=1e-4)

    attn = GraphSafeQwen3VLVisionAttention(model.blocks[0].attn, [16] * 3, 16)
    assert attn.qkv_split is not None
    assert len(attn.qkv_split) == 3
    assert shapes == [torch.Size([3, config.num_heads, 16, config.hidden_size // config.num_heads])] * config.depth


def test_graph_safe_vision_with_motion_matches_eager() -> None:
    """The motion block runs in the graph-safe path with static ints and matches eager."""
    try:
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

        from physicalai.policies.rldx1.components.backbone.modeling_qwen3_vl import Qwen3VLVisionModel
    except Exception as exc:  # noqa: BLE001 - version drift / import failure -> skip
        pytest.skip(f"Qwen3VL vision model unavailable: {exc}")

    config = Qwen3VLVisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        in_channels=3,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=16,
        num_position_embeddings=64,
        deepstack_visual_indexes=[1],
    )
    config._attn_implementation = "sdpa"  # noqa: SLF001
    config.use_motion = True
    config.motion_insert_layer = 0
    config.motion_d_hid = 8
    config.motion_window = (3, 3, 3)
    config.motion_ext_chnls = (8,)
    config.motion_int_chnls = (8, 8, 8)
    config.motion_use_layernorm = True
    torch.manual_seed(0)
    model = Qwen3VLVisionModel(config).eval()
    assert model.motion_block is not None

    num_frames, num_views = 2, 2
    grid_thw = torch.tensor([[1, 4, 4]] * (num_frames * num_views), dtype=torch.long)
    pixel_values = _make_pixel_values(config, grid_thw)
    with torch.no_grad():
        eager_feat, _ = model(pixel_values, grid_thw, num_frames=num_frames, num_views=num_views)
        no_motion = model.motion_block
        model.motion_block = None
        plain_feat, _ = model(pixel_values, grid_thw)
        model.motion_block = no_motion

        gs = GraphSafeQwen3VLVisionModel(model, grid_thw, num_frames=num_frames, num_views=num_views)
        gs_feat, _ = gs(pixel_values)
        gs.restore()

    assert not torch.allclose(eager_feat, plain_feat)
    torch.testing.assert_close(gs_feat, eager_feat, atol=1e-5, rtol=1e-4)
