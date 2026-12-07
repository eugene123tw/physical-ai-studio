# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Vendored from RLWRLD/RLDX-1 (Apache-2.0)

"""Graph-safe Qwen3-VL vision encoder for RLDX-1 export.

Ports ``rldx/inference/backbone/vision_encoder/model/
graph_safe_qwen3vl_vision_model.py`` from RLWRLD/RLDX-1 for the export path
(motion module included when the checkpoint has one).

The eager :class:`Qwen3VLVisionModel` runs ops ``torch.export`` /
``torch.onnx.export`` cannot trace: ``fast_pos_embed_interpolate`` builds
``torch.linspace(0, N-1, h)`` with a data-dependent step count ``h``, and the
attention splits the sequence via ``cu_seqlens.tolist()`` / ``.max()``. Because
image resolution is fixed for a given export, ``grid_thw`` is constant, so all
of these are compile-time constants. This wrapper precomputes them once in
``__init__`` (``pos_embeds``, rotary ``cos`` / ``sin``, ``cu_seqlens``, per-window
split lengths) and reduces ``forward`` to a static graph.

Parameters are shared with the wrapped module by reference. Each block's
attention is swapped in place for a static variant; :meth:`restore` puts the
originals back so the trained model is left untouched after export.
"""

from __future__ import annotations

import sys
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional

_GRID_THW_NDIM_3D = 3


class GraphSafeQwen3VLVisionAttention(nn.Module):
    """Vision attention with pre-computed static window lengths.

    Replaces the eager ``cu_seqlens.tolist()`` / ``.max()`` (data-dependent) with
    Python ints fixed at construction, so the split is a graph constant. For
    OpenVINO GPU speed, ``qkv`` runs as three q / k / v projections (no
    reshape / permute / unbind of its output) and equal-size images share one
    batched 4D SDPA instead of one call per image.
    """

    def __init__(self, attn: nn.Module, static_lengths: list[int], static_max_seqlen: int) -> None:
        """Initialize the graph-safe vision attention wrapper.

        Args:
            attn: Wrapped eager attention module.
            static_lengths: Precomputed per-window sequence lengths.
            static_max_seqlen: Precomputed maximum window length.
        """
        super().__init__()
        attn_any = cast("Any", attn)
        self.qkv = cast("nn.Module", attn_any.qkv)
        self.proj = cast("nn.Module", attn_any.proj)
        self.num_heads = int(attn_any.num_heads)
        self.head_dim = int(attn_any.head_dim)
        self.scaling = float(attn_any.scaling)
        self.config = attn_any.config
        self.attention_dropout = float(attn_any.attention_dropout)
        self.is_causal = bool(attn_any.is_causal)
        self.num_key_value_groups = int(attn_any.num_key_value_groups)
        self.static_lengths = static_lengths
        self.static_max_seqlen = static_max_seqlen
        self.qkv_split = self._split_qkv(self.qkv)

        # Resolve attention helpers from the module that defines the wrapped attn
        # (the vendored modeling_qwen3_vl), then select at runtime via config.
        vis_mod = sys.modules[type(attn).__module__]
        self._apply_rope_vision = vis_mod.apply_rotary_pos_emb_vision
        all_attn_fns = vis_mod.ALL_ATTENTION_FUNCTIONS
        self._fa2_fn = all_attn_fns.get("flash_attention_2")
        self._sdpa_fn = all_attn_fns.get("sdpa")
        self._eager_fn = vis_mod.eager_attention_forward

    @staticmethod
    @torch.no_grad()
    def _split_qkv(qkv: nn.Module) -> nn.ModuleList | None:
        """Copy a fused ``qkv`` projection into exact q / k / v projections.

        Returns:
            The three projections, or ``None`` when ``qkv`` is not a plain ``nn.Linear`` (e.g. LoRA).
        """
        if type(qkv) is not nn.Linear:
            return None
        split = nn.ModuleList()
        biases = qkv.bias.chunk(3) if qkv.bias is not None else (None,) * 3
        for weight, bias in zip(qkv.weight.chunk(3), biases, strict=True):
            linear = nn.Linear(
                qkv.in_features,
                weight.shape[0],
                bias=bias is not None,
                device=weight.device,
                dtype=weight.dtype,
            )
            linear.weight.copy_(weight)
            if bias is not None:
                linear.bias.copy_(bias)
            split.append(linear.requires_grad_(requires_grad=False))
        return split

    @property
    def _use_fa2(self) -> bool:
        return bool(self.config._attn_implementation == "flash_attention_2")  # noqa: SLF001

    @property
    def _attn_fn(self):  # noqa: ANN202
        impl = str(self.config._attn_implementation)  # noqa: SLF001
        if impl == "flash_attention_2":
            return self._fa2_fn
        if impl == "sdpa":
            return self._sdpa_fn
        return self._eager_fn

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,  # noqa: ARG002
        rotary_pos_emb: torch.Tensor | None = None,  # noqa: ARG002
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **_kwargs: object,
    ) -> torch.Tensor:
        """Run vision self-attention using the static window split.

        Returns:
            Projected attention output with the same sequence length as input.
        """
        seq_length = hidden_states.shape[0]
        if self.qkv_split is not None:
            q, k, v = (linear(hidden_states).reshape(seq_length, self.num_heads, -1) for linear in self.qkv_split)
        else:
            q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        position_embeddings = cast("tuple[torch.Tensor, torch.Tensor]", position_embeddings)
        cos, sin = position_embeddings
        q, k = self._apply_rope_vision(q, k, cos, sin)

        # Call SDPA directly instead of transformers' sdpa_attention_forward:
        # on CPU with attention_mask=None that wrapper sets enable_gqa=True even
        # though vision is not GQA (num_key_value_groups=1, q_heads==kv_heads),
        # and onnxscript's GQA lowering asserts q_heads > kv_heads. Direct SDPA
        # is numerically identical here. The output is laid out (N, H, Dh) as
        # the wrapper's, for the reshape below.
        chunk = self.static_lengths[0]
        if all(length == chunk for length in self.static_lengths):
            # One batched 4D call over equal-size images: OpenVINO GPU fuses it, and
            # one SDPA per image costs a kernel launch each.
            count = len(self.static_lengths)
            q, k, v = (t.reshape(count, chunk, self.num_heads, -1).transpose(1, 2) for t in (q, k, v))
            attn_output = functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=0.0,
                scale=self.scaling,
                is_causal=False,
            ).transpose(1, 2)
        else:
            q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            splits = [torch.split(t, self.static_lengths, dim=2) for t in (q, k, v)]
            attn_output = torch.cat(
                [
                    functional.scaled_dot_product_attention(
                        qi,
                        ki,
                        vi,
                        attn_mask=None,
                        dropout_p=0.0,
                        scale=self.scaling,
                        is_causal=False,
                    ).transpose(1, 2)
                    for qi, ki, vi in zip(*splits, strict=True)
                ],
                dim=1,
            )

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)


class GraphSafeQwen3VLVisionModel(nn.Module):
    """Qwen3-VL vision model with pre-computed static buffers.

    Data-dependent ops replaced (all constant for a fixed ``grid_thw``):
      - ``fast_pos_embed_interpolate(grid_thw)`` -> ``self.pos_embeds``
      - ``rot_pos_emb(grid_thw)`` -> ``self.pos_cos`` / ``self.pos_sin``
      - ``cu_seqlens`` cumsum -> ``self.cu_seqlens``
      - per-window attention split -> :class:`GraphSafeQwen3VLVisionAttention`
      - motion-module grid -> Python ints (``num_frames`` / ``num_views`` / ``h`` / ``w``)
    """

    def __init__(
        self,
        visual: nn.Module,
        grid_thw: torch.Tensor,
        *,
        num_frames: int = 1,
        num_views: int = 1,
    ) -> None:
        """Initialize graph-safe vision model buffers and attention wrappers.

        Args:
            visual: Wrapped eager Qwen3-VL vision module.
            grid_thw: Static image-grid descriptor used for precomputation.
            num_frames: Frames per sample (motion module only).
            num_views: Camera views per frame (motion module only).

        Raises:
            ValueError: If the motion module is configured for an unsupported
                injection point or the image grids are not uniform.
        """
        super().__init__()
        visual_any = cast("Any", visual)
        self._visual: Any = visual_any
        grid_thw = grid_thw.reshape(-1, 3) if grid_thw.ndim == _GRID_THW_NDIM_3D else grid_thw

        with torch.no_grad():
            pos_embeds = visual_any.fast_pos_embed_interpolate(grid_thw)

            rotary = visual_any.rot_pos_emb(grid_thw)
            emb = torch.cat((rotary, rotary), dim=-1)

            cu = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
                dim=0,
                dtype=torch.int32,
            )
            cu_seqlens = functional.pad(cu, (1, 0), value=0)

            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()

        # Register precomputed tensors as buffers so torch.export treats them as
        # buffers, not lifted constants (non-persistent buffers are lifted as
        # constants, which trips a fake-tensor check).
        nn.Module.register_buffer(self, "pos_embeds", pos_embeds)
        nn.Module.register_buffer(self, "pos_cos", emb.cos())
        nn.Module.register_buffer(self, "pos_sin", emb.sin())
        nn.Module.register_buffer(self, "cu_seqlens", cu_seqlens)
        self.max_seqlen = max(lengths)
        spatial_merge_size = int(visual_any.spatial_merge_size)
        self.split_sizes = (grid_thw.prod(-1) // spatial_merge_size**2).tolist()

        self._motion_kwargs: dict[str, int] | None = None
        if getattr(visual_any, "motion_block", None) is not None:
            if visual_any.motion_injection_point != "vision_encoder":
                msg = (
                    "Graph-safe export supports motion injection 'vision_encoder' only, "
                    f"got {visual_any.motion_injection_point!r}."
                )
                raise ValueError(msg)
            if not bool((grid_thw[:, 1:] == grid_thw[0, 1:]).all()):
                msg = "Motion module export requires every image to share one (h, w) grid."
                raise ValueError(msg)
            self._motion_kwargs = {
                "num_images": int(grid_thw.shape[0]),
                "h": int(grid_thw[0, 1]),
                "w": int(grid_thw[0, 2]),
                "num_frames": int(num_frames),
                "num_views": int(num_views),
            }
            self.motion_insert_layer = int(visual_any.motion_insert_layer)

        # Swap each block's attention in place; keep originals for restore().
        blocks = list(visual_any.blocks)
        self._orig_attns: list[nn.Module] = [cast("nn.Module", blk.attn) for blk in blocks]
        for blk in blocks:
            blk.attn = GraphSafeQwen3VLVisionAttention(blk.attn, lengths, self.max_seqlen)

    def restore(self) -> None:
        """Reinstate the original attention modules (undo the in-place swap)."""
        for blk, attn in zip(list(self._visual.blocks), self._orig_attns, strict=True):
            blk.attn = attn

    @property
    def dtype(self) -> torch.dtype:
        """Dtype of the wrapped vision parameters."""
        return next(iter(self._visual.parameters())).dtype

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor | None = None,  # noqa: ARG002 - static; buffers used instead
        **kwargs: object,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode patches into image features using the pre-computed buffers.

        Returns:
            ``(image_features, deepstack_feature_lists)`` matching the eager
            :meth:`Qwen3VLVisionModel.forward` output.
        """
        hidden_states = cast("torch.Tensor", self._visual.patch_embed(hidden_states))
        hidden_states += cast("torch.Tensor", self.pos_embeds)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)

        deepstack_feature_lists: list[torch.Tensor] = []
        deepstack_indexes = list(self._visual.deepstack_visual_indexes)
        deepstack_mergers = list(self._visual.deepstack_merger_list)
        for layer_num, blk in enumerate(list(self._visual.blocks)):
            hidden_states = cast(
                "torch.Tensor",
                blk(
                    hidden_states,
                    cu_seqlens=self.cu_seqlens,
                    position_embeddings=(self.pos_cos, self.pos_sin),
                    **kwargs,
                ),
            )
            if self._motion_kwargs is not None and layer_num == self.motion_insert_layer:
                hidden_states = cast(
                    "torch.Tensor",
                    self._visual._apply_moss_static(hidden_states, **self._motion_kwargs),  # noqa: SLF001
                )
            if layer_num in deepstack_indexes:
                idx = deepstack_indexes.index(layer_num)
                deepstack_feature_lists.append(cast("torch.Tensor", deepstack_mergers[idx](hidden_states)))

        hidden_states = cast("torch.Tensor", self._visual.merger(hidden_states))
        return hidden_states, deepstack_feature_lists

    def __getattr__(self, name: str) -> nn.Module | torch.Tensor:
        """Delegate unknown attributes to the wrapped vision model.

        Returns:
            The attribute from this wrapper or the wrapped vision model.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            return cast("nn.Module | torch.Tensor", getattr(self._visual, name))
