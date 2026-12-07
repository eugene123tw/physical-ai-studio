# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared key constants for RLDX-1 tensor-dict contracts.

These keys are exchanged between the RLDX-1 preprocessor, backbone, action
model, graph-safe export wrapper, and policy export pipeline. Centralizing them
avoids drift across modules.
"""

INPUT_IDS = "input_ids"
IMAGE_GRID_THW = "image_grid_thw"
BACKBONE_FEATURES = "backbone_features"
ACTION_PRED = "action_pred"
PIXEL_VALUES = "pixel_values"
STATE = "state"
EMBODIMENT_ID = "embodiment_id"
POSITION_IDS = "position_ids"
ATTENTION_MASK = "attention_mask"
ACTION_DIM_MASK = "action_dim_mask"
NOISE = "noise"

# Built-in visual feature shapes for known pretrained checkpoints whose
# upstream stats do not include camera resolution metadata.
_LIBERO_INPUT_FEATURE_SHAPES = {
    "front_view": (3, 256, 256),
    "left_wrist_view": (3, 256, 256),
}
_ROBOCASA_INPUT_FEATURE_SHAPES = {
    "left_view": (3, 256, 256),
    "right_view": (3, 256, 256),
    "wrist_view": (3, 256, 256),
}
_GR1_INPUT_FEATURE_SHAPES = {"ego_view": (3, 256, 256)}
DEFAULT_INPUT_FEATURE_SHAPES_BY_MODEL_ID: dict[str, dict[str, tuple[int, int, int]]] = {
    "RLWRLD/RLDX-1-FT-LIBERO": _LIBERO_INPUT_FEATURE_SHAPES,
    "RLWRLD/RLDX-1.1-FT-LIBERO": _LIBERO_INPUT_FEATURE_SHAPES,
    "RLWRLD/RLDX-1.1-FT-LIBERO-IMG": _LIBERO_INPUT_FEATURE_SHAPES,
    "RLWRLD/RLDX-1.1-FT-ROBOCASA": _ROBOCASA_INPUT_FEATURE_SHAPES,
    "RLWRLD/RLDX-1.1-FT-ROBOCASA-IMG": _ROBOCASA_INPUT_FEATURE_SHAPES,
    "RLWRLD/RLDX-1.1-FT-GR1": _GR1_INPUT_FEATURE_SHAPES,
    "RLWRLD/RLDX-1.1-FT-GR1-IMG": _GR1_INPUT_FEATURE_SHAPES,
}

# Pinned commits used when the caller passes no ``revision`` (lib.security rule 9).
DEFAULT_REVISION_BY_MODEL_ID: dict[str, str] = {
    "RLWRLD/RLDX-1.1-FT-LIBERO": "9ce0cbe8ad19562e9d9722b512ee66c17ddbbf86",
    "RLWRLD/RLDX-1.1-FT-LIBERO-IMG": "a5dcfaa5225676d77c67e7f25eaf0b3d651345f5",
    "RLWRLD/RLDX-1.1-FT-ROBOCASA": "bc870b35ee63df100e6c1269ac8f1a5f38eb2a20",
    "RLWRLD/RLDX-1.1-FT-GR1": "f239edbf3330573660af136295a5476c0db6df6c",
}

__all__ = [
    "ACTION_DIM_MASK",
    "ACTION_PRED",
    "ATTENTION_MASK",
    "BACKBONE_FEATURES",
    "DEFAULT_INPUT_FEATURE_SHAPES_BY_MODEL_ID",
    "DEFAULT_REVISION_BY_MODEL_ID",
    "EMBODIMENT_ID",
    "IMAGE_GRID_THW",
    "INPUT_IDS",
    "NOISE",
    "PIXEL_VALUES",
    "POSITION_IDS",
    "STATE",
]
