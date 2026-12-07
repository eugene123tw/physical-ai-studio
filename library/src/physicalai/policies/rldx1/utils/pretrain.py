# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Vendored from RLWRLD/RLDX-1 (Apache-2.0)

"""Checkpoint and policy utility helpers for the RLDX-1 policy.

The RLDX-1 weights ship as sharded ``safetensors`` files alongside a
``config.json``. These helpers resolve a HuggingFace repo (or local directory)
to a local snapshot and load the merged state dict using the ``safetensors``
backend only - never ``torch.load`` / pickle (lib.security rule 8).

This module also hosts lightweight policy utilities shared by construction,
schema resolution, and export-graph preparation paths.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open

from physicalai.data.observation import Feature, FeatureType
from physicalai.policies.rldx1.components.embodiments import EMBODIMENT_TAG_TO_PROJECTOR_INDEX
from physicalai.policies.rldx1.constants import DEFAULT_INPUT_FEATURE_SHAPES_BY_MODEL_ID

logger = logging.getLogger(__name__)

# Only these files are pulled from a remote checkpoint repo (lib.security rule 8:
# safetensors allowlist; no pickled ``*.bin`` / ``*.pt`` weights).
ALLOW_PATTERNS = ["*.safetensors", "*.safetensors.index.json", "config.json"]

# Per-embodiment projector weight whose leading dim is the slot count.
_SLOT_PROBE_KEY = "action_model.action_decoder.layer1.W"


def resolve_checkpoint_dir(
    base_model_path: str,
    *,
    revision: str | None = None,
) -> Path:
    """Resolve a repo id or local path to a local directory of weight files.

    Args:
        base_model_path: HuggingFace repo id or a local directory path.
        revision: Pinned git commit SHA for remote repos (lib.security rule 9).
            A concrete SHA, never a mutable branch/tag.

    Returns:
        Path to a local directory containing the ``safetensors`` shards and
        ``config.json``.
    """
    local = Path(base_model_path)
    if local.is_dir():
        return local

    if revision is None:
        logger.warning(
            "Loading %s without a pinned revision; pass a commit SHA to "
            "guarantee reproducible, tamper-evident weights (lib.security rule 9).",
            base_model_path,
        )

    snapshot = snapshot_download(
        base_model_path,
        revision=revision,
        allow_patterns=ALLOW_PATTERNS,
    )
    return Path(snapshot)


def retrieve_safetensors_shards(base_model_path: str, revision: str | None) -> list[Path]:
    """Resolve the checkpoint directory and list its ``safetensors`` shards.

    Args:
        base_model_path: HuggingFace repo id or local directory path.
        revision: Pinned git commit SHA for remote repos (lib.security rule 9).

    Returns:
        Sorted list of shard file paths.

    Raises:
        FileNotFoundError: If no ``safetensors`` shards are found.
    """
    ckpt_dir = resolve_checkpoint_dir(base_model_path, revision=revision)
    shards = sorted(ckpt_dir.glob("*.safetensors"))
    if not shards:
        msg = f"No *.safetensors weight shards found under {ckpt_dir}"
        raise FileNotFoundError(msg)
    return shards


def extract_camera_names(
    processor_config_path: Path | None,
    embodiment_tag: str = "general_embodiment",
) -> list[str]:
    """Read camera view names for one embodiment from ``processor_config.json``.

    Robust to a missing/unreadable file or an ``embodiment_tag``/``video`` section
    absent from it: any of those return an empty list rather than raising. Note
    RLWRLD checkpoints never record pixel resolution here (or anywhere else in
    the repo) -- callers must still supply that separately.

    Args:
        processor_config_path: Path to the ``processor_config.json`` file, or ``None``.
        embodiment_tag: Key selecting the embodiment's modality config block.

    Returns:
        Ordered camera view names (``video.modality_keys`` for ``embodiment_tag``
        under ``processor_kwargs.modality_configs``), or an empty list when
        unavailable.
    """
    if processor_config_path is None or not processor_config_path.exists():
        logger.warning("No processor_config.json found; camera names must be supplied explicitly.")
        return []

    with processor_config_path.open(encoding="utf-8") as f:
        processor_config = json.load(f)

    video_config = (
        processor_config.get("processor_kwargs", {}).get("modality_configs", {}).get(embodiment_tag, {}).get("video")
    )
    if not video_config:
        logger.warning(
            "Embodiment tag %r has no video modality config in %s; camera names must be supplied explicitly.",
            embodiment_tag,
            processor_config_path,
        )
        return []

    return list(video_config.get("modality_keys", []))


def read_num_embodiments(shard_files: list[Path]) -> int | None:
    """Read the projector slot count from the checkpoint weights (header only).

    Upstream warns that ``config.json`` can disagree with the weights, so the
    weights are the source of truth.

    Returns:
        The leading dim of the per-embodiment action decoder, or ``None`` if the
        tensor is not present in ``shard_files``.
    """
    for shard in shard_files:
        with safe_open(str(shard), framework="pt") as f:
            if _SLOT_PROBE_KEY in f.keys():  # noqa: SIM118
                return int(f.get_slice(_SLOT_PROBE_KEY).get_shape()[0])
    return None


def resolve_embodiment_id(
    embodiment_id_path: Path | None,
    embodiment_tag: str,
    max_num_embodiments: int,
) -> int:
    """Resolve an embodiment tag to its projector slot.

    Reads the checkpoint's ``embodiment_id.json`` when present (RLDX-1.1 moved
    ``new_embodiment`` from slot 35 to 7), else falls back to the RLDX-1.0 table.

    Args:
        embodiment_id_path: Path to ``embodiment_id.json``, or ``None``.
        embodiment_tag: Embodiment tag to resolve.
        max_num_embodiments: Slot count of the checkpoint projectors.

    Returns:
        Projector slot index.

    Raises:
        TypeError: If ``embodiment_id.json`` is not a ``{str: int}`` object.
        KeyError: If the tag is unknown.
        ValueError: If the slot is out of range for ``max_num_embodiments``.
    """
    table: dict[str, int] = EMBODIMENT_TAG_TO_PROJECTOR_INDEX
    if embodiment_id_path is not None:
        with embodiment_id_path.open(encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict) or not all(
            isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) for k, v in raw.items()
        ):
            msg = "embodiment_id.json must map embodiment tags to integer slots."
            raise TypeError(msg)
        table = raw
    if embodiment_tag not in table:
        msg = f"Unknown embodiment tag {embodiment_tag!r}; known tags: {sorted(table)}"
        raise KeyError(msg)
    slot = table[embodiment_tag]
    if not 0 <= slot < max_num_embodiments:
        msg = f"Embodiment slot {slot} for {embodiment_tag!r} is out of range for {max_num_embodiments} slots."
        raise ValueError(msg)
    return slot


def get_default_input_features_for_model_id(model_id: str | None) -> dict[str, Feature] | None:
    """Return built-in visual feature defaults for known pretrained model IDs."""
    if model_id is None:
        return None
    specs = DEFAULT_INPUT_FEATURE_SHAPES_BY_MODEL_ID.get(model_id)
    if specs is None:
        return None
    return {name: Feature(ftype=FeatureType.VISUAL, shape=shape, name=name) for name, shape in specs.items()}
