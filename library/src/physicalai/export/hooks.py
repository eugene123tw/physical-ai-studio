# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Post-export hooks for model compression and optimization."""

import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch.export import ExportedProgram

logger = logging.getLogger(__name__)


def compress_weights_openvino_int8_sym(model_path: str) -> None:
    """Compress an exported OpenVINO model to INT8 symmetric weights.

    Reads the model from ``model_path``, applies ``nncf.compress_weights``
    with ``INT8_SYM`` mode, and replaces the original model files.

    The compressed model is first saved to a temporary directory, then the
    original ``.xml`` and ``.bin`` files are replaced atomically to avoid
    issues with OpenVINO overwriting files it currently has open.

    Args:
        model_path: Path to the exported OpenVINO IR model (``.xml`` file).
    """
    _compress_weights_openvino(model_path, "INT8_SYM")


def compress_weights_openvino_int8_asym(model_path: str) -> None:
    """Compress an exported OpenVINO model to INT8 asymmetric weights.

    Same as :func:`compress_weights_openvino_int8_sym` with ``INT8_ASYM`` mode:
    per-channel weights with a zero point. Slightly slower than symmetric, but
    closer to the original model (e.g. RLDX-1.1 open-loop action error).

    Args:
        model_path: Path to the exported OpenVINO IR model (``.xml`` file).
    """
    _compress_weights_openvino(model_path, "INT8_ASYM")


def _compress_weights_openvino(model_path: str, mode: str) -> None:
    """Compress an OpenVINO IR in place with ``nncf.compress_weights``.

    Args:
        model_path: Path to the exported OpenVINO IR model (``.xml`` file).
        mode: ``nncf.CompressWeightsMode`` member name.

    Raises:
        ImportError: If ``nncf`` is not installed.
    """
    try:
        import nncf  # noqa: PLC0415  # pyrefly: ignore[missing-import]
    except ImportError as e:
        msg = "nncf is required for weight compression hooks. Install with: pip install physicalai-train[nncf]"
        raise ImportError(msg) from e

    import openvino  # noqa: PLC0415

    logger.info("Compressing weights to %s: %s", mode, model_path)

    xml_path = Path(model_path)
    bin_path = xml_path.with_suffix(".bin")

    core = openvino.Core()
    ov_model = core.read_model(str(xml_path))

    compressed_model = nncf.compress_weights(ov_model, mode=getattr(nncf.CompressWeightsMode, mode))

    # Stage the compressed model in a temp dir on the *same filesystem* as the export
    # (the parent directory) so the final swap can be an atomic ``Path.replace``. Using the
    # system temp dir risks a cross-filesystem move, which is non-atomic and can leave the
    # export without a model if it fails midway.
    with tempfile.TemporaryDirectory(dir=xml_path.parent) as tmp_dir:
        tmp_xml = Path(tmp_dir) / xml_path.name
        openvino.save_model(compressed_model, str(tmp_xml))
        tmp_bin = tmp_xml.with_suffix(".bin")

        # Release model references before touching original files —
        # OpenVINO memory-maps the .bin file, causing segfault if deleted while mapped.
        del compressed_model, ov_model, core

        # Atomically replace the originals. ``Path.replace`` overwrites the destination in a
        # single step on the same filesystem, so the originals are never removed unless the
        # compressed files are already in place.
        tmp_xml.replace(xml_path)
        tmp_bin.replace(bin_path)

    logger.info("%s weight compression complete: %s", mode, model_path)


def compress_weights_executorch_openvino_int8_sym(
    exported_program: "ExportedProgram",
    example_args: tuple[Any, ...],
    **export_kwargs: Any,  # noqa: ANN401
) -> "ExportedProgram":
    """Compress weights before lowering an ExecuTorch program to OpenVINO.

    Args:
        exported_program: ATen-dialect program to compress.
        example_args: Positional inputs used to re-export the compressed module.
        **export_kwargs: Keyword arguments for ``torch.export.export`` (e.g. ``dynamic_shapes``,
            ``strict``). Pass the same values used for the original export so they are preserved.

    Returns:
        Exported program with INT8 symmetric compressed weights.

    Raises:
        ImportError: If ``nncf`` is not installed.
    """
    try:
        import nncf  # noqa: PLC0415  # pyrefly: ignore[missing-import]
    except ImportError as e:
        msg = "nncf is required for weight compression. Install with: pip install physicalai-train[nncf]"
        raise ImportError(msg) from e

    import torch  # noqa: PLC0415

    compressed_module = nncf.compress_weights(exported_program.module(), mode=nncf.CompressWeightsMode.INT8_SYM)
    return torch.export.export(compressed_module, example_args, **export_kwargs)
