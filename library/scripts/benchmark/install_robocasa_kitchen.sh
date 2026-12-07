#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Install the GR00T RoboCasa Kitchen fork (squarefk/robocasa, robocasa 0.2.0)
# into the active PAS library venv, for `RoboCasaGym(backend="kitchen")`.
#
# This is the simulator behind the RLDX-1 / GR00T "RoboCasa Kitchen" 24-task
# numbers (`RLWRLD/RLDX-1.1-FT-ROBOCASA`). It is a different codebase from
# robocasa v1.0 (`install_robocasa.sh`): different fixtures, layouts, styles
# and object split, so the two must live in separate venvs.
#
# Pins follow RLDX-1's run_scripts/eval/robocasa_kitchen/setup_robocasa.sh:
#   - robosuite 1.5.1: 1.5.2 silently drops RoboCasa's object solref override.
#   - mujoco 3.2.6: asserted by the fork.
# The fork also asserts numpy 1.23/1.26, but PAS deps (pyarrow) need numpy 2,
# so that assert is relaxed in the local clone below.
#
# Usage:
#   uv venv .venv-robocasa-kitchen --python 3.12
#   source .venv-robocasa-kitchen/bin/activate
#   uv sync --active --extra cu132       # or --extra cpu / --extra xpu
#   bash library/scripts/benchmark/install_robocasa_kitchen.sh
#
# Kitchen assets (~5 GB) are downloaded into the clone unless
# ROBOCASA_KITCHEN_ASSETS_FROM points at an existing fork checkout whose
# assets are already present (they are hard-linked, not copied), e.g.:
#   ROBOCASA_KITCHEN_ASSETS_FROM=~/git/RLDX-1/external_dependencies/robocasa \
#   bash library/scripts/benchmark/install_robocasa_kitchen.sh

set -euo pipefail

ROBOCASA_KITCHEN_SHA="${ROBOCASA_KITCHEN_SHA:-d89d481ce9c76da7f179466981676e268aa842e5}"
CLONE_ROOT="${CLONE_ROOT:-$HOME/.cache/physicalai/robocasa-kitchen-src}"
ASSETS_FROM="${ROBOCASA_KITCHEN_ASSETS_FROM:-}"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    echo "error: no active virtual environment; activate one first." >&2
    exit 1
fi

if python -c "import libero" 2>/dev/null; then
    echo "error: libero is installed in the active environment; use a separate venv." >&2
    exit 1
fi

mkdir -p "$CLONE_ROOT"
REPO="$CLONE_ROOT/robocasa"

if [[ ! -d "$REPO" ]]; then
    git clone https://github.com/squarefk/robocasa.git "$REPO"
fi
git -C "$REPO" fetch --quiet origin "$ROBOCASA_KITCHEN_SHA"
git -C "$REPO" checkout --quiet "$ROBOCASA_KITCHEN_SHA"

python - "$REPO/robocasa/__init__.py" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
src = path.read_text()
old = "assert numpy.__version__ in ["
new = "assert numpy.__version__ >= '2' or numpy.__version__ in ["
if new not in src:
    if old not in src:
        sys.exit(f"error: numpy version assert not found in {path}")
    path.write_text(src.replace(old, new, 1))
    print(f"Relaxed numpy version assert in {path}")
PY

uv pip install --no-cache -e "$REPO" --no-deps --config-settings editable_mode=compat

uv pip install --no-cache \
    "robosuite==1.5.1" "mujoco==3.2.6" \
    "numpy==2.2.5" "numba==0.61.2" "scipy==1.15.3" \
    pygame Pillow opencv-python pyyaml pynput tqdm termcolor \
    imageio h5py lxml hidapi "gymnasium>=0.29.1"

ASSETS="$REPO/robocasa/models/assets"
kitchen_assets_present() {
    [[ -d "$ASSETS/textures" && -d "$ASSETS/objects/objaverse" && -d "$ASSETS/generative_textures" ]] \
        && [[ -n "$(find "$ASSETS/fixtures" -name '*.obj' -print -quit)" ]]
}

if kitchen_assets_present; then
    echo "Kitchen assets present; skipping download."
elif [[ -n "$ASSETS_FROM" ]]; then
    cp -a --link -n "$ASSETS_FROM/robocasa/models/assets/." "$ASSETS/"
    kitchen_assets_present || { echo "error: incomplete assets in $ASSETS_FROM" >&2; exit 1; }
    echo "Hard-linked kitchen assets from $ASSETS_FROM."
else
    printf 'y\n' | python -m robocasa.scripts.download_kitchen_assets
    kitchen_assets_present || { echo "error: kitchen asset download incomplete" >&2; exit 1; }
fi

MUJOCO_GL="${MUJOCO_GL:-egl}" python - <<'PY'
import robocasa
import robosuite
import robocasa.utils.gym_utils.gymnasium_groot  # noqa: F401

print("robocasa", robocasa.__version__, "| robosuite", robosuite.__version__)
PY

echo
echo "RoboCasa Kitchen fork installed. Run with RoboCasaBenchmark(backend=\"kitchen\"),"
echo "e.g. library/configs/benchmark/robocasa_kitchen.yaml."
echo "For headless servers also set:    export MUJOCO_GL=egl"
