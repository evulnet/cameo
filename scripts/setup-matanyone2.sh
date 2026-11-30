#!/usr/bin/env bash
# Sets up MatAnyone 2 for `cameo --matte matanyone2`: a Python virtual environment with
# PyTorch and MatAnyone 2's inference dependencies, plus its source code, in
# ./matanyone2-env. cameo finds that folder in the current directory or next to cameo.
#
# Several GB (mostly PyTorch). The model weights (~500 MB) download on first use.
# MatAnyone 2 is under the NTU S-Lab License 1.0: non-commercial use only.
#
#   scripts/setup-matanyone2.sh [dest]
#
# Environment: PYTHON (default python3); TORCH_INDEX, a PyTorch wheel index such as
# https://download.pytorch.org/whl/cu128 for NVIDIA on Linux (default: PyPI's build,
# which uses Metal on Apple Silicon and CUDA on Linux).
set -euo pipefail
dest="${1:-matanyone2-env}"
python="${PYTHON:-python3}"
# The version tested with cameo.
commit=0079197acd6d16a741f71558809c06c586c579e0

mkdir -p "$dest"
dest="$(cd "$dest" && pwd)"
[ -d "$dest/venv" ] || "$python" -m venv "$dest/venv"
py="$dest/venv/bin/python"
"$py" -m pip install --quiet --upgrade pip
if [ -n "${TORCH_INDEX:-}" ]; then
    "$py" -m pip install --quiet torch torchvision --index-url "$TORCH_INDEX"
else
    "$py" -m pip install --quiet torch torchvision
fi
# Not `pip install` of MatAnyone 2 itself: its wheel build fails with current build tools,
# and it would pull in its GUI's dependencies too. Inference needs only these.
"$py" -m pip install --quiet opencv-python tqdm typer Pillow requests "huggingface_hub==0.36.2" \
    hydra-core omegaconf "imageio[ffmpeg]" einops safetensors

src="$dest/MatAnyone2"
[ -d "$src" ] || git clone --quiet https://github.com/pq-yang/MatAnyone2.git "$src"
git -C "$src" fetch --quiet origin "$commit"
git -C "$src" checkout --quiet "$commit"

PYTHONPATH="$src" "$py" -c "import torch, matanyone2; print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available())"
echo "MatAnyone 2 is set up in $dest"
