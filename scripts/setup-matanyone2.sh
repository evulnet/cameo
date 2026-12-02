#!/usr/bin/env bash
# Sets up MatAnyone 2 for `cameo --matte matanyone2`: its own Python (via uv), PyTorch,
# MatAnyone 2's inference dependencies, its source code and its weights, all in one folder
# (by default ~/Library/Application Support/cameo/matanyone2-env on macOS and
# ~/.local/share/cameo/matanyone2-env on Linux, where cameo looks). Nothing needs to be
# installed first but curl. To remove it, delete the folder.
#
# `cameo setup-matanyone2` (or Set up in the launcher) runs this. Several GB, mostly PyTorch.
# MatAnyone 2 is under the NTU S-Lab License 1.0: non-commercial use only.
#
#   scripts/setup-matanyone2.sh [--tensorrt] [dest]
#
# Environment: TORCH_INDEX, a PyTorch wheel index such as https://download.pytorch.org/whl/cu128
# (default: PyPI's build, which uses Metal on Apple Silicon and CUDA on Linux, with Triton,
# so MatAnyone 2 runs compiled there). --tensorrt (or CAMEO_SETUP_TENSORRT=1) installs
# TensorRT too on Linux (about 3 GB more), which is a little faster again and starts
# matting sooner; cameo uses it when it's there.
set -euo pipefail
tensorrt="${CAMEO_SETUP_TENSORRT:-0}"
if [ "${1:-}" = --tensorrt ]; then tensorrt=1; shift; fi
if [ "$(uname)" = Darwin ]; then
    data="$HOME/Library/Application Support/cameo"
else
    data="${XDG_DATA_HOME:-$HOME/.local/share}/cameo"
fi
dest="${1:-$data/matanyone2-env}"
# The version tested with cameo.
commit=0079197acd6d16a741f71558809c06c586c579e0
# "==> [2/7] Installing ...": the launcher shows how far along it is.
n=0
step() { n=$((n + 1)); echo "==> [$n/$steps] $*"; }

mkdir -p "$dest"
dest="$(cd "$dest" && pwd)"
rm -f "$dest/ready"
# Everything in $dest: uv's Python, its download cache (removed at the end) and the weights.
export UV_PYTHON_INSTALL_DIR="$dest/python" UV_PYTHON_PREFERENCE=only-managed UV_CACHE_DIR="$dest/cache"
export HF_HOME="$dest/huggingface"

uv="$dest/uv/uv"
py="$dest/venv/bin/python"
src="$dest/MatAnyone2"
fetch_source=0
[ "$(cat "$src/.cameo-commit" 2>/dev/null)" != "$commit" ] && fetch_source=1
# PyTorch, the dependencies and the weights, and what's still to do of the rest.
steps=$((3 + fetch_source))
[ -x "$uv" ] || steps=$((steps + 1))
[ -x "$py" ] || steps=$((steps + 1))
[ "$tensorrt" = 1 ] && [ "$(uname)" != Darwin ] && steps=$((steps + 1))
if [ ! -x "$uv" ]; then
    step "Downloading uv, to install Python with"
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64) target=aarch64-apple-darwin ;;
        Darwin-x86_64) target=x86_64-apple-darwin ;;
        Linux-x86_64) target=x86_64-unknown-linux-gnu ;;
        Linux-aarch64) target=aarch64-unknown-linux-gnu ;;
        *) echo "no uv build for $(uname -sm)" >&2; exit 1 ;;
    esac
    mkdir -p "$dest/uv"
    curl -fsSL "https://github.com/astral-sh/uv/releases/latest/download/uv-$target.tar.gz" |
        tar xz -C "$dest/uv" --strip-components 1
fi
if [ ! -x "$py" ]; then
    step "Installing Python 3.12"
    "$uv" venv --quiet --python 3.12 "$dest/venv"
fi

step "Installing PyTorch (several GB; this takes a while)"
if [ -n "${TORCH_INDEX:-}" ]; then
    "$uv" pip install --quiet --python "$py" torch torchvision --index-url "$TORCH_INDEX"
else
    "$uv" pip install --quiet --python "$py" torch torchvision
fi
if [ "$tensorrt" = 1 ] && [ "$(uname)" = Darwin ]; then
    echo "TensorRT needs an NVIDIA GPU; not installing it." >&2
elif [ "$tensorrt" = 1 ]; then
    step "Installing TensorRT (about 3 GB)"
    # The torch_tensorrt built for this PyTorch, and what it needs but PyTorch itself (so
    # it stays the build installed above) and the "tensorrt" package (which only downloads
    # the tensorrt-cuNN ones, installed directly instead).
    tt="$("$py" -c "import torch; v = torch.__version__.split('+')[0].split('.'); print(f'{v[0]}.{v[1]}.*')")"
    "$uv" pip install --quiet --python "$py" --no-deps "torch_tensorrt==$tt" ${TORCH_INDEX:+--index-url "$TORCH_INDEX"}
    "$py" -c "import importlib.metadata as m, re; print(chr(10).join(r.replace(chr(34), chr(39)) for r in m.requires('torch_tensorrt') if 'extra ==' not in r and re.split(r'[<>=!~; \[]', r)[0] not in ('torch', 'tensorrt')))" |
        xargs -d '\n' "$uv" pip install --quiet --python "$py"
fi
# Not `pip install` of MatAnyone 2 itself: its wheel build fails with current build tools,
# and it would pull in its GUI's dependencies too. Inference needs only these.
step "Installing MatAnyone 2's dependencies"
"$uv" pip install --quiet --python "$py" opencv-python tqdm typer Pillow requests "huggingface_hub==0.36.2" \
    hydra-core omegaconf "imageio[ffmpeg]" einops safetensors

if [ "$fetch_source" = 1 ]; then
    step "Downloading MatAnyone 2"
    rm -rf "$src" && mkdir -p "$src"
    curl -fsSL "https://github.com/pq-yang/MatAnyone2/archive/$commit.tar.gz" | tar xz -C "$src" --strip-components 1
    echo "$commit" > "$src/.cameo-commit"
fi

step "Downloading MatAnyone 2's weights (about 500 MB)"
export PYTHONPATH="$src"
"$py" -c "from huggingface_hub import snapshot_download; snapshot_download('PeiqingYang/MatAnyone2')"
"$py" -c "import importlib.util as u, torch, matanyone2; print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available(), '| Triton:', bool(u.find_spec('triton')), '| TensorRT:', bool(u.find_spec('torch_tensorrt')))"

rm -rf "$dest/cache"
echo "$commit" > "$dest/ready"
echo "MatAnyone 2 is set up in $dest"
