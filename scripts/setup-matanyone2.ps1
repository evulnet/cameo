# Sets up MatAnyone 2 for `cameo --matte matanyone2`: a Python virtual environment with
# PyTorch (CUDA) and MatAnyone 2's inference dependencies, plus its source code, in
# .\matanyone2-env. cameo finds that folder in the current directory or next to cameo.exe.
#
# About 6 GB (mostly PyTorch). The model weights (~500 MB) download on first use.
# MatAnyone 2 is under the NTU S-Lab License 1.0: non-commercial use only.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup-matanyone2.ps1 [-Dest dir] [-Python python] [-Torch cu128]
#
# -Torch picks the PyTorch build: cu128 (default; needed for RTX 50-series), cu126, or cpu.

param(
    [string]$Dest = "matanyone2-env",
    [string]$Python = "python",
    [string]$Torch = "cu128"
)
$ErrorActionPreference = "Stop"
# The version tested with cameo.
$Commit = "0079197acd6d16a741f71558809c06c586c579e0"

function Run($exe) {
    & $exe @args
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $args" }
}

New-Item -ItemType Directory -Force $Dest | Out-Null
$Dest = (Resolve-Path $Dest).Path
if (-not (Test-Path "$Dest\venv")) { Run $Python -m venv "$Dest\venv" }
$py = "$Dest\venv\Scripts\python.exe"
Run $py -m pip install --quiet --upgrade pip
Run $py -m pip install --quiet torch torchvision --index-url "https://download.pytorch.org/whl/$Torch"
# Not `pip install` of MatAnyone 2 itself: its wheel build fails with current build tools,
# and it would pull in its GUI's dependencies too. Inference needs only these.
Run $py -m pip install --quiet opencv-python tqdm typer Pillow requests "huggingface_hub==0.36.2" `
    hydra-core omegaconf "imageio[ffmpeg]" einops safetensors

$src = "$Dest\MatAnyone2"
if (-not (Test-Path $src)) { Run git clone --quiet https://github.com/pq-yang/MatAnyone2.git $src }
Run git -C $src fetch --quiet origin $Commit
Run git -C $src checkout --quiet $Commit

$env:PYTHONPATH = $src
Run $py -c "import torch, matanyone2; print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
Write-Host "MatAnyone 2 is set up in $Dest"
