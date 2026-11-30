# Sets up MatAnyone 2 for `cameo --matte matanyone2`: its own Python (via uv), PyTorch,
# MatAnyone 2's inference dependencies, its source code and its weights, all in one folder
# (by default %LOCALAPPDATA%\cameo\matanyone2-env, where cameo looks). Nothing needs to be
# installed first. To remove it, delete the folder.
#
# `cameo setup-matanyone2` (or Set up in the launcher) runs this. About 6 GB, mostly PyTorch.
# MatAnyone 2 is under the NTU S-Lab License 1.0: non-commercial use only.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup-matanyone2.ps1 [-Dest dir] [-Torch cu128]
#
# -Torch picks the PyTorch build: cu128 (needed for RTX 50-series), cu126, or cpu. The
# default is cu128 with an NVIDIA driver, else cpu.

param(
    [string]$Dest = "",
    [string]$Torch = ""
)
$ErrorActionPreference = "Stop"
# Invoke-WebRequest is many times slower with its progress bar.
$ProgressPreference = "SilentlyContinue"
# The version tested with cameo.
$Commit = "0079197acd6d16a741f71558809c06c586c579e0"

function Run($exe) {
    & $exe @args
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $args" }
}
function Step($text) { Write-Host "==> $text" }

if (-not $Dest) { $Dest = Join-Path $env:LOCALAPPDATA "cameo\matanyone2-env" }
New-Item -ItemType Directory -Force $Dest | Out-Null
$Dest = (Resolve-Path $Dest).Path
Remove-Item "$Dest\ready" -ErrorAction SilentlyContinue
# Everything in $Dest: uv's Python, its download cache (removed at the end) and the weights.
$env:UV_PYTHON_INSTALL_DIR = "$Dest\python"
$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:UV_CACHE_DIR = "$Dest\cache"
$env:HF_HOME = "$Dest\huggingface"

$uv = "$Dest\uv\uv.exe"
if (-not (Test-Path $uv)) {
    Step "Downloading uv, to install Python with"
    $zip = "$Dest\uv.zip"
    Invoke-WebRequest "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
    Expand-Archive $zip "$Dest\uv" -Force
    Remove-Item $zip
}
$py = "$Dest\venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Step "Installing Python 3.12"
    Run $uv venv --quiet --python 3.12 "$Dest\venv"
}

if (-not $Torch) { $Torch = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { "cu128" } else { "cpu" } }
if ($Torch -eq "cpu") { Write-Warning "No NVIDIA GPU found: MatAnyone 2 will run on the CPU, which is very slow." }
Step "Installing PyTorch ($Torch, about 3 GB; this takes a while)"
Run $uv pip install --quiet --python $py torch torchvision --index-url "https://download.pytorch.org/whl/$Torch"
# Not `pip install` of MatAnyone 2 itself: its wheel build fails with current build tools,
# and it would pull in its GUI's dependencies too. Inference needs only these.
Step "Installing MatAnyone 2's dependencies"
Run $uv pip install --quiet --python $py opencv-python tqdm typer Pillow requests "huggingface_hub==0.36.2" `
    hydra-core omegaconf "imageio[ffmpeg]" einops safetensors

$src = "$Dest\MatAnyone2"
$stamp = "$src\.cameo-commit"
if (-not ((Test-Path $stamp) -and ((Get-Content $stamp) -eq $Commit))) {
    Step "Downloading MatAnyone 2"
    $zip = "$Dest\MatAnyone2.zip"
    Invoke-WebRequest "https://github.com/pq-yang/MatAnyone2/archive/$Commit.zip" -OutFile $zip
    if (Test-Path $src) { Remove-Item -Recurse -Force $src }
    Expand-Archive $zip $Dest -Force
    Rename-Item "$Dest\MatAnyone2-$Commit" $src
    Remove-Item $zip
    Set-Content $stamp $Commit
}

Step "Downloading MatAnyone 2's weights (about 500 MB)"
$env:PYTHONPATH = $src
Run $py -c "from huggingface_hub import snapshot_download; snapshot_download('PeiqingYang/MatAnyone2')"
Run $py -c "import torch, matanyone2; print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())"

# The venv's files are copies or hard links of what's in the cache, so it can go.
Remove-Item -Recurse -Force "$Dest\cache" -ErrorAction SilentlyContinue
Set-Content "$Dest\ready" $Commit
Write-Host "MatAnyone 2 is set up in $Dest"
