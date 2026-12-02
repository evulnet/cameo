# Sets up MatAnyone 2 for `cameo --matte matanyone2`: its own Python (via uv), PyTorch,
# MatAnyone 2's inference dependencies, its source code and its weights, all in one folder
# (by default %LOCALAPPDATA%\cameo\matanyone2-env, where cameo looks). Nothing needs to be
# installed first. To remove it, delete the folder.
#
# `cameo setup-matanyone2` (or Set up in the launcher) runs this. About 6 GB, mostly PyTorch.
# MatAnyone 2 is under the NTU S-Lab License 1.0: non-commercial use only.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup-matanyone2.ps1 [-Dest dir] [-Torch cu128] [-TensorRT]
#
# -Torch picks the PyTorch build: cu128 (needed for RTX 50-series), cu126, or cpu. The
# default is cu128 with an NVIDIA driver, else cpu. With CUDA, Triton is installed too, so
# MatAnyone 2 runs compiled (about 40% faster). -TensorRT (or CAMEO_SETUP_TENSORRT=1)
# installs TensorRT as well (about 3 GB more), which is a little faster again and starts
# matting sooner; cameo uses it when it's there.

param(
    [string]$Dest = "",
    [string]$Torch = "",
    [switch]$TensorRT
)
if ($env:CAMEO_SETUP_TENSORRT -eq "1") { $TensorRT = $true }
$ErrorActionPreference = "Stop"
# Invoke-WebRequest is many times slower with its progress bar.
$ProgressPreference = "SilentlyContinue"
# The version tested with cameo.
$Commit = "0079197acd6d16a741f71558809c06c586c579e0"

function Run($exe) {
    & $exe @args
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $args" }
}
# "==> [2/7] Installing ...": the launcher shows how far along it is.
$script:step = 0
function Step($text) { $script:step++; Write-Host "==> [$($script:step)/$script:steps] $text" }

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
$py = "$Dest\venv\Scripts\python.exe"
$src = "$Dest\MatAnyone2"
$stamp = "$src\.cameo-commit"
if (-not $Torch) { $Torch = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { "cu128" } else { "cpu" } }
$fetchSource = -not ((Test-Path $stamp) -and ((Get-Content $stamp) -eq $Commit))
# PyTorch, the dependencies and the weights, and what's still to do of the rest.
$script:steps = 3 + [int](-not (Test-Path $uv)) + [int](-not (Test-Path $py)) + [int]($Torch -ne "cpu") +
    [int]($TensorRT -and $Torch -ne "cpu") + [int]$fetchSource
if (-not (Test-Path $uv)) {
    Step "Downloading uv, to install Python with"
    $zip = "$Dest\uv.zip"
    Invoke-WebRequest "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
    Expand-Archive $zip "$Dest\uv" -Force
    Remove-Item $zip
}
if (-not (Test-Path $py)) {
    Step "Installing Python 3.12"
    # Its output is shown only if Python didn't install, as the junction error below is expected.
    $ErrorActionPreference = "Continue"
    $out = & $uv python install --quiet 3.12 2>&1
    $ErrorActionPreference = "Stop"
    # uv links cpython-3.12-* to the full version with a junction, and the venv would go
    # through it. Windows refuses to traverse a junction a standard user made when the
    # process is under RedirectionGuard (seen over SSH: "untrusted mount point (os error
    # 448)", astral-sh/uv#19616). We don't need uv's patch upgrades, so remove the junction
    # and point the venv at the real folder.
    $dirs = Get-ChildItem "$Dest\python" -Directory -Filter "cpython-3.12*"
    $dirs | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint } | ForEach-Object { $_.Delete() }
    $real = $dirs | Where-Object { -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) } |
        Sort-Object { [version]($_.Name -replace '^cpython-([\d.]+)-.*$', '$1') } | Select-Object -Last 1
    if (-not $real) { $out | Write-Host; throw "uv didn't install Python 3.12 in $Dest\python" }
    Run $uv venv --quiet --python "$($real.FullName)\python.exe" "$Dest\venv"
}

if ($Torch -eq "cpu") { Write-Warning "No NVIDIA GPU found: MatAnyone 2 will run on the CPU, which is very slow." }
Step "Installing PyTorch ($Torch, about 3 GB; this takes a while)"
Run $uv pip install --quiet --python $py torch torchvision --index-url "https://download.pytorch.org/whl/$Torch"
# Not `pip install` of MatAnyone 2 itself: its wheel build fails with current build tools,
# and it would pull in its GUI's dependencies too. Inference needs only these.
if ($Torch -ne "cpu") {
    # For torch.compile. triton-windows 3.N goes with PyTorch 2.(N+4) (its README's table).
    $tv = & $py -c "import torch; v = torch.__version__.split('.'); print(f'3.{int(v[1]) - 4}.*')"
    Step "Installing Triton ($tv)"
    & $uv pip install --quiet --python $py "triton-windows==$tv"
    if ($LASTEXITCODE -ne 0) { Write-Warning "Couldn't install Triton; MatAnyone 2 will run uncompiled, which is slower." }
}
if ($TensorRT -and $Torch -eq "cpu") { Write-Warning "TensorRT needs an NVIDIA GPU; not installing it." }
elseif ($TensorRT) {
    Step "Installing TensorRT (about 3 GB)"
    # The torch_tensorrt built for this PyTorch, and what it needs but PyTorch itself (which
    # it would otherwise take from PyPI, without CUDA) and the "tensorrt" package (which only
    # downloads the tensorrt-cuNN ones, installed directly instead).
    $tt = & $py -c "import torch; v = torch.__version__.split('+')[0].split('.'); print(f'{v[0]}.{v[1]}.*')"
    Run $uv pip install --quiet --python $py --no-deps "torch_tensorrt==$tt" --index-url "https://download.pytorch.org/whl/$Torch"
    $deps = & $py -c "import importlib.metadata as m, re; print(chr(10).join(r.replace(chr(34), chr(39)) for r in m.requires('torch_tensorrt') if 'extra ==' not in r and re.split(r'[<>=!~; \[]', r)[0] not in ('torch', 'tensorrt')))"
    Run $uv pip install --quiet --python $py @deps
}
Step "Installing MatAnyone 2's dependencies"
Run $uv pip install --quiet --python $py opencv-python tqdm typer Pillow requests "huggingface_hub==0.36.2" `
    hydra-core omegaconf "imageio[ffmpeg]" einops safetensors

if ($fetchSource) {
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
# As real files, not symlinks into the cache's blobs: like uv's junction above, a symlink a
# standard user made can't be followed under RedirectionGuard ("Invalid argument").
Run $py -c "import huggingface_hub.file_download as f; f.are_symlinks_supported = lambda *a, **k: False; from huggingface_hub import snapshot_download; snapshot_download('PeiqingYang/MatAnyone2')"
Run $py -c "import importlib.util as u, torch, matanyone2; print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Triton:', bool(u.find_spec('triton')), '| TensorRT:', bool(u.find_spec('torch_tensorrt')))"

# The venv's files are copies or hard links of what's in the cache, so it can go.
Remove-Item -Recurse -Force "$Dest\cache" -ErrorAction SilentlyContinue
Set-Content "$Dest\ready" $Commit
Write-Host "MatAnyone 2 is set up in $Dest"
