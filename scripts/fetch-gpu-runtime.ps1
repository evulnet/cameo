# Downloads the NVIDIA runtime DLLs that ONNX Runtime's CUDA and TensorRT providers need
# (CUDA 13, cuDNN 9, TensorRT 10) into .\gpu-runtime, without installing anything system-wide.
# cameo looks for that folder next to cameo.exe, in the current directory or in its data
# folder (%LOCALAPPDATA%\cameo, where the launcher's "Get NVIDIA libraries" puts it).
#
# The DLLs come from NVIDIA's official Python wheels (zip files), from PyPI and pypi.nvidia.com.
# About 2.8 GB to download. NVIDIA's licenses apply to these files; don't redistribute them.
#
#   powershell -ExecutionPolicy Bypass -File scripts\fetch-gpu-runtime.ps1 [-Dest dir] [-NoTensorRT]

param(
    [string]$Dest = "gpu-runtime",
    [switch]$NoTensorRT
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # the progress bar makes Invoke-WebRequest very slow
Add-Type -AssemblyName System.IO.Compression.FileSystem

# Versions matching the ONNX Runtime 1.31 build that the ort crate downloads.
$packages = @(
    @{ Name = "nvidia-cublas"; Version = "13.10.0.20" },
    @{ Name = "nvidia-cufft"; Version = "12.5.0.14" },
    @{ Name = "nvidia-curand"; Version = "10.4.5.25" },
    @{ Name = "nvidia-cuda-nvrtc"; Version = "13.5.37" },
    @{ Name = "nvidia-cudnn-cu13"; Version = "9.28.1.4" }
)
if (-not $NoTensorRT) {
    $packages += @{ Name = "tensorrt-cu13-libs"; Version = "10.16.1.11"; Index = "https://pypi.nvidia.com" }
}
# Last: cameo takes the folder to be complete once cudart64_13.dll is there.
$packages += @{ Name = "nvidia-cuda-runtime"; Version = "13.5.37" }

function Get-Wheel($pkg) {
    if ($pkg.Index) {
        # PEP 503 simple index: links carry the hash in the URL fragment.
        $page = (Invoke-WebRequest -UseBasicParsing "$($pkg.Index)/$($pkg.Name)/").Content
        $file = ($pkg.Name -replace "-", "_") + "-$($pkg.Version)-py3-none-win_amd64.whl"
        $m = [regex]::Match($page, "href=""([^""]*$([regex]::Escape($file)))#sha256=([0-9a-f]{64})""")
        if (-not $m.Success) { throw "no Windows wheel for $($pkg.Name) $($pkg.Version)" }
        $url = [Uri]::new([Uri]"$($pkg.Index)/$($pkg.Name)/", $m.Groups[1].Value).AbsoluteUri
        return @{ Url = $url; Sha256 = $m.Groups[2].Value; File = $file }
    }
    $info = Invoke-RestMethod "https://pypi.org/pypi/$($pkg.Name)/$($pkg.Version)/json"
    $u = $info.urls | Where-Object { $_.filename -like "*win_amd64.whl" } | Select-Object -First 1
    if (-not $u) { throw "no Windows wheel for $($pkg.Name) $($pkg.Version)" }
    return @{ Url = $u.url; Sha256 = $u.digests.sha256; File = $u.filename }
}

New-Item -ItemType Directory -Force $Dest | Out-Null
$Dest = (Resolve-Path $Dest).Path
$tmp = Join-Path ([IO.Path]::GetTempPath()) "cameo-gpu-runtime"
New-Item -ItemType Directory -Force $tmp | Out-Null

$n = 0
foreach ($pkg in $packages) {
    $n++
    # "==> [2/7] ...": the launcher shows how far along it is.
    Write-Host "==> [$n/$($packages.Count)] Downloading $($pkg.Name) $($pkg.Version)"
    $w = Get-Wheel $pkg
    $whl = Join-Path $tmp $w.File
    if (-not ((Test-Path $whl) -and (Get-FileHash $whl -Algorithm SHA256).Hash -eq $w.Sha256)) {
        Invoke-WebRequest -UseBasicParsing $w.Url -OutFile $whl
        if ((Get-FileHash $whl -Algorithm SHA256).Hash -ne $w.Sha256) {
            Remove-Item $whl
            throw "checksum mismatch for $($w.File)"
        }
    }
    $zip = [IO.Compression.ZipFile]::OpenRead($whl)
    try {
        foreach ($entry in $zip.Entries | Where-Object { $_.Name -like "*.dll" }) {
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $Dest $entry.Name), $true)
        }
    } finally {
        $zip.Dispose()
    }
    Remove-Item $whl
}
Remove-Item -Recurse -Force $tmp
Write-Host "NVIDIA runtime DLLs are in $Dest"
