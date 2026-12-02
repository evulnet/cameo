# Makes the Microsoft Store package (.msix) from a Store build of cameo:
#
#   $env:ORT_CUDA_VERSION = "13"
#   cargo build --release --locked -p cameo --features cuda,tensorrt,directml,store
#   powershell -ExecutionPolicy Bypass -File scripts\fetch-models.ps1
#   python scripts\prepare_model.py --width 1920 --height 1080 --fp16 --rgba-io
#   python scripts\prepare_model.py --width 1280 --height 720 --fp16 --rgba-io
#   powershell -ExecutionPolicy Bypass -File scripts\package-msix.ps1 [-TestSign]
#
# The Store signs the package itself; -TestSign signs it with a self-signed certificate
# instead, to install it on this PC for testing (see the end of this script). Needs the
# Windows SDK, or makeappx and signtool on PATH.
#
# ffmpeg and ffprobe come with it (a GPL build from github.com/BtbN/FFmpeg-Builds, pinned
# below with its checksum; cached in %TEMP%\cameo-ffmpeg).
#
# -Name, -Publisher and -PublisherDisplayName are the app's identity from Partner Center
# (Product management > Product identity); the defaults are Cameo Player's.

param(
    [string]$Bin = "target\release",
    [string]$Name = "Palmatum.CameoPlayer",
    [string]$Publisher = "CN=A5B09595-F75D-429E-82CD-5B6F79A0FA7D",
    [string]$PublisherDisplayName = "Palmatum",
    [string]$Version = "",
    [string]$Out = "cameo-windows-x64-store.msix",
    [string]$FfmpegUrl = "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n9.1-7-gb19b76de55-win64-gpl-shared-9.1.zip",
    [string]$FfmpegSha256 = "65b78c3dd8e2885e1ac98f8ff39ae04fde4d88e9373fe30f24b87a4644ff3df4",
    [switch]$TestSign
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # the progress bar makes Invoke-WebRequest very slow
$repo = Split-Path -Parent $PSScriptRoot
Add-Type -AssemblyName System.Drawing

# On PATH, else the newest in the Windows SDK.
function Find-SdkTool($exe) {
    $onPath = Get-Command $exe -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    $kits = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin"
    $tool = Get-ChildItem -Path $kits -Filter $exe -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.Directory.Name -eq "x64" } | Sort-Object FullName -Descending | Select-Object -First 1
    if (-not $tool) { throw "$exe not found: install the Windows SDK" }
    return $tool.FullName
}

# The Store wants four numbers ending in 0: 0.1.3 -> 0.1.3.0. A release candidate gets the
# version it's a candidate for (1.0.0-rc.1 -> 1.0.0.0); once one is in the Store, the next
# upload needs a higher version (-Version 1.0.1.0, or bump Cargo.toml).
if (-not $Version) {
    $m = Select-String -Path (Join-Path $repo "Cargo.toml") -Pattern '^version = "([0-9.]+)[-"]' | Select-Object -First 1
    $Version = $m.Matches[0].Groups[1].Value + ".0"
}

$cli = Join-Path $Bin "cameo.exe"
foreach ($f in @($cli, (Join-Path $Bin "cameow.exe"))) {
    if (-not (Test-Path $f)) { throw "$f not found: build cameo first (see the top of this script)" }
}
# A build without the store feature can download from websites, which the Store doesn't allow.
# (Windows PowerShell stops at anything the program writes to stderr, such as a log line.)
$ErrorActionPreference = "Continue"
$help = & $cli --help 2>&1 | Out-String
$ErrorActionPreference = "Stop"
if ($help -match "(?m)^\s+download\s") { throw "$cli was built without --features store" }
$model = Join-Path $repo "models\rvm_mobilenetv3_fp32.onnx"
if (-not (Test-Path $model)) { throw "$model not found: run scripts\fetch-models.ps1" }

$layout = Join-Path ([IO.Path]::GetTempPath()) "cameo-msix"
if (Test-Path $layout) { Remove-Item -Recurse -Force $layout }
New-Item -ItemType Directory -Force "$layout\models", "$layout\scripts", "$layout\Assets" | Out-Null

Copy-Item (Join-Path $Bin "cameo.exe"), (Join-Path $Bin "cameow.exe") $layout
# The ONNX Runtime provider and DirectML libraries.
Get-ChildItem (Join-Path $Bin "*.dll") | ForEach-Object { Copy-Item $_.FullName $layout }
Copy-Item $model "$layout\models\"
# The models made for 1080p and 720p (scripts\prepare_model.py), which cameo picks for
# videos of those sizes: several times faster.
$specialized = Get-ChildItem (Join-Path $repo "models") -Filter "rvm_mobilenetv3_*x*_fp16_rgba.onnx" |
    Where-Object { $_.Name -match "_(1920x1080|1280x720)_" }
if (-not $specialized) { Write-Warning "no models made for 1080p or 720p in models\: see the top of this script" }
$specialized | ForEach-Object { Copy-Item $_.FullName "$layout\models\" }
Copy-Item (Join-Path $repo "packaging\LICENSE-RVM.txt") "$layout\models\"
Copy-Item (Join-Path $repo "scripts\fetch-gpu-runtime.ps1") "$layout\scripts\"
Copy-Item (Join-Path $repo "README.md"), (Join-Path $repo "LICENSE") $layout
# The sample video, to try cameo with straight away.
Copy-Item -Recurse (Join-Path $repo "samples") $layout

# ffmpeg, in ffmpeg\bin, where cameo looks for it.
$cache = Join-Path ([IO.Path]::GetTempPath()) "cameo-ffmpeg"
New-Item -ItemType Directory -Force $cache | Out-Null
$zipName = [IO.Path]::GetFileName(([Uri]$FfmpegUrl).AbsolutePath)
$zip = Join-Path $cache $zipName
if (-not ((Test-Path $zip) -and (Get-FileHash $zip -Algorithm SHA256).Hash -eq $FfmpegSha256)) {
    Write-Host "downloading $zipName"
    Invoke-WebRequest -UseBasicParsing $FfmpegUrl -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $FfmpegSha256) {
        Remove-Item $zip
        throw "checksum mismatch for $zipName"
    }
}
$unzipped = Join-Path $cache ([IO.Path]::GetFileNameWithoutExtension($zipName))
if (-not (Test-Path $unzipped)) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($zip, $cache)
}
New-Item -ItemType Directory -Force "$layout\ffmpeg\bin" | Out-Null
Copy-Item "$unzipped\bin\ffmpeg.exe", "$unzipped\bin\ffprobe.exe" "$layout\ffmpeg\bin\"
Copy-Item "$unzipped\bin\*.dll" "$layout\ffmpeg\bin\"
Copy-Item "$unzipped\LICENSE.txt" "$layout\ffmpeg\LICENSE.txt"
$notice = @"
ffmpeg and ffprobe in bin are FFmpeg (https://ffmpeg.org), built by
https://github.com/BtbN/FFmpeg-Builds with the libraries it lists, and distributed under the
GNU General Public License v3 (LICENSE.txt). This build is $zipName from
$FfmpegUrl
Its source: FFmpeg at the commit in that name (https://git.ffmpeg.org/ffmpeg.git), and the
build scripts, which pin each library's source, at https://github.com/BtbN/FFmpeg-Builds.
"@
[IO.File]::WriteAllText("$layout\ffmpeg\README.txt", $notice)

# The tiles and logos, from the icon.
$icon = [System.Drawing.Image]::FromFile((Join-Path $repo "assets\icon.png"))
function Save-Logo($file, $w, $h) {
    $bmp = New-Object System.Drawing.Bitmap $w, $h
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
    $g.Clear([System.Drawing.Color]::Transparent)
    $side = [Math]::Min($w, $h)
    $g.DrawImage($icon, [int](($w - $side) / 2), [int](($h - $side) / 2), $side, $side)
    $g.Dispose()
    $bmp.Save("$layout\Assets\$file", [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
}
Save-Logo "Square44x44Logo.png" 44 44
Save-Logo "Square150x150Logo.png" 150 150
Save-Logo "Wide310x150Logo.png" 310 150
Save-Logo "StoreLogo.png" 50 50
$icon.Dispose()

$manifest = Get-Content -Raw (Join-Path $repo "packaging\msix\AppxManifest.xml")
$manifest = $manifest.Replace("@NAME@", $Name).Replace("@PUBLISHER@", [Security.SecurityElement]::Escape($Publisher))
$manifest = $manifest.Replace("@PUBLISHER_DISPLAY_NAME@", [Security.SecurityElement]::Escape($PublisherDisplayName))
$manifest = $manifest.Replace("@VERSION@", $Version)
[IO.File]::WriteAllText("$layout\AppxManifest.xml", $manifest, (New-Object Text.UTF8Encoding $false))

if (-not [IO.Path]::IsPathRooted($Out)) { $Out = Join-Path (Get-Location) $Out }
& (Find-SdkTool "makeappx.exe") pack /o /d $layout /p $Out
if ($LASTEXITCODE -ne 0) { throw "makeappx failed" }
Remove-Item -Recurse -Force $layout

if ($TestSign) {
    $cert = Get-ChildItem Cert:\CurrentUser\My | Where-Object { $_.Subject -eq $Publisher } | Select-Object -First 1
    if (-not $cert) {
        $cert = New-SelfSignedCertificate -Type Custom -Subject $Publisher -KeyUsage DigitalSignature `
            -CertStoreLocation Cert:\CurrentUser\My -FriendlyName "Cameo test signing" `
            -TextExtension @("2.5.29.37={text}1.3.6.1.5.5.7.3.3", "2.5.29.19={text}")
    }
    & (Find-SdkTool "signtool.exe") sign /fd SHA256 /sha1 $cert.Thumbprint $Out
    if ($LASTEXITCODE -ne 0) { throw "signtool failed" }
    $cer = [IO.Path]::ChangeExtension($Out, ".cer")
    Export-Certificate -Cert $cert -FilePath $cer | Out-Null
    Write-Host "To install it here, trust the certificate once (as administrator):"
    Write-Host "  Import-Certificate -FilePath `"$cer`" -CertStoreLocation Cert:\LocalMachine\TrustedPeople"
    Write-Host "then: Add-AppxPackage `"$Out`""
}
Write-Host "made $Out (version $Version)"
