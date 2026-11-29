# Downloads Robust Video Matting ONNX models into .\models.
# RVM is by Shanchuan Lin et al., GPL-3.0: https://github.com/PeterL1n/RobustVideoMatting
param([string[]]$Models = @('rvm_mobilenetv3_fp32.onnx'))
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
New-Item -ItemType Directory -Force models | Out-Null
$base = 'https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0'
foreach ($m in $Models) {
  $dest = "models\$m"
  if (Test-Path $dest) { "$dest already present"; continue }
  "fetching $m"
  Invoke-WebRequest -Uri "$base/$m" -OutFile "$dest.part"
  Move-Item "$dest.part" $dest
}
