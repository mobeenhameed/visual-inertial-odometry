# Run from repo `Code/` directory:  .\Phase2\run_all.ps1
# Train all three models then evaluate (adjust --epochs as needed).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
$env:PYTHONUNBUFFERED = "1"
python -m Phase2.train --model vision --epochs 100 --device cpu
python -m Phase2.train --model imu --epochs 100 --device cpu
python -m Phase2.train --model fusion --epochs 100 --device cpu
python -m Phase2.evaluate --device cpu
