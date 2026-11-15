$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
python -m unittest -v test_calibration
if ($LASTEXITCODE -ne 0) { throw 'Calibration tests failed.' }
$part2Folder = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../part2'))
if (-not (Test-Path -LiteralPath (Join-Path $part2Folder 'run_part2.py'))) {
    $part2Folder = Join-Path $part2Folder 'metric_depth'
}
$runner = Join-Path $part2Folder 'run_part2.py'
$trainArgs = @('-u', $runner, '--split', 'train', '--device', 'cpu', '--threads', '8', '--resolution-level', '0', '--output', 'cache/nyu_train_vits')
if (Test-Path -LiteralPath 'cache/nyu_train_vits/run.json') { $trainArgs += '--resume' }
python @trainArgs
if ($LASTEXITCODE -ne 0) { throw 'Development inference failed; resume with the same settings.' }
python -u calibrate.py all
if ($LASTEXITCODE -ne 0) { throw 'Calibration/evaluation/report failed.' }
python -u verify_calibration.py
if ($LASTEXITCODE -ne 0) { throw 'Independent verification failed.' }
