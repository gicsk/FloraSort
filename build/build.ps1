# Build the Windows release: dist\FloraSort\ (onedir) and dist\FloraSort-<version>-win64.zip
#   powershell -ExecutionPolicy Bypass -File build\build.ps1 [-SkipTests]
param([switch]$SkipTests)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root '.venv-build\Scripts\python.exe'
$Version = (& $Py -c "import sys; sys.path.insert(0, 'src'); import florasort; print(florasort.__version__)").Trim()
Write-Host "FloraSort $Version"

# 1. Build dependencies (no torch: BioCLIP runs in its own Python)
$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($uv) { & $uv.Source pip install --python $Py -r requirements-build.txt --index-url https://pypi.org/simple | Out-Host }

# 2. Bundled data: WCVP names database, icon and self-test samples
if (-not (Test-Path 'data_bundled\wcvp.sqlite')) {
    & $Py tools\make_wcvp_db.py
    if ($LASTEXITCODE -ne 0) { throw 'make_wcvp_db failed' }
}
& $Py tools\make_icon.py
if ($LASTEXITCODE -ne 0) { throw 'make_icon failed' }

# 3. Offline tests
if (-not $SkipTests) {
    & $Py -m pytest -m 'not worker and not network and not frozen' -q -p no:cacheprovider
    if ($LASTEXITCODE -ne 0) { throw 'tests failed' }
}

# 4. PyInstaller (work files under build\work so build\ keeps only sources)
& $Py -m PyInstaller build\FloraSort.spec --noconfirm --clean --distpath dist --workpath build\work
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed' }

# 5. Release checks: no keys/settings/torch shipped, required files present, size limit
& $Py tools\check_dist.py dist\FloraSort
if ($LASTEXITCODE -ne 0) { throw 'check_dist failed' }

# 6. Frozen self-test
& dist\FloraSort\florasort-cli.exe selftest --json build\selftest.json | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'selftest failed (see build\selftest.json)' }

# 7. Zip + checksums
$Zip = "dist\FloraSort-$Version-win64.zip"
if (Test-Path $Zip) { Remove-Item $Zip }
# florasort-cli.exe can stay locked for a moment after the self-test exits (or while antivirus scans it): retry
for ($i = 1; $i -le 6; $i++) {
    try { Compress-Archive -Path dist\FloraSort -DestinationPath $Zip -ErrorAction Stop; break }
    catch {
        if ($i -eq 6) { throw }
        if (Test-Path $Zip) { Remove-Item $Zip }
        Write-Host "zip: file in use, retrying ($i/5)..."
        Start-Sleep -Seconds 5
    }
}
$Hash = (Get-FileHash $Zip -Algorithm SHA256).Hash.ToLower()
"$Hash  $(Split-Path -Leaf $Zip)" | Out-File -Encoding ascii dist\SHA256SUMS.txt
Write-Host "done: $Zip ($([math]::Round((Get-Item $Zip).Length / 1MB)) MB)"
