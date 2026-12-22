$backupRoot = Join-Path $PSScriptRoot 'External\Backups'
New-Item -ItemType Directory -Path $backupRoot -Force | Out-Null
$backupDir = Join-Path $backupRoot ('backup_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $backupDir -ErrorAction Stop | Out-Null

$keyFiles = @('app.py', 'guard_pipeline.py', 'requirements.txt', 'requirements-dev.txt', 'README.md', 'templates/index.html', 'templates/auth.html', 'templates/guard_visual_report.html', 'templates/guard_comparison.html', 'templates/guard_classifier_report.html')

foreach ($f in $keyFiles) {
    $src = Join-Path $PSScriptRoot $f
    $dst = $backupDir + '\' + $f
    if (Test-Path $src) {
        $dstDir = Split-Path $dst -Parent
        if (-not (Test-Path $dstDir)) { New-Item -ItemType Directory -Path $dstDir | Out-Null }
        Copy-Item $src $dst -Force
    }
}

$staticDirs = @('static/css', 'static/js', 'static/img', 'static/fonts')
foreach ($d in $staticDirs) {
    $src = Join-Path $PSScriptRoot $d
    $dst = $backupDir + '\' + $d
    if (Test-Path $src) {
        Copy-Item $src $dst -Recurse -Force
    }
}

Write-Host "Backup created at: $backupDir"
