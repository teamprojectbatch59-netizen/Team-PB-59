# Pull the local Ollama models used by Hybim AI for chat and content screening.
$ErrorActionPreference = "Stop"

$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollama) {
    $ollamaPath = $ollama.Source
} else {
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
        "$env:ProgramFiles\Ollama\ollama.exe"
    )
    $ollamaPath = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}

if (-not $ollamaPath) {
    Write-Host "Ollama was not found. Install it from https://ollama.com/download and run this again." -ForegroundColor Red
    exit 1
}

Write-Host "Using $ollamaPath" -ForegroundColor Cyan
Write-Host "Pulling qwen3-vl:4b (flowchart vision model)..." -ForegroundColor Cyan
& $ollamaPath pull qwen3-vl:4b
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Pulling llama-guard3:1b (pretrained content safety model)..." -ForegroundColor Cyan
& $ollamaPath pull llama-guard3:1b
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Pulling llama3.2:3b (optional lightweight text fallback model)..." -ForegroundColor Cyan
& $ollamaPath pull llama3.2:3b
if ($LASTEXITCODE -ne 0) { throw "Failed to pull llama3.2:3b (exit code $LASTEXITCODE)" }

Write-Host ""
Write-Host "Done. Installed models:" -ForegroundColor Green
& $ollamaPath list
