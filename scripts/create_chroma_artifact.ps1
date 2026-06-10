param(
    [string]$Source = "data-source/rag/chroma",
    [string]$Output = "dist/deadlock-rag-chroma-bge-m3-v2.zip"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $Source)) {
    throw "Chroma source folder not found: $Source"
}

$sqlitePath = Join-Path $Source "chroma.sqlite3"
if (-not (Test-Path $sqlitePath)) {
    throw "Chroma sqlite file not found: $sqlitePath"
}

$outputParent = Split-Path -Parent $Output
if ($outputParent) {
    New-Item -ItemType Directory -Force -Path $outputParent | Out-Null
}

Compress-Archive -Path (Join-Path $Source "*") -DestinationPath $Output -Force

$artifact = Get-Item $Output
"Created $($artifact.FullName) ($([math]::Round($artifact.Length / 1MB, 2)) MB)"
