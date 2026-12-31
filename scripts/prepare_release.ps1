param([string]$Destination = ".work\AgroLens-source.zip")
$ErrorActionPreference = "Stop"
$project = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$archive = [System.IO.Path]::GetFullPath($Destination, $project)
python (Join-Path $PSScriptRoot "package_source.py") $archive
if ($LASTEXITCODE -ne 0) { throw "Packaging failed" }
