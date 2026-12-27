[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$ModelPath = (Join-Path $PSScriptRoot 'app\src\main\assets\hey_tia.onnx')
)

$ErrorActionPreference = 'Stop'
$python = Get-Command python.exe -ErrorAction SilentlyContinue
if (-not $python) { throw 'python.exe is required for model validation.' }
if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    throw "Model not found: $ModelPath"
}

& $python.Source (Join-Path $PSScriptRoot 'scripts\validate_model.py') $ModelPath
if ($LASTEXITCODE -ne 0) { throw 'Streaming ONNX validation failed.' }
