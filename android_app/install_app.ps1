[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$sdkRoot = $env:ANDROID_SDK_ROOT
if (-not $sdkRoot) { $sdkRoot = $env:ANDROID_HOME }
if (-not $sdkRoot) { $sdkRoot = Join-Path $env:LOCALAPPDATA 'Android\Sdk' }
$adb = Join-Path $sdkRoot 'platform-tools\adb.exe'
$apk = Join-Path $PSScriptRoot 'app\build\outputs\apk\debug\app-debug.apk'
if (-not (Test-Path -LiteralPath $adb -PathType Leaf)) { throw "adb not found: $adb" }
if (-not (Test-Path -LiteralPath $apk -PathType Leaf)) {
    throw 'APK missing. Run build_app.ps1 first.'
}

& $adb devices
& $adb install -r $apk
if ($LASTEXITCODE -ne 0) { throw 'Installation failed. Check USB debugging authorization.' }
