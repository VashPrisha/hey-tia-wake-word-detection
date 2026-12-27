[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [ValidateSet('arm64-v8a', 'armeabi-v7a', 'x86', 'x86_64')]
    [string]$TargetAbi = 'arm64-v8a'
)

$ErrorActionPreference = 'Stop'
$expectedModelSha256 = '08715777c0f0325b7df9c4b8337e35411b9e8f74ad124f8f295288cb42231cbf'
$expectedCueSha256 = 'f506581190c13fe8a5693570e904d528ee310d3625ba1a04e326de0faf55c61d'

$studioJbr = Join-Path $env:ProgramFiles 'Android\Android Studio\jbr'
$configuredJava = if ($env:JAVA_HOME) { Join-Path $env:JAVA_HOME 'bin\java.exe' } else { $null }
$configuredJavaExists = $configuredJava -and (Test-Path -LiteralPath $configuredJava)
$studioJava = Join-Path $studioJbr 'bin\java.exe'
if (-not $configuredJavaExists -and (Test-Path -LiteralPath $studioJava)) {
    $env:JAVA_HOME = $studioJbr
}
if (-not $env:JAVA_HOME -or -not (Test-Path -LiteralPath (Join-Path $env:JAVA_HOME 'bin\java.exe'))) {
    throw 'Java 17 was not found. Install Android Studio or set JAVA_HOME.'
}

$sdkRoot = $env:ANDROID_SDK_ROOT
if (-not $sdkRoot) { $sdkRoot = $env:ANDROID_HOME }
if (-not $sdkRoot) { $sdkRoot = Join-Path $env:LOCALAPPDATA 'Android\Sdk' }
if (-not (Test-Path -LiteralPath (Join-Path $sdkRoot 'platforms\android-36\android.jar'))) {
    throw "Android SDK 36 not found: $sdkRoot"
}
$env:ANDROID_SDK_ROOT = $sdkRoot
$env:ANDROID_HOME = $sdkRoot

$model = Join-Path $PSScriptRoot 'app\src\main\assets\hey_tia.onnx'
$cue = Join-Path $PSScriptRoot 'app\src\main\res\raw\detection_chord.wav'
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $model).Hash.ToLowerInvariant() -ne $expectedModelSha256) {
    throw 'Packaged Recall V6 model checksum mismatch.'
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $cue).Hash.ToLowerInvariant() -ne $expectedCueSha256) {
    throw 'Packaged detection cue checksum mismatch.'
}

& (Join-Path $PSScriptRoot 'validate_model.ps1') -ModelPath $model
if ($LASTEXITCODE -ne 0) { throw 'Recall V6 model validation failed.' }

& (Join-Path $PSScriptRoot 'gradlew.bat') :app:assembleDebug "-PtargetAbi=$TargetAbi"
if ($LASTEXITCODE -ne 0) { throw 'Recall V6 Android build failed.' }

$apk = Join-Path $PSScriptRoot 'app\build\outputs\apk\debug\app-debug.apk'
if (-not (Test-Path -LiteralPath $apk -PathType Leaf)) {
    throw 'Gradle completed but the APK is missing.'
}
Write-Host "Recall V6 APK ready: $apk"
Write-Host 'Application ID: org.airawat.heytia.recallv6'
