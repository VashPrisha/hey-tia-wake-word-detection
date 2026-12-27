[CmdletBinding()]
param(
    [switch]$SkipDependencyWarmup
)

$ErrorActionPreference = 'Stop'

$studioJbr = Join-Path $env:ProgramFiles 'Android\Android Studio\jbr'
$configuredJava = if ($env:JAVA_HOME) { Join-Path $env:JAVA_HOME 'bin\java.exe' } else { $null }
$configuredJavaExists = $configuredJava -and (Test-Path -LiteralPath $configuredJava)
if (-not $configuredJavaExists -and (Test-Path -LiteralPath (Join-Path $studioJbr 'bin\java.exe'))) {
    $env:JAVA_HOME = $studioJbr
}
if (-not $env:JAVA_HOME -or -not (Test-Path -LiteralPath (Join-Path $env:JAVA_HOME 'bin\java.exe'))) {
    throw 'JDK not found. Install Android Studio from https://developer.android.com/studio/ and rerun this script.'
}

$sdkRoot = $env:ANDROID_SDK_ROOT
if (-not $sdkRoot) { $sdkRoot = $env:ANDROID_HOME }
if (-not $sdkRoot) { $sdkRoot = Join-Path $env:LOCALAPPDATA 'Android\Sdk' }

$sdkManagerCandidates = @(
    (Join-Path $sdkRoot 'cmdline-tools\latest\bin\sdkmanager.bat'),
    (Join-Path $sdkRoot 'cmdline-tools\bin\sdkmanager.bat')
)
$versionedManagers = @(Get-ChildItem -LiteralPath (Join-Path $sdkRoot 'cmdline-tools') -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending |
    ForEach-Object { Join-Path $_.FullName 'bin\sdkmanager.bat' })
$sdkManager = @($sdkManagerCandidates + $versionedManagers |
    Where-Object { Test-Path -LiteralPath $_ } |
    Select-Object -First 1)
if (-not $sdkManager) {
    throw 'sdkmanager not found. Run the Android Studio Setup Wizard with Android SDK Command-line Tools selected, then rerun.'
}
$sdkManager = $sdkManager[0]

$env:ANDROID_SDK_ROOT = $sdkRoot
$env:ANDROID_HOME = $sdkRoot
$sdkForProperties = $sdkRoot.Replace('\', '\\')
Set-Content -LiteralPath (Join-Path $PSScriptRoot 'local.properties') -Value "sdk.dir=$sdkForProperties" -Encoding ASCII

Write-Host 'Accept the Android SDK licenses in the prompt.'
& $sdkManager --licenses
if ($LASTEXITCODE -ne 0) { throw 'Android SDK license step failed.' }

Write-Host 'Downloading the phone-only Android SDK packages (no emulator image)...'
& $sdkManager 'platform-tools' 'platforms;android-36' 'build-tools;36.0.0'
if ($LASTEXITCODE -ne 0) { throw 'Android SDK package installation failed.' }

& (Join-Path $PSScriptRoot 'bootstrap_wrapper.ps1')

if (-not $SkipDependencyWarmup) {
    Write-Host 'Downloading pinned Gradle, Android plugin, and ONNX Runtime dependencies...'
    & (Join-Path $PSScriptRoot 'gradlew.bat') :app:dependencies --configuration debugRuntimeClasspath
    if ($LASTEXITCODE -ne 0) { throw 'Gradle dependency warm-up failed.' }
}

Write-Host 'Android toolchain is ready.'
