[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$wrapperDir = Join-Path $PSScriptRoot 'gradle\wrapper'
$wrapperJar = Join-Path $wrapperDir 'gradle-wrapper.jar'
$baseUrl = 'https://services.gradle.org/distributions'
$jarUrl = 'https://raw.githubusercontent.com/gradle/gradle/v9.6.0/gradle/wrapper/gradle-wrapper.jar'
$checksumUrl = "$baseUrl/gradle-9.6.0-wrapper.jar.sha256"

New-Item -ItemType Directory -Force -Path $wrapperDir | Out-Null
$temporaryJar = "$wrapperJar.download"
$temporaryChecksum = "$wrapperJar.sha256.download"

Write-Host 'Downloading the official Gradle 9.6 wrapper JAR and checksum...'
Invoke-WebRequest -UseBasicParsing -Uri $jarUrl -OutFile $temporaryJar
Invoke-WebRequest -UseBasicParsing -Uri $checksumUrl -OutFile $temporaryChecksum

$expected = (Get-Content -LiteralPath $temporaryChecksum -Raw).Trim().Split()[0].ToLowerInvariant()
$actual = (Get-FileHash -LiteralPath $temporaryJar -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $expected) {
    Remove-Item -LiteralPath $temporaryJar, $temporaryChecksum -Force -ErrorAction SilentlyContinue
    throw 'Gradle wrapper checksum mismatch.'
}

Move-Item -LiteralPath $temporaryJar -Destination $wrapperJar -Force
Remove-Item -LiteralPath $temporaryChecksum -Force
Write-Host "Gradle wrapper ready: $wrapperJar"
