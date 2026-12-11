# Start the existing ActuatorLab AVD and install the mobile CV build.
[CmdletBinding()]
param(
    [string]$Lab = "$env:USERPROFILE\AppData\Local\ActuatorLab3D",
    [string]$Avd = "ActuatorLab3D_API31_x64",
    [int]$Port = 5562
)
$ErrorActionPreference = 'Stop'
$env:ANDROID_HOME = Join-Path $Lab "AndroidSdk"
$env:ANDROID_AVD_HOME = Join-Path $Lab "avd"
$adb = Join-Path $env:ANDROID_HOME "platform-tools\adb.exe"
$emulator = Join-Path $env:ANDROID_HOME "emulator\emulator.exe"
$apk = (Resolve-Path -LiteralPath "$PSScriptRoot\..\bin\ActuatorLab-CV-debug.apk").Path
$serial = "emulator-$Port"
function Invoke-ActuatorDevice {
    & $adb -s $serial @args
    if ($LASTEXITCODE -ne 0) { throw "ADB failed on $serial" }
}
$devices = & $adb devices
if (-not ($devices -match "^$serial\s")) {
    if (-not (Test-Path -LiteralPath (Join-Path $env:ANDROID_AVD_HOME "$Avd.ini"))) {
        throw "Cannot find AVD $Avd in $env:ANDROID_AVD_HOME"
    }
    Start-Process -FilePath $emulator -ArgumentList "-avd",$Avd,"-port",$Port,"-no-snapshot","-gpu","swiftshader"
}
$deadline = (Get-Date).AddMinutes(4)
do {
    if ((Get-Date) -gt $deadline) { throw "Timeout waiting for $serial" }
    Start-Sleep -Seconds 2
    $boot = & $adb -s $serial shell getprop sys.boot_completed 2>$null
} until ($boot -eq '1')
$names = Invoke-ActuatorDevice emu avd name | ForEach-Object { $_.Trim() }
if (-not ($names -contains $Avd)) {
    throw "A different emulator is using $serial"
}
Invoke-ActuatorDevice install -r $apk
Invoke-ActuatorDevice shell am start -W -n org.actuatorlab.vision/.MainActivity
