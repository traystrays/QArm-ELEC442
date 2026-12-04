#Requires -Version 5.1
<#
.SYNOPSIS
    Builds the 'qarm' conda environment for all ELEC 442 QArm work on this PC,
    and removes the stray pygame that was pip-installed into conda base.

.DESCRIPTION
    Follows the course's own lab-PC recipe
    (lab-machine-env\setup\windows\Initialize-QArmLabMachine.ps1) so this
    laptop matches the lab computers, but as a per-user conda env (no admin):

      1. Checks everything it needs BEFORE changing anything.
      2. Removes pygame from conda base (only if pip put it there).
      3. Creates the env with Python 3.13 (same as the lab PCs).
      4. Installs the Quanser Python API wheel from the Quanser SDK folder,
         Quanser Academic Resources' requirements.txt (with opencv-python
         swapped for opencv-contrib-python, needed for cv2.aruco), plus
         numpy<2.4, pyrealsense2, pygame, matplotlib, scipy.
         OpenCV is held below 5 (4.x): OpenCV 5.1 changed the ChArUco API.
      5. Adds a .pth file so the env can import pal/hal (Quanser Academic
         Resources) and QArm_functions (lab-machine-env\QArm-control).
      6. Verifies every import used by lab-machine-env and ELEC442-QArm.
      7. Sets QARM_PYTHON (user level) to the env's python.exe, which the
         ELEC442-QArm README uses, and fills in QARM_LAB_ENV / QAL_DIR /
         RTMODELS_DIR only if they are not set yet.
      8. Points VS Code at the env for ELEC442-QArm (.vscode is gitignored).
      9. Runs pip check and writes a package list next to this script.

    Safe to re-run: if the env already exists it stops, unless -Recreate.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\setup\setup_qarm_env.ps1
#>
[CmdletBinding()]
param(
    [string]$EnvName = 'qarm',
    [string]$PythonVersion = '3.13',
    [string]$QuanserResources = '',
    [string]$LabMachineEnvironment = '',
    [string]$QsdkDirectory = '',
    [switch]$Recreate
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# --------------------------------------------------------------- helpers

function Get-EnvValue {
    param([Parameter(Mandatory)][string]$Name)
    foreach ($scope in 'Process', 'User', 'Machine') {
        $value = [Environment]::GetEnvironmentVariable($Name, $scope)
        if (-not [string]::IsNullOrWhiteSpace($value)) { return $value }
    }
    return $null
}

function Assert-Path {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$Description
    )
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "$Description was not found at: $Path"
    }
}

function Invoke-External {
    param(
        [Parameter(Mandatory)][string]$FilePath,
        [Parameter(Mandatory)][string[]]$ArgumentList,
        [Parameter(Mandatory)][string]$Description
    )
    Write-Host "`n==> $Description" -ForegroundColor Cyan
    & $FilePath @ArgumentList
    if ($LASTEXITCODE -ne 0) {
        throw "$Description failed with exit code $LASTEXITCODE."
    }
}

function Invoke-CondaJson {
    param([Parameter(Mandatory)][string[]]$ArgumentList)
    $output = & $script:CondaExe @ArgumentList --json
    if ($LASTEXITCODE -ne 0) {
        throw "conda $($ArgumentList -join ' ') failed with exit code $LASTEXITCODE."
    }
    return ($output | Out-String | ConvertFrom-Json)
}

function Find-CondaEnv {
    param([Parameter(Mandatory)][string]$Name)
    $info = Invoke-CondaJson -ArgumentList @('env', 'list')
    foreach ($prefix in @($info.envs)) {
        if ($prefix -and ((Split-Path -Leaf $prefix) -ieq $Name)) { return $prefix }
    }
    return $null
}

function Set-UserVariable {
    param(
        [Parameter(Mandatory)][string]$Name,
        [Parameter(Mandatory)][string]$Value
    )
    $old = [Environment]::GetEnvironmentVariable($Name, 'User')
    if ($old -ne $Value) {
        [Environment]::SetEnvironmentVariable($Name, $Value, 'User')
        if ($old) { Write-Host "$Name = $Value   (was: $old)" }
        else      { Write-Host "$Name = $Value   (new)" }
    }
    else {
        Write-Host "$Name = $Value   (unchanged)"
    }
    Set-Item -Path "Env:$Name" -Value $Value
}

Write-Host "ELEC 442 '$EnvName' environment setup" -ForegroundColor Green

# ------------------------------------------- 1. preflight (no changes yet)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Assert-Path (Join-Path $ProjectRoot 'ros2_ws') `
    'ELEC442-QArm project folder ros2_ws (this script must stay in ELEC442-QArm\setup)'

# conda
$script:CondaExe = [Environment]::GetEnvironmentVariable('CONDA_EXE')
if (-not $script:CondaExe -or -not (Test-Path -LiteralPath $script:CondaExe)) {
    $script:CondaExe = $null
    foreach ($candidate in @(
            (Join-Path $HOME 'miniconda3\Scripts\conda.exe'),
            (Join-Path $HOME 'anaconda3\Scripts\conda.exe'))) {
        if (Test-Path -LiteralPath $candidate) { $script:CondaExe = $candidate; break }
    }
}
if (-not $script:CondaExe) {
    throw 'conda.exe was not found. Run this from an Anaconda/Miniconda PowerShell prompt.'
}
Write-Host "conda:                $script:CondaExe"

$CondaInfo = Invoke-CondaJson -ArgumentList @('info')
$BasePrefix = $CondaInfo.root_prefix
$BasePython = Join-Path $BasePrefix 'python.exe'
Assert-Path $BasePython 'conda base python.exe'
Write-Host "conda base:           $BasePrefix"

$ExistingEnv = Find-CondaEnv -Name $EnvName
if ($ExistingEnv -and -not $Recreate) {
    throw ("A conda env named '$EnvName' already exists at $ExistingEnv. " +
        'Nothing was changed. Re-run with -Recreate to delete and rebuild it.')
}

# Quanser Academic Resources (pal, hal, requirements.txt)
if (-not $QuanserResources) { $QuanserResources = Get-EnvValue 'QAL_DIR' }
if (-not $QuanserResources) { $QuanserResources = Join-Path $HOME 'Documents\Quanser' }
$QuanserRequirements = Join-Path $QuanserResources '1_setup\requirements.txt'
$AcademicPython = Join-Path $QuanserResources '0_libraries\python'
$RtModelsDirectory = Join-Path $QuanserResources '0_libraries\resources\rt_models'
Assert-Path $QuanserRequirements 'Quanser requirements.txt'
Assert-Path (Join-Path $AcademicPython 'pal') 'Quanser Academic Resources pal library'
Assert-Path (Join-Path $AcademicPython 'hal') 'Quanser Academic Resources hal library'
Write-Host "Quanser resources:    $QuanserResources"

# Quanser SDK / QUARC wheel (quanser.hardware etc.)
$SdkCandidates = @()
if ($QsdkDirectory) { $SdkCandidates += $QsdkDirectory }
$QsdkFromEnv = Get-EnvValue 'QSDK_DIR'
if ($QsdkFromEnv) { $SdkCandidates += $QsdkFromEnv }
$SdkCandidates += 'C:\Program Files\Quanser\Quanser SDK'
$SdkCandidates += 'C:\Program Files\Quanser\QUARC'

$QuanserWheel = $null
foreach ($sdk in $SdkCandidates) {
    $wheelDirectory = Join-Path $sdk 'python'
    if (Test-Path -LiteralPath $wheelDirectory) {
        $wheels = @(Get-ChildItem -LiteralPath $wheelDirectory -Filter 'quanser_api*.whl' -File |
                Sort-Object LastWriteTime -Descending)
        if ($wheels.Count -gt 0) { $QuanserWheel = $wheels[0]; break }
    }
}
if (-not $QuanserWheel) {
    throw ('No quanser_api*.whl was found in the python folder of: ' +
        ($SdkCandidates -join '; ') + '. Pass -QsdkDirectory <Quanser SDK folder>.')
}
Write-Host "Quanser API wheel:    $($QuanserWheel.FullName)"

# lab-machine-env (QArm_functions.py)
if (-not $LabMachineEnvironment) { $LabMachineEnvironment = Get-EnvValue 'QARM_LAB_ENV' }
if (-not $LabMachineEnvironment) { $LabMachineEnvironment = Join-Path $HOME 'Documents\lab-machine-env' }
$QArmSupportPython = Join-Path $LabMachineEnvironment 'QArm-control'
Assert-Path (Join-Path $QArmSupportPython 'QArm_functions.py') 'lab-machine-env QArm_functions.py'
Write-Host "lab-machine-env:      $LabMachineEnvironment"

Write-Host "`nPreflight OK. Making changes now." -ForegroundColor Green

# ------------------------------------------- 2. remove pygame from base

Write-Host "`n==> Checking conda base for pygame" -ForegroundColor Cyan
# List all of base and filter here: 'conda list <name>' exits 1 when the
# package is absent on newer conda.
$BasePygame = @(Invoke-CondaJson -ArgumentList @('list', '-n', 'base') |
        Where-Object { $_ -and $_.name -eq 'pygame' })
if ($BasePygame.Count -eq 0) {
    Write-Host 'pygame is not in conda base. Nothing to remove.'
}
elseif ($BasePygame[0].channel -ne 'pypi') {
    Write-Warning ("pygame in base came from conda channel '$($BasePygame[0].channel)', " +
        'not pip, so it was left alone. Remove it yourself with: conda remove -n base pygame')
}
else {
    Invoke-External -FilePath $BasePython `
        -ArgumentList @('-m', 'pip', 'uninstall', '-y', 'pygame') `
        -Description "Uninstalling pygame $($BasePygame[0].version) from conda base"
}

# ------------------------------------------- 3. create the env

if ($ExistingEnv) {
    Invoke-External -FilePath $script:CondaExe `
        -ArgumentList @('remove', '-n', $EnvName, '--all', '-y') `
        -Description "Removing the existing '$EnvName' env (-Recreate)"
}

# conda-forge only: avoids the Anaconda 'defaults' terms-of-service prompt.
Invoke-External -FilePath $script:CondaExe `
    -ArgumentList @('create', '-y', '-n', $EnvName, '--override-channels', '-c', 'conda-forge',
        "python=$PythonVersion", 'pip') `
    -Description "Creating conda env '$EnvName' (Python $PythonVersion)"

$EnvPrefix = Find-CondaEnv -Name $EnvName
if (-not $EnvPrefix) { throw "conda reported success but env '$EnvName' is not listed." }
$Py = Join-Path $EnvPrefix 'python.exe'
Assert-Path $Py "python.exe of env '$EnvName'"

$ActualVersion = (& $Py -c 'import platform; print(platform.python_version())' | Select-Object -First 1).Trim()
if ($ActualVersion -notlike "$PythonVersion.*") {
    throw "Env python is $ActualVersion, expected $PythonVersion.x"
}
Write-Host "Env python:           $Py ($ActualVersion)"

# ------------------------------------------- 4. packages

Invoke-External -FilePath $Py -ArgumentList @('-m', 'pip', 'install', '--upgrade', 'pip') `
    -Description 'Updating pip'

Push-Location -LiteralPath $QuanserWheel.DirectoryName
try {
    Invoke-External -FilePath $Py `
        -ArgumentList @('-m', 'pip', 'install', '--upgrade', '--find-links=.', $QuanserWheel.Name) `
        -Description 'Installing the Quanser Python API'
}
finally {
    Pop-Location
}

# Both OpenCV distributions install the same cv2 package; Lab 3 and the
# hand-eye calibration need cv2.aruco, so use opencv-contrib-python only.
$TemporaryRequirements = Join-Path ([IO.Path]::GetTempPath()) `
    ('qarm-requirements-{0}.txt' -f [Guid]::NewGuid().ToString('N'))
try {
    Get-Content -LiteralPath $QuanserRequirements |
        Where-Object { $_ -notmatch '^\s*opencv-python(?:\s*[<>=!~].*)?\s*$' } |
        Set-Content -LiteralPath $TemporaryRequirements -Encoding ASCII

    Invoke-External -FilePath $Py -ArgumentList @('-m', 'pip', 'install', '-r', $TemporaryRequirements) `
        -Description 'Installing Quanser Academic Resources requirements'
}
finally {
    Remove-Item -LiteralPath $TemporaryRequirements -Force -ErrorAction SilentlyContinue
}

Invoke-External -FilePath $Py `
    -ArgumentList @('-m', 'pip', 'install', '--upgrade',
        'numpy<2.4', 'opencv-contrib-python<5', 'pyrealsense2', 'pygame', 'matplotlib', 'scipy') `
    -Description 'Installing course and project packages'

# ------------------------------------------- 5. import paths

# No double quotes inside -c: Windows PowerShell 5.1 strips them from native arguments.
$SitePackages = (& $Py -c 'import sysconfig; print(sysconfig.get_path(''purelib''))' |
        Select-Object -First 1).Trim()
Assert-Path $SitePackages 'env site-packages'
$PathFile = Join-Path $SitePackages 'qarm_lab_paths.pth'
@($AcademicPython, $QArmSupportPython) | Set-Content -LiteralPath $PathFile -Encoding ASCII
Write-Host "`nCreated $PathFile"

# ------------------------------------------- 6. verify imports (no hardware)

$env:QAL_DIR = $QuanserResources
$env:RTMODELS_DIR = $RtModelsDirectory
$env:QARM_LAB_ENV = $LabMachineEnvironment

$VerificationCode = @'
import sys
import cv2
import numpy
import scipy
import matplotlib
import pygame
import pyrealsense2

from quanser.hardware import HIL
from pal.products.qarm import QArm
from pal.utilities.keyboard import PygameKeyboard
from hal.products.qarm import QArmUtilities, QArmKeyboardNavigator
from QArm_functions import QArm_Lab_interface

assert hasattr(cv2, "aruco"), "cv2.aruco is unavailable (opencv-python is shadowing opencv-contrib-python)"

print("Python:    ", sys.executable)
print("NumPy:     ", numpy.__version__)
print("OpenCV:    ", cv2.__version__, "(aruco OK)")
print("SciPy:     ", scipy.__version__)
print("Matplotlib:", matplotlib.__version__)
print("pygame:    ", pygame.version.ver)
print("RealSense, Quanser API, PAL/HAL, QArm_functions: imports OK")
'@
$TemporaryVerification = Join-Path ([IO.Path]::GetTempPath()) `
    ('verify-qarm-{0}.py' -f [Guid]::NewGuid().ToString('N'))
try {
    Set-Content -LiteralPath $TemporaryVerification -Value $VerificationCode -Encoding ASCII
    Invoke-External -FilePath $Py -ArgumentList @($TemporaryVerification) `
        -Description 'Verifying imports (does not open hardware)'
}
finally {
    Remove-Item -LiteralPath $TemporaryVerification -Force -ErrorAction SilentlyContinue
}

# ------------------------------------------- 7. environment variables

Write-Host "`n==> Setting user environment variables" -ForegroundColor Cyan
Set-UserVariable -Name 'QARM_PYTHON' -Value $Py
foreach ($pair in @(
        @('QARM_LAB_ENV', $LabMachineEnvironment),
        @('QAL_DIR', $QuanserResources),
        @('RTMODELS_DIR', $RtModelsDirectory))) {
    $name = $pair[0]
    $persisted = $null
    foreach ($scope in 'User', 'Machine') {
        $v = [Environment]::GetEnvironmentVariable($name, $scope)
        if (-not [string]::IsNullOrWhiteSpace($v)) { $persisted = $v; break }
    }
    if ($persisted) { Write-Host "$name = $persisted   (already set, left as is)" }
    else { Set-UserVariable -Name $name -Value $pair[1] }
}
$MachinePython = [Environment]::GetEnvironmentVariable('QARM_PYTHON', 'Machine')
if ($MachinePython -and $MachinePython -ne $Py) {
    Write-Host "Note: a machine-wide QARM_PYTHON ($MachinePython) exists; your user value takes priority."
}

# ------------------------------------------- 8. VS Code for ELEC442-QArm

$VsCodeDirectory = Join-Path $ProjectRoot '.vscode'
$SettingsFile = Join-Path $VsCodeDirectory 'settings.json'
if (Test-Path -LiteralPath $SettingsFile) {
    Write-Warning ("$SettingsFile already exists and was not changed. Add this line to it: " +
        "`"python.defaultInterpreterPath`": `"$($Py -replace '\\', '\\')`"")
}
else {
    New-Item -ItemType Directory -Force $VsCodeDirectory | Out-Null
    $settingsJson = @{ 'python.defaultInterpreterPath' = $Py } | ConvertTo-Json
    [IO.File]::WriteAllText($SettingsFile, $settingsJson + "`r`n")
    Write-Host "`nCreated $SettingsFile"
}

# ------------------------------------------- 9. consistency + record

Write-Host "`n==> pip check" -ForegroundColor Cyan
& $Py -m pip check
$PipCheckFailed = ($LASTEXITCODE -ne 0)

$ManifestPath = Join-Path $PSScriptRoot 'qarm-installed-packages.txt'
$FreezeOutput = & $Py -m pip freeze
if ($LASTEXITCODE -ne 0) { throw 'Could not record the installed packages.' }
$FreezeOutput | Set-Content -LiteralPath $ManifestPath -Encoding ASCII

Write-Host ''
if ($PipCheckFailed) {
    Write-Warning 'pip check reported conflicts (above). All imports work, but send me that output.'
}
Write-Host "Setup completed." -ForegroundColor Green
Write-Host "Interpreter:      $Py"
Write-Host "Package list:     $ManifestPath"
Write-Host ''
Write-Host 'Next: close ALL VS Code windows and terminals, reopen them, then in VS Code'
Write-Host "run 'Python: Select Interpreter' once in lab-machine-env and pick '$EnvName'."
if ($PipCheckFailed) { exit 1 }
