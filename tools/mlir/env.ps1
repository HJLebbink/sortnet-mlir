# Prepares the current PowerShell session to build against the LLVM and MLIR
# toolchain. Dot-source env.ps1 from the project root:
#
#   . tools\mlir\env.ps1
#   . tools\mlir\env.ps1 -LlvmRoot D:\llvm
#
# env.ps1 loads the MSVC x64 environment (headers and libraries) and puts the
# LLVM tools on PATH. env.ps1 sets CMAKE_PREFIX_PATH so that CMake finds
# LLVMConfig.cmake and MLIRConfig.cmake. The toolchain is the newest accepted
# release below %USERPROFILE%; pass -LlvmRoot a folder to use that folder
# instead. An empty value names no folder.
#
# The LLVM and MLIR libraries hold ThinLTO bitcode and use the static C runtime.
# CMake therefore compiles with clang-cl and links with lld-link, which
# tools/mlir/clang-cl.cmake selects through CMAKE_TOOLCHAIN_FILE.

# -LlvmRoot names the folder of the toolchain to prepare the session for. Without
# -LlvmRoot the newest accepted release of the list below is the toolchain, the
# rule that xtask/src/toolchain.rs follows for cargo.
param(
    [string] $LlvmRoot = ''
)

# llvm-releases.txt names the LLVM releases the project has run on, newest
# first, one release per line. One file holds the list for both routes to the
# tools: env.ps1 reads llvm-releases.txt for PowerShell, and
# xtask/src/toolchain.rs reads llvm-releases.txt for cargo. A blank line and a
# line whose first non-blank character is # hold no release. A release joins the
# list only after the project has built the dialect and run the tests of the
# dialect on the release. See docs/development.md.
$SortnetReleaseList = Join-Path $PSScriptRoot 'llvm-releases.txt'
if (-not (Test-Path -LiteralPath $SortnetReleaseList)) {
    throw "No release list in $SortnetReleaseList. See docs/development.md."
}
$SortnetAcceptedReleases = @(
    Get-Content -LiteralPath $SortnetReleaseList |
        Where-Object { $_ -match '\S' -and $_ -notmatch '^\s*#' } |
        ForEach-Object { $_.Trim() }
)
if ($SortnetAcceptedReleases.Count -eq 0) {
    throw ("No release in $SortnetReleaseList." +
           " Name one release on a line of its own, newest first," +
           " or pass -LlvmRoot the folder of a toolchain. See docs/development.md.")
}

# $SortnetTools names the tools a run takes from the bin folder of the toolchain.
# A release counts as installed only when the folder of the release holds every
# tool of the list. Both routes to the tools therefore take one folder. TOOLS of
# xtask/src/toolchain.rs holds the list too, and a test there compares the two
# lists.
$SortnetTools = 'mlir-opt', 'mlir-translate', 'llc', 'llvm-mca', 'FileCheck', 'clang-format'

if (-not $LlvmRoot) {
    foreach ($release in $SortnetAcceptedReleases) {
        $candidate = Join-Path $env:USERPROFILE "LLVM-$release"
        $missing = $SortnetTools |
            Where-Object { -not (Test-Path -LiteralPath (Join-Path $candidate "bin\$_.exe")) }
        if (-not $missing) {
            $LlvmRoot = $candidate
            break
        }
    }
}
if (-not $LlvmRoot) {
    $looked = $SortnetAcceptedReleases | ForEach-Object { "  $env:USERPROFILE\LLVM-$_" }
    $folders = $looked -join "`n"
    throw ("No accepted LLVM release is installed. Looked for these folders:`n$folders" +
           "`nPass -LlvmRoot the folder of a toolchain, or see docs/development.md.")
}

if (-not (Test-Path (Join-Path $LlvmRoot 'lib\cmake\mlir\MLIRConfig.cmake'))) {
    throw "No MLIR toolchain in $LlvmRoot. Pass -LlvmRoot the folder of a toolchain."
}

# Visual Studio 18 is a prerelease (Insiders), so vswhere needs -prerelease.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vsPath = & $vswhere -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { throw 'No Visual Studio with the x64 C++ tools found.' }
$vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'

# vcvars64.bat only changes a cmd.exe environment, so env.ps1 runs vcvars64.bat
# in cmd and copies every variable back. vcvars64.bat also puts the CMake and
# Ninja of Visual Studio on PATH.
if (-not $env:VSCMD_ARG_TGT_ARCH) {
    # vcvars64.bat calls vswhere.exe and expects vswhere.exe on PATH.
    $env:PATH = (Split-Path $vswhere) + ';' + $env:PATH
    cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
    }
}

$env:PATH = (Join-Path $LlvmRoot 'bin') + ';' + $env:PATH
$env:CMAKE_PREFIX_PATH = $LlvmRoot

# The toolchain file names clang-cl, lld-link and the static C runtime. CMake
# reads CMAKE_TOOLCHAIN_FILE from the environment since version 3.21.
$env:CMAKE_TOOLCHAIN_FILE = Join-Path $PSScriptRoot 'clang-cl.cmake'
# env.ps1 clears the compiler names that an earlier session of the project set.
Remove-Item Env:CC, Env:CXX -ErrorAction SilentlyContinue
