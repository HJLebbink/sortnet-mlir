# Prepares the current PowerShell session to build against the LLVM and MLIR
# toolchain. Dot-source env.ps1 from the project root:
#
#   . tools\mlir\env.ps1
#   . tools\mlir\env.ps1 -LlvmRoot D:\llvm
#
# env.ps1 loads the MSVC x64 environment (headers and libraries) and puts the
# LLVM tools on PATH. env.ps1 sets CMAKE_PREFIX_PATH so that CMake finds
# LLVMConfig.cmake and MLIRConfig.cmake. The toolchain is the folder that
# `cargo xtask toolchain` prints, the newest accepted release of the machine;
# pass -LlvmRoot a folder to use that folder instead. An empty value names no
# folder.
#
# The LLVM and MLIR libraries hold ThinLTO bitcode and use the static C runtime.
# CMake therefore compiles with clang-cl and links with lld-link, which
# tools/mlir/clang-cl.cmake selects through CMAKE_TOOLCHAIN_FILE.
param(
    [string] $LlvmRoot = ''
)

if (-not $LlvmRoot) {
    # Cargo knows the command `xtask` inside the repository alone. The command prints the
    # folder as UTF-8, and PowerShell reads the output of a program in the encoding of the
    # console.
    $SortnetEncoding = [Console]::OutputEncoding
    Push-Location -LiteralPath $PSScriptRoot
    try {
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
        $LlvmRoot = cargo xtask toolchain
    } finally {
        [Console]::OutputEncoding = $SortnetEncoding
        Pop-Location
    }
    if ($LASTEXITCODE -ne 0) { throw 'cargo xtask toolchain names no toolchain, see above.' }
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
