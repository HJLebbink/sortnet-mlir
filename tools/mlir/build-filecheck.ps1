# build-filecheck.ps1 builds FileCheck.exe and installs FileCheck.exe into the
# bin folder of the toolchain. Run build-filecheck.ps1 once per toolchain, from
# the project root:
#
#   powershell -File tools\mlir\build-filecheck.ps1 -LlvmRoot <toolchain> -LlvmSource <tree>
#
# LlvmRoot is the folder of the toolchain, which no search finds before the folder holds
# FileCheck.exe. LlvmSource is the llvm-project source tree that the toolchain was built from.
param(
    [Parameter(Mandatory = $true)][string]$LlvmRoot,
    [Parameter(Mandatory = $true)][string]$LlvmSource
)
$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'env.ps1') -LlvmRoot $LlvmRoot

$build = Join-Path $PSScriptRoot '..\..\target\filecheck-build'
cmake -G Ninja -S (Join-Path $PSScriptRoot 'filecheck') -B $build `
    -DCMAKE_BUILD_TYPE=Release "-DLLVM_SOURCE_DIR=$LlvmSource\llvm"
if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed.' }
cmake --build $build
if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }
cmake --install $build --prefix $LlvmRoot
if ($LASTEXITCODE -ne 0) { throw 'Install failed.' }

Remove-Item -Recurse -Force $build
FileCheck --version
