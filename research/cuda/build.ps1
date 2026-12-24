# build.ps1 builds the CUDA mapping trials that docs/research-cuda.md reports.
#
#   powershell -File research\cuda\build.ps1                  # generate and build all
#   powershell -File research\cuda\build.ps1 -Only 128        # only the names holding the text
#   powershell -File research\cuda\build.ps1 -Run             # build, then time every trial
#   powershell -File research\cuda\build.ps1 -GenerateOnly    # write the compare lists only
#
# build.ps1 finds nvcc in the CUDA toolkit and the MSVC host compiler the way
# tools/mlir/env.ps1 does, with vswhere and vcvars64.bat. The generated compare lists and
# the built programs go to -OutDir, which is in the cargo target folder of the repository.
#
# The compare lists come from data/sort-NNN.txt, and for the sizes without a data file
# from `cargo xtask network matrix`, the matrix construction of design decision D1.
param(
    [string]$OutDir = (Join-Path $PSScriptRoot '..\..\target\research-cuda-1'),
    [string]$Only = '',
    [string]$CudaRoot = '',
    [string]$Arch = '75',
    [switch]$Run,
    [switch]$GenerateOnly
)

$ErrorActionPreference = 'Stop'
# The script lives in research/cuda/, two levels below the repository root.
$repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent

function Find-Cuda {
    $root = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
    $toolkits = @(Get-ChildItem $root -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^v\d+\.\d+$' } |
            Sort-Object { [version]$_.Name.Substring(1) } -Descending)
    $folders = @($env:CUDA_PATH) + @($toolkits | ForEach-Object { $_.FullName })
    $looked = "CUDA_PATH and $root"
    if ($CudaRoot) {
        $folders = @($CudaRoot)
        $looked = $CudaRoot
    }
    $found = $folders | Where-Object { $_ -and (Test-Path (Join-Path $_ 'bin\nvcc.exe')) } |
        Select-Object -First 1
    if (-not $found) { throw "No bin\nvcc.exe under $looked" }
    return $found
}

function Enter-Msvc {
    # Enter-Msvc runs the steps of tools/mlir/env.ps1, without the LLVM part. nvcc needs the
    # MSVC host compiler on PATH.
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) { throw "No vswhere.exe at $vswhere" }
    $vsPath = & $vswhere -latest -prerelease -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) { throw 'No Visual Studio with the x64 C++ tools found.' }
    $vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'
    $env:PATH = (Split-Path $vswhere) + ';' + $env:PATH
    cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw 'cl.exe is not on PATH.' }
}

function Invoke-Tool([string]$Command) {
    # Invoke-Tool runs one tool through cmd, folding the progress lines of the tool into the
    # output, because $ErrorActionPreference = Stop would turn a line on standard error into
    # a fatal error. Invoke-Tool returns the exit code and the printed lines.
    $ErrorActionPreference = 'Continue'
    $lines = @(& cmd /c "$Command 2>&1")
    return [pscustomobject]@{ Code = $LASTEXITCODE; Lines = $lines }
}

# A trial is one mapping, the config of the row, the source file of the kernel, and the -D
# flags that name the case. The config of a network says how many keys the array holds and how
# many keys one thread holds, so the threads per array follow: lanes = n / keys.
$trials = @()
$networks = [ordered]@{
    # Mapping A: one key per thread, one warp per array up to 32 keys.
    a = 'net_16_k1', 'net_32_k1', 'net_64_k2', 'net_128_k4', 'net_256_k8'
    # Mapping B: several keys per thread, the matrix construction of design decision D1.
    b = 'net_16_k2', 'net_16_k4', 'net_16_k8', 'net_16_k16',
    'net_32_k2', 'net_32_k4', 'net_32_k8', 'net_32_k16',
    'net_64_k2', 'net_64_k4', 'net_64_k8', 'net_64_k16',
    'net_128_k4', 'net_128_k8', 'net_128_k16', 'net_256_k8', 'net_256_k16'
}
foreach ($mapping in $networks.Keys) {
    foreach ($config in $networks[$mapping]) {
        $trials += [pscustomobject]@{
            Mapping = $mapping; Config = $config; File = "map_$mapping.cu"; Network = $true
            Defs = "-DNET_CASE=$config"
        }
    }
}
# Mapping C builds the network from index rules, so the mapping C trials name the size alone.
# The baseline rows name the size alone too. In the rank sort, one thread holds the whole array
# in registers of the thread alone. The trials time that baseline at 16 keys, and 32 keys shows
# where the baseline stops paying.
foreach ($sized in @(
        @{ Mapping = 'c'; Label = 'bitonic'; File = 'map_c.cu'; Sizes = 64, 128, 256, 512 }
        @{ Mapping = 'd'; Label = 'cub'; File = 'baseline_cub.cu'; Sizes = 16, 32, 64, 128, 256 }
        @{ Mapping = 'b'; Label = 'rank'; File = 'map_b_rank.cu'; Sizes = 16, 32 })) {
    foreach ($size in $sized.Sizes) {
        $config = "$($sized.Label)_$size"
        $trials += [pscustomobject]@{
            Mapping = $sized.Mapping; Config = $config; File = $sized.File; Network = $false
            Defs = "-DKEYS_N=$size -DTRIAL_LABEL=$config"
        }
    }
}
# The trials time 64-bit keys beside the 32-bit keys at 64 keys per array.
$bothWidths = 'net_64_k2', 'bitonic_64', 'cub_64'
$trials = @($trials | Where-Object { $_.Config -like "*$Only*" })

function Get-Layers([int]$Keys, [int]$Lanes) {
    # Returns the layers of the network of $Lanes threads of $Keys keys, each layer as the
    # lower and the higher position of each pair, and the source of the network. One thread, or
    # one key per thread, takes a data file as the file stands.
    $sorter = "data/sort-{0:d3}.txt" -f $(if ($Keys -eq 1) { $Lanes } else { $Keys })
    if ($Keys -eq 1 -or $Lanes -eq 1) {
        $source = $sorter
        $lines = Get-Content -LiteralPath (Join-Path $repo $sorter)
    } else {
        $source = "cargo xtask network matrix $sorter --lanes $Lanes"
        Push-Location $repo
        $made = Invoke-Tool $source
        Pop-Location
        if ($made.Code -ne 0) { throw "$source failed: $($made.Lines -join ' / ')" }
        $lines = $made.Lines
    }
    $layers = @()
    foreach ($line in $lines) {
        $pairs = [regex]::Matches(($line -replace '#.*'), '\(\s*(\d+)\s*,\s*(\d+)\s*\)')
        if ($pairs.Count -gt 0) {
            $layers += , @($pairs | ForEach-Object {
                    , @([int]$_.Groups[1].Value, [int]$_.Groups[2].Value) })
        }
    }
    return [pscustomobject]@{ Source = $source; Layers = $layers }
}

function Get-NetworkText([string]$Config) {
    # Returns the C++ type and the two tables of the network $Config.
    $n, $keys = [regex]::Matches($Config, '\d+') | ForEach-Object { [int]$_.Value }
    $lanes = $n / $keys
    $network = Get-Layers $keys $lanes
    $calls = @()
    $list = @()
    $cross = @()
    foreach ($layer in $network.Layers) {
        $calls += "    // layer $($cross.Count)"
        $crosses = 0
        foreach ($pair in $layer) {
            $calls += "    ce_key<Key, lanes, keys, $($pair[0]), $($pair[1])>(v, lane);"
            $list += "  { $($pair[0]), $($pair[1]), $($cross.Count) },"
            if ([Math]::Floor($pair[0] / $lanes) -ne [Math]::Floor($pair[1] / $lanes)) { $crosses = 1 }
        }
        $cross += $crosses
    }
    # The block kernel of mapping A reads the layers of the list from memory, together with
    # one flag per layer that says whether a compare of the layer reaches across a warp
    # boundary.
    return @"

// ${Config}: $n keys, $lanes threads per array, $($list.Count) compare-exchanges,
// $($cross.Count) layers. Source: $($network.Source).
struct ${Config}_t {
  static constexpr int n = $n;
  static constexpr int lanes = $lanes;
  static constexpr int keys = $keys;
  static constexpr int count = $($list.Count);
  template <typename Key>
  __device__ __forceinline__ static void apply(Key (&v)[keys], int lane) {
$($calls -join "`n")
  }
};
inline constexpr Ce ${Config}_list[] = {
$($list -join "`n")
};
inline constexpr uint8_t ${Config}_cross[] = { $($cross -join ', ') };
"@
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$generated = Join-Path $OutDir 'networks.gen.cuh'
$configs = @($trials | Where-Object Network | ForEach-Object Config | Select-Object -Unique)
@"
// networks.gen.cuh holds the compare lists of the CUDA mapping trials as C++ types.
// research/cuda/build.ps1 writes networks.gen.cuh from the network files in data/ and from
// cargo xtask network matrix, so a change belongs in build.ps1.
#ifndef SORTNET_CUDA_NETWORKS_GEN_CUH
#define SORTNET_CUDA_NETWORKS_GEN_CUH
#include "net.cuh"
$(($configs | ForEach-Object { Get-NetworkText $_ }) -join "`n")

#endif  // SORTNET_CUDA_NETWORKS_GEN_CUH
"@ | Set-Content -LiteralPath $generated -Encoding utf8
Write-Host "wrote $generated ($($configs.Count) networks for $($trials.Count) trials)"

if ($GenerateOnly) { return }

$CudaRoot = Find-Cuda
Enter-Msvc
$nvcc = Join-Path $CudaRoot 'bin\nvcc.exe'
Write-Host "nvcc: $nvcc"
Write-Host "cl:   $((Get-Command cl.exe).Source)"

$fails = @()
foreach ($trial in $trials) {
    $name = "$($trial.Mapping)_$($trial.Config)"
    $exe = Join-Path $OutDir "$name.exe"
    $log = Join-Path $OutDir "$name.build.log"
    $started = Get-Date
    # CCCL needs the standard-conforming preprocessor of MSVC, and can include the Windows
    # headers, whose macros `min` and `max` break `std::min`.
    $build = Invoke-Tool ("`"$nvcc`" -arch=compute_$Arch -code=sm_$Arch -O3 -std=c++17 " +
        "--resource-usage -Xcompiler=/Zc:preprocessor,/utf-8 -DNOMINMAX " +
        "-I `"$PSScriptRoot`" -I `"$OutDir`" " +
        "-I `"$CudaRoot\include\cccl`" $($trial.Defs) -o `"$exe`" `"$PSScriptRoot\$($trial.File)`"")
    $build.Lines | Out-File -LiteralPath $log -Encoding utf8
    $seconds = [int]((Get-Date) - $started).TotalSeconds
    if ($build.Code -ne 0) {
        Write-Host "FAIL $name ($seconds s), exit $($build.Code); see $log"
        $build.Lines | Select-Object -Last 20 | ForEach-Object { Write-Host $_ }
        $fails += $name
        continue
    }
    $regs = ($build.Lines | Select-String -Pattern 'Used (\d+) registers' |
            Select-Object -First 1).Matches[0].Groups[1].Value
    Write-Host "built $name in $seconds s ($regs registers per thread)"
    if (-not $Run) { continue }
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader |
        ForEach-Object { Write-Host "gpu: $_" }
    $widths = $(if ($trial.Config -in $bothWidths) { '' } else { '--widths=32' })
    $timed = Invoke-Tool "`"$exe`" $widths"
    $timed.Lines | Out-File -LiteralPath (Join-Path $OutDir "$name.out") -Encoding utf8
    $timed.Lines | ForEach-Object { Write-Host $_ }
    if ($timed.Code -ne 0) {
        Write-Host "FAIL $name exited $($timed.Code)"
        $fails += $name
    }
    $timed.Lines | Where-Object { $_.StartsWith('row,') } |
        Add-Content -LiteralPath (Join-Path $OutDir 'rows.csv')
}
if ($fails.Count -gt 0) {
    Write-Host "failed: $($fails -join ', ')"
    exit 1
}
Write-Host "done"
