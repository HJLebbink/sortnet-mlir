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

function Find-Cuda([string]$Given) {
    if ($Given) {
        $nvcc = Join-Path $Given 'bin\nvcc.exe'
        if (-not (Test-Path $nvcc)) { throw "No nvcc under $Given" }
        return $Given
    }
    $candidates = @()
    if ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH 'bin\nvcc.exe'))) {
        $candidates += $env:CUDA_PATH
    }
    $root = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path $root) {
        $candidates += Get-ChildItem $root -Directory |
            Where-Object { Test-Path (Join-Path $_.FullName 'bin\nvcc.exe') } |
            Sort-Object Name -Descending | Select-Object -ExpandProperty FullName
    }
    if ($candidates.Count -eq 0) { throw "No CUDA toolkit with nvcc.exe was found." }
    return $candidates[0]
}

function Enter-Msvc([string]$SdkVersion) {
    # Enter-Msvc runs the steps of tools/mlir/env.ps1, without the LLVM part. nvcc needs the
    # MSVC host compiler on PATH, and CCCL needs the standard-conforming preprocessor.
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) { throw "No vswhere.exe at $vswhere" }
    $vsPath = & $vswhere -latest -prerelease -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) { throw 'No Visual Studio with the x64 C++ tools found.' }
    $vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'
    if ($SdkVersion) { $vcvars = "$vcvars" + " 10.0.$SdkVersion" }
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
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $lines = @(& cmd /c "$Command 2>&1")
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    return [pscustomobject]@{ Code = $code; Lines = $lines }
}

# A trial is one mapping, one network config, and the source file holding the kernel.
# The name says how many keys the array holds and how many keys one thread holds, so
# the threads per array follow: lanes = n / keys.
$trials = @(
    # Mapping A: one key per thread, one warp per array up to 32 keys.
    [pscustomobject]@{ Mapping = 'a'; Config = 'net_16_k1'; Source = 'data/sort-016.txt'; Lanes = 16; Keys = 1; Widths = '32' }
    [pscustomobject]@{ Mapping = 'a'; Config = 'net_32_k1'; Source = 'data/sort-032.txt'; Lanes = 32; Keys = 1; Widths = '32' }
    [pscustomobject]@{ Mapping = 'a'; Config = 'net_64_k2'; Source = 'matrix:sort-002:32'; Lanes = 32; Keys = 2; Widths = '96' }
    [pscustomobject]@{ Mapping = 'a'; Config = 'net_128_k4'; Source = 'matrix:sort-004:32'; Lanes = 32; Keys = 4; Widths = '32' }
    [pscustomobject]@{ Mapping = 'a'; Config = 'net_256_k8'; Source = 'matrix:sort-008:32'; Lanes = 32; Keys = 8; Widths = '32' }
    # Mapping B: several keys per thread, the matrix construction of design decision D1.
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_16_k2'; Source = 'matrix:sort-002:8'; Lanes = 8; Keys = 2; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_16_k4'; Source = 'matrix:sort-004:4'; Lanes = 4; Keys = 4; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_16_k8'; Source = 'matrix:sort-008:2'; Lanes = 2; Keys = 8; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_16_k16'; Source = 'data/sort-016.txt'; Lanes = 1; Keys = 16; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_32_k2'; Source = 'matrix:sort-002:16'; Lanes = 16; Keys = 2; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_32_k4'; Source = 'matrix:sort-004:8'; Lanes = 8; Keys = 4; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_32_k8'; Source = 'matrix:sort-008:4'; Lanes = 4; Keys = 8; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_32_k16'; Source = 'matrix:sort-016:2'; Lanes = 2; Keys = 16; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_64_k2'; Source = 'matrix:sort-002:32'; Lanes = 32; Keys = 2; Widths = '96' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_64_k4'; Source = 'matrix:sort-004:16'; Lanes = 16; Keys = 4; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_64_k8'; Source = 'matrix:sort-008:8'; Lanes = 8; Keys = 8; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_64_k16'; Source = 'matrix:sort-016:4'; Lanes = 4; Keys = 16; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_128_k4'; Source = 'matrix:sort-004:32'; Lanes = 32; Keys = 4; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_128_k8'; Source = 'matrix:sort-008:16'; Lanes = 16; Keys = 8; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_128_k16'; Source = 'matrix:sort-016:8'; Lanes = 8; Keys = 16; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_256_k8'; Source = 'matrix:sort-008:32'; Lanes = 32; Keys = 8; Widths = '32' }
    [pscustomobject]@{ Mapping = 'b'; Config = 'net_256_k16'; Source = 'matrix:sort-016:16'; Lanes = 16; Keys = 16; Widths = '32' }
)

# Mapping C builds the network from index rules, so the mapping C trials name the size
# alone. The baseline rows name the size alone too.
foreach ($size in 64, 128, 256, 512) {
    $trials += [pscustomobject]@{
        Mapping = 'c'; Config = "bitonic_$size"; Source = ''; Lanes = 0; Keys = 0
        Widths = ($(if ($size -eq 64) { '96' } else { '32' }))
        File = 'map_c.cu'
        Defs = @("-DKEYS_N=$size", "-DTRIAL_LABEL=bitonic_$size")
    }
}
foreach ($size in 16, 32, 64, 128, 256) {
    $trials += [pscustomobject]@{
        Mapping = 'd'; Config = "cub_$size"; Source = ''; Lanes = 0; Keys = 0
        Widths = ($(if ($size -eq 64) { '96' } else { '32' }))
        File = 'baseline_cub.cu'
        Defs = @("-DKEYS_N=$size", "-DTRIAL_LABEL=cub_$size")
    }
}
# Baseline of one thread: a thread holds the whole array in registers of the thread alone
# and sorts the array with a rank sort, so the baseline uses no shuffle and no shared
# memory. The trials time the baseline at 16 keys, and 32 keys shows where the baseline
# stops paying.
foreach ($size in 16, 32) {
    $trials += [pscustomobject]@{
        Mapping = 'b'; Config = "rank_$size"; Source = ''; Lanes = 0; Keys = 0
        Widths = '32'
        File = 'map_b_rank.cu'
        Defs = @("-DKEYS_N=$size", "-DTRIAL_LABEL=rank_$size")
    }
}

function Get-NetworkText([string]$Source) {
    # Returns the lines of one network: a data file, or the matrix construction of one.
    if ($Source.StartsWith('data/')) {
        $path = Join-Path $repo ($Source -replace 'data/', 'data\')
        if (-not (Test-Path $path)) { throw "No network file at $path" }
        return @(Get-Content -LiteralPath $path)
    }
    $parts = $Source -split ':'
    if ($parts.Count -ne 3 -or $parts[0] -ne 'matrix') { throw "Unknown network source $Source" }
    $base = Join-Path $repo "data\$($parts[1]).txt"
    if (-not (Test-Path $base)) { throw "No network file at $base" }
    Push-Location $repo
    $run = Invoke-Tool "cargo xtask network matrix data/$($parts[1]).txt --lanes $($parts[2])"
    Pop-Location
    if ($run.Code -ne 0) {
        throw "cargo xtask network matrix $Source failed with $($run.Code): $($run.Lines -join ' / ')"
    }
    if ($run.Lines.Count -lt 2) { throw "cargo xtask network matrix $Source returned no layers" }
    return $run.Lines
}

function Get-Layers([string]$Source) {
    # Reads the layers of a network file, dropping the header comment.
    $layers = @()
    foreach ($line in (Get-NetworkText $Source)) {
        $text = $line.Trim()
        if ($text -eq '' -or $text.StartsWith('#')) { continue }
        $pairs = @()
        foreach ($match in [regex]::Matches($text, '\(\s*(\d+)\s*,\s*(\d+)\s*\)')) {
            $pairs += [pscustomobject]@{ Low = [int]$match.Groups[1].Value; High = [int]$match.Groups[2].Value }
        }
        if ($pairs.Count -gt 0) { $layers += ,$pairs }
    }
    return ,$layers
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$generated = Join-Path $OutDir 'networks.gen.cuh'

$body = [System.Text.StringBuilder]::new()
[void]$body.AppendLine('// networks.gen.cuh holds the compare lists of the CUDA mapping trials as C++ types.')
[void]$body.AppendLine('// research/cuda/build.ps1 writes this file from the network files in data/ and from')
[void]$body.AppendLine('// cargo xtask network matrix. The generator owns it, so a change belongs there.')
[void]$body.AppendLine('#ifndef SORTNET_CUDA_NETWORKS_GEN_CUH')
[void]$body.AppendLine('#define SORTNET_CUDA_NETWORKS_GEN_CUH')
[void]$body.AppendLine('#include "net.cuh"')

$built = @()
$seen = @{}
foreach ($trial in $trials) {
    if ($Only -and $trial.Config -notlike "*$Only*") { continue }
    $built += $trial
    if (-not $trial.Source) { continue }
    if ($seen.ContainsKey($trial.Config)) { continue }
    $seen[$trial.Config] = $true
    $layers = Get-Layers $trial.Source
    $count = ($layers | ForEach-Object { $_.Count } | Measure-Object -Sum).Sum
    $n = $trial.Lanes * $trial.Keys
    [void]$body.AppendLine()
    [void]$body.AppendLine("// $($trial.Config): $n keys, $($trial.Lanes) threads per array, $count compare-exchanges,")
    [void]$body.AppendLine("// $($layers.Count) layers. Source: $($trial.Source).")
    [void]$body.AppendLine("struct $($trial.Config)_t {")
    [void]$body.AppendLine("  static constexpr int n = $n;")
    [void]$body.AppendLine("  static constexpr int lanes = $($trial.Lanes);")
    [void]$body.AppendLine("  static constexpr int keys = $($trial.Keys);")
    [void]$body.AppendLine("  static constexpr int count = $count;")
    [void]$body.AppendLine("  static constexpr int layers = $($layers.Count);")
    [void]$body.AppendLine('  template <typename Key>')
    [void]$body.AppendLine('  __device__ __forceinline__ static void apply(Key (&v)[keys], int lane) {')
    $layerIndex = 0
    foreach ($layer in $layers) {
        [void]$body.AppendLine("    // layer $layerIndex")
        foreach ($pair in $layer) {
            [void]$body.AppendLine("    ce_key<Key, lanes, keys, $($pair.Low), $($pair.High)>(v, lane);")
        }
        $layerIndex++
    }
    [void]$body.AppendLine('  }')
    [void]$body.AppendLine('};')
    # The block kernel of mapping A reads the layers of the list from memory, together with
    # one flag per layer that says whether a compare of the layer reaches across a warp
    # boundary.
    [void]$body.AppendLine("inline constexpr Ce $($trial.Config)_list[] = {")
    $line = '  '
    $layerIndex = 0
    foreach ($layer in $layers) {
        foreach ($pair in $layer) {
            $line += "{ $($pair.Low), $($pair.High), $layerIndex },"
            if ($line.Length -gt 92) {
                [void]$body.AppendLine($line)
                $line = '  '
            }
        }
        $layerIndex++
    }
    if ($line.Trim().Length -gt 2) { [void]$body.AppendLine($line) }
    [void]$body.AppendLine('};')
    $cross = @($layers | ForEach-Object {
            $flag = 0
            foreach ($pair in $_) {
                $lowWarp = [int][Math]::Floor($pair.Low / $trial.Lanes)
                $highWarp = [int][Math]::Floor($pair.High / $trial.Lanes)
                if ($lowWarp -ne $highWarp) { $flag = 1 }
            }
            $flag
        })
    [void]$body.AppendLine("inline constexpr uint8_t $($trial.Config)_cross[] = {")
    [void]$body.AppendLine('  ' + ($cross -join ', ') + ',')
    [void]$body.AppendLine('};')
}
[void]$body.AppendLine()
[void]$body.AppendLine('#endif  // SORTNET_CUDA_NETWORKS_GEN_CUH')
Set-Content -LiteralPath $generated -Value $body.ToString() -Encoding utf8 -NoNewline
Write-Host "wrote $generated ($($built.Count) configs)"

if ($GenerateOnly) { return }

$CudaRoot = Find-Cuda $CudaRoot
Enter-Msvc ''
$nvcc = Join-Path $CudaRoot 'bin\nvcc.exe'
Write-Host "nvcc: $nvcc"
Write-Host "cl:   $((Get-Command cl.exe).Source)"

$csv = Join-Path $OutDir 'rows.csv'
$fails = @()
foreach ($trial in $built) {
    if ($Only -and $trial.Config -notlike "*$Only*") { continue }
    $name = "$($trial.Mapping)_$($trial.Config)"
    $exe = Join-Path $OutDir "$name.exe"
    $log = Join-Path $OutDir "$name.build.log"
    $file = $(if ($trial.File) { $trial.File } else { "map_$($trial.Mapping).cu" })
    $defs = $(if ($trial.Defs) { @($trial.Defs) } else { @("-DNET_CASE=$($trial.Config)") })
    $source = Join-Path $PSScriptRoot $file
    $cccl = Join-Path $CudaRoot 'include\cccl'
    $flags = @(
        "-arch=compute_$Arch", "-code=sm_$Arch", '-O3', '-std=c++17', '--resource-usage',
        '-Xcompiler=/Zc:preprocessor,/utf-8',
        '-I', "`"$PSScriptRoot`"", '-I', "`"$OutDir`"", '-I', "`"$cccl`""
    ) + $defs + @('-o', "`"$exe`"", "`"$source`"")
    $started = Get-Date
    $nvcc_run = Invoke-Tool "`"$nvcc`" $($flags -join ' ')"
    $code = $nvcc_run.Code
    $nvcc_run.Lines | Out-File -LiteralPath $log -Encoding utf8
    $seconds = [int]((Get-Date) - $started).TotalSeconds
    if ($code -ne 0 -or -not (Test-Path $exe)) {
        Write-Host "FAIL $name ($seconds s), exit $code; see $log"
        $nvcc_run.Lines | Select-Object -Last 20 | ForEach-Object { Write-Host $_ }
        $fails += $name
        continue
    }
    $regs = ($nvcc_run.Lines | Select-String -Pattern 'Used (\d+) registers' -List |
            Select-Object -First 1).Matches[0].Groups[1].Value
    Write-Host "built $name in $seconds s ($regs registers per thread)"
    if ($Run) {
        nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader |
            ForEach-Object { Write-Host "gpu: $_" }
        $timed = Invoke-Tool "`"$exe`" --widths=$($trial.Widths)"
        $timed.Lines | Out-File -LiteralPath "$OutDir\$name.out" -Encoding utf8
        $timed.Lines | ForEach-Object { Write-Host $_ }
        if ($timed.Code -ne 0) {
            Write-Host "FAIL $name exited $($timed.Code)"
            $fails += $name
        }
        $timed.Lines | Where-Object { $_.StartsWith('row,') } |
            ForEach-Object { Add-Content -LiteralPath $csv -Value $_ }
    }
}
if ($fails.Count -gt 0) {
    Write-Host "failed: $($fails -join ', ')"
    exit 1
}
Write-Host "done"
