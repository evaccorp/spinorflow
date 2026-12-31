<#
.SYNOPSIS
    SpinorFlow v3 :: Native Windows Build & Full Verification Runner (MSVC + Optional CUDA)

.DESCRIPTION
    Zero-PII, relocatable native Windows build and verification script for SpinorFlow v3.
    Automatically locates Visual Studio 2022 BuildTools/IDE (via vswhere.exe), Python, and
    optional NVIDIA CUDA Toolkit (nvcc.exe), builds both compilers and all C++20/Python/CUDA
    verification suites, and checks release hygiene.

.EXAMPLE
    .\build_win.ps1
    .\build_win.ps1 -Simd AVX512 -RunGpu -CudaArch sm_120a
    .\build_win.ps1 -Clean
#>

[CmdletBinding()]
param(
    [ValidateSet("AVX2", "AVX512")]
    [string]$Simd = "AVX2",
    [string]$CudaArch = "sm_120a",
    [string]$PythonExe = "",
    [string]$GpuCkpt = "",
    [switch]$RunGpu,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$env:PYTHONDONTWRITEBYTECODE = "1"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $RepoRoot "build"

if ($Clean) {
    if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }
    Get-ChildItem -Path $RepoRoot -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "[SpinorFlow v3] Cleaned build/ and __pycache__."
    exit 0
}

function Find-VcVars64 {
    $pf86 = ${env:ProgramFiles(x86)}
    if (-not $pf86) { $pf86 = "C:\Program Files (x86)" }
    $vswhere = Join-Path $pf86 "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($inst) {
            $vc = Join-Path ($inst | Select-Object -First 1) "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $vc) { return $vc }
        }
    }
    foreach ($year in @("2022", "2019")) {
        foreach ($ed in @("BuildTools", "Community", "Professional", "Enterprise")) {
            foreach ($base in @($pf86, $env:ProgramFiles)) {
                if (-not $base) { continue }
                $vc = Join-Path $base "Microsoft Visual Studio\$year\$ed\VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path $vc) { return $vc }
            }
        }
    }
    throw "Visual Studio C++ x64 toolset (vcvars64.bat) not found."
}

function Find-Python([string]$Explicit) {
    if ($Explicit -and (Test-Path $Explicit)) { return $Explicit }
    $parentVenv = Join-Path (Split-Path -Parent $RepoRoot) ".venv\Scripts\python.exe"
    if (Test-Path $parentVenv) { return $parentVenv }
    $localVenv = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $localVenv) { return $localVenv }
    foreach ($cand in @("python", "python3", "py")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    throw "Python 3 executable not found; pass -PythonExe <path>."
}

function Find-Nvcc {
    $cmd = Get-Command nvcc -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    if ($env:CUDA_PATH) {
        $c = Join-Path $env:CUDA_PATH "bin\nvcc.exe"
        if (Test-Path $c) { return $c }
    }
    $cudaRoot = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $cudaRoot) {
        $latest = Get-ChildItem -Path $cudaRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($latest) {
            $c = Join-Path $latest.FullName "bin\nvcc.exe"
            if (Test-Path $c) { return $c }
        }
    }
    return $null
}

$VcVars = Find-VcVars64
$Python = Find-Python $PythonExe
$ArchFlag = if ($Simd -eq "AVX512") { "/arch:AVX512" } else { "/arch:AVX2" }

Push-Location $RepoRoot
try {

Write-Host "================================================================================"
Write-Host "SpinorFlow v3 :: Native Windows Build & Verification ($Simd)"
Write-Host "  Repo   : $RepoRoot"
Write-Host "  MSVC   : $VcVars"
Write-Host "  Python : $Python"
Write-Host "================================================================================"

New-Item -ItemType Directory -Force -Path $BuildDir, "$BuildDir\syn_ckpts", "$BuildDir\syn_v1", "$BuildDir\v1_hdrs", "$BuildDir\v2_hdrs", "$BuildDir\v3_hdrs" | Out-Null

# Helper to invoke a batch script under vcvars64
function Invoke-MsvcBatch([string]$ScriptBody, [string]$Tag) {
    $bat = Join-Path $BuildDir "run_$Tag.bat"
    $content = "@echo off`r`ncall `"$VcVars`" >NUL`r`ncd /d `"$RepoRoot`"`r`n$ScriptBody`r`n"
    Set-Content -Path $bat -Value $content -Encoding ASCII
    & cmd /c $bat
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Tag' failed with exit code $LASTEXITCODE."
    }
}

$CommonCxx = "/nologo /std:c++20 /O2 $ArchFlag /EHsc /W3 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /bigobj /utf-8 /Iinclude /Iinclude\spinorflow"
$V3StandaloneCxx = "/nologo /std:c++20 /O2 $ArchFlag /EHs-c- /GR- /D_HAS_EXCEPTIONS=0 /W3 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /bigobj /utf-8 /Iinclude /Iinclude\spinorflow"

Write-Host "`n[1/7] Building C++20 Compilers (spinor_ir_compiler + spinor_v3_compiler_standalone)..."
Invoke-MsvcBatch @"
cl $CommonCxx tools\spinor_ir_compiler.cpp /Fe:build\spinor_ir_compiler.exe /Fo:build\ || exit /b 1
cl $V3StandaloneCxx /DSPINORFLOW_V3_STANDALONE tools\spinor_ir_compiler.cpp /Fe:build\spinor_v3_compiler_standalone.exe /Fo:build\v3_ || exit /b 1
"@ "compilers"

Write-Host "`n[2/7] Generating deterministic synthetic v1 (.mgv3) & v2 (.ctrl1) checkpoints..."
foreach ($p in @("hex9_f0", "go9_pass", "chess_bil")) {
    & $Python tools\make_synthetic_mgv3.py --preset $p --out "$BuildDir\syn_v1\$p.mgv3"
    if ($LASTEXITCODE -ne 0) { throw "make_synthetic_mgv3 failed for $p" }
    & $Python tools\spinor_codegen_avx2.py --ckpt "$BuildDir\syn_v1\$p.mgv3" --name "synth_$p" --out "$BuildDir\v1_hdrs\synth_${p}_avx2.h"
    if ($LASTEXITCODE -ne 0) { throw "spinor_codegen_avx2 failed for $p" }
}
$CtrlPresets = @(
    "go9_hybrid_32k", "hex9_mobius_32k", "go9_poincare_16k", "chess_poincare_60k",
    "go9_wcycle_l1", "go9_wcycle_l2", "hex9_wcycle_l2", "chess_wcycle_l2_60k",
    "chess_wcycle_l2_256k", "multiscale_1mb_l4", "multiscale_4mb_l6"
)
foreach ($p in $CtrlPresets) {
    & $Python tools\make_synthetic_ctrl1.py --preset $p --out "$BuildDir\syn_ckpts\$p.ctrl1"
    if ($LASTEXITCODE -ne 0) { throw "make_synthetic_ctrl1 failed for $p" }
}

Write-Host "`n[3/7] Compiling v2 (.ctrl1) & v3 (KataHex/S7/S8) AOT AVX2/VNNI + PTX headers..."
$V2Models = @(
    @("hex9_mobius_32k", "v2_hex9_mobius_32k"),
    @("go9_poincare_16k", "v2_go9_poincare_16k"),
    @("go9_wcycle_l2", "v2_go9_wcycle_l2"),
    @("chess_wcycle_l2_60k", "v2_chess_wcycle_l2"),
    @("multiscale_1mb_l4", "v2_multiscale_1mb_l4")
)
foreach ($pair in $V2Models) {
    & "$BuildDir\spinor_ir_compiler.exe" --ckpt "$BuildDir\syn_ckpts\$($pair[0]).ctrl1" --name $pair[1] --out "$BuildDir\v2_hdrs\$($pair[1])_avx2.h"
    if ($LASTEXITCODE -ne 0) { throw "spinor_ir_compiler failed for $($pair[0])" }
}
foreach ($pair in @(@("katahex_128k", "v3_katahex_128k"), @("s7_xaxb_128k", "v3_s7_xaxb_128k"), @("s8_spinorflow_128k", "v3_s8_spinorflow_128k"))) {
    & "$BuildDir\spinor_v3_compiler_standalone.exe" --preset $pair[0] --name $pair[1] --gpu-arch $CudaArch --autotune --emit-avx2 "$BuildDir\v3_hdrs\$($pair[1])_avx2.h" --emit-ptx "$BuildDir\v3_hdrs\$($pair[1])_ptx.cuh" --plan-out "$BuildDir\v3_hdrs\$($pair[1])_plan.json"
    if ($LASTEXITCODE -ne 0) { throw "spinor_v3_compiler_standalone failed for $($pair[0])" }
}
foreach ($pair in @(@("llg_10m_e0", "v3_llg_10m_e0"), @("llg_10m_e2", "v3_llg_10m_e2"), @("llg_10m_e5", "v3_llg_10m_e5"), @("llg_10m_e6", "v3_llg_10m_e6"))) {
    & "$BuildDir\spinor_v3_compiler_standalone.exe" --preset $pair[0] --name $pair[1] --gpu-arch $CudaArch --emit-avx2 "$BuildDir\v3_hdrs\$($pair[1])_avx2.h" --emit-ptx "$BuildDir\v3_hdrs\$($pair[1])_ptx.cuh" --quiet
    if ($LASTEXITCODE -ne 0) { throw "spinor_v3_compiler_standalone failed for $($pair[0])" }
}

Write-Host "`n[4/7] Compiling all C++20 verification suites with MSVC..."
Invoke-MsvcBatch @"
cl $CommonCxx tests\test_turbo_mcts.cpp /Fe:build\test_turbo_mcts.exe /Fo:build\ || exit /b 1
cl $CommonCxx tests\test_chess_bitboard.cpp /Fe:build\test_chess_bitboard.exe /Fo:build\ || exit /b 1
cl $CommonCxx tests\test_go9_solver.cpp /Fe:build\test_go9_solver.exe /Fo:build\ || exit /b 1
cl $CommonCxx tests\test_hex9_solver.cpp /Fe:build\test_hex9_solver.exe /Fo:build\ || exit /b 1
cl $CommonCxx /Ibuild\v1_hdrs tests\test_avx2_codegen.cpp /Fe:build\test_avx2_codegen.exe /Fo:build\ || exit /b 1
cl $CommonCxx tests\test_unified_ir_and_scale.cpp /Fe:build\test_unified_ir_and_scale.exe /Fo:build\ || exit /b 1
cl $CommonCxx /Ibuild\v2_hdrs tests\test_v2_avx2_compiler.cpp /Fe:build\test_v2_avx2_compiler.exe /Fo:build\ || exit /b 1
cl $CommonCxx tests\test_v3_general_fusion.cpp /Fe:build\test_v3_general_fusion.exe /Fo:build\ || exit /b 1
cl $V3StandaloneCxx /Ibuild\v3_hdrs tests\test_v3_standalone_compiler.cpp /Fe:build\test_v3_standalone_compiler.exe /Fo:build\v3t_ || exit /b 1
cl $V3StandaloneCxx /Ibuild\v3_hdrs tests\test_llglab_v3_compiler.cpp /Fe:build\test_llglab_v3_compiler.exe /Fo:build\llgt_ || exit /b 1
"@ "cpp_tests"

Write-Host "`n[5/7] Executing all C++20 CPU verification suites..."
foreach ($t in @("test_turbo_mcts.exe", "test_chess_bitboard.exe", "test_go9_solver.exe", "test_hex9_solver.exe", "test_v3_general_fusion.exe", "test_v3_standalone_compiler.exe", "test_llglab_v3_compiler.exe")) {
    & "$BuildDir\$t"
    if ($LASTEXITCODE -ne 0) { throw "$t failed!" }
}
& "$BuildDir\test_avx2_codegen.exe" --hex9 "$BuildDir\syn_v1\hex9_f0.mgv3" --go9 "$BuildDir\syn_v1\go9_pass.mgv3" --chess "$BuildDir\syn_v1\chess_bil.mgv3"
if ($LASTEXITCODE -ne 0) { throw "test_avx2_codegen.exe failed!" }

& "$BuildDir\test_unified_ir_and_scale.exe" `
    --hybrid "$BuildDir\syn_ckpts\go9_hybrid_32k.ctrl1" `
    --mobius "$BuildDir\syn_ckpts\hex9_mobius_32k.ctrl1" `
    --p16k "$BuildDir\syn_ckpts\go9_poincare_16k.ctrl1" `
    --p60k "$BuildDir\syn_ckpts\chess_poincare_60k.ctrl1" `
    --wc1 "$BuildDir\syn_ckpts\go9_wcycle_l1.ctrl1" `
    --wc2-go "$BuildDir\syn_ckpts\go9_wcycle_l2.ctrl1" `
    --wc2-hex "$BuildDir\syn_ckpts\hex9_wcycle_l2.ctrl1" `
    --wc2-chess "$BuildDir\syn_ckpts\chess_wcycle_l2_60k.ctrl1" `
    --wc2-256k "$BuildDir\syn_ckpts\chess_wcycle_l2_256k.ctrl1" `
    --scale-1mb "$BuildDir\syn_ckpts\multiscale_1mb_l4.ctrl1" `
    --scale-4mb "$BuildDir\syn_ckpts\multiscale_4mb_l6.ctrl1"
if ($LASTEXITCODE -ne 0) { throw "test_unified_ir_and_scale.exe failed!" }

& "$BuildDir\test_v2_avx2_compiler.exe" `
    --mobius "$BuildDir\syn_ckpts\hex9_mobius_32k.ctrl1" `
    --poincare "$BuildDir\syn_ckpts\go9_poincare_16k.ctrl1" `
    --wcycle-go "$BuildDir\syn_ckpts\go9_wcycle_l2.ctrl1" `
    --wcycle-ch "$BuildDir\syn_ckpts\chess_wcycle_l2_60k.ctrl1" `
    --scale-1mb "$BuildDir\syn_ckpts\multiscale_1mb_l4.ctrl1"
if ($LASTEXITCODE -ne 0) { throw "test_v2_avx2_compiler.exe failed!" }

Write-Host "`n[6/7] Executing all Python planner, codegen, autotuner, and hygiene suites..."
Push-Location $RepoRoot
try {
    foreach ($pyt in @(
        "tests\test_v3_fusion_planner.py",
        "tests\test_codegen_smoke.py",
        "tests\test_autotune_cpu.py",
        "tests\test_autotune_v2_cli.py",
        "tests\test_clean_release.py"
    )) {
        Write-Host "  Running $pyt..."
        & $Python $pyt
        if ($LASTEXITCODE -ne 0) { throw "$pyt failed!" }
    }
} finally {
    Pop-Location
}

if ($RunGpu) {
    $Nvcc = Find-Nvcc
    if (-not $Nvcc) { throw "CUDA nvcc.exe not found; cannot run -RunGpu." }
    Write-Host "`n[7/7] Compiling & running Blackwell/CUDA GPU verification ($CudaArch)..."
    & "$BuildDir\spinor_v3_compiler_standalone.exe" --preset katahex_128k --name v3_kata_bw --gpu-arch $CudaArch --autotune --ptx-deq-mode nvfp4 --emit-ptx "$BuildDir\v3_kata_nvfp4.cuh" --quiet
    & "$BuildDir\spinor_v3_compiler_standalone.exe" --preset s8_spinorflow_128k --name v3_s8_nvfp4 --gpu-arch $CudaArch --autotune --ptx-deq-mode nvfp4 --emit-ptx "$BuildDir\v3_s8_nvfp4.cuh" --quiet
    foreach ($spec in @(
        @("llg_10m_e0", "llg_10m_e0_fp32", "fp32"),
        @("llg_10m_e2", "llg_10m_e2_fp32", "fp32"),
        @("llg_10m_e2", "llg_10m_e2_fp16", "fp16"),
        @("llg_10m_e2", "llg_10m_e2_int8", "int8"),
        @("llg_10m_e2", "llg_10m_e2_nvfp4", "nvfp4"),
        @("llg_10m_e5", "llg_10m_e5_fp32", "fp32"),
        @("llg_10m_e5", "llg_10m_e5_int8", "int8"),
        @("llg_10m_e5", "llg_10m_e5_nvfp4", "nvfp4"),
        @("llg_10m_e6", "llg_10m_e6_fp32", "fp32"),
        @("llg_10m_e6", "llg_10m_e6_int8", "int8"),
        @("llg_10m_e6", "llg_10m_e6_nvfp4", "nvfp4"),
        @("llg_40m_e2", "llg_40m_e2_fp32", "fp32"),
        @("llg_40m_e2", "llg_40m_e2_fp16", "fp16"),
        @("llg_40m_e2", "llg_40m_e2_int8", "int8"),
        @("llg_40m_e2", "llg_40m_e2_nvfp4", "nvfp4")
    )) {
        & "$BuildDir\spinor_v3_compiler_standalone.exe" --preset $spec[0] --name $spec[1] --gpu-arch $CudaArch --ptx-deq-mode $spec[2] --emit-ptx "$BuildDir\$($spec[1]).cuh" --quiet
        if ($LASTEXITCODE -ne 0) { throw "LLG PTX emit failed for $($spec[1])" }
    }
    $Gencode = if ($CudaArch -eq "sm_120a") { "-gencode arch=compute_120a,code=sm_120a" } else { "-arch=$CudaArch" }
    $CkptArg = if ($GpuCkpt) { $GpuCkpt } else { "$BuildDir\syn_ckpts\go9_wcycle_l2.ctrl1" }
    Invoke-MsvcBatch @"
echo #include "v3_kata_nvfp4.cuh"> build\kata_nvfp4_check.cu
echo int main(){ v3_kata_bw::ConfigureKernelSmem^<11^>(); return 0; }>> build\kata_nvfp4_check.cu
"$Nvcc" -std=c++20 -O3 $Gencode -Xptxas=-v -Xcompiler "/EHsc /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /utf-8" -Ibuild -Iinclude -Iinclude\spinorflow -c build\kata_nvfp4_check.cu -o build\kata_nvfp4_check.obj || exit /b 1
"$Nvcc" -std=c++20 -O3 $Gencode -Xptxas=-v -DSPINOR_FUSED_ONLY_9X9 -Xcompiler "/EHsc /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /bigobj /utf-8" -Ibuild -Iinclude -Iinclude\spinorflow tests\test_blackwell_sm120_cuda.cu -lcublas -o build\test_blackwell_sm120_cuda.exe || exit /b 1
build\test_blackwell_sm120_cuda.exe --ckpt "$CkptArg" || exit /b 1
"$Nvcc" -std=c++20 -O3 $Gencode -Xptxas=-v -Xcompiler "/EHsc /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /bigobj /utf-8" -Ibuild -Ibuild\v3_hdrs -Iinclude -Iinclude\spinorflow tests\test_llglab_blackwell_sm120_cuda.cu -o build\test_llglab_blackwell_sm120_cuda.exe || exit /b 1
build\test_llglab_blackwell_sm120_cuda.exe || exit /b 1
"@ "gpu_tests"
} else {
    Write-Host "`n[7/7] GPU verification skipped (pass -RunGpu to compile & run CUDA/Blackwell tests)."
}

Write-Host "`n================================================================================"
Write-Host "[ALL SPINORFLOW v3 NATIVE WINDOWS TESTS PASSED!]"
Write-Host "================================================================================"
} finally {
    Pop-Location
}
