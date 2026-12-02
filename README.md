# Ascend C Kernels on Ascend 910B — 2026 Ascend Cuihuo Action (淬火行动) Shanghai Operator Hackathon

English | [中文](README.zh-CN.md)

Solutions for the [2026 Ascend Cuihuo Action (淬火行动) Flagship Summit — Shanghai Operator Hackathon](https://gitcode.com/org/CANN/discussions/382) ([CANNJudge contest](https://cannjudge.cn/ascend_sh/ascend_hackathon)): theory 100/100, Softmax 3/51, QuantBatchMatmulV3Pertoken 4/57, AddRmsNormQwen3 9/67 with tied #1 on case 11, and AddLora 4.77× speedup via single-launch `__mix__(1,2)` dual-cube fusion. This repository holds the submitted direct-invoke Ascend C kernels, step-by-step profiling notes, and hardware-boundary experiments on a single Ascend 910B (`dav-2201` / CANN 9.1.0; dev 910B4 with 20 AIC + 40 AIV, judge 910B2 with 24 AIC + 48 AIV).

> **Ascend 910B quick map for CUDA/GPU readers**: **AIC** = Cube (matrix) cores; **AIV** = Vector cores (`__mix__(1,2)` launches 1 AIC paired with 2 AIVs in one kernel); **UB** = per-core Unified Buffer SRAM (192 KB); **L0C** = matrix accumulator buffer; **MTE2 / MTE3** = GM↔UB DMA load/store pipes; **FFTS** = hardware cross-core sync barrier.

## Kernel Overview

| Kernel | Core Type & Workload | Main Optimization | Key Measured Gain (910B4) | Code & Notes |
| --- | --- | --- | --- | --- |
| Softmax | AIV (`__vector__`) · 1D–8D arbitrary-axis Softmax | Tail-axis online Softmax + unaligned narrow-column dispatch | `[256, 33] dim=0 fp32`: `21.55 → 9.83 μs` (**2.19×**) | [kernel.asc](01-softmax/kernel.asc) · [notes (zh)](01-softmax/优化说明.md) |
| QuantBatchMatmulV3Pertoken | AIC + `__mix__(1,2)` · W8A8 per-token quantized GEMM | Zero-cost degenerate-dim transpose normalization + fused / split-K dispatch | `2048×1×2048`: `1136 → 33 μs` (**34×**); `1×1×8192`: `271 → 10.4 μs` (**26×**) | [kernel.asc](02-quantbmm/kernel.asc) · [notes (zh)](02-quantbmm/优化说明.md) |
| AddLora | `__mix__(1,2)` · Multi-tenant two-stage LoRA fusion | Single-launch dual-cube fusion + FFTS sync + AIV copy overlap + L0C double buffering | `B=128, H1=H2=4096, R=64`: `154.86 → 32.44 μs` (**4.77×**) | [kernel.asc](03-addlora/kernel.asc) · [notes (zh)](03-addlora/优化说明.md) |
| AddRmsNormQwen3 | AIV (`__vector__`) · Qwen3 FP32 residual add + RMSNorm | Zero scalar sync + raw UB bank-conflict solver + 3-pipe overlap + tiny-shape kernel | `4096×8`: `27.79 → 5.02 μs` (**5.54×**); judge case 11 `12.097 μs` | [kernel.asc](04-addrmsnorm/kernel.asc) · [notes (zh)](04-addrmsnorm/优化说明.md) |

## Kernel Architecture & Optimizations

### 1. Softmax

- **Workload & multi-path dispatch**: Numerically stable Softmax over 1D–8D dynamic shapes and arbitrary reduction axes including negative dims (`fp32` / `fp16` / `bf16`, reducing in FP32). The host dispatches by axis position and length across dedicated kernels (`softmax_tiny`, `softmax_short`, `softmax_rowb`, `softmax_long` 1.5-pass online Softmax, and `softmax_col`).
- **Unaligned narrow-column speedup**: Rewrote strided loading and core partitioning for non-contiguous narrow columns whose inner stride is not 32-byte aligned (such as `outer=1, inner=33`). On 910B4 `msprof` against [kernel-v2.asc](01-softmax/kernel-v2.asc), `[256, 33] dim=0 fp32` drops from `21.55 μs` to `9.83 μs` (**2.19×**), and `[512, 128] dim=0 fp32` drops from `9.14 μs` to `7.80 μs` (17% faster).
- **Measured limits**: Shrinking the long-axis tile (`CHUNK_HALF` from `8192` to `4096`) adds an extra memory pass above 32,768 elements, regressing `[1, 65536] dim=-1 fp32` by 45% (`12.96 → 18.76 μs`). Core-split thresholds also shift between 40 AIV (910B4) and 48 AIV (910B2), causing regressions on some unaligned column shapes on 910B2. Details in [01-softmax/优化说明.md](01-softmax/优化说明.md).

### 2. QuantBatchMatmulV3Pertoken

- **Workload & topology**: W8A8 per-token dynamic quantized GEMM (INT8 Cube multiply, INT32 accumulation, FP32 per-token and per-channel dequantization, FP16 output). Small and medium shapes run fused `__mix__(1,2)` kernels (`q_plain_00`, `q4_wave_wide`; `16×32×16` runs in `7.54 μs` with no separate pack kernel), while large-K skinny shapes use a two-kernel split-K path (`q_split_cube` + `q_split_scale`, where Cube accounts for 80.5% on `16×16×4096`).
- **Zero-cost degenerate-dimension fix**: `[X][1]` and `[1][X]` are identical bytes in memory, yet Cube `ND→NZ` fractal DMA degrades to one descriptor per element whenever the inner dimension is below 32 bytes (1 INT8 fractal). Three host lines normalize effective transpose flags (`taEff` / `tbEff`) across tiling and specialized kernels. On 910B4 `build-dyn` device timing vs unnormalized flags, `2048×1×2048` drops from `1136 μs` to `33 μs` (**34×**) and `1×1×8192` drops from `271 μs` to `10.4 μs` (**26×**).
- **Hardware boundaries**: For `2 ≤ N < 32`, padding B to 32 columns via `aclrtMemsetAsync` + `aclrtMemcpy2dAsync` degrades `16×16×4096` from `62 μs` to `11923 μs` due to per-row DMA descriptors. Under `ASCENDC_CUBE_ONLY`, the 5th argument of `SetOrgShape` (`orgKc`) has no effect, so the accumulator workspace must use a 32-column stride and pass that stride explicitly to the dequant kernel. Details in [02-quantbmm/优化说明.md](02-quantbmm/优化说明.md).

### 3. AddLora

- **Single-launch `__mix__(1,2)` dual-cube fusion**: Multi-tenant LoRA computes two dynamic matmuls (`A@x` and `B@h`) grouped by `indices`, while preserving missed rows and zero-tolerance edge cases (`scale==0`, out-of-range negative indices, unaligned offsets) bit-for-bit. `add_lora_fused_dual_cube_mix_kernel` fuses index grouping, Stage 1, per-row power-of-2 lossless scaling (preventing FP16 overflow), Stage 2, and a double-buffered epilogue into one launch synchronized by hardware FFTS barriers, removing 4 launch gaps.
- **Heterogeneous overlap & on-chip pipelining**: After Barrier 1, idle AIV cores copy missed rows and hit-row left/right slices concurrently with AIC Stage 1/2 execution, hiding `6–12 μs` of copy latency. Stage 2 dynamically selects large tiles (`<64,128,64>`, `<32,128,128>`, `<16,64,128>`, `<16,128,128>`) to cut weight traffic 2–4×, double-buffers `L0C` to overlap `Mmad` and `Fixpipe`, and bypasses `Nd2Nz` with linear `DataCopy` when `R=16`.
- **Measured speedup & open bottleneck**: On 910B4 `msprof` (20 AIC) against the prior baseline (`d4cd2d5b`), `B=128, H1=4096, H2=4096, R=64, W=4` drops from `154.86 μs` to `32.44 μs` (**4.77×**), and `noA-mid` (`B=64, H2=512, R=512`) drops from `79.18 μs` to `18.80 μs` (**4.21×**). Large-batch cases still trail the fastest judge times by `1.98×–4.94×`, bounded by post-grouping load balance and keeping Stage 1→2 intermediates on chip. Details in [03-addlora/优化说明.md](03-addlora/优化说明.md).

### 4. AddRmsNormQwen3

- **Pure vector entry & zero scalar sync**: Fuses Qwen3 FP32 residual addition and RMSNorm (`bf16` I/O, `fp32` residual sum and `rstd`, 2D–4D shapes with inner dim `[1, 4096]` including primes). Because this kernel is HBM bandwidth-bound, performance depends on cutting launch, sync, and SRAM overhead. Switching to `extern "C" __global__ __vector__` (since `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` is ignored in `LANGUAGES ASC` direct-invoke builds) skips AIC wakeup and saves `0.60–0.81 μs` on 8 tiny cases. Replacing per-row `GetValue` + `V_S`/`S_V` syncs (~20 μs on large shapes) with `WholeReduceSum + Brcb` removes scalar-vector round-trips completely.
- **Raw UB layout & exact bank-conflict solver**: Bypasses `TQue`/`TPipe` queue overhead and manages 188 KB of UB manually. On the host, `BuildUbLayout` solves buffer offsets modulo both 1536 B (48 UB banks) and 512 B (16 bank groups) to prevent bank-group arbitration stalls, and passes precomputed parameters by value in a 76-byte struct for zero scalar division on device.
- **Three-pipe overlap & tiny-shape specialization**: [kernel-ag-v4.asc](04-addrmsnorm/kernel-ag-v4.asc) splits `MTE3_MTE2` and `MTE2_V` hardware events so residual `x` writeback releases the input slot to prefetch the next tile while `y` writes out, and widens single-tile rescue (`8192×16` drops from `9.16 μs` to `6.64 μs` vs `v32`, **1.38×**). [kernel.asc](04-addrmsnorm/kernel.asc) adds single-core fast entries (`add_rms_norm_qwen3_tiny_fast` / `tiny_gen`, 20-byte args, static UB layout) for `elems <= 1024 && rows <= 32`, cutting `512×2` by **71.0%** vs `v32`. Combined with `cols % 8 == 0` contiguous loads and proportional core scaling, 910B4 `msprof` cuts `4096×8` from `27.79 μs` to `5.02 μs` (**5.54×** vs `v22`), and 910B2 judge case 11 reaches `12.097 μs`. Details in [04-addrmsnorm/README.md](04-addrmsnorm/README.md) and [04-addrmsnorm/优化说明.md](04-addrmsnorm/优化说明.md).

## Cross-Kernel Ascend 910B Findings

1. **Direct-invoke mixed-core constraints**: `REGIST_MATMUL_OBJ` hangs during KFC handshake in direct-invoke projects, and 910B has `ifSupportL0CToUB = false` (Fixpipe cannot write L0C directly to UB). AIC/AIV fusion requires explicit `__mix__(1,2)` kernels with hardware FFTS barriers.
2. **`Rsqrt` precision boundary**: On 910B hardware, `Rsqrt` exhibits `1.86e-3–1.98e-3` relative error—two orders of magnitude looser than `rstd` tolerance (`rtol = 1.53e-5`). Accuracy-sensitive norms must keep `Sqrt + Div`.
3. **GM alignment & DMA degradation**: 32B-aligned GM→UB transfers drop as low as ~70% of 512B-aligned bandwidth. Inner dimensions under 32 bytes in `ND→NZ` transfers and short-row `aclrtMemcpy2dAsync` calls degrade to per-element or per-row DMA descriptors; group rows to 512B boundaries or normalize degenerate dims instead.
4. **Core-count portability across SKUs**: 910B4 (20 AIC / 40 AIV) and 910B2 (24 AIC / 48 AIV) differ in core counts, and `availableCoreNum` reports AIC count for `quantbmmv3p` vs AIV count for the other three kernels. Express tiling and core-split thresholds as fractions of `availableCoreNum`.
5. **Device profiling & ACL memory lifecycle**: Synchronous host timing adds ~`10 μs` floor noise plus `30–35 μs` per round of `aclrtMalloc`/`aclrtFree`, so A/B comparisons must use `msprof` `Task Duration`. Temporary device buffers must be freed after `aclrtSynchronizeStream` within the same round; caching pointers in `static` variables fails profiling validation (`ProfileError`).

Hardware parameters, direct-invoke signatures, and container workarounds are documented in [平台与环境.md](平台与环境.md).

## Repository Layout

```text
01-softmax/      题目.md  kernel.asc (final)  kernel-v2.asc (baseline)  优化说明.md
02-quantbmm/     题目.md  kernel.asc  优化说明.md
03-addlora/      题目.md  kernel.asc  kernel-safe.asc (zero-malloc fallback)  优化说明.md
04-addrmsnorm/   README.md  题目.md  kernel.asc  kernel-ag-v4.asc  kernel-v32.asc  优化说明.md
05-kntest1/      README.md (theory quiz metadata, 100/100, no code artifact)
平台与环境.md     Hardware specs, direct-invoke syntax, container & profiling rules (zh)
```

Each `题目.md` records the specification, shape/precision constraints, kernel contract, and `reference.py`; each `优化说明.md` logs bottlenecks, measured device timings, and reverted experiments.

## Local Build & Profiling

Directories contain only the kernel source without the competition `starter_project.zip`. Drop the target `kernel.asc` into the direct-invoke starter project and run:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh npu

# Measure device Task Duration (see op_summary_*.csv)
msprof --application="./sample 0" --output=./po --ai-core=on --aicpu=off
```

Author: [liangyue.site](https://liangyue.site)
