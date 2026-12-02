# 昇腾「淬火行动」旗舰峰会（上海专场）· 算子黑客松 — Ascend C 算子实现

[English](README.md) | 中文

2026 [昇腾「淬火行动」旗舰峰会（上海专场）· 算子黑客松大赛](https://gitcode.com/org/CANN/discussions/382)（[CANNJudge 赛题入口](https://cannjudge.cn/ascend_sh/ascend_hackathon)）参赛实现：理论 100/100，Softmax 3/51，QuantBatchMatmulV3Pertoken 4/57，AddRmsNormQwen3 9/67 且测试点 11 并列第 1，AddLora 单次 `__mix__(1,2)` 双级 Cube 融合加速 4.77×。本仓库收录全部 4 道 Ascend C Kernel 直调算子的提交源码、逐版性能剖析与硬件边界实验，运行环境为单卡昇腾 910B（`dav-2201` / CANN 9.1.0；开发机 910B4 20 AIC / 40 AIV，评测机 910B2 24 AIC / 48 AIV）。

> **昇腾 910B 硬件术语速查（对照 CUDA/GPU）**：**AIC** = 矩阵计算核（类似 Tensor Core）；**AIV** = 向量计算核（`__mix__(1,2)` 在单次启动内绑定 1 个 AIC 与 2 个 AIV）；**UB** = 每核 192 KB 片上高速缓存（类似 Shared Memory）；**L0C** = 矩阵累加缓存；**MTE2 / MTE3** = 显存与片上缓存之间的搬入/搬出引擎；**FFTS** = 跨核硬件同步屏障。

## 算子与实测总览

| 算子 | 核类型与计算模式 | 核心优化机制 | 关键实测收益（910B4） | 源码与记录 |
| --- | --- | --- | --- | --- |
| Softmax | 纯 AIV `__vector__` · 1D–8D 任意轴归一化 | 尾轴单趟 Online Softmax + 非对齐窄列分核 | `[256, 33] dim=0 fp32`：`21.55 → 9.83 μs`（**2.19×**） | [kernel.asc](01-softmax/kernel.asc) · [记录](01-softmax/优化说明.md) |
| QuantBatchMatmulV3Pertoken | AIC + `__mix__(1,2)` · W8A8 Per-Token 动态量化矩阵乘 | 退化维转置归一化 + 单核融合 / split-K 分流 | `2048×1×2048`：`1136 → 33 μs`（**34×**）；`1×1×8192`：`271 → 10.4 μs`（**26×**） | [kernel.asc](02-quantbmm/kernel.asc) · [记录](02-quantbmm/优化说明.md) |
| AddLora | `__mix__(1,2)` 混核 · 多租户动态分组双级 LoRA 融合 | 单次启动双级 Cube 融合 + FFTS 同步 + AIV 旁路掩盖 + L0C 双缓冲 | `B=128, H1=H2=4096, R=64`：`154.86 → 32.44 μs`（**4.77×**） | [kernel.asc](03-addlora/kernel.asc) · [记录](03-addlora/优化说明.md) |
| AddRmsNormQwen3 | 纯 AIV `__vector__` · Qwen3 FP32 残差相加 + RMSNorm | 零标量同步 + 零 `TQue` 裸 UB Bank 求解 + 三流水重叠 + 极小核 | `4096×8`：`27.79 → 5.02 μs`（**5.54×**）；评测机点 11 `12.097 μs` | [kernel.asc](04-addrmsnorm/kernel.asc) · [记录](04-addrmsnorm/优化说明.md) |

## 核心实现与优化技术

### 1. Softmax

- **计算形态与多路径分派**：支持 1D–8D 动态 shape、沿任意维度（含负轴）计算的数值稳定 Softmax（`fp32` / `fp16` / `bf16`，低精度输入在 FP32 域归约）。Host 侧按归约轴位置与长度分派至极小、短行、批行、长行（1.5 趟 Online Softmax）与列向非连续核函数（`softmax_tiny` / `softmax_short` / `softmax_rowb` / `softmax_long` / `softmax_col` 等）。
- **窄列非对齐优化**：针对内层步长非 32 字节整倍的非尾轴窄列场景（如 `outer=1, inner=33`），重构跨步搬运与分核策略。在 910B4 上以 `msprof` 对比 [kernel-v2.asc](01-softmax/kernel-v2.asc) 基线，`[256, 33] dim=0 fp32` 从 `21.55 μs` 降至 `9.83 μs`（**2.19×**），`[512, 128] dim=0 fp32` 从 `9.14 μs` 降至 `7.80 μs`（快 17%）。
- **退化定位与边界**：长轴切块过小（`CHUNK_HALF` 从 `8192` 缩至 `4096`）会在 32768 以上长度多出一轮搬运，导致 `[1, 65536] dim=-1 fp32` 退化 45%（`12.96 → 18.76 μs`）。910B4（40 AIV）与 910B2（48 AIV）的分核临界点偏移，使部分非对齐列向形状在 48 核下出现回退。详见 [01-softmax/优化说明.md](01-softmax/优化说明.md)。

### 2. QuantBatchMatmulV3Pertoken

- **计算形态与多路径拓扑**：W8A8 Per-Token 动态量化矩阵乘（INT8 进 Cube 计算、INT32 累加、FP32 双轴反量化、FP16 输出）。小中形状走 `__mix__(1,2)` 单核融合路径（`q_plain_00` / `q4_wave_wide`，`16×32×16` 单核 `7.54 μs`，免去独立 pack 核开销），大 K 瘦形状走 split-K 双核路径（`q_split_cube` + `q_split_scale`，`16×16×4096` 中 Cube 占 80.5%）。
- **退化维零成本归一化**：`[X][1]` 与 `[1][X]` 在内存中字节相同，但 Cube 的 `ND→NZ`（普通行主序转分形块）搬运在内层维小于 1 个 INT8 fractal（32 字节）时会退化为逐元素 DMA 描述符。Host 侧用三行规则统一重写有效转置标志 `taEff` / `tbEff` 并联动 tiling 与特化核分派。910B4 `build-dyn` 设备口径对比未归一化标志，`2048×1×2048` 从 `1136 μs` 降至 `33 μs`（**34×**），`1×1×8192` 从 `271 μs` 降至 `10.4 μs`（**26×**）。
- **硬件边界实测**：`2 ≤ N < 32` 需将 B 矩阵补齐至 32 列，实测 `aclrtMemsetAsync` + `aclrtMemcpy2dAsync` 因逐行 DMA 描述符使 `16×16×4096` 从 `62 μs` 退化至 `11923 μs`。`SetOrgShape` 第五参 `orgKc` 在 `ASCENDC_CUBE_ONLY` 下实测不生效，需让累加工作区统一按 32 列距对齐并在反量化核内显式传参读取。详见 [02-quantbmm/优化说明.md](02-quantbmm/优化说明.md)。

### 3. AddLora

- **单次 `__mix__(1,2)` 双级 Cube 融合**：按 `indices` 动态分组执行两级 LoRA 矩阵乘（`A@x` 与 `B@h`），并对未命中行及零容差边界（`scale==0`、负索引、非对齐 offset）逐位保持原值。终版 `add_lora_fused_dual_cube_mix_kernel` 将索引分组、Stage 1、按行 2 次幂无损缩放（防 FP16 溢出）、Stage 2 与双缓冲 Epilogue 融为单次启动，用硬件 FFTS 屏障消除 4 次启动间隔。
- **异构并行与片上流水**：将命中行的左右切片拷贝与未命中行整行拷贝安排在 Barrier 1 之后，由空闲 AIV 与 AIC 的 Stage 1 / Stage 2 完全重叠，隐藏 `6–12 μs` 拷贝开销。Stage 2 动态派发 `<64,128,64>` / `<32,128,128>` / `<16,64,128>` / `<16,128,128>` 大 Tile 降低权重访存 2–4×，配 `L0C` 双缓冲重叠矩阵乘（`Mmad`）与写出（`Fixpipe`），`R=16` 时绕过 `Nd2Nz` 改用线性 `DataCopy`。
- **实测对比与瓶颈定位**：910B4 `msprof`（20 AIC）对比原有基线（md5 `d4cd2d5b`），`B=128, H1=4096, H2=4096, R=64, W=4` 从 `154.86 μs` 降至 `32.44 μs`（**4.77×**），`noA-mid`（`B=64, H2=512, R=512`）从 `79.18 μs` 降至 `18.80 μs`（**4.21×**）。大 Batch 场景相对评测机最优仍有 `1.98×–4.94×` 差距，瓶颈在按 `indices` 重排后的负载均衡和两级矩阵乘中间结果的片上驻留。详见 [03-addlora/优化说明.md](03-addlora/优化说明.md)。

### 4. AddRmsNormQwen3

- **纯矢量入口与零标量同步**：融合 Qwen3 的 FP32 精确残差相加与 RMSNorm（`bf16` 输入输出、`fp32` 残差累加与 `rstd`，支持 2D–4D 及 `[1, 4096]` 任意末维含质数维）。该算子受限于显存带宽，核心是消除启动与同步开销：直调工程下用 `extern "C" __global__ __vector__` 替代无效的 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，跳过 AIC 唤醒与两波拆核，8 个极小点各省 `0.60–0.81 μs`；用 `WholeReduceSum`（向量归约求和）+ `Brcb`（广播）彻底移除 `GetValue` 与向量-标量同步（初版每行两次同步在大用例占 `20 μs` 量级）。
- **零 `TQue` 裸 UB 调度与精确 Bank 求解**：绕开 Ascend C 标准队列 `TQue`/`TPipe` 的同步开销，手管 188 KB UB 布局。Host 侧 `BuildUbLayout` 按 1536B（48 Bank）与 512B（16 Bank Group）双周期求解缓冲区偏移，消除片上内存 Bank Group 仲裁冲突，并通过 76 字节紧凑结构体按值下发全部预计算参数，实现核内零标量除法。
- **三流水真重叠与多档特化**：并列终版 [kernel-ag-v4.asc](04-addrmsnorm/kernel-ag-v4.asc) 拆分 `MTE3_MTE2` 与 `MTE2_V` 硬事件，使残差 `x` 写回完成后立即释放输入槽预取下一 tile，与当前 tile 的 `y` 写回并行，并扩充单 tile 拯救范围（`8192×16` 对比 `v32` 从 `9.16 μs` 降至 `6.64 μs`，**1.38×**）。终版 [kernel.asc](04-addrmsnorm/kernel.asc) 对 `elems <= 1024 && rows <= 32` 新增单核专用入口（`add_rms_norm_qwen3_tiny_fast` / `tiny_gen`，20 字节参数、静态 UB 布局），`512×2` 较 `v32` 快 **71.0%**。结合 `cols % 8 == 0` 连续搬运与按 `availCores` 比例分核，910B4 `msprof` 实测 `4096×8` 从 `27.79 μs` 降至 `5.02 μs`（**5.54×**，对比 `v22`），评测机 910B2 测试点 11 达 `12.097 μs`。详见 [04-addrmsnorm/README.md](04-addrmsnorm/README.md) 与 [04-addrmsnorm/优化说明.md](04-addrmsnorm/优化说明.md)。

## 昇腾 910B 跨算子工程发现

1. **混核与片上通路约束**：Kernel 直调工程下 `REGIST_MATMUL_OBJ` 会触发 KFC 握手挂死，且 910B 的 `ifSupportL0CToUB = false` 不支持 Fixpipe 从 L0C 直写 UB；AIC/AIV 融合需显式使用 `__mix__(1,2)` 与硬件 FFTS 屏障。
2. **指令精度边界**：910B 真机实测 `Rsqrt` 相对误差为 `1.86e-3–1.98e-3`，高于 `rstd` 容差（`rtol = 1.53e-5`）两个数量级；精度敏感路径需保留 `Sqrt + Div`。
3. **GM 对齐与 DMA 退化**：GM→UB 搬运在 32B 对齐下最差带宽仅约 512B 对齐的 70%；内层维小于 32B 的 `ND→NZ` 搬运及短行 `aclrtMemcpy2dAsync` 会退化为逐元素或逐行 DMA 描述符，需通过按行分组对齐或退化维转置归一化规避。
4. **跨核数型号的可移植分核**：不同 910B 型号核数不同（910B4 为 20 AIC / 40 AIV，910B2 为 24 AIC / 48 AIV），且 `availableCoreNum` 来源随算子类型变化（`quantbmmv3p` 取 AIC 数，其余三题取 AIV 数），分核与单块阈值需按比例计算而非硬编码。
5. **设备侧 Profiling 与 ACL 生命周期**：单次同步调用自带约 `10 μs` host 底噪，每轮 `aclrtMalloc`/`aclrtFree` 再增 `30–35 μs`，A/B 对比必须以 `msprof` 的 `Task Duration` 为准；临时显存需在同轮 `aclrtSynchronizeStream` 后释放，跨轮 `static` 缓存指针会在 profiling 资源校验阶段报 `ProfileError`。

更多容器环境、编译契约与调试说明见 [平台与环境.md](平台与环境.md)。

## 仓库结构

```text
01-softmax/      题目.md  kernel.asc（终版）  kernel-v2.asc（对比基线）  优化说明.md
02-quantbmm/     题目.md  kernel.asc  优化说明.md
03-addlora/      题目.md  kernel.asc  kernel-safe.asc（零 malloc 保底版）  优化说明.md
04-addrmsnorm/   README.md  题目.md  kernel.asc  kernel-ag-v4.asc  kernel-v32.asc  优化说明.md
05-kntest1/      README.md（理论题元信息，满分，无源码产物）
平台与环境.md     硬件参数、直调入口写法、容器排错与平台校验规则
```

`题目.md` 包含数学语义、形状约束、精度判定表、核函数入口契约与参考 `reference.py`；`优化说明.md` 记录逐版瓶颈诊断、真机实测数据与回退原因。

## 本地验证与 Profiling

各目录仅保留算子本体，不含赛事下发的 `starter_project.zip`。将对应 `kernel.asc` 放入直调工程后执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh npu

# 抓取设备侧真实 Task Duration（结果位于 op_summary_*.csv）
msprof --application="./sample 0" --output=./po --ai-core=on --aicpu=off
```

作者主页：[liangyue.site](https://liangyue.site)
