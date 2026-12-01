# 2026 上海昇腾算子黑客松 — 全部参赛题目与实现

四道 Ascend C 算子题加一道理论题的赛题原文、提交版源码和逐版优化记录（含失败实验与回退原因）。全部算子基于单卡昇腾 910B（`dav-2201` / CANN 9.1.0）Kernel 直调工程实现，开发机为 910B4（20 AIC / 40 AIV），评测机为 910B2（24 AIC / 48 AIV）。

账号 `tututu366` · 赛事平台 CANNJudge · 作者主页 [liangyue.site](https://liangyue.site)

## 终榜成绩

| 题目 | 平台标识 | 终榜分数 | 单题名次 | 计分方式 | 源码与记录 |
| --- | --- | ---: | ---: | --- | --- |
| 算子生成赛题 1 · Softmax | `softmax_test` | 62.74 | 3 / 51 | `latest` | [目录](01-softmax/) · [优化说明](01-softmax/优化说明.md) |
| 算子生成赛题 2 · QuantBatchMatmulV3Pertoken | `quantbmmv3p` | 69.93 | 4 / 57 | `best` | [目录](02-quantbmm/) · [优化说明](02-quantbmm/优化说明.md) |
| 算子生成赛题 3 · AddLora | `addlora_test` | 54.24 | 15 / 51 | `best` | [目录](03-addlora/) · [优化说明](03-addlora/优化说明.md) |
| 算子手术赛 · AddRmsNormQwen3 | `addrmsnormqwen3_debug` | 72.85 | 9 / 67 | `best` | [目录](04-addrmsnorm/) · [优化说明](04-addrmsnorm/优化说明.md) |
| 昇腾基础知识题 | `kntest1` | 100（满分） | — | `best` | [说明](05-kntest1/README.md) |

计分规则：全部测试点精度通过才计分，任一点未过整题记 0 分。单点得分 `100 / [1 + ln(t / TBest) / ln 1.5]`，`TBest` 随全站最优提交动态刷新，因此不同时刻的分数不能直接比较。

## 四道算子题的核心优化与实测结果

### 1. Softmax（3 / 51，62.74 分）

- **任务**：1D～8D 动态 shape、沿任意维度（含负轴）计算的数值稳定 Softmax。
- **优化与实测**：尾轴走单趟 Online Softmax，非尾轴单独优化跨步搬运。列向改版在窄列（`[256, 33] dim=0 fp32`，内层非 32B 整倍）上，将设备耗时从 `21.55 μs` 降至 `9.83 μs`（**2.19×**）。
- **复盘记录**：`V2` 一度在线上拿到 `79.03` 分第 1；后续合并版在开发机 40 AIV 未复现退化，但在评测机 48 AIV 的两个点位退化，因本题按 `latest` 计分无法无损回探。详见 [01-softmax/优化说明.md](01-softmax/优化说明.md)。

### 2. QuantBatchMatmulV3Pertoken（4 / 57，69.93 分）

- **任务**：W8A8 Per-Token 动态量化矩阵乘（INT8 进 Cube、INT32 累加、FP32 双轴反量化、FP16 输出）。
- **优化与实测**：用三行转置标志归一化规避内层维小于 32B（INT8 单 fractal）的逐元素 DMA 退化，实测 `2048×1×2048` 从 `1136 μs` 降至 `33 μs`（**34×**），`1×1×8192` 从 `271 μs` 降至 `10.4 μs`（**26×**）；小形状走单核融合路径，大 K 形状走 split-K 双核路径。
- **边界验证**：实测确认 `2 ≤ N < 32` 的 B 矩阵补齐不能走 `aclrtMemcpy2dAsync`（`16×16×4096` 会从 `62 μs` 暴涨到 `11923 μs`），且 `SetOrgShape` 第五参在 `ASCENDC_CUBE_ONLY` 下不生效。详见 [02-quantbmm/优化说明.md](02-quantbmm/优化说明.md)。

### 3. AddLora（15 / 51，54.24 分）

- **任务**：多租户 LoRA 融合，按 `indices` 动态分组执行两级矩阵乘，未命中行逐位保持原值。
- **优化与实测**：单次 `__mix__(1,2)` 融合双级手写 Cube 流水线，用硬件 FFTS 屏障消除 4 次启动间隔；AIV 旁路拷贝与 AIC 计算并行隐藏 `6–12 μs`；Stage 2 动态选大 Tile 并加 L0C 双缓冲。相对队友线上基线，大形状（`B=128, H1=4096, H2=4096, R=64`）从 `154.86 μs` 降至 `32.44 μs`（**4.77×**），`noA-mid` 快 **4.21×**。
- **差距定位**：大 B 场景下相对全站最优仍有 `1.98×–4.94×` 差距，瓶颈在按 `indices` 重排后的负载均衡和 Stage 1 → Stage 2 中间结果片上驻留。详见 [03-addlora/优化说明.md](03-addlora/优化说明.md)。

### 4. AddRmsNormQwen3（9 / 67，72.85 分）

- **任务**：算子手术赛，接手含 TODO 与性能瓶颈的遗留代码，融合 Qwen3 FP32 精确残差相加与 RMSNorm。
- **优化与实测**：改用纯矢量入口 `extern "C" __global__ __vector__` 后 8 个极小点各省 `0.60–0.81 μs`（线上 `48.75 → 63.67` 分）；`WholeReduceSum + Brcb` 清零向量-标量同步；零 `TQue` 手管 188 KB UB，按 1536B / 512B 周期精确求解 Bank 偏移；拆开 `MTE3_MTE2` 硬事件实现三流水真重叠，并为 `elems <= 1024` 写极小形状专用单核。测试点 11 以 `12.097 μs` 并列全站第 1。详见 [04-addrmsnorm/README.md](04-addrmsnorm/README.md) 与 [04-addrmsnorm/优化说明.md](04-addrmsnorm/优化说明.md)。

## 跨题工程结论

1. **A/B 计时只认设备侧 profiling**：本地 harness 单次同步调用自带约 `10 μs` 底噪，每轮申请释放显存再增 `30–35 μs` host 开销。版本对比必须以 `msprof` 输出的 `Task Duration` 为准。
2. **ACL 资源必须同轮释放**：host 侧用 `static` 跨轮缓存 `aclrtMalloc` 指针，会在平台 profiling 阶段触发 `ProfileError` 判 Runtime Error 整题 0 分，本地 harness 不会拦下这一项。
3. **分核阈值必须按比例写**：开发机与评测机核数不同，且 `availableCoreNum` 来源因题而异（`quantbmmv3p` 取 AIC 数，其余三题取 AIV 数）。不能硬编码 40 或 48，否则分核临界点会在评测机上偏移。
4. **直调混核与指令精度边界**：直调工程下 `REGIST_MATMUL_OBJ` 会因 KFC 握手挂死，910B 也不支持 L0C 直写 UB，混核需显式使用 `__mix__(1,2)`；910B 上 `Rsqrt` 相对误差达 `1.86e-3–1.98e-3`，超 `rstd` 容差（`1.53e-5`）两个数量级，精度敏感路径需保留 `Sqrt + Div`。
5. **`latest` 计分不赌未在平台验证的版本**：按最后一次提交计分的题目，终交应保留经平台实测确认的版本，不在截止前赌仅在开发机测过的新版。

更多平台 JSON API、容器踩坑和提交审计规则见 [平台与环境.md](平台与环境.md)。

## 仓库结构

```text
01-softmax/      题目.md  kernel.asc（终版）  kernel-v2.asc（回滚基线）  优化说明.md
02-quantbmm/     题目.md  kernel.asc  优化说明.md
03-addlora/      题目.md  kernel.asc  kernel-safe.asc（零 malloc 保底版）  优化说明.md
04-addrmsnorm/   README.md  题目.md  kernel.asc  kernel-ag-v4.asc  kernel-v32.asc  优化说明.md
05-kntest1/      README.md（理论题，满分，无源码产物）
平台与环境.md     平台 JSON API、硬件参数、提交审计规则、踩过的坑
```

`题目.md` 按平台 `/api/problems/<id>` 原始描述整理，包含数学语义、形状约束、精度判定表、核函数入口契约和参考 `reference.py`。`优化说明.md` 记录每一版的瓶颈诊断、真机实测数字和回退原因。

## 本地验证与 Profiling

各目录只放算子本体，不含赛事下发的 `starter_project.zip`。将对应 `kernel.asc` 放入赛事工程后执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh npu

# 抓取设备侧真实 Task Duration（结果见 op_summary_*.csv）
msprof --application="./sample 0" --output=./po --ai-core=on --aicpu=off
```
