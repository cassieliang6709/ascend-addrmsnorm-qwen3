# 2026 上海昇腾算子黑客松 — 全部参赛题目与实现

四道 Ascend C 算子题加一道理论题的赛题原文、提交版算子源码和逐版优化记录。全部跑在单卡昇腾 910B（`dav-2201` / CANN 9.1.0）的 Kernel 直调工程上，开发机是 910B4（20 AIC / 40 AIV），评测机是 910B2（24 AIC / 48 AIV）。

账号 `tututu366`，赛事平台 CANNJudge。作者的其他项目与文章：[liangyue.site](https://liangyue.site)。

## 成绩

| 题 | 平台标识 | 终榜分数 | 名次 | 计分方式 | 目录 |
| --- | --- | ---: | --- | --- | --- |
| 算子生成赛题1 Softmax | `softmax_test` | 62.74 | 3 / 51 | latest | [01-softmax/](01-softmax/) |
| 算子生成赛题2 QuantBatchMatmulV3Pertoken | `quantbmmv3p` | 69.93 | 4 / 57 | best | [02-quantbmm/](02-quantbmm/) |
| 算子生成赛题3 AddLora | `addlora_test` | 54.24 | 15 / 51 | best | [03-addlora/](03-addlora/) |
| 算子手术赛 AddRmsNormQwen3 | `addrmsnormqwen3_debug` | 72.85 | 9 / 67 | best | [04-addrmsnorm/](04-addrmsnorm/) |
| 昇腾基础知识题 | `kntest1` | 100（满分） | — | best | [05-kntest1/](05-kntest1/) |

四道代码题分数合计 259.76，按参赛方去重后在全部选手里**第 2**。第 1 名合计 278.70，只认真做了三道题——其排名第 2 的账号（269.18）是同一参赛方的小号，所以账号榜上的前两位实为一方。这是按平台榜单 API 自算的合计口径，官方总榜的加权规则可能不同。

计分规则：全部测试点精度 PASS 才有有效成绩，任一点未过记 0 分。单点得分 `100 / [1 + ln(t / TBest) / ln 1.5]`，TBest 是全站最优用时，随更优提交动态刷新——所以**不同时刻的分数不能直接比较**，比赛中看到的分数普遍高于终榜重算的分数。

## 四道题分别在做什么

- **Softmax**：1D～8D 动态 shape、任意归约轴（含负轴）的数值稳定 Softmax。难点在归约轴位置分流——尾轴走单趟 Online Softmax，首轴 / 中间轴要优化跨步搬运。
- **QuantBatchMatmulV3Pertoken**：W8A8 Per-Token 动态量化矩阵乘。INT8 进 Cube、INT32 累加、FP32 双轴反量化、FP16 出。难点在退化维和小 N 的 layout 选择。
- **AddLora**：多租户 LoRA 融合，两级矩阵乘加按 indices 动态分组，未命中行要逐位保持原值。难点在两级矩阵乘的片上融合与 Cube/Vector 协同。
- **AddRmsNormQwen3**（手术赛）：接手一份有 TODO 和性能瓶颈的遗留算子，先补全再调优。难点在小形状的核启动开销和零标量同步。

## 每个目录里有什么

```
01-softmax/      题目.md  kernel.asc（终版）  kernel-v2.asc（回滚基线）  优化说明.md
02-quantbmm/     题目.md  kernel.asc  优化说明.md
03-addlora/      题目.md  kernel.asc  kernel-safe.asc（零 malloc 保底版）  优化说明.md
04-addrmsnorm/   README.md  题目.md  kernel.asc  kernel-ag-v4.asc  kernel-v32.asc  优化说明.md
05-kntest1/      README.md（理论题，满分，无源码产物）
平台与环境.md     平台 JSON API、硬件参数、提交审计规则、踩过的坑
```

`题目.md` 是按平台 `/api/problems/<id>` 返回的原始描述整理的，含数学语义、形状约束、精度判定表、核函数入口契约和平台给的 `reference.py`。`优化说明.md` 记每一版的瓶颈诊断、真机实测数字和回退原因，包括失败的版本。

各目录只放算子本体，不含赛事下发的 `starter_project.zip`。本地验证：

```
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh npu
```

## 四道题下来最有用的四条

1. **平台计分是设备侧 profiling，本地 harness 的墙钟不是。** 本地单次同步调用自带约 10 μs 底噪，改成每轮申请释放显存后还要再加 30 μs host 开销。版本间 A/B 只认 `msprof --application="./sample 0" --output=./po --ai-core=on --aicpu=off` 读出的 `Task Duration`。
2. **每轮申请的 ACL 资源必须在本轮内释放。** host 侧用 `static` 缓存 `aclrtMalloc` 出来的指针跨轮复用，会在 profiling 阶段被判 Runtime Error，整题 0 分。本地 harness 不做这项审计，本地全过不代表平台能过。
3. **开发机和评测机核数不同，分核临界点会移位。** 分核策略要写成 `availableCoreNum` 的比例，不能硬编码 40 或 48。Softmax 那道题开发机复现不出的平台退化，很可能就出在这里。
4. **`latest` 计分的题，最后一次提交是全部赌注。** 详见 [01-softmax/优化说明.md](01-softmax/优化说明.md)。

更多环境细节和踩过的坑见 [平台与环境.md](平台与环境.md)。
