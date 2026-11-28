# AddRmsNormQwen3 — 昇腾 910B 融合残差归一化算子

2026 上海昇腾算子黑客松大赛 Track 1「算子手术赛」的参赛实现。把 Qwen3 推理里的残差相加（Residual Add）和均方根层归一化（RMSNorm）融合成一次算子执行，跑在单卡 Ascend 910B 上。

## 算子做什么

```
s    = fp32(x1) + fp32(x2)              FP32 精确残差和，不提前舍入
rstd = 1 / sqrt(mean(s^2, -1) + eps)    输出恒为 float32
y    = bf16((s * rstd) * fp32(gamma))
x    = bf16(s)
```

输入 x1、x2 是 bfloat16，支持 2D～4D，末维 ∈ [1, 4096]（含非 32 字节对齐的质数维），总元素数 ≤ 33,554,432。

## 文件

| 文件 | 内容 |
| --- | --- |
| [kernel.asc](kernel.asc) | 算子实现，CANN 9.1.0 / Ascend C / C++14 |
| [题目.md](题目.md) | 赛题原文整理：数学语义、形状约束、精度判定表、计分规则 |
| [优化说明.md](优化说明.md) | v1 到 v5 每一版的瓶颈诊断和改法，含榜单读数和本地验证清单 |

## 实现要点

- **零标量同步**：用 `Brcb` 把每行的 rstd 广播成一个 32 字节块，后续 `Mul` 以 `src1BlkStride = 0` 直接读，整个 kernel 没有 `GetValue`，也就没有向量与标量之间的事件同步。初版是每行两次同步，大用例上这一项就占掉 20 µs 量级。
- **归约全向量化**：末维 ≤ 64 时一条 `WholeReduceSum` 覆盖整批行；末维是 2 的幂时用带 repeat 参数的 `Add` 跨行同时折叠成 `[n, 64]` 再归约；其余末维先折掉非 2 的幂的尾巴。
- **软件预取**：先发下一个 tile 的搬入，再算当前 tile，让 MTE2 和 Vector 重叠。
- **GM 512 字节对齐**：分核与 tile 都按 `512 / gcd(cols * 2, 512)` 行一组对齐。A2 上 32 字节对齐的搬运带宽最差只有 512 字节对齐的 70%。
- **单 tile 快速路径**：每核行数装得下时不做 ping-pong 切分，单个 tile 更大。
- **gamma 常驻 UB**，`avgFactor = 1/cols` 在 host 侧算好（dav-2201 核内不支持 uint32_t 直接转 float）。

详细的瓶颈分析见 [优化说明.md](优化说明.md)。

## 本地调试

```
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -m pip install -r requirements.txt
bash run.sh npu
```

需要赛事下发的 `starter_project.zip`（内置 `[5, 37]`、eps=1e-4 的非对齐多行样例），本仓库只放算子本体。

至少验五个形状：`[5, 37]`（非对齐）、`[1, 12, 1024]`（对齐多行）、`[64, 128]`、`[64, 16]`（行分组对齐）、`[1, 1]`（单元素边界）。每个形状对应的风险点见 [优化说明.md](优化说明.md) 第六节。

## 状态

初版（v1）线上 46.33 分，排名 6。当前是 v5，尚未编译、尚未提交线上。改动历史和每一版的瓶颈判断见 [优化说明.md](优化说明.md)。
