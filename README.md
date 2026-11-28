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
| [优化说明.md](优化说明.md) | 两轮改写的瓶颈诊断和改法，含榜单读数和 UB 预算表 |

## 实现要点

- **多核切分**：按行切到 `availableCoreNum` 个 AI Core，余数分给前几个核各多一行。
- **tile 大小按 UB 反解**：`tileRows = (180224 - 6*colsAlign) / (24*colsAlign + 40)`，末维 1024 时 7 行一批，末维 128 时 57 行一批。
- **每批只做一次标量往返**：先用向量指令把整批行的平方和归约到连续 scratch，一次 `V_S` 读出全部标量算 rstd，一次 `S_V` 回到向量域做缩放。初版是每行两次同步，大用例上这一项就占掉 20 µs 量级。
- **对齐与非对齐统一搬运路径**：`DataCopyPad` 的 dstStride 是「块尾到下一块头的间隔」，UB 侧每块自动按 32B 对齐，所以 stride 填 0、`blockCount = n` 就能一条指令搬完整批，不用按行循环。
- **gamma 常驻 UB**：启动时搬一次、Cast 一次，不随行重复加载。
- **`avgFactor = 1/cols` 在 host 侧算好**：dav-2201 核内不支持 uint32_t 直接转 float。

详细的瓶颈分析见 [优化说明.md](优化说明.md)。

## 本地调试

```
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -m pip install -r requirements.txt
bash run.sh npu
```

需要赛事下发的 `starter_project.zip`（内置 `[5, 37]`、eps=1e-4 的非对齐多行样例），本仓库只放算子本体。

建议至少验三个形状：`[5, 37]`（非对齐）、`[1, 12, 1024]`（对齐多行）、`[1, 1]`（单元素边界）。

## 状态

初版线上 46.33 分，排名 6/N。当前版本（去掉 per-row 标量同步）尚未提交线上验证。
