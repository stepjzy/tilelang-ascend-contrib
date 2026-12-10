# fp32_native 删除法实验报告（duall1_rules3）

分支：`diag/wy-fast-copy-rules3`（归档基线 = diag/wy-fast-copy-rules2 @
51bf1ef2）。基线源码：本地 commit `d5a3865a` 的
`examples_experiment/kda/wy_fast_fp32_audit/perf/source/fp32_native.py`
（SHA256 `b4452c6118d544ef7f69ee5ae6338da6770f8bb38b6a1d46ccb214220337d1a4`，
即性能实验实际使用的文件，复制为
`source/fp32_native_baseline.py`，未重写）。PASS_CONFIGS = 四件套全 True。

测试配置：三 shape [(1,8192,64,128,128), (1,128,1,128,128),
(2,256,2,32,64)] × 3 次连续运行；每变体清缓存重编译；保留原 FP32 GEMM；
golden = harness `wy_fast_fwd_ref`（CPU fp32 域）；门禁 = 原 bf16 输出
口径（atol 2^-10 / rtol 2^-6 / max_abs 1e0 / ratio==1.0 且 finite）。

## 1. 基线复验

fp32_native_baseline：三 shape × 3 次，w/u/kg 全部 ratio=1.0000
（max_rel 最大 1.3e-2）。**基线成立。**

## 2. 第一轮：分支删除矩阵（V0-V6）

| 变体 | 保留 | 结果（三 shape × 3 次） |
|---|---|---|
| fp32_native_baseline (V0) | U+W+KG | PASS |
| variant_u_w (V1) | U+W | PASS |
| variant_u_kg (V2) | U+KG | PASS |
| variant_w_kg (V3) | W+KG（A 装载移至 prologue） | PASS |
| variant_u (V4) | U | PASS |
| variant_w (V5) | W | PASS |
| variant_kg (V6) | KG（纯 V 链，无 GEMM） | PASS |

**结论：U、W、KG 三个分支均可独立删除，删除任一/任二分支后剩余分支
保持正确。** 原始日志：logs/<variant>.log。

## 3. 第二轮：最小化与边界探针

| 变体 | 改动 | 结果 |
|---|---|---|
| variant_kg_min | variant_kg 删除 dead A 链（A 装载/A_l1/a_bf/a_ub） | PASS（纯 V 链 KG 的最小形态） |
| probe_w_grid1 | variant_w 在 (1,64,1,128,128)（GRID=1） | PASS（ratio=1.0，max_abs=0） |
| variant_w_no_beta | variant_w 的 β 列 gather 链替换为 `T.tile.fill(bt, 1.0)`（输入域 β=1，golden 同步） | PASS（三 shape） |

## 4. 回答任务八问

1. **哪些分支可独立删除**：U、W、KG 全部可以——7 个变体（含任一单
   分支）三 shape × 3 次全部通过。
2. **最小正确计算组合**：任一单分支（variant_u / variant_w /
   variant_kg 均 PASS）；纯 V 链的 variant_kg_min（连 A 装载都可删）
   也 PASS。含 GEMM 的最小正确组合 = variant_w 或 variant_u
   （单 gemm 链 + A 的 UB→L1 装载 + 输出链）。
3. **不可删的结构**（在含 GEMM 变体中）：A 的装载与 cast 链
   （a_bf→a_ub→A_l1，一次拷贝）；右操作数的 V 侧计算与 UB→L1 中转
   （v/kbg 链）；frag→UB→bf16→GM 输出链；各分支自身的计算链。
   kg_min 证明 A 链对纯 V 分支是 dead、可删。
4. **A_l1 写入与消费**：原版在 U 分支循环内逐迭代写入（Pipelined 两
   分支均如此）；删除 U 后的变体（w_kg/w/kg/no_beta）在 prologue 写入
   一次；两种位置都正确。消费者 = U/W 的 gemm（KG 不消费）。A_l1 可
   跨 Pipelined 与 serial 循环复用（V3 结构）。
5. **Pipelined/Serial 组合是否必须**：否。单 W（仅 serial 循环）与
   单 U（Pipelined+serial 双分支）均通过；组合形态不是正确性依赖。
6. **删除是否引发同步/规划变化**：本轮所有删除变体均通过——分支删除
   本身不触发上轮观察到的失败；说明上轮失败与"分支多少"无关。
7. **上轮双 L1 最小实验为何无法复现正确行为**：桥接证据链：GRID=1
   通过（排除 GRID）；β 链替换为常数 fill 通过（排除 β 列计算）；A
   装载 prologue 通过（排除装载位置）。剩余未排除差异（相对上轮失败
   的 i 系探针）：G 的 exp 计算链、右操作数 UB→L1 中转、输入 4D
   布局、输出张量数量等。**尚未锁定单一触发条件**；但删除法证明
   fp32_native 家族从完整到单分支全部稳定正确，可作为后续搬运规则
   实验的可靠基准（推荐 variant_w 或 variant_u）。

## 5. 文件清单

```
source/fp32_native_baseline.py       基线（d5a3865a 原文件，SHA256 见上）
source/variant_{u_w,u_kg,w_kg,u,w,kg}.py   第一轮六变体
source/variant_kg_min.py             第二轮：纯 KG 最小
source/variant_w_no_beta.py          第二轮：β 链常数化桥接探针
source/probe_w_grid1.py              GRID=1 桥接探针
source/probe_w_no_beta.py            no-beta 验证脚本
scripts/test_variants.py             三 shape × 3 次精度测试
logs/<variant>.log                   全部原始日志
checksums.sha256
```