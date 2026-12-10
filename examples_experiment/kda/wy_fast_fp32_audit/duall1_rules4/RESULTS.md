# UB→L1 搬运支持规则验证（真实 wy_fast 结构，duall1_rules4）

分支：`diag/wy-fast-copy-rules4`（基线 = diag/wy-fast-copy-rules3 @ 7e12bab5）。
基准：真实已验证的 `fp32_native_baseline.py`（本地 d5a3865a 原文件），
只修改 A 的 UB→L1 搬运方式；计算结构、数据布局、同步配置（四件套）、
GEMM、输出路径全部保留。固定 shape (1,128,1,128,128)（GRID=2，
pipe_u=True，n_blk_k=n_blk_v=2，bDK=bDV=64）。五模式经环境变量
`WY_COPY_CASE` 切换静态分支，每组独立进程（清缓存）、3 次运行、
w/u/kg 三个输出独立按 bf16 门禁检查；不同源模式 W 的 golden 取负
（W 消费 -A，用于通过结果识别是否读错源）。

> 任务书代码一处必要修正（已在 source 注释记录）：TVM script parser 把
> Python `if` 块内的 `alloc_shared` 视为块作用域，块外引用报
> "Undefined variable: D_l1 / a2_ub"。最小修正 = Buffer 无条件分配、
> 使用仍按 COPY_CASE 条件（baseline 模式下这两个 buffer 为 dead，
> 与 variant_kg 的 dead 链一样不影响结果）。

## 结果矩阵

| 写法 | 编译 | NPU 运行 | W 精度 | U 精度 | KG 精度 | 是否支持 |
|---|---|---|---|---|---|---|
| 单次搬运复用（baseline） | 通过 | 成功 | 1.000000 | 1.000000 | 1.000000 | **支持** |
| 同源同目标重复写 | **失败**（CombineCV `cube has 1, vec has 2`，workspace_5） | — | — | — | — | 不支持 |
| 不同源同目标 | 通过 | **aicore 挂死**（timeout 507014） | — | — | — | 不支持 |
| 同源不同目标 | **失败**（CombineCV `cube has 1, vec has 2`，workspace_5） | — | — | — | — | 不支持 |
| 不同源不同目标 | 通过 | 成功 | **1.000000（负 golden）** | 1.000000 | 1.000000 | **支持** |

（精度值 = 三 run 最小 ratio；原始日志 logs/<case>.log。）

## 编译器证据要点（ir/<case>/stage1_lower_legalize.tir）

different_source_different_l1 的 workspace 映射（行 93/99/116/117）：
- workspace_1：a_ub → A_l1（U 循环装载，1 写 1 读）
- workspace_2：v_ub → vb_l1（U 右操作数）
- workspace_5：a2_ub → D_l1（W 循环第二次搬运，1 写 1 读）
- workspace_4：kbg_f32 → kbg_l1（W 右操作数）

每个 (src→dst) 对独立 workspace、1:1 对称；A_l1 与 D_l1 是两个独立
L1 buffer；CombineCV 通过、生成 C++ 与逐阶段 TIR 已存档
（ir/<case>/、generated_cpp 位于各 case 的 ir 目录 kernel_source.cc）。
同源同目标与同源不同目标在 stage3 后于 CombineCV 报同一 2:1
（workspace_5，vec 2 写 / cube 1 读）；不同源同目标编译通过但运行挂死
（与 duall1_rules 的最小实验现象一致，但此处为真实算子结构复现）。

## 明确结论

1. **可以使用**：单次搬运复用（baseline，正式算子的写法）与
   **不同源→不同 L1**（双源双 L1，各配一条 1:1 中转）。
2. **触发 WorkspaceReduction 映射问题**：同源同目标重复写（写端全留
   且同 workspace 合并 + 读端去重 → 2:1）与同源不同目标
   （`src_to_dst_map_` 以 src 为键，首个目标映射被覆盖 → 2:1）。
3. **原始 wy_fast 的第二次 `T.copy(a_ub, A_l1)` 不能保留**：它在
   W/KG 循环里正是"同源同目标重复写"，编译期即失败——正式交付的
   fp32_native 删除它是正确的（既有结论得到真实结构复验）。
4. **独立 D_l1 在真实算子结构下可以正确工作**：different_source_
   different_l1 三输出全过、W 负 golden 验证了第二源数据路径。
   这修正了 duall1_rules/duall1 轮次基于最小 kernel 得出的
   "双 L1 不支持"结论——在真实结构（Pipelined U + serial W + 完整
   链）下该写法完全正确。

## 文件清单

```
source/copy_rule_probe.py          五模式探针（含 parser 作用域修正注释）
scripts/test_copy_rule.py          三 run × 三输出精度测试
scripts/stagewise_copyrule.py      逐阶段 TIR + 生成 C++ 导出
logs/<case>.log                    五组完整运行日志
ir/<case>/stage{0..4}_*.tir        逐阶段 TIR（编译失败组含 stage_failure）
ir/<case>/kernel_source.cc         成功编译组的生成 Ascend C
ir/<case>/stagewise.log            阶段摘要
RESULTS.md                         本报告
checksums.sha256
```