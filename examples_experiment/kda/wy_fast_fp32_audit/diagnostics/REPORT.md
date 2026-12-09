# wy_fast FP32 跨核同步缺陷根因定位报告

固定基线：`audit/wy-fast-fp32-evidence` @ `e6df1678`（上游公开 fork
`stepjzy/tilelang-ascend-contrib`）。诊断分支：`diag/wy-fast-fp32-rootcause`。
本轮不修改任何编译器源码（tilelang/TVM/catlass），不修改正式交付算子，
所有 IR 均通过公开 API（含 monkey-patch `tilelang.jit.compile` 模块属性）
导出。证据等级：**[已证实]** = 源码或实际运行直接支持；**[高度怀疑]** =
多项证据支持但缺最后一步验证；**[未证实]** = 仅推测。

## 结论摘要

| # | 问题 | 结论 | 等级 |
|---|---|---|---|
| 1 | A staging 能否安全提取到循环外 | 语义上 A 是循环不变量；但编译产物行为下**提取后精度崩溃**（benchmark FAIL），不能提取 | 已证实 |
| 2 | 提取后能否编译 | **能**（CombineCV OK, ORIG_COMPILE_OK） | 已证实 |
| 3 | 提取后精度 | small PASS / benchmark **FAIL**（w ratio=0.0001, u=0.5001, kg=1.0000） | 已证实 |
| 4 | workspace_4 的 cube:vec = 1:2 不对称最早出现在哪个阶段 | **LowerAndLegalize 内的 AscendWorkspaceReduction**（phase.py:84），即 stage1。stage0 无 workspace；CrossCorePipeline 与 CombineCV 均未引入，CombineCV 只是第一个报错点 | 已证实 |
| 5 | 为什么 U 循环有 cube 读、W/KG 循环没有 | copy-back（copy_gm_to_l1）按 buffer 名**全局去重**（ascend_workspace_reduction.cc:1168-1173 `inserted_buffers_`）：第一个消费点（U gemm）插入读端后，后续消费点一律跳过；写端是逐语句替换、不去重 → 2 写 1 读 | 已证实 |
| 6 | 能否源码定位产生该现象的逻辑 | 可以，见 §3 | 已证实 |
| 7 | 算子冗余复制 vs TileLang 框架问题 | **两者叠加**：算子两循环各写一次同一 A（语义合法、冗余）；框架 `AscendWorkspaceReduction` 假设"每个 (src,dst) 对每 kernel 只写一次"（写端全留、读端去重），随后 `CombineCV::AutoInsertCrossCoreSync`（ascend_combinecv.cc:380）强制两侧数量对称 → LOG(FATAL) | 已证实 |
| 8 | 形成可复现 Issue 还缺什么 | 见 §7 | — |

## 1. 实验一：A staging 提取到循环外（fp32_both_a_hoist）

变体：`source/fp32_both_a_hoist.py`（相对 `../source/fp32_both.py` 的唯一
改动 = prologue 增加一次 `T.copy(a_ub, A_l1)`、删除 U 循环 Pipelined/serial
与 W/KG 循环内的三处同名 copy；diff 见文件头 docstring 标注，完整 diff 可
`diff -u ../source/fp32_both.py source/fp32_both_a_hoist.py` 复现）。

- 编译：**成功**（`ir/fp32_both_a_hoist/stagewise.log`：stage1-4 全 OK、
  ORIG_COMPILE_OK）。原始失配错误消失。
- 精度（`precision_logs/a_hoist_precision.log`，golden 与判定同审计基线）：
  - (2,256,2,32,64) PASS：w/u/kg ratio 全 1.0000
  - (1,8192,64,128,128) **FAIL**：w ratio=0.0001（max_abs 5.280e+02）、
    u ratio=0.5001（max_abs 6.275e+01）、kg ratio 1.0000
- 解释（IR 证据链）：提取后的 stage1/stage4 TIR
  （`ir/fp32_both_a_hoist/stage1_lower_legalize.tir` 行 87/94、
  `stage4_combinecv.tir` 行 80/112）显示：workspace（编号 1）只有 1 次
  V 写 + 1 次 C 读，读端插在**第一个**消费点（U gemm，stage4 行 83）之前；
  W/KG 的 gemm（stage4 行 112）之前**没有**任何重新装载或同步。
  u 的 ratio≈0.5 与"半个正确"（约一个 stage 吃到正确数据、另一个没有）
  吻合；w 全错与 W/KG 消费到未刷新/被复用区域吻合。该"读端一次、后续
  消费裸读"的 L1 区域是否被 storage 规划复用，需生成 C++ 地址级证实
  （未取得），为 [高度怀疑]。**不管理论预期如何，实测结果就是
  benchmark 精度失败，因此"提取"在该编译器版行为下不可行。**
- 由此反推：原 fp32_both 每循环迭代重拷 A，恰好使写读成对（每循环 1:1），
  是当前框架行为下维持正确性的必要结构（而非可随手消除的冗余）。

## 2. 实验二：逐阶段定位不对称产生阶段

取证脚本：`scripts/stagewise_ir.py`（对每个变体复制 engine 的 pass 顺序：
LowerAndLegalize → PlanAndUpdateBufferAllocationLocation →
CrossCorePipeline → CombineCV，每阶段单独 dump；全部公开 API；原始
compile 调用原样执行以保留原始失败）。四变体对照组 + hoist 变体共 6 个，
输出在 `ir/<variant>/stage{0..4}_*.tir` 与 `stagewise.log`。

### workspace_4（A 的 fp32 跨核中继）逐阶段访问计数（fp32_both）

| 阶段 | 文件 | V 写（copy_ub_to_gm） | C 读（copy_gm_to_l1） | 对称性 |
|---|---|---|---|---|
| stage0（PrimFunc 原文） | stage0_in.tir | 0（DSL 为 `T.copy`，无 workspace 名） | 0 | 无 workspace |
| stage1（LowerAndLegalize 后） | stage1_lower_legalize.tir:88,94,102 | 2（U 行 88、W/KG 行 102） | 1（U 行 94） | **1:2 在此首次出现** |
| stage2（PlanAndUpdate 后） | stage2_plan_update.tir:76,82,108 | 2 | 1 | 保持 |
| stage3（CrossCorePipeline 后） | stage3_cross_core_pipeline.tir:82,90,120 | 2 | 1 | 保持 |
| stage4（CombineCV） | stage_failure.log | — | — | **LOG(FATAL) 崩在此** |

对照：`fp32_both_a_hoist` 的 stage1（行 87/94）为 1 写 1 读，CombineCV
通过。基线（hi/lo）的 A 为 `copy_gm_to_l1` C 侧直载（scope 0，
operation_config.h），根本不经过 UB→L1 通道，无此 workspace。

**对审计 README §7 的更正确认**：审计材料 `compiler/ir2/wy_fast_fp32ge_
pre_combinecv.tir`（即本报告 stage3）确为 2 写 1 读（行 82/120 写、90 读），
README 原"pre-CombineCV IR 中两侧语句各 2 条（对称）"的表述**不实**；
真实情况是不对称从 stage1（LowerAndLegalize 中的
AscendWorkspaceReduction）就已产生。README 该节需按本报告更正。

## 3. 根因源码定位（只读分析）

pass 顺序（`tilelang/engine/phase.py`）：
`LowerAndLegalize`（:49）内含 `AscendWorkspaceReduction`（:84）；
`CrossCorePipeline`（:103）；`CombineCV`（:104）。

1. **写端——逐语句替换，不去重**
   `src/transform/ascend_workspace_reduction.cc`
   `VisitStmt_(EvaluateNode)`（约 :1293 起）对目标 copy 的 in-place
   替换段（约 :1319-1410）：`copy_ub_to_l1` → `copy_ub_to_gm`
   （copy_replace_table_ :1004），dst access 改指
   `src_to_workspace_map_` 中的 workspace。**每个 copy 语句都替换**，
   两循环两处 → 2 次 V 写。

2. **读端——按 buffer 全局去重，先到先得**
   同文件 copy-back 逻辑：`VisitStmt_(EvaluateNode)`（约 :1408-1445）
   对"消费 dst buffer 的语句"前插 `copy_gm_to_l1`（CreateGmToDstStmt）。
   消费识别 `IsTargetAccessNode`（:1117-1183），其中：
   ```cpp
   if (!inserted_buffers_.count(buffer_name) && buffer_name == dst_buffer_name) {
     dst_buffers_vec.push_back(buffer_name);
     inserted_buffers_.insert(buffer_name);       // :1171
   } else if (inserted_buffers_.count(buffer_name) && ...) {
     continue;                                     // :1174 后续消费点跳过
   }
   ```
   `inserted_buffers_`（:996）是**整个 kernel 全局**集合：A_l1 在
   U 循环 gemm 前第一次被识别为消费 dst → 插入唯一一次
   `copy_gm_to_l1(workspace→A_l1)`；W/KG 循环的 gemm 前因其已在集合中
   而跳过。→ 1 次 C 读。

3. **崩溃点——对称性强制检查**
   `src/transform/ascend_combinecv.cc`
   `AutoInsertCrossCoreSync::AutoInsert`（约 :350-395）：按 workspace 名
   统计 cube_pipe 与 vec_pipe 两侧 GM copy 语句数，数量不等 →
   `LOG(FATAL) ... cube has 1, vec has 2`（:380）。
   CombineCV 自身不改变 2:1（对照四变体 stage3→stage4 行为）。

执行域判据（`src/transform/common/operation_config.h` `copy_resource_scope`）：
`copy_ub_to_gm` = scope 1（V 侧，PIPE_MTE3）；`copy_gm_to_l1` = scope 0（C
侧，PIPE_MTE2）；`copy_ub_to_l1` = scope 1（V 侧，PIPE_MTE3，被替换的原
型）。与 TIR 观察一致。

## 4. 回答问题 7 的完整表述

**算子实现本身**：两个循环各自显式 `T.copy(a_ub, A_l1)` 是语义合法的
"重复装载同一不变数据"，冗余但无错误。[已证实——源码]

**框架行为**：`AscendWorkspaceReduction` 的写端保留/读端去重设计隐含
"每个 (src, dst) 对在整个 kernel 中只写一次"的假设；对该假设的违反产
生静默不对称（不报错），直到下游 CombineCV 的对称性检查将其拦下。
[已证实——源码 + 逐阶段 IR]

因此：**这是算子的（冗余但合法的）写法与框架跨核 workspace 同步变形
的相互作用**；单方面说"算子写错了"或"框架 bug"都不完整。当前该写法
（两个循环各拷一次）被 CombineCV 拒绝的本质是框架不支持同一 workspace
的多次写/消费配对。

## 5. 附带确认

- `TL_ASCEND_AUTO_CV_SYNC` 必要性由既有审计材料
  （sync_off 3/3 精度崩溃）支撑，本轮未重复。
- fp32_both 失败在 7 次独立进程中一致（既有审计材料
  compile_both_fp32_attempt_01..07）。
- 本诊断未做性能测量（任务要求之外）。

## 6. 未取得 / 待补充的证据（形成上游 Issue 所需）

1. **CombineCV 内部（Substitute 后、AutoInsert 前）中间 IR**：无公开导出
   点，导出需编译器插桩（本轮禁止）。影响：无法展示 CombineCV 内部语句
   形态，但已不影响根因结论（不对称在 stage1 已存在）。
2. **hoist 精度失败的确切资源复用证据**：需要 hoist 变体生成 C++ 中
   A_l1/vb_l1/kbg_l1 的实际 L1 地址分配比对（本次取回生成 C++ 的尝试
   失败，未取得）。当前是 [高度怀疑]：读端去重 → 后续消费无刷新 →
   生命周期分析可能复用区域。
3. **最小独立复现 kernel**：建议构造一个 20 行级的小 kernel（两个
   serial 循环各 copy 同一 UB→L1 常量 + 各一个 gemm，native fp32）来
   复现 2:1 失配，作为 issue 附件。本轮未做（非任务要求）。
4. **issue 文本**：未起草（本轮只做定位与证据，等待审查）。

## 7. 文件清单

```
source/fp32_both_a_hoist.py        A hoist 变体（与 fp32_both 的唯一 diff 如上）
scripts/stagewise_ir.py            逐阶段 IR 导出取证脚本
scripts/run_a_hoist.py             编译+精度验证脚本
ir/<variant>/stage{0..4}_*.tir     六变体逐阶段 IR（fp32_both 无 stage4 成功 IR，
                                   stage_failure.log 记录其失败）
ir/<variant>/stagewise.log         各阶段执行摘要
compile_logs/fp32_both_combinecv_failure.log   原始 CombineCV 失败全文
precision_logs/a_hoist_precision.log            hoist 变体精度输出全文
checksums.sha256
```