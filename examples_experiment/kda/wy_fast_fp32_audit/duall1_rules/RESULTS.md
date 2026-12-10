# UB→L1 搬运支持规则验证结果（duall1_rules）

分支：`diag/wy-fast-copy-rules`（基于 `diag/wy-fast-fp32-duall1` @ 133e2c86）。
固定条件：B=1，M=K=N=64；A1/A2 bf16、X/Y fp32、L1 中 A 为 fp32、
native FP32 GEMM、FP32 蓄积后转 bf16 输出；同 PASS_CONFIGS
（四件套全 True，AUTO_CV_SYNC=True）；threads=1；五组实验各自独立进程
（`timeout 180s`），日志 `logs/<case>.log` 为原始输出。

> 说明：任务书代码中 `T.Kernel(1, ...) as (cid,)` 在当前解析器下报
> "cannot unpack non-iterable Var"，已做最小修正为 `as cid`（cid 未使用，
> 不影响任何语义）；其余代码逐字采用。

## 1. 结果矩阵

| 实验 | 编译 | CombineCV | NPU 运行 | O1 精度 | O2 精度 | 最终判定 |
|---|---|---|---|---|---|---|
| one_copy_reuse（单次搬运复用） | 通过 | 通过 | 成功 | **FAIL**（ratio=0.000000） | **FAIL**（ratio=0.000244） | **不支持** |
| same_source_same_l1（相同源相同目标） | **失败** | `cube has 1, vec has 2`（workspace_3） | — | — | — | **不支持** |
| different_source_same_l1（不同源相同目标） | 通过 | 通过 | **挂死**（RUN_EXIT=124，aicore timeout） | — | — | **不支持** |
| same_source_different_l1（相同源不同目标） | **失败** | `cube has 1, vec has 2`（workspace_3） | — | — | — | **不支持** |
| different_source_different_l1（不同源不同目标） | 通过 | 通过 | 成功 | **FAIL**（ratio=0.000000） | **FAIL**（ratio=0.000000） | **不支持** |

判定口径：编译通过≠运行成功≠精度通过；"完全受支持"要求三者+双输出
精度全部通过。本矩阵中**没有任何一组完全受支持**。

## 2. workspace 映射（stage1 TIR 行级证据，ir/<case>/stage1_lower_legalize.tir）

| 实验 | 写端（copy_ub_to_gm） | 读端（copy_gm_to_l1） | 结构结论 |
|---|---|---|---|
| one_copy_reuse | src_ub1→ws1（行 48） | ws1→A_l1（行 49） | 1:1 对称 |
| same_source_same_l1 | src_ub1→ws3 ×2（行 48/55） | ws3→A_l1 仅 1 条（行 49） | **2:1**；同一 src 的两次写合并到同一 ws |
| different_source_same_l1 | src_ub1→ws1（行 50）、src_ub2→ws3（行 57） | **ws3→A_l1 仅 1 条（行 51），插在第一个 GEMM 前** | A_l1 的读端指向最后注册的 (src→dst) 映射；ws1 成孤儿写；第一 GEMM 静态可证读 A2 数据 |
| same_source_different_l1 | src_ub1→ws3 ×2（行 48/54） | 只有 ws3→D_l1（行 55），**A_l1 的读端未生成** | `src_to_dst_map_` 以 src 为键：src_ub1→A_l1 被 src_ub1→D_l1 覆盖，首个目标丢失 |
| different_source_different_l1 | src_ub1→ws1（行 50）、src_ub2→ws3（行 57） | ws1→A_l1（行 51）、ws3→D_l1（行 58） | 2:2 对称 |

生成 Ascend C：编译通过的三个实验存于 `ir/<case>/kernel_source.cc`
（脚本把源码写在 case 的 ir 目录内；generated_cpp/ 为空目录，保留占位）。

## 3. 对照组的意外结果（one_copy_reuse 错值）

单次搬运 + 两个 GEMM 复用同一 L1 的对照组在 NPU 上**运行成功但数值
全错**（O1 ratio=0.000000/max_abs=29.623、O2 ratio=0.000244/
max_abs=35.096），且多次实验 max_abs 逐位相同（确定性错误）。
补充探针（scripts 同目录 source/）：loop_wrap（serial(1) 循环包装）、
probe_pipelined（Pipelined(2) 循环）、probe_rpath（右操作数走 UB→L1
中转）**全部仍然 FAIL**。这与此前 wy_fast 完整算子 fp32_native
（同"单次搬运复用"模式，多 block + Pipelined + 多输出链）的交付测试
ratio=1.0000 存在矛盾；矛盾根因**未定位**，候选差异：
- GRID=8192（多 block）vs 本任务书 T.Kernel(1) 单 block；
- 右操作数经 β 乘链（V 侧计算+中转）vs 本任务书直拷/简单中转；
- 输出张量数（3 输出+kg 纯 V 链）与中间 buffer 布局/声明顺序。
以上均未证实（[未证实]）。数据确定性错误（每轮 max_abs 相同）提示
并非 flag 竞态，更可能是 L1 区域复用/固定错配（[高度怀疑]）。

## 4. 回答任务问题

1. **原始 wy_fast 的重复 copy 属于哪一种组合**：相同 src（a_ub）→ 相同
   dst（A_l1），即 same_source_same_l1。
2. **为什么触发 2 写 1 读**：写端逐语句替换不去重；读端 copy-back 按
   dst buffer 全局去重（`inserted_buffers_`）只插一次——同一 src 的两
   次写还被合并到同一 workspace，形成 2:1，CombineCV 强制对称时报错。
3. **不同源写入同一 L1 是否受支持**：**否**。编译与 TIR 均通过，但
   读端只指向最后注册的 (src→dst) 映射：第一 GEMM 会读到第二个源的
   数据（静态可证），运行实测挂死（aicore timeout）。
4. **同一源写入不同 L1 是否受支持**：**否**。`src_to_dst_map_` 以 src
   为键，后续 copy 覆盖首个映射：第一个 L1 的读端丢失，编译即失败
   （2:1）。
5. **两个独立源、两个独立 L1 是否受支持**：**否**。TIR 2:2 对称、
   编译通过，但运行后两路输出全部错误（ratio≈0）。
6. **wy_fast 的"一次搬运 + 复用"写法是否已验证安全**：在 wy_fast 完整
   算子形态（fp32_native：GRID=8192、Pipelined、多输出）下交付测试
   ratio=1.0000（已验证）；但本任务书最小形态（单 block、直链）下同一
   模式数值全错（多探针均 FAIL）。**该写法存在未明结构依赖，不能作为
   无条件安全规则**；矛盾根因待后续定位。
7. **编写算子时 UB→L1 应遵循什么规则**（基于本轮与既往诊断证据）：
   - 当前工具链下唯一反复验证过的安全形态是"每个 (src,dst) 对在
     kernel 内出现且仅出现一次写+配对的读"，且本身已验证形态为 wy_fast
     完整结构（多 block + Pipelined 循环内 copy）；
   - 相同 src 重复写（无论同/异 dst）、不同 src 写同 dst、以及本任务书
     最小直链形态的单次复用，均未获正确性验证；
   - 最稳妥的工程实践：把 UB→L1 搬运放在 Pipelined/串行循环体内、
     每循环一个配对；新写法的正确性必须过 NPU 精度门禁，不能以编译
     通过或 TIR 对称作为通过标准。

## 5. 结论等级

- [已证实]：五组实验的编译/运行/精度结果；各组 stage1 TIR 的写读
  对应关系；2:1 与 2:2 计数；(src→dst) 以 src 为键的覆盖行为导致
  same_source_different_l1 失败；不同源同 L1 读端指向后注册 ws。
- [高度怀疑]：one_copy_reuse 确定性错值的根因（L1 区域复用/固定错配）。
- [未证实]：wy_fast fp32_native 与最小形态矛盾的根因。

## 6. 文件清单

```
source/duall1_rules.py          任务书实验代码（仅 T.Kernel as 解包最小修正）
source/probe_{loop_wrap,pipelined,rpath}.py   补充探针
scripts/stagewise_rules.py      逐阶段 TIR + 生成 C++ 导出
logs/<case>.log                 五组实验原始运行日志（tee 全量）
ir/<case>/stage{0..4}_*.tir     逐阶段 TIR（编译失败组缺 stage4 成功件，
                                stage_failure 已并入 stagewise.log）
ir/<case>/kernel_source.cc      成功编译组的生成 Ascend C
ir/<case>/stagewise.log         各阶段执行摘要
generated_cpp/                  空占位（源码实际写在 ir/<case>/）
RESULTS.md                      本报告
checksums.sha256
```