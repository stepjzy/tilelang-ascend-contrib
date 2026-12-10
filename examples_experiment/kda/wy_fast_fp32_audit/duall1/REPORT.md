# 双 L1 Buffer 规避实验报告（AscendWorkspaceReduction 重复 UB→L1 copy 缺陷）

分支：`diag/wy-fast-fp32-duall1`（基于公开诊断分支 `diag/wy-fast-fp32-rootcause`
@ ac96dd29）。任务：验证"两次不同数据的 UB→L1 搬运分别写入两个独立
L1 Buffer（T.alloc_L1）"能否规避此前定位的 CombineCV
`cube has 1, vec has 2` 编译失配，并保持两个 GEMM 数据正确。
纪律：不改交付算子/编译器/CI；两次搬运数据确实不同（src_ub1←A1、
src_ub2←A2，A1≠A2）；同 shape/dtype/计算量/pass_configs；AUTO_CV_SYNC=True。

## 1. 实验变体（source/）

| 变体 | 结构 | 编译 | 运行 | 正确性 |
|---|---|---|---|---|
| `repro_v1_same_l1.py` | 双 src（src_ub1/src_ub2）写**同一** L1 `A_l1` | 通过 | **aicore 挂死**（507014 timeout） | 不可判定（挂死） |
| `repro_v2_dual_l1.py` | 双 src 写**两个独立** L1 `A_l1`/`D_l1` | 通过 | 挂死（声明顺序版，见下） | — |
| `repro_v2_fixed.py` | V2 的 buffer 声明顺序修正版（f 系列紧随 L1 声明） | 通过 | **运行成功** | **全错**（o1/o2 ratio ≈ 0.001，max_abs 28~32） |
| `repro_v1_fixed.py` | V1 的 buffer 声明顺序修正版 | 通过 | **挂死** | — |
| `repro_ref_single_copy.py` | 单 src 单 L1、循环 2 无第二次 copy（参照） | 通过 | 挂死（声明顺序版；修正后 OK） | — |
| `probe_p1/p2a/p2b/p2c` | 挂死二分探针（逐步逼近） | 通过 | **全部 RUN OK** | 见 §3 |

## 2. 逐阶段 TIR 检查（核心证据）

`ir/repro_v2_fixed/stage1_lower_legalize.tir`（行 50/52/59/61）：

- ws1：`copy_ub_to_gm(src_ub1→workspace_1)` 写 + `copy_gm_to_l1(workspace_1→A_l1)` 读
- ws3：`copy_ub_to_gm(src_ub2→workspace_3)` 写 + `copy_gm_to_l1(workspace_3→D_l1)` 读

**2 写 2 读完全对称 → CombineCV 通过（stage4 OK）。双 L1 在 TIR/编译层
确实消除了 2:1 失配。** 对照 `repro_v1_same_l1` 的 stage1（行 48/50/57）：
src_ub1 写到 ws1、src_ub2 写到 ws3，而 A_l1 的**唯一读端从 ws3 读**——
同 L1 方案下读端指向"后注册"的 workspace，循环 1 的 gemm 静态可证将
读到 A2 的数据（数据路径已错）。

## 3. 运行时验证（NPU 实测）

- V1（同 L1 双写，修正版）：**aicore 挂死**（`AclrtSynchronizeDeviceWithTimeout
  507014`，两次独立复现）。
- V2（双 L1，修正版）：运行成功但**精度全错**——两个 GEMM 输出 ratio
  ≈ 0.001（o1: 0.001465/0.001221；o2: 0.000977/0.001221），max_abs
  28.8~32.5。golden = CPU fp32 GEMM（A1@X、A2@Y，数据确实不同）。
- 二分探针（P1 单循环单 copy → P2a 加第二循环 → P2b 加 A2 装载 →
  P2c 修正声明顺序）：**全部 RUN OK**，说明挂死/错值只在"第二次
  UB→L1 copy"出现时发生，与第二循环、A2 装载、buffer 声明顺序无关
  （声明顺序只影响 ref 变体自身的挂死与否）。
- 生成代码（`gen_cpp/repro_v2_fixed.cc`）：两个 workspace 各有一对
  CrossCoreSetFlag/CrossCoreWaitFlag（flag 0/1 与 2/3），但其运行时
  行为仍产生错值——**跨核同步链在多 UB→L1 copy 场景下运行时配对
  错误**（[高度怀疑]：SetFlag/WaitFlag 与 MTE2/FIX 事件链的次序或
  slot 配对错位；精确错位点需编译器插桩才能定位，未取得）。

## 4. 回答任务问题

1. **双 L1 是否规避 2:1 编译失配**：是（TIR 2 写 2 读对称、CombineCV
   通过）。
2. **是否保证两个 GEMM 数据正确**：**否**——V2 运行成功但两路输出
   全部错误（ratio≈0.001）；同 L1 双写（V1）则运行挂死。双 L1 只把
   失败模式从"编译失配"转移为"运行时错值"，正确性不成立。
3. **L1 占用**：双 L1 = 2×16KB（A_l1、D_l1 各 64×64 fp32）vs 单 L1
   16KB；单 Buffer 方案 +50% 上行 L1 预算（静态可证）。
4. **GM 搬运量**：V2 = 2 写 + 2 读（4 条 GM copy/循环对）；单写正确
   结构（fp32_native 形态）= 1 写 + 1 读。GM 流量翻倍（静态语句级）。
5. **性能**：因 V2 输出错误，延迟对比无意义（其"快/慢"均不代表可用
   实现）。对比参考：wy_fast 实际算子中 fp32_native（每 (src,dst) 对
   单写单读）完整延迟 4524~4924us（见 perf/PERF_REPORT.md）。
6. **是否值得用于实际算子**：**不值得**。双 L1 不能获得正确结果；
   正确路径仍是每 (src,dst) 对单写单读。该缺陷（多 UB→L1 copy 的
   编译失配 + 运行时挂死/错值）需框架修复（AscendWorkspaceReduction
   的写端全保留/读端去重 + AutoInsertCrossCoreSync 的运行时配对）。

## 5. 结论等级

- [已证实]：双 L1 消除编译期 2:1 失配（逐阶段 TIR）；同 L1 双 src 时
  读端指错 workspace（stage1 TIR 行 48/50/57）；V2 运行全错、V1 挂死
  （NPU 实测，多次复现）；二分探针定位到"第二次 UB→L1 copy"为触发
  条件。
- [高度怀疑]：V2 错值的精确机制（跨核 flag 的运行时配对错位）——
  需要编译器插桩导出 CombineCV 内部态才能证实。
- [未证实]：无。

## 6. 文件清单

```
REPORT.md                          本报告
source/repro_v{1,2}_*.py           双 L1 / 同 L1 变体（原始+修正）
source/repro_ref_single_copy.py    单 copy 参照
source/probe_p{1,2a,2b,2c}*.py     挂死二分探针 + 运行脚本
scripts/stagewise_repro.py         逐阶段 TIR 导出
scripts/check_and_bench.py         正确性 + 延迟 harness
ir/repro_v2_fixed/stage{0..4}*.tir 双 L1 修正版逐阶段 TIR
gen_cpp/repro_v2_fixed.cc          生成 Ascend C（含 flag 链）
precision_logs/                    运行/精度原始输出
checksums.sha256
```