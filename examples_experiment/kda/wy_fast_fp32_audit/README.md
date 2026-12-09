# wy_fast native-FP32 对照实验核查材料（audit）

本目录是对 wy_fast（KDA chunked WY 前向 recompute_w_u_fwd）算子的一次
**GEMM 精度链对照实验**的全部留存材料：bf16 hi/lo 双发基线 vs native FP32
单发变体。目的不是证明某一方案更优，而是把实验中实际使用的代码、日志、
IR 证据完整公开，供外部审查者独立判断以下三个结论是否成立：

1. 单循环改为 native FP32 时精度通过、但 do_bench 性能慢 2.55%（U 循环）/
   4.05%（W/KG 循环）；
2. 两个循环同时改 FP32 时，CombineCV 报 `Mismatch in sync points between
   cube and vec for workspace workspace_4: cube has 1, vec has 2`；
3. 对失败机理的归因是否正确。

> 证据等级约定（README 与文件间引用统一使用）：
> **[源码]** = 直接阅读仓库源码 / 实验代码可证明；**[日志]** = 实验运行
> 日志可证明；**[硬件]** = 公开硬件规格推导；**[推测]** = 尚未取得直接
> 证据的判断。不得把等级混淆使用。

---

## 1. 本实验要解决的问题

交付实现（`../wy_fast.py`，bf16 hi/lo：右操作数拆 bf16 hi/lo 两次 GEMM、
fp32 L0C 累加）最初选型依据是早期工具链 "fp32 A/B operand 损坏" 的规避
设计。本实验在最新基线（tilelang 0.1.4+330ccc4e）上重新验证 native FP32
单发路径是否可用、更快或更慢、以及全量 FP32 能否编译。

## 2. 两种方案的实现区别

| 维度 | bf16 hi/lo（基线 = 交付版） | native FP32（变体） |
|---|---|---|
| A 矩阵（A_c，64×64 bf16 输入） | prologue 一次 `T.copy` GM→L1，**保持 bf16**，C 侧直载，无跨核中转 | prologue GM→UB(bf16) → UB 内 cast fp32 → 每循环迭代 UB→L1；由于 cast 过程在 V 侧，**A 的 fp32 版本经 GM workspace 跨核中转** |
| 右操作数（β⊙v / β⊙k⊙2^g） | fp32 拆 hi/lo 两个 bf16，两次 `gemm_v0` 累加 | 保持 fp32，一次 `gemm_v0` |
| 每迭代 GEMM 次数 | 2 | 1 |
| GEMM 输入 dtype | bf16 × bf16 | fp32 × fp32 |

## 3. 五个实验变体（均在 `source/`，SHA256 见 `checksums.sha256`）

| 文件 | 内容 | 修改点 |
|---|---|---|
| `source/baseline_bf16_hilo.py` | bf16 hi/lo 基线（= 交付版 wy_fast.py 原文件，当时实验所用） | — |
| `source/fp32_u_only.py` | U 循环 native FP32 单发；W/KG 循环保持 hi/lo | U 循环：删 hi/lo 六 buffer，加 `vb_l1` fp32，`gemm_v0(A_l1_u, vb_l1)` 单发；A 双 staging（U 用 fp32、W/KG 用 bf16） |
| `source/fp32_wkg_only.py` | W/KG 循环 native FP32；U 循环保持 hi/lo | 对称修改：W/KG 的 `kbg_l1` fp32 单发 |
| `source/fp32_both.py` | 两循环同时 native FP32 | 两循环都单发；A staging 共享一个 buf（`A_l1` fp32）。**编译失败** |
| `source/fp32_sync_off.py` | fp32_both + `TL_ASCEND_AUTO_CV_SYNC: False` | pass_configs 仅此一处差异。**编译过、精度崩溃** |
| `source/fp32_both_split_a_staging.py` | fp32_both + A staging 拆成 `A_l1_u`/`A_l1_k` 两个独立 buf | 试探"共享 A staging 是失配源"。**仍编译失败（同一错误）** |
| `source/fp32_both_serial_u.py` | fp32_both + U 循环改 `T.serial` | 试探"Pipelined 与 serial 混排是失配源"。**仍编译失败（同一错误）** |

每个变体相对基线的完整 unified diff：`source/diff_baseline_to_*.patch`。
benchmark/精度/探针脚本：`scripts/`（均为实验当次执行的原文件）。

## 4. 单循环 FP32 的精度与性能结果

**[日志]** 执行脚本 `scripts/probe_fp32ge_ab.py`（口径：NPU Event、
warmup=20、rep=10、均值，仅设备侧；计时只包裹 `wy_fast()` 调用，不含
张量构造、H2D/D2H 与 JIT；每次调用含 host 分发，但 4.7ms 级 kernel 远大于
~435us 分发，队列被 kernel 塞满，事件对量到的是 kernel 时长）。
原始输出见 `compiler/joblogs_historical/ab.stdout.log`（当日命令仅经过
`grep -E 'SMOKE|BENCH'` 过滤，数字未经加工）。

| 实验 | 10 次原始计时（us） | 均值（us） | vs 基线 |
|---|---|---|---|
| 基线 hi/lo | 5287.4, 4719.0, 4717.7, 4707.0, 4697.6, 4710.4, 4720.3, 4707.5, 4715.4, 4718.7 | 4770.1 | — |
| fp32_u_only | 5473.0, 4828.6, 4832.6, 4834.8, 4824.5, 4821.4, 4822.3, 4817.2, 4831.9, 4829.5 | 4891.6 | +2.55% |
| fp32_wkg_only | 5411.4, 4927.0, 4923.3, 4916.6, 4909.3, 4906.4, 4916.1, 4906.6, 4911.9, 4902.5 | 4963.1 | +4.05% |

均值计算 = `sum(times) / len(times)`（脚本 `scripts/probe_fp32ge_ab.py`
`do_bench`）。首 rep 偏高为稳定前排队效应，未剔除。

**精度 [日志]**（small=(2,256,2,32,64) 与 benchmark=(1,8192,64,128,128)，
golden = `scripts/test_wy_fast_harness.py` 的 fp32 域 chunk 循环参考，
判定 = 该 harness 的 `check_precision`（atol 2^-10 / rtol 2^-6 /
max_abs 1e0 / ratio >= 0.99），原始输出 `compiler/joblogs_historical/bisect.stdout.log`
与 `benchmark/smoke/`）：

| 变体 | shape | w/u/kg ratio | w/u/kg max_abs |
|---|---|---|---|
| fp32_u_only | small | 1.0000 / 1.0000 / 1.0000 | 1.250e-01 / 6.250e-02 / 0 |
| fp32_u_only | bench | 1.0000 / 1.0000 / 1.0000 | 5.000e-01 / 1.250e-01 / 2.500e-01 |
| fp32_wkg_only | small | 1.0000 / 1.0000 / 1.0000 | 6.250e-02 / 6.250e-02 / 0 |
| fp32_wkg_only | bench | 1.0000 / 1.0000 / 1.0000 | 2.500e-01 / 1.250e-01 / 2.500e-01 |

两个单循环变体的**完整编译日志**：`compiler/fp32_u_only.*.log`、
`compiler/fp32_wkg_only.*.log`；生成 C++：`compiler/generated_cpp/`。
msprof 画像：本系列实验**未采集**（缺失），仅有基线交付轮的 OPPROF 数据
（不属本对照实验，未收录）。

## 5. 双循环 FP32 的编译失败情况

**[日志]** 7 个独立 Python 进程（`scripts/gen_evidence.py` 段 A，每个进程
全新解释器，异常不捕获、原样写出），全部 exit=1、同一错误：
`TVMError: Mismatch in sync points between cube and vec for workspace
workspace_4: cube has 1, vec has 2`
（`src/transform/ascend_combinecv.cc:380`）。完整 stdout/stderr/exit 见
`compiler/compile_both/compile_both_fp32_attempt_01..07.*`。
更早的 4 次以同样变体文件、同样配置发生的失败（历史执行）：
`compiler/joblogs_historical/verify.stdout.log`（1 次）、
`e1.stdout.log`（2 次，split-A 变体）、`ab.stdout.log` 内 e3（1 次，
serial-U 变体）——注意这些历史日志因当日命令含 `tail`/`grep`，正文被
截断，仅保留尾部；去重不可恢复部分见第 10 节。

## 6. 关闭自动 CV 同步后的精度结果

**[日志]** `fp32_sync_off`（唯一差异 `TL_ASCEND_AUTO_CV_SYNC: False`，
其余三个开关与基线一致）可编译，但结果错误，3 次独立进程一致：
`compiler/joblogs_historical/stability.stdout.log`：

| 轮次 | w ratio | u ratio | kg ratio |
|---|---|---|---|
| round0 | 0.0000 | 0.0001 | 1.0000 |
| round1 | 0.0000 | 0.0001 | 1.0000 |
| round2 | 0.0000 | 0.0001 | 1.0000 |

（w/u 依赖 C/V 跨核中转，全错；kg 是纯 V 链，正确。）该对照证明
`TL_ASCEND_AUTO_CV_SYNC` 是本算子 C/V 交互的必要开关，失配不是"该关
没关"而是"开着也崩"。

## 7. CombineCV 报错涉及的 workspace 与访问关系

**[源码]** `AutoInsertCrossCoreSync::AutoInsert`
（`src/transform/ascend_combinecv.cc`，公开仓库 ascendc_pto 分支）按
workspace 名字收集 cube_pipe 与 vec_pipe 两侧的 GM copy 语句（
`copy_gm_to_l1` / `copy_ub_to_gm` 等，见其 `GM_COPY_CFG_INFOS`），并要求
每个 workspace 两侧语句数相等，否则 `LOG(FATAL)`。

**[源码]** **workspace_4 的语义溯源**（`compiler/ir2/wy_fast_fp32ge_pre_combinecv.tir`，
取法见第 9 节，为 CombineCV 执行前的 IR）：
- 第 7 行：`workspace_4: T.Buffer((2, 8192, 64, 64), "float32")`；
- 第 82 行（U 循环，Pipelined 后的 stage 结构内）：
  `copy_ub_to_gm<float,64,64>(a_ub -> workspace_4)` —— **V 侧把 A 的
  fp32 版本 a_ub 写入 workspace_4**；
- 第 90 行（同循环）：`copy_gm_to_l1<float,64,64>(workspace_4 -> A_l1)`
  —— C 侧读回 L1 作 GEMM 左操作数；
- 第 120 行（W/KG 循环）：又一次 `copy_ub_to_gm(a_ub -> workspace_4)`。

即 **workspace_4 = A 矩阵（A_c）fp32 版本（a_ub）的跨核 GM 中转缓冲**。
它只在 native FP32 变体出现：基线 A 为 bf16，`copy_gm_to_l1` 由 Cube 侧
经 MTE2 直载、不经过 V 侧 UB cast，因此没有这个 workspace。

**[推测]** 失配计数（cube 1 / vec 2）发生在 CombineCV pass **内部**
Substitute 变换之后的 IR 上：pre-CombineCV IR 中 workspace_4 两侧语句各 2
条（对称），但 CombineCV 内部变换后两侧数量不对称。导致不对称的具体内部
语句形态 **未取得**：AutoInsert 运行于 pass 内部，其输入 IR 无公开导出点，
导出需要编译器插桩（本任务禁止修改编译器）。因此"cube 侧为什么只剩 1"
属未验证推测。可以确认的是：错误对象 workspace_4 的语义 = A 的 fp32
跨核 staging；错误检查 = 两侧 GM copy 语句数必须相等。

**对原报告的更正**：原报告把失败简化为"GEMM 从每迭代 2 次变 1 次导致
计数不对称"。按当前 IR 证据，更准确的表述是：**native FP32 使 A 的 cast
发生在 V 侧，引入跨核中转 workspace_4；CombineCV 内部变换后该 workspace
在 cube/vec 两侧的 sync point 数不对称**。GEMM 次数的变化只是伴随差异。
（split-A 与 serial-U 变体同样失败，说明失配与"A staging 是否共享"、
"U 是否 Pipelined"无关。）

## 8. A 矩阵转换与数据搬运差异

**[源码]** 基线（`source/baseline_bf16_hilo.py`）：
prologue `T.copy(A[...], A_l1)` 一次，`A_l1` bf16 L1（64×64×2B=8KB），
循环内不重拷。每块 A 相关搬运：GM→L1 8KB，仅此一次。

**[源码]** FP32 变体（`source/fp32_both.py`）：prologue
`A -> a_bf`(bf16 UB, 8KB) + `a_bf -> a_ub`(cast fp32 UB, 16KB) 一次；
随后 **每个循环迭代体内** `T.copy(a_ub, A_l1)`（UB→L1，16KB）。经
`compiler/ir2/*.tir` 证实该 UB→L1 的 copy 被 CrossCorePipeline 展开为
`copy_ub_to_gm(a_ub → workspace_4)` + `copy_gm_to_l1(workspace_4 → A_l1)`。
benchmark 形状（DV=DK=128，U 2 迭代 + W/KG 2 迭代）下每块 A 相关 GM 流量：
8KB + 4×16KB（workspace 写）+ 4×16KB（L1 读）= 136KB（未计 L2 命中，
[推测] 部分流量被 L2 吸收，吸收比例未测量）。

**[源码]** A 是否必须在循环内重拷：实验代码把 `copy(a_ub, A_l1)` 写在
循环体内（每次迭代执行）。serial 循环中 A 是循环不变量，理论上存在
hoist 到循环外的写法；**未做该变体实验**（未验证）。

**[推测]** fp32 单发性能劣化的构成 = ① [硬件] 910B3 Cube fp32 GEMM 吞吐
为 bf16 的一半（公开规格），1 次 fp32 GEMM 与 2 次 bf16 GEMM 的 Cube
耗时相当；② [源码+IR] A 的额外 cast 与跨核中继流量。两部分各自的
实测占比：**未测**（本系列实验未采 msprof，缺失）。

## 9. 证据采集方法与中间 IR

`compiler/ir/`：4 个可编译变体（基线/u_only/wkg_only/sync_off）的
pre-CombineCV TIR，由 `scripts/gen_evidence_tir.py` 生成——用公开 API
手动执行与引擎相同的 pass 链（LowerAndLegalize →
PlanAndUpdateBufferAllocationLocation → CrossCorePipeline），在
CombineCV **之前**截断 dump。**[日志]**
`compiler/ir2/`：fp32_both 与 sync_off 的 prim_func 与 pre-CombineCV TIR，
由 `scripts/gen_evidence_primfunc.py` 生成——通过 monkey-patch 模块属性
`tilelang.jit.compile`（公开属性）在工厂产出 PrimFunc、进入编译前捕获
IR，随后调用原编译函数、保留原始失败。注意：实验文件本身**未修改**，
编译器**未修改**；该取证手段不影响失败本身。fp32_both 的
`pass_chain.log` 表明手动链到 CombineCV 前全部成功，失败位置就是
CombineCV 内部的 AutoInsert。
CombineCV 执行**过程中**（Substitute 之后、AutoInsert 之前）的中间 IR：
**未取得、缺失**（无公开导出点）。

编译产物中 workspace 的即时检查脚本原型取自 `scripts/` 内
`probe_fp32ge.py` 同批工具（细分写法见文件）。

## 10. 已证实结论（汇总）

1. **[日志]** native FP32 单发在最新提交（330ccc4e）的 NPU 上可编译、
   精度通过（4/4 smoke，ratio 1.0000）。
2. **[日志]** 单循环 FP32 性能慢 2.55%/4.05%（同窗口 A/B，原始数据见
   §4；构成分解未测，见 §8）。
3. **[日志+源码]** 全 fp32 双循环编译失败，7+4 次独立进程一致；
   错误检查逻辑位于 `ascend_combinecv.cc:380`；错误对象 workspace_4 =
   A 的 fp32 跨核 GM staging（IR 直接证据）。
4. **[日志]** 关闭 `TL_ASCEND_AUTO_CV_SYNC` 可编译但 w/u 精度崩溃，
   证明该开关必要。
5. **[源码]** 失配与 A staging 是否共享、U 是否 Pipelined 无关
   （两个对照变体同样失败）。
6. **[硬件]** 910B3 fp32 Cube 吞吐约为 bf16 一半（公开规格），据此
   1 次 fp32 GEMM 与 2 次 bf16 GEMM 的 Cube 耗时同量级。

**缺失/未能取得**：CombineCV 内部（Substitute 后）的精确语句形态与
"cube has 1" 的来源；A 搬运中 L2 命中占比；fp32 变体的 msprof 分项
（MTE/Cube/Vector）；A hoist 变体实验；部分历史日志被当日 `tail`/`grep`
截断的部分（见 §5）。

## 11. 测试环境

| 项 | 值 | 证据 |
|---|---|---|
| NPU 型号 | 910B3（npu-smi 25.5.0，单卡） | `env/env_info.txt` |
| CANN Toolkit | 9.2.0（路径 /home/developer/Ascend/cann-9.2.0） | `env/env_info.txt` |
| Driver | 25.5.0（Innerversion V100R001C23SPC005B219） | `env/env_info.txt` |
| Firmware | 未知（未采集到独立版本号） | — |
| TileLang-Ascend | 0.1.4+330ccc4e9c42a6e956b7685f7ae6b233ff351dba | `env/env_info.txt` |
| Catlass | v2.2.0（3rdparty/catlass/version） | 主仓源码 |
| PyTorch / torch_npu | 2.7.1+cpu / 2.7.1.post11 | `env/env_info.txt` |
| Python | 3.12.9 | `env/env_info.txt` |
| pass_configs | 四开关（AUTO_CV_COMBINE/AUTO_CV_SYNC/AUTO_SYNC/MEMORY_PLANNING 全 True，sync_off 变体 AUTO_CV_SYNC=False） | 各 `source/*.py` |
| 运行时环境变量 | ASCEND_* / LD_LIBRARY_PATH 等 | `env/env_info.txt` |
| 测试 shape/dtype | (2,256,2,32,64) 与 (1,8192,64,128,128)；k/v/beta/A bf16、gk fp32、输出 bf16 | `scripts/` |

## 12. 目录内容

```
source/        六/七个实验变体 + 基线（当时真实执行的原文件）+ diff
scripts/       当时执行的 benchmark/精度/探针/取证脚本
benchmark/     精度 smoke 复现输出（smoke/）
compiler/      7 次独立失败编译日志、三个成功编译日志、生成 C++、
               pre-CombineCV TIR（ir/ 与 ir2/）、历史 job 日志
env/           环境信息采集
checksums.sha256  全部文件的 SHA256
```