# wy_fast_bwd 性能分析复核（audit）

范围：IO 下界核算、三个优化方向（Beta/A 重复读、block 数）、八个失败候选复查。
全部数字基于交付代码逐 T.copy 独立核算。验收 case：
B=1, S=32768, H=8, DK=DV=128, chunk=64, 全 fp32（4096 blocks）。

## 1. IO 时间估算（区分三个口径）

### 1.1 compulsory IO（每个输入恰好读一次、输出恰好写一次）

| 张量 | 字节 |
|---|---|
| k, gk, dw, dk, dg | 5 × 134.2MB |
| v, du | 2 × 134.2MB |
| A | 67.1MB |
| beta | 1.05MB |
| dA | 67.1MB |
| dk2, dv, dg2 | 3 × 134.2MB |
| dbeta | 1.05MB |

- 输入合计 = 1007.6MB；输出 = 470.7MB；**compulsory IO = 1.478GB**。
- **估算时间 = 1478MB / 实测 D2D 带宽（1263GB/s）≈ 1170us**。
- 口径声明：1263GB/s 是本设备实测的 D2D 大拷贝带宽（256MiB~1GiB r+w，
  两次独立会话测量一致），**不是硬件规格宣称的绝对带宽上限**；1170us 是
  "compulsory IO 在该实测带宽下的时间估算"，不是物理定律意义上的不可达值。
  结论的准确表述：1000us 目标要求有效带宽 ≥1.478TB/s，超出本设备实测 D2D
  带宽约 17%，在该测量条件下不可达。

### 1.2 当前实现的真实 GM 流量（逐 kernel 逐 T.copy，每 block）

| kernel | 读 | 写 | 合计 |
|---|---|---|---|
| k1 | BetaFlat 2KB + K/G/dw 各 32KB | dA_part 16KB | 114KB |
| k2 | BetaFlat 2KB + K/G/A/dw/dk/dg 各 32KB（A 2 slices 重读） | dk2/dg2 各 32KB + dbeta_flat 256B | 258KB |
| v1 | BetaFlat 2KB + V/du 各 32KB + Msk 16KB + dA_part 16KB | S_out 16KB | 114KB |
| v2 | BetaFlat 2KB + V/A/du 各 32KB + dbeta_flat 256B | dv 32KB + dbeta/dbeta_flat | 130KB |
| zda | S_in/A/Msk 各 16KB | dA 16KB | 64KB |

- 合计 680KB/block × 4096 ≈ **2.79GB**（Flash 账本独立核算 697344B×4096=2.856GB，
  同量级）→ 实测带宽下 **≈2210~2260us**（实现流量的时间估算）。
- **compulsory（1170us 估算）与实现流量（≈2260us 估算）必须区分**：前者是
  理论下界，后者是当前六 kernel 架构的流量下限。实测 5872us（per-kernel SUM）
  是流量下限的 ≈2.6 倍，剩余 ≈3.6ms 是"非流量开销"（见 §3）。

### 1.3 冗余流量构成（实现 vs compulsory 之差 ≈1.31GB）

| 项 | 冗余量 | 原因 |
|---|---|---|
| K/G/dw/du 各被 2 个 kernel 读 | 4×134.2 = 537MB | 六 kernel 拆分，无跨 kernel 缓存 |
| A 被 5 次读（k2 2 + v2 2 + zda 1） | 4×67.1 = 268MB | A 每 K-slice 重读 + 跨 kernel |
| Msk 被 v1/zda 各读一次 | 134MB | 常量 mask，无片上驻留 |
| dA_part/S_out GM 交接写+读 | 268MB | kernel 间握手 |
| Beta 整 chunk 读（BS×H 而非 BS） | ~40MB | 见 §2 |

## 2. 三个优化方向核查

### 方向 A：Beta 重复读取
- 现状：每 kernel 读 `BetaFlat[bb, s0*H:(s0+BS)*H]`（BS×H=512 元素，H=8 时 2KB）
  再 `T.tile.gather` 取当前 head 的 64 个，实际使用率 1/H。
- 冗余 2KB × 5 × 4096 = 41MB（总流量 1.5%），非瓶颈。
- **DSL 层无跨步直读路径**：`T.copy` 的 BufferRegion 只有 (min, extent)，
  无 stride 语义（tvm/tir/stmt.py：BufferRegion = List[Range]）；gather 链
  已是 DSL 层面取列的现行做法。底层 DataCopyPad 的 stride 模式未通过
  tilelang DSL 暴露。
- 结论：**方向 A 排除**（收益 1.5% 且无 DSL 实现路径；历史同构变体
  host 常量化实测净负）。

### 方向 B：A 的重复读取
- 现状：A 被读 5 次共 335.5MB（compulsory 67.1MB，冗余 268MB 为最大单项）。
- 削减路径均已实测阻塞：
  - 直列化省 A 重读（C2/C3）→ workspace-reduction 把直列 UB→L1 transit
    改成 GM 往返，净 +0.8%/+2.3%（实测）。
  - 循环不变代码提升（A 装载提出 Pipelined body）→ prologue V→C 交换被
    pipeline pass 错误版本化（工具链缺陷，历史实测）。
  - kernel 合并（k2/v2）→ 多 gemm-group 损坏 L0C staging（工具链缺陷）。
- 结论：**268MB（≈212us 估算）是最大单项冗余，但已知削减路径全被工具链
  缺陷阻塞**；工具链修复后优先重验。

### 方向 C：Block 数量与固定开销
- GRID = B×H×(S/chunk) = 4096；设备 20 AI Cores（见 §4），每 kernel
  ≈4096/20 ≈ 205 waves；msprof 实测每 block 关键路径 4.9~5.5us。
- Cube 负载极低（cube_ratio 0.03）；per-block 时间与 GM 流量大小几乎解耦
  （k1 114KB 与 k2 258KB 同为 ~5us/block）→ per-block 固定成本主导。
- Block 数削减：唯一尝试 C4（2-chunk M=128，4096→2048）编译失败
  （AutoInsertCrossCoreSync 对共享 UB 源的切片 transit 配对缺陷）。
- "20 组 CV 核 ≠ block 数上限"：4096 blocks 在 20 核上平铺为 205 waves，
  调度轮次本身不是瓶颈，per-block 固定成本才是。

## 3. 固定开销归因（区分，不可直接相加）

实测锚点：整链 6020us（torch.npu.Event 整链事件口径，新基线 6e086ff7 交付
复测）；per-kernel SUM 5872us（逐 kernel 事件，r2 三窗口均值 5895us）。

各组成部分（msprof OPPROF k1 TaskDur 1023.5us / BlockDim 4096 / 满频
1800MHz；PROF 链式 task_time 与事件口径交叉一致）：

| 组成 | 证据与量级 | 说明 |
|---|---|---|
| GM 搬运（实现流量） | ≈2.79GB / 1263GB/s ≈ 2210~2260us | 实现流量估算，见 §1.2 |
| 跨核同步等待 | AIC wait_ib ≈0.92~1.04us/block（OPPROF） | 与搬运重叠，不单独加 |
| Pipeline prologue/epilogue | 块级 prologue（beta gather 链、4D 切片地址计算） | 计入 per-block 固定成本 |
| per-block 固定成本 | 每 block 关键路径 4.9~5.5us（含上述各项的重叠） | 与流量解耦，主导项 |
| Host 侧调用开销 | do_bench 口径（设备事件）不含；首 rep 暴露 JIT 分发 | 不计入设备侧时间 |

- **这些部分存在重叠（跨核等待与搬运并行、prologue 与前一 block 流水），
  不能直接相加**；每 block 关键路径 4.9~5.5us 是它们的墙钟合成。
- 归因结论：5872us ≈ 流量下限 2260us + 每 block 固定成本的非重叠部分。
  per-block 固定成本 ≈ (5872 - 2260)/4096 ≈ 0.88us/block 的非重叠增量，
  与 msprof 的 wait_ib ≈1us/block 量级吻合——**跨核同步等待是固定成本的
  主要构成**（推断，依据 OPPROF wait_ib 读数）。

## 4. 设备拓扑证据

- **设备**：Ascend 910B3 单卡（npu-smi：Chip 910B3，HBM 65536MB，OK）。
- **AI Core 数 = 20**：CANN 9.2.0 平台配置
  `/home/developer/Ascend/cann-9.2.0/aarch64-linux/data/platform_config/Ascend910B3.ini`
  的 `[SoCInfo] ai_core_cnt=20`（权威运行时证据）。
- 修正历史错误：早前分析文档曾写 "Cube=24 Vector=48"——那是 910B2 族系
  典型值（同目录 `Ascend910B2.ini ai_core_cnt=24`），套用在 910B3 上是
  统计错误，本版全部改为 20 核口径（waves = 4096/20 ≈ 205）。
- msprof 调度证据：OpBasicInfo.csv（k1）TaskDur 1023.5us / BlockDim 4096 /
  Mix Block Dim 8 / Current Freq 1800MHz（满频）；每 block ≈ 1023.5/205 ≈ 5.0us
  与"4.9~5.5us/block"一致。
- "20 组 CV 核"即 20 AI Cores（每 core 一组 Cube+Vector），与 20 核口径
  是同一事实的两种说法。

## 5. 八个失败候选复查

| # | 候选 | 失败原因 | 算法 or 工具链 | 可否绕开 | 实验充分性 | 值得重验？ |
|---|---|---|---|---|---|---|
| 1 | r2-C1 use_hf32 | 精度失败（dA ratio 0.92，5 层链式 gemm 放大 tf32 尾数误差） | 算法（与 fp32 门禁结构性冲突） | 无 | 充分 | **否** |
| 2 | r2-C2 k2 直列化 | +0.8% 无收益（精度过） | 工具链（直列 transit 被 workspace-reduction GM 化） | 无 | 充分 | 工具链修复后**可重验** |
| 3 | r2-C3 k1/v1 直列化 | +2.3%（k1 +5.8%） | 同上 | 无 | 充分 | 同上 |
| 4 | r2-C4 双 chunk M=128 | 编译失败 | 工具链（CV emitter 切片 transit 配对缺陷） | 3 轮修复均失败 | 充分 | 工具链修复后**可重验** |
| 5 | r1-V2 单 kernel 全 pipe | 编译失败（FlagID 静态分配上限） | 工具链（TPush.hpp 断言） | 站点数不可减 | 充分 | **否** |
| 6 | r1-V3 双 kernel 全 pipe | 精度失败（pipe 循环内 CV 竞态） | 工具链（运行时竞态） | 无 | 充分 | 工具链修复后**可重验** |
| 7 | r1-V4 混合拆分 | +3.7% 回滚 | 架构（边界同步+S_mid 往返 > 收益） | 收益上界已实测标定 | 充分 | **否** |
| 8 | r1-C4/C4c 双 chunk（serial 外层） | 编译/精度失败 | 工具链（serial V→C 陷阱） | 随 r2-C4 一并等修复 | 充分 | 随 #4 重验 |

2 个是算法本质冲突，6 个是工具链缺陷；4 个在工具链修复后值得重验，
其余 4 个证据充分排除。与 Flash r2 的 resume_condition（workspace-reduction
直列 transit / CV emitter 切片配对 / 多 Pipelined body）一致。
