# wy_fast_bwd 性能分析复核（audit）

范围：GM 流量账本、IO 时间估算、测量口径解释（Event/TaskDur/Mix Block Dim）、
性能差距归因、八个失败候选复查、gk=88 数值契约。全部数字从交付代码逐 T.copy
推导。验收 case：B=1, S=32768, H=8, DK=DV=128, chunk=64, 全 fp32，
GRID = B×H×(S/chunk) = 4096 blocks。

## 1. GM 流量账本（逐 kernel 逐 T.copy，per-block 字节）

tile 尺寸（fp32）：K/G/dw/dk/dg/V/du/A = 64×64×4B = 16KB；BetaFlat 整 chunk
= BS×H×4B = 2KB；Msk = 64×64×4B = 16KB；dbeta_flat 一行 = 64×4B = 256B。

| Kernel | 输入读取 | 中间读取 | 中间写入 | 输出写入 | 总流量 |
|---|---:|---:|---:|---:|---:|
| k1 | BetaFlat 2048 + K/G/dw 各 32768 = 100352 | 0 | dA_part 16384 | 0 | 116736 |
| k2 | BetaFlat 2048 + K/G/A/dw/dk/dg 各 32768（A 2 slices）= 198656 | 0 | dbeta_flat 256 | dk2 32768 + dg2 32768 = 65536 | 264448 |
| v1 | BetaFlat 2048 + V/du 各 32768 + Msk 16384 = 83968 | dA_part 16384 | S_out 16384 | 0 | 116736 |
| v2 | BetaFlat 2048 + V/A/du 各 32768 = 100352 | dbeta_flat 256 | dbeta_flat 256 | dv 32768 + dbeta 256 = 33024 | 133888 |
| zda | A 16384 + Msk 16384 = 32768 | S_in 16384 | 0 | dA 16384 | 65536 |
| **合计/block** | **516096** | **33024** | **16896** | **114944** | **680960** |

× 4096 blocks（1KB=1024B）：

| 类别 | 总量 |
|---|---:|
| 输入读取 | 2.114GB |
| 中间读取 | 0.135GB |
| 中间写入 | 0.069GB |
| 输出写入 | 0.471GB |
| **GM 总流量** | **2.789GB** |

与 Flash r2 账本（697344B×4096=2.856GB）的差异：r2 的 per-block 核算把 dbeta
scatter 的宽 tile staging 计为 133888B 以外的尾量，本账本按最终代码逐 copy 重算
为 680960B/block；差异约 2.4%，不影响结论，本账本为当前代码的精确值。

## 2. compulsory IO 与重复/中间分类对账

compulsory IO（每个用户输入恰好读一次、输出恰好写一次）：

| 张量 | 字节 |
|---|---|
| k, gk, dw, dk, dg | 5 × 134.2MB |
| v, du | 2 × 134.2MB |
| A | 67.1MB |
| beta | 1.05MB |
| dA | 67.1MB |
| dk2, dv, dg2 | 3 × 134.2MB |
| dbeta | 1.05MB |

- compulsory IO = 输入 1007.6MB + 输出 470.7MB = **1.478GB**。
- 对账（compulsory + 各类附加 = 总流量）：
  - K/G/dw 各被 k1/k2 读 2 次：重复 3×134.2 = 402.6MB
  - V/du 各被 v1/v2 读 2 次：重复 2×134.2 = 268.4MB
  - A 被读 5 次（k2 2 + v2 2 + zda 1）：重复 4×67.1 = 268.4MB
  - Beta 被读 4 次（每次整 chunk 2KB×4096=8.2MB）：重复 ≈31.7MB
  - Msk（内部常量，非用户输入）：2 次读 = 134.2MB
  - 中间交接（dA_part 写+读 134.2MB、S_out 写+读 134.2MB、dbeta_flat 读写 ≈2MB）= 0.204GB
  - dk/dg 各读 1 次：无重复 ✓
  - 合计：1478.3 + 402.6 + 268.4 + 268.4 + 31.7 + 134.2 + 204 ≈ 2787.6MB ✓
    与 §1 总流量 2.789GB 一致（1.6MB 差为 Beta/dbeta 尾量的四舍五入）。

**重复读取合计 ≈0.95GB（K/G/dw/V/du/A/Beta），中间交接 ≈0.20GB，
内部常量 Msk ≈0.13GB。**

## 3. IO 时间估算与未解释差距

- **compulsory 估算时间** = 1.478GB / 1263GB/s ≈ **1170us**。
  口径：1263GB/s 是本设备历史实测 D2D 大拷贝带宽（256MiB~1GiB r+w，
  两次独立会话一致），**是测量值而非硬件绝对带宽上限**；1170us 是
  "compulsory IO 在该实测带宽下的估算"，不是物理定律不可达值。准确表述：
  1000us 目标要求有效带宽 ≥1.478TB/s，超出本设备实测 D2D 带宽约 17%。
- **实现流量估算时间** = 2.789GB / 1263GB/s ≈ **2209us**。
- 实测锚点：per-kernel SUM 5893.7us（本轮复测），整链 5994.7us，
  理想化流量时间 2209us → **未解释差距 ≈3.7ms（相对 SUM）**。

### 未解释差距的候选构成（区分证据等级，不可直接相加）

| 因素 | 证据等级 | 量级/说明 |
|---|---|---|
| 小块 GM 访问效率 | 推断（有效带宽 ~80GB/s 仅为实测 D2D 的 6%，msprof Memory 组） | 大量 2KB/16KB 小块搬运达不到大拷贝带宽，方向确定、数值未单独标定 |
| GM 访问延迟 | 推断（与上项重叠） | 与小块效率同源，不单独加 |
| 跨核同步等待 | **实测**：AIC wait_ib ≈0.92~1.04us/block（OPPROF 读数） | 与搬运/流水重叠，wall-clock 贡献未单独标定 |
| Pipeline prologue/epilogue | 推断（块级 prologue 的 beta gather 链与 4D 地址计算在代码中可见） | 计入 per-block 关键路径，未单独标定 |
| Block 调度固定成本 | 推断 | 未单独标定 |
| Host 侧调用开销 | 事件口径不含；首 rep 暴露 JIT 分发 | do_bench 口径已排除，不计入 |

- 已排除解释：Cube 算力（cube_ratio 0.03）、带宽饱和（6% 利用率）。
- **归因边界**：3.7ms 差距只能证明"非理想化带宽时间"，其中 wait_ib ≈1us/block
  是唯一有 msprof 实测的单项（且与搬运重叠、不能直接 4096×1us 相加）；
  其余因素均属代码结构推断。此前"per-block 固定开销 0.88us/block"的
  表述作废——那是两种口径直接相减的结果，无独立证据支持。

## 4. 测量口径解释（Event / TaskDur / SUM / 整链）

| 指标 | 数值 | 统计内容 |
|---|---:|---|
| k1 Event 时间 | 1302.8us | torch.npu.Event 对包住单次 k1 调用（链内），含排队与相邻 kernel 的重叠边界 |
| k1 TaskDur | 1023.5us | msprof op 隔离采集（单算子 launch）的设备侧任务时长 |
| per-kernel SUM | 5893.7us | 五 kernel 各自 Event 均值之和 |
| 整链时间 | 5994.7us | 一对 Event 包住五 kernel 整链 |

- **Event vs TaskDur**：口径不同。Event 在五 kernel 链中逐 kernel 记录，
  相邻 kernel 的 launch 排队与尾部重叠计入区间；TaskDur 来自 OPPROF
  隔离采集（每个 kernel 单独 warm-up/launch 5 次），无链式前后文。
  k1 差 ≈280us、k2 差 ≈3us 的方向与"k1 链首受 launch 队列影响、k2 中间
  稳定"一致——但该解释为**推断**（未做逐次 launch trace 验证）。
- **SUM vs 整链**：差 101us（1.7%）。SUM 的每 kernel Event 各自独立
  记录，链中 kernel 间缝隙重复计入了部分边界；整链一对事件只计一次
  边界。此为口径细节差异，未进一步取证。
- **Mix Block Dim=8**：来自 OPPROF OpBasicInfo.csv 的字段（k1 行：
  Block Dim=4096、Mix Block Dim=8）。该字段的权威语义**未找到 CANN
  文档定义，不猜测**；可陈述的事实：当前 kernel 是 C/V 混合（mix）算子
  类型（Op Type=mix），BlockDim=4096 是总 block 数。Mix Block Dim 与
  Cube/Vector 任务映射的关系标记为**待验证**。

## 5. 三个优化方向核查（保留上轮结论）

- **Beta 重复读取**：冗余 31.7MB（总流量 1.1%），`T.copy` BufferRegion 无
  stride 语义（tvm/tir/stmt.py：List[Range]），DSL 层无跨步直读路径，
  历史同构变体实测净负 → 排除。
- **A 重复读取**：冗余 268.4MB（最大单项），三条削减路径（直列化/LICM/
  kernel 合并）均被工具链缺陷阻塞（实测）→ 工具链修复后优先重验。
- **Block 数**：4096 blocks / 20 AI Cores ≈205 waves；Cube 负载 3%；
  2-chunk 拼接（C4）被同步配对缺陷阻塞。

## 6. 八个失败候选复查（同上轮，结论不变）

2 个算法本质冲突（hf32 精度、混合拆分权衡）排除；6 个工具链缺陷中 4 个
（直列化×2、双 chunk、全 pipe）工具链修复后值得重验，其余证据充分排除。
与 Flash r2 的 resume_condition 一致。

## 7. gk=88 数值契约

- 2^88 ≈ 3.09e26 < fp32 最大有限值 3.40e38，**fp32 表示不会溢出**。
- gk=88 是**扩展数值压力输入**，不是典型上游 KDA gate 值域（正常训练中
  gate 累积量级远小于此；上游无显式 gate 上界源码约束）。
- 正式 API 契约：**接受任意有限 fp32 输入**（kernel 数值路径对全部 fp32
  有限域有定义；inf/nan 为诊断性输入，非正式契约）。
- 测试契约：bnd_dbound（gk=88）为阻塞精度测试，用相对误差口径
  （逐元素 atol+rtol·|golden| + matched_ratio ≥0.99），不放宽阈值。
- 大值域绝对误差硬帽（1e-2）仅适用于单位量级输出，对 1e21~1e26 量级
  输出改用相对口径，此为量级适配而非阈值放宽（已在上轮报告说明）。

## 8. 设备拓扑证据（不变）

CANN 9.2.0 `Ascend910B3.ini` `[SoCInfo] ai_core_cnt=20`；npu-smi 单卡
910B3（HBM 64GB）；msprof OpBasicInfo BlockDim=4096、1800MHz 满频。
