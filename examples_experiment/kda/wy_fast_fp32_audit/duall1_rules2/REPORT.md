# duall1_rules 复核：最小正确性基线诊断（第二轮）

分支：`diag/wy-fast-copy-rules2`（基于 diag/wy-fast-copy-rules @ db42b6ce）。
目标：为上一轮 duall1_rules 的结果建立正确性基线——用一个数据路径清晰、
CPU Golden 对照通过、NPU 稳定运行的最小 GEMM kernel 作为一切结论的前提。
**结论先行：此前提未能建立。** 详情如下。

## 1. 环境与同步配置核实（任务问题 2 的一部分）

- 所有探针与对照组一致使用四件套 PASS_CONFIGS（AUTO_CV_COMBINE /
  AUTO_CV_SYNC / AUTO_SYNC / MEMORY_PLANNING 全 True，均含 AUTO_CV_SYNC）。
- 环境健康度决定性测试：`tilelang.cache.clear_cache()` 后**重新编译**
  wy_fast 的 fp32_native（同一配置、同一工具链），三个输出 ratio 全
  1.0000；并在多个 shape（1,8192,64,128,128 / 1,128,1,128,128 /
  2,256,2,32,64）下全部通过。**环境与编译器产物正常，与新编译无关；
  pass_configs 生效。**（logs/fp32_native_rebuild_ok.log）

## 2. 最小 GEMM 失败现象（全部确定性、非偶发）

每轮以单位阵 X 使 golden = bf16(A1)，输出与 golden 的偏差特征为
全零 / 微小值（1e-33~1e-41）/ NaN / 巨值（1e19~1e31），部分出现"值
错位"（actual 元素等于 golden 的相邻元素）。明细（logs/probe_*.log）：

| 探针 | 结构变量 | 结果 |
|---|---|---|
| t0 | 任务书 T0：fp32 GM→L1 直拷、单 GEMM、bf16 输出链 | FAIL（全 0） |
| t1 | bf16→UB cast→workspace→L1 单 GEMM | FAIL |
| t2/t3 | 两次 GEMM / 双源双 L1 | FAIL（NaN/巨值） |
| g1 | **官方 examples 结构**（`as (cid,_)`、fp32 直出、frag→GM 直拷） | FAIL（全 0） |
| g2 | 官方结构 + bf16 输出链 | **编译失败**（codegen "undefined Variable _"） |
| g3 | 任务书单变量 `as cid` | FAIL |
| g4 | serial(1) 循环包装 | FAIL |
| h1 | GRID=512 + serial(1) | FAIL |
| h2 | GRID=1 + Pipelined(2) | FAIL |
| t0a | 右操作数显式 alloc_L1 | FAIL |
| t0d | GRID=2 多 block | FAIL |
| i0/i1 | 右操作数直拷 vs V 侧中转 | 均 FAIL（i0 出现移位特征） |
| i2 | serial(2) 真双迭代全链循环 | FAIL |
| i4 | i2 + V 侧真实 tile 计算（broadcast+mul） | FAIL |

## 3. 排除与未排除的变量

**已排除（每项均有反例）**：环境/构建产物（fp32_native 重编译通过）；
pass_configs 缺失（同配置 fp32_native 通过）；循环类型（无循环 / serial(1)
/ serial(2) / Pipelined(2) 全部失败）；GRID 大小（1/2/512 全失败）；
右操作数装载路径（直拷 / UB 中转 / tile 计算后中转 全失败）；输出链
（fp32 直拷与 bf16 链路 全失败）；buffer 分配 API（alloc_shared /
alloc_L1 全失败）；V 侧 tile 计算有无（i4 失败）；官方 as (cid,_) 形式
（g1 失败）。另发现独立问题：g2（官方结构+bf16 输出链）触发 codegen
崩溃 "undefined Variable _"（另一个新缺陷，日志留存）。

**未排除（仍可能是决定性差异）**：fp32_native 与最小 kernel 之间剩余
的结构差异（多输出三链、γ/β 独立 V 链、A 输入 4D 布局、
workspace 数量与声明顺序、Pipelined 与 serial 的"混合"布局等）尚未
逐项隔离。

## 4. 回答任务问题（基于本轮证据）

1. **单次搬运复用为何两个 GEMM 都错**：未定位到单一根因。大量正交
   探针表明该失败属于更大范围的"最小 kernel 族普遍失败"现象——连
   官方结构的最小单 GEMM 都失败，因此不能把它归因于搬运复用本身。
2. **同步配置是否未生效或插入错误**：配置生效（同配置 fp32_native
   重编译正确）；"同步插入是否错误"无法直接判定——需要以能运行的
   最小 kernel 为对照才能定位 flag 链差异，而该对照尚未建立。
3. **UB→GM→L1 各阶段是否独立验证正确**：未能做到。fp32_native 的整体
   路径正确（全 shape ratio 1.0），但最小形态无法通过任何中间步骤
   独立验证（workspace 阶段无公开导出点；其余阶段受制于整体错误）。
4. **两次 GEMM 复用同一 L1 能否正确运行**：在 fp32_native（完整结构，
   已验证形态）里正确；在本轮所有最小形态里失败。**运行正确与否依赖
   尚未定位的结构条件，不能说"能"也不能说"不能"。**
5. **错误发生在哪个阶段、TIR/C++ 证据**：未定位（未取得失败点的
   决定性证据；各探针的 TIR/生成代码虽有留存，但因无正确基线对照，
   无法判定何处引入错误）。
6. **五组实验中哪些可归因于编译器缺陷**：在最小基线建立之前，上一轮
   "四种组合均不支持"的结论**应当回退/降级**——数值失败的探针可能受
   同一个未知的"最小 kernel 族"问题影响；仍保留的确定结论只剩：
   - same_source_same_l1 与 same_source_different_l1 编译期 2:1 报错
     （CombineCV 源码强制检查，纯编译期事实，不受数值问题影响）；
   - different_source_same_l1 的 TIR 被改写出错误数据流（静态可证，
     但运行观察被同一未知因素污染）；
   - different_source_different_l1 的"编译通过/TIR 对称"是事实，其
     运行错值是否独立于未知因素，无法确定。
7. **是否建立了可复用基准**：**未建立**。这是本轮的明确负结果。
   fp32_native（完整算子）是现有的唯一正确参照系，但它与最小 kernel
   的差异条件未穷尽。

## 5. 下一步建议（供上游/后续）

1. 以 fp32_native 为起点做"删除法"二分（从完整 kernel 逐块删减），
   而不是从最小往上加——本轮加法路线的变量空间过大。
2. 修复 g2 暴露的独立缺陷（官方结构 + bf16 输出链 → codegen
   "undefined Variable _" 崩溃）后，用官方例子的输出链作为最小基准
   的候选。
3. 最小 kernel 族的全零/巨值模式疑似 L1/L0C 数据未就绪或地址错位，
   值得在 ImageInsight/msprof 下对单个失败 kernel 观察 L1 写读时序。

## 6. 文件清单

```
source/probe_t.py           T0-T3 渐进探针（单位阵验证）
source/probe_g.py           g1-g4 官方结构对照矩阵
source/probe_h.py           h1-h2（GRID/循环正交）
source/probe_i.py           i0-i1（右操作数装载路径）
source/probe_i2.py          i2-i3（真双迭代循环 / 双循环结构）
source/probe_i4.py          i4（V 侧真实 tile 计算）
source/probe_t0x.py         t0a/t0d（alloc_L1 / 多 block）
logs/*.log                  全部原始运行日志
logs/fp32_native_rebuild_ok.log  环境健康性复测
checksums.sha256
```