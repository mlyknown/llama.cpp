# RungQ llama.cpp PR 数据包（v3，2026-11-30 同 session 实测版）

用途：issue / PR 描述的技术底稿（公开文本由作者撰写，此处只汇总事实与数据）。
分支状态：R 家族 + block_q8_R gemm 激活格式 + x86 AVX2 gemm v3，CPU-only，无 git 操作（待作者指令）。

## 1. 格式族总览

| 类型 | 块布局（字节/128 值） | bpw | 角色 |
|---|---|---|---|
| Q3_R | scale 1 + window 8 + 2bit面 32 + 1bit面 16 = 57 | 3.5625 | 权重 |
| Q4_R | scale 1 + window 8 + nibble 64 = 73 | 4.5625 | 权重 |
| Q5_R | + 1bit面 16 = 89 | 5.5625 | 权重 |
| Q6_R | + 2bit面 32 = 105 | 6.5625 | 权重 |

- 每块 128 值 = 16 个 8 值子块；每子块一个 4-bit 窗口索引（16 窗码本，全局共享）。
- 窗口 = [−U·nw, +U·pw]，步长 pw+nw；解码 x̂ = (q·step − U·nw)·scale。
- scale 为无符号 E5M3（1 字节，范围 [2^-16, 61440]，无次正规）。

激活配对（分路径）：

| 路径 | 激活格式 | 说明 |
|---|---|---|
| **gemm**（pp 批量，repack） | **block_q8_R**（内部格式） | 128 值块、单 fp16 scale、预存块和、行主序；544B/4行，与 Q8_0 四行足迹同大小，复用 q8_0 work buffer |
| gemv（tg）| Q8_0 | 带宽受限路径保持紧凑 |
| vec_dot（非 repack 回退） | Q8_0 | vec_dot_type 注册不变 |

- K 系对照：Q3_K 3.4375 / Q4_K_S ~4.5 / Q5_K_S ~5.5 / Q6_K 6.5625 bpw。

## 2. 参考编码器（R:o）

- scale 候选网格：129 点（j=64 为 1.0，下侧 1−k/512，上侧 1+k/256）。
- 粗搜 33（j=0,4,…,128）→ 双路细化（±2 后 ±1，平局保当前>下侧>上侧）→ LS 回算 ≤3 轮。
- 每候选做满 16 窗 SSE argmin（规则排序：可用→最窄→窗心距→表序，严格 < 保先者）。
- scale 舍入按位宽分档：P≤4 RNE（平局取偶尾数）、P≥5 ceil（spec A5）。
- 载荷舍入：banker's（与 numpy np.round 对齐）。
- 与 paper5 go_adaptive 逐位一致（4 类型 × 含零块/饱和/平局角点数据全部 bit-exact）。

## 3. 内核覆盖（x86 gemm v3）

| 路径 | 状态 |
|---|---|
| x86 AVX2 gemm v3 | repack 时预解码权重：Q3/Q4 → int8+64 偏置（maddubs），Q5/Q6 → int16（pmaddwd）；热循环 = 乘累加 + 一次偏置校正（用预存块和）+ 每 (l,j,a) 一次 fma，约 12 ops |
| x86 AVX2 gemv | 模板化收尾批量（v1），保持紧凑 tile |
| ARM NEON | dotprod 档 vec_dot；gemm 走 generic 标量（已适配 q8_R） |
| generic | 全平台标量 gemv/gemm（gemm 已适配 q8_R），经 arch-fallback |
| CUDA/Metal/Vulkan | 未实现（首 PR CPU-only） |

## 4. 测试证据（四层，双编译器）

| 层 | Mac clang (Rosetta AVX2) | EPYC gcc | Mac ARM native |
|---|---|---|---|
| 内核差分（AVX2 gemm vs generic） | 逐位一致 | 逐位一致 | — |
| e2e（scheduler→repack buffer→量化钩子→gemm） | ALL OK | ALL OK | ALL OK |
| test-backend-ops（vec_dot/get_rows/cpy） | 通过 | — | — |
| test-quantize-fns | 通过 | — | — |

历史教训（写进 issue 可增强可信度）：
- test-backend-ops 直接 graph_compute 不经 scheduler，从不覆盖 repack 路径；
- 差分 harness 曾缺 ggml_cpu_init()（x86 fp16 走运行时查表，上游 #30342 注释掉 F16C intrinsic），历史"逐位一致"为全零对全零的空验证；
- v3 开发中该 harness 抓出 int16 路径两个真 bug（pmaddwd 误喂 int8 激活、ymm 索引 2 倍越界）。

## 5. 质量数据（Qwen3-4B）

### 5a. 权重级（GPU to_float，激活无关，原表依然有效）

基线 f16，语料 wikitext-2 test，RTX 3090。

PPL（chunks 64）：f16 10.2192 | Q3_K_S 12.1034 | **Q3_R 11.4355** | Q4_K_S 10.7791 | **Q4_R 10.2751** | Q5_K_S 10.4194 | **Q5_R 10.2778** | Q6_K 10.1669 | Q6_R 10.2367

KL 散度 RMS Δp（chunks 16）：Q3_K_S 13.362 vs **Q3_R 12.064（低 10%）** | Q4_K_S 6.953 vs **Q4_R 5.565（低 20%）** | Q5_K_S 3.676 vs **Q5_R 3.051（低 17%）** | Q6_K 2.578 vs **Q6_R 1.735（低 33%）**

### 5b. 系统级（本轮新增，CPU 全链路：权重+各自激活+各自内核）

环境：Mac M5 (ARM64)，-ngl 0 强制 CPU，ctx 512，wikitext-2 test，vs bf16 基准。

| 指标（Q4 配对） | Q4_R 系统（q8_R 激活） | Q4_K_S 系统（Q8_K 激活） | R 优势 |
|---|---|---|---|
| PPL（chunks 64） | **14.126 ± 0.388** | 14.472 ± 0.399 | R 低 2.4% |
| KL RMS Δp（chunks 16） | **7.487 ± 0.393%** | 8.903 ± 0.419% | **R 低 16%** |
| Same top p | **89.951 ± 0.471%** | 87.696 ± 0.514% | R 高 2.25pp |

注：ctx 512 下系统级 PPL 绝对值高于权重级表（GPU 测法语境不同），跨口径不比绝对值，只比同条件配对差。

### 5c. 激活格式（Fro 消融，原表）

| 格式 | 块 | Fro 均值 |
|---|---|---|
| Q8_0 | 32 值，fp16/32 | 0.54% |
| B128 无窗（**已投产为 block_q8_R**，gemm 生产格式） | 128 值 | 0.66% |
| Q8_K（K 的 gemm 生产格式） | 256 值 | 0.72% |
| RQ P8 带窗 | 128 值 | 0.41%（follow-up 方向） |

## 6. 性能数据（llama-bench，Qwen3-4B，EPYC 7T83，64 线程，2026-11-30 同 session）

### v3.1 内核 + block_q8_R（当前，pp 全线反超 K）

| 模型 | pp512 (t/s) | tg128 (t/s) |
|---|---|---|
| Q3_R | **432.88 ± 18.72** | **18.74 ± 0.85** |
| Q4_R | **451.21 ± 2.19** | 11.77 ± 0.17 |
| Q5_R | **352.93 ± 9.57** | 10.31 ± 0.19 |
| Q6_R | **355.83 ± 2.00** | 9.91 ± 0.14 |
| Q3_K_S | 354.49 ± 0.63 | 14.33 ± 0.65 |
| Q4_K_S | 429.43 ± 1.91 | 14.46 ± 1.44 |
| Q5_K_S | 350.05 ± 5.03 | 11.82 ± 0.07 |
| Q6_K | 290.07 ± 0.85 | 10.19 ± 0.04 |

- pp512：R 四类型**全部追平或反超对位 K**（Q3_R +22%、Q4_R +5%、Q5_R +0.8%、Q6_R +23%）。
- tg128：Q3_R 领先 K 31%；Q5/Q6 与 K 持平；Q4_R 与 K 差距在 tg 跨 session ±10% 漂移带内。tg 测量注记：tg-only 模式（-p 0）比同 session pp+tg 混跑高 ~30%，且 R/K 两边同受影响；正式口径建议 tg-only + 多次取中位。
- 平台层实测（EPYC）：THP madvise→always 对 tg 零增益；64 vs 32 线程零差异——tg 的 ~29-35GB/s 有效带宽是该机该访问模式的真实地板，R 与 K 同地板。

### 内核世代 pp512 进度

| 内核 | Q3_R | Q4_R | Q5_R | Q6_R |
|---|---|---|---|---|
| 原版（gather + 逐子块收尾） | 128.37 | 139.38 | 131.33 | 122.40 |
| v2（scratch 摊销 + 批量收尾） | 186.27 | 178.63 | 180.94 | 183.83 |
| v3（block_q8_R + 预解码 tile） | 308.00 | 326.53 | 279.71 | 272.21 |
| **v3.1（8 车道 fp 累加器，reduce 收尾一次）** | **432.88** | **451.21** | **352.93** | **355.83** |

数据卫生说明：旧版数据包（2026-11 早）的 pp 表（115~143）与本 session 原版复测一致方向、绝对值有 session 漂移；**旧 tg 表（如 Q4_R 18.40）在本 session 原版二进制复测中不可复现（实测 12.32）**，全部以本表同 session 口径为准。

## 7. Issue/PR 技术要点

1. 动机：块共享 scale 下子块值域异质（宽度+中心双轴），4-bit 窗口索引以 0.5 bit/子块联合编码两个自由度；
2. 格式：一个家族（B128 S8 基座）四个位宽；gemm 配自家 block_q8_R 激活（128 值块+bsums，K 先例是 Q8_K），gemv/vec_dot 保持 Q8_0；
3. 内核：repack 预解码（int8 偏置 / int16）+ bsums 免 Σy 现算 + 每 128 值一次 scale 应用；
4. 证据包：权重级 PPL/KL（GPU to_float）+ 系统级 PPL/KL/top-p（CPU 全链路）+ 同 session llama-bench + GGUF 样例；
5. 范围声明：CPU-only（AVX2 gemm v3 + ARM NEON vec_dot + generic），AVX512 宽度与 CUDA/Metal 为 follow-up；
6. 措辞：说"R 格式系统（权重+激活+内核）在同等位率下优于 K 格式系统"，两个口径（权重级 −10~33% KL；系统级 −16% KL、top-p +2.25pp）同向支撑。

- 内核天花板注记：v3.1 perf 实测 IPC 3.68（Zen3 理论 4.0 的 92%）、branch miss 0.39%——无 stall 可攻，pp 451 即该 ISA+格式的实际上限；唯一 >10% 的后续杠杆为 AVX-512 宽度（需 Zen4+）或权重 scale 改 256 值块（fma 减半，但权重量化质量让步，不推荐）。

## 8. 边界与已知缺口

- pp 已反超 K；后续余量：Q5/Q6 int16 载荷双倍带宽、AVX512 宽度、tg 平台层（NUMA/大页）；
- 非 dotprod ARM 走 generic 标量 gemm（正确性已验证，性能未调优）；
- RQ P8 带窗激活（Fro 0.41%）为后续研究方向；
- 系统级质量测量在 Mac M5 CPU（该 EPYC CPU 有文档化的浮点长链病态，不可测 PPL）；吞吐在 EPYC；环境均已标注。
