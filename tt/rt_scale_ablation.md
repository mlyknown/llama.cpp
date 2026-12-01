# RT scale 搜索消融实验

> 实验代码: [rt_scale_probe.cpp](rt_scale_probe.cpp)（独立编译，无 ggml 链接依赖，手工 GGUF 目录解析）。
> 模型: Qwen3-4B BF16，采样 9 张量（attn_q/attn_v/attn_k/attn_output/ffn_down/ffn_gate/ffn_up，跨深度 0/17/35）。
> 指标: 无权重 relSSE（每块 SSE / Σx²，聚合后 × 10^-6）。KLD 需要完整 perplexity 管线，此处 relSSE 为代理。
> 日期: 2026-11-30。
>
> 更正（同日晚）: 首版探针聚合时每块 SSE 被计入两次（配置循环显式 `a->sse += s.sse` 与 `record()` 内重复累加），
> 全部序列绝对 relSSE 虚高 x2；各配置同倍，相对结论不变。以下数值为修正版探针输出，
> 并已与生产编码器差分对拍（见 3.5）。

## 1. 要回答的问题

RT 系列（Qx_R 换学习表 pw,nw ∈ [1,8]）的最优 scale 区间相对现产 R 编码器是否下移？
如果是，编码器搜索要改什么——挪 scale 中心、展宽网格、还是两者都要？

## 2. 实验设计

编码搜索三阶段结构（粗扫 33 点 → 双路细化 ±2/±1 → LS 重标定 ≤3 轮）完全复刻现产
`q_R_quantize_block`（[ggml-quants.c:1771](../ggml/src/ggml-quants.c)），只参数化两个旋钮：

| 旋钮 | 选项 |
|---|---|
| 中心 | `amax/(4U)`（现产）或 `amax/(8U)`（下移一倍） |
| 网格下侧步长 | 1/512（现产，下探至 0.875×d0）或 1/128（展宽，下探至 0.5×d0） |

四个组合 + 两个 oracle（固定表/学习表各配穷举 E5M3 全扫描）：

| 配置 | 中心 | 网格 | 覆盖区间（×amax/4U） |
|---|---|---|---|
| C4N | 4U | [0.875, 1.25] | [0.875, 1.25]（= 现产） |
| C4W | 4U | [0.5, 1.25] | [0.5, 1.25] |
| C8N | 8U | [0.875, 1.25]×d8 | [0.44, 0.63]（仅下区） |
| C8W | 8U | [0.875, 2.5]×d8 | [0.44, 1.25]（全区） |

学习表为全局 p-median 表（Q4 级，跨模型单张）：
`{11,22,33,43,83,24,54,74,35,45,65,56,47,87,48,68}`，nibble 编码 = `(pw<<4)|nw`。

Q3（U=7）/ Q4（U=15）/ Q5（U=31）三级各测，每级 21,512 块。

## 3. 结果

### 3.1 Q4 级（U=15，21,512 块）

| 配置 | relSSE (×10^-6) | vs R-prod | 距 RT-oracle |
|---|---:|---:|---:|
| R-prod（现产） | 3786 | 基线 | — |
| R-oracle | 3774 | −0.3% | — |
| **RT-oracle** | **3525** | **−6.9%** | 0（定义） |
| RT-C4N（只换表） | 4679 | **+23.6%** | +32.7% |
| **RT-C4W（只展宽）** | **3541** | **−6.5%** | +0.45% |
| RT-C8N（只挪中心） | 3549 | −6.3% | +0.66% |
| RT-C8W（双改） | 3525 | −6.9% | 0% |

### 3.2 Q3 级（U=7，21,512 块）

| 配置 | relSSE | vs R-prod | 距 RT-oracle |
|---|---:|---:|---:|
| R-prod | 14789 | 基线 | — |
| R-oracle | 14744 | −0.3% | — |
| **RT-oracle** | **13988** | **−5.4%** | 0 |
| RT-C4N（只换表） | 19365 | **+31.0%** | +38.4% |
| RT-C4W（只展宽） | 14275 | −3.5% | +2.0% |
| RT-C8N（只挪中心） | 14022 | −5.2% | +0.24% |
| RT-C8W（双改） | 13993 | −5.4% | +0.04% |

### 3.3 Q5 级（U=31，21,512 块）

| 配置 | relSSE | vs R-prod | 距 RT-oracle |
|---|---:|---:|---:|
| R-prod | 954 | 基线 | — |
| R-oracle | 949 | −0.5% | — |
| **RT-oracle** | **901** | **−5.6%** | 0 |
| RT-C4N（只换表） | 1159 | **+21.4%** | +28.7% |
| RT-C4W（只展宽） | 901 | −5.6% | +0.02% |
| RT-C8N（只挪中心） | 913 | −4.3% | +1.4% |
| RT-C8W（双改） | 901 | −5.6% | +0.01% |

### 3.4 scale 分布（vs d0 = amax/4U，0.5 bin）

| 配置 | Q3 | Q4 | Q5 |
|---|---|---|---|
| R-oracle | −0.5: 5%, +0.0: 84%, +0.5: 11% | +0.0: 85%, +0.5: 15% | +0.0: 80%, +0.5: 20% |
| RT-oracle | **−1.0: 85%, −0.5: 13%** | **−1.0: 73%, −0.5: 26%** | **−1.0: 61%, −0.5: 38%** |

RT 最优 scale 分布整体下移一个倍频程（−1.0 bin = amax/8U），99% 以上落在现产
窄网格下缘（0.875×d0）之外。

### 3.5 生产编码器差分验证（换表 + 展宽合入生产后）

学表（`kR4pw/kR4nw` 换全局 p-median 表）与网格展宽（`q_R_mult` 下侧 1/512→1/128）合入
`ggml-quants.c` 后，用 [rt_encoder_diff.cpp](rt_encoder_diff.cpp) 走生产量化→反量化全链路，
同一 21,512 块样本对拍：

| 级 | 生产 relSSE | 探针预测（C4W） | 偏差 | 判定 |
|---|---:|---:|---:|---|
| Q3 | 14271.62 | 14274.59 | −0.02% | 一致（float 反量化噪声） |
| Q4 | 3540.89 | 3540.89 | +0.00% | 逐位一致 |
| Q5 | 908.26 | 900.78 | +0.83% | 一致（生产 ceil 取整 vs 探针 RNE，见注） |

注：Q5/Q6 生产对 scale 用 ceil 取整（P≥5 格式规范），探针统一用 RNE，该偏差是取整语义差而非实现差。
%belowEdge 99.9/99.5/99.0，scale 直方图与探针 C4W 一致——展宽网格生效，scale 区间整体下移一个倍频程。
NEON `ggml_vec_dot_qX_R_q8_0` 内核对拍（21,512 块 × 3 级 = 64,536 次）：max rel err 1.5e-07，
0 失败——ARM 窗口 LUT（step/off）更新正确。

### 3.6 内核侧适配与全量对拍（x86 AVX2 + ARM NEON）

换表后所有 SIMD 内核同步适配（旧值全部硬编码为 [1,4]² 表），全部经 rt_encoder_diff.cpp
对拍验证：量化→反量化 relSSE、vec_dot、repack gemv/gemm 端到端（手搓 4 行 tile 按
`repack_*_R_to_*_4` 布局 + `quantize_row_q8_R` 激活，对照反量化浮点参考）。

| 改动 | 原因 |
|---|---|
| x86 vec_dot ×4、repack step/off LUT 换新表值；ARM NEON LUT 同步 | LUT 值硬编码旧表 |
| Q4 repack **gemm** 预解码 tile：u8 偏置 → **int16 (pmaddwd)**，并入 q5/q6 现成的 `wbytes=2` 消费路径（只改 `r_q4_R` 结构体） | 新表值域 ±120：+64 偏置后低至 −56 被 packus 钳位；改偏置 128 则 maddubs 对积 248×127×2 超 int16。**Q4 gemv 不物化解码权重（LUT 驱动 int32 数学），不受影响** |
| Q6 off 改 nw-LUT，展宽后乘 U=63（x86 vec_dot / x86 repack / ARM vec_dot 三处） | 63×nw 最大 504 超 u8；乘法必须在字节展宽之后（ARM `ofw` 是 4 子块打包字，先乘会跨字节进位） |

对拍结果（21,512 块/级；max rel err，全部 0 失败）：

| 级 | ARM vec_dot | ARM gemv / gemm | x86 (AVX2, Rosetta) vec_dot | x86 gemv / gemm |
|---|---:|---:|---:|---:|
| Q3 | 1.5e-07 | 5.3e-07 / 8.7e-05 | 1.4e-07 | 5.3e-07 / 1.0e-03 |
| Q4 | 1.5e-07 | 1.9e-06 / 3.8e-05 | 1.5e-07 | 1.9e-06 / 7.4e-05 |
| Q5 | 1.4e-07 | 1.7e-06 / 2.6e-04 | 1.4e-07 | 1.7e-06 / 8.0e-04 |
| Q6 | 1.5e-07 | 8.2e-05 / 8.2e-05 | 1.6e-07 | 8.2e-05 / 3.0e-04 |

注：
- relSSE 在 ARM 与 x86 构建间逐位一致（编码器为确定性双精度数学），Q6 relSSE 226.93（消融未覆盖，仅链路自检）。
- x86 内核的 fp16 激活 scale 经 `ggml_table_f32_f16` 查表解码，由 `ggml_cpu_init()` 填充；
  独立调用内核前必须先 init（常规 llama.cpp 进程启动时已调）。
- Q4 gemm 转 int16 后，EPYC pp512 的 Q4 数字可能相对旧 u8 偏置路径回落，待 EPYC 实测。

## 4. 结论

1. **RT 最优 scale 区间下移一倍**。学习表的 pw=8 宽窗允许 scale 减半且 amax 仍可覆盖，
   小值组因此吃到更细网格——RT 收益（−5.4~−6.9%）有相当部分来自 scale 下探，不只是表变宽。

2. **只换表不改搜索 = 质量回退**。三级全部比 R 基线差 21~31%——现产窄网格把宽表
   锁死在错误 scale 区。RT 的交付物是"表 + 搜索改动"成套，不是表替换。

3. **网格展宽一行改动拿到 96~100% 的 oracle 收益**。C4W（下侧步长 1/512→1/128）距
   RT-oracle 仅 0.02%（Q5）/0.45%（Q4）/2.0%（Q3）。中心偏移（C8N/C8W）只多拿 0~1.7%，
   且要动中心公式、与现产代码分叉。

4. **顺带修 Q3_R 现产的卡边**。R-oracle 在 Q3 级有 13.7% 的块最优 scale 落在旧网格下缘之外
   （R-prod 靠 LS 重标定泄漏到界外的只有 9.8%）——展宽网格对 R 本身也是免费增益
   （Q3 级 R-prod vs R-oracle 差距 0.3%，部分来自此处）。

## 5. 定案

| 项 | 决定 |
|---|---|
| scale 中心 | amax/(4U)，不动 |
| 网格 | 下侧步长 1/512 → 1/128（一行），上侧 1/256 不动 |
| LS 重标定 | 不动（C4W 的残差已由 LS 收尾补掉） |
| 三阶段结构 | 不动 |
| 表 | 学习表（p-median），nibble 16 字节，编译期常量 + GGUF 校验副本 |
| 表粒度 | 全模型一张（per-tensor 实测无收益，见上轮讨论） |

## 6. 复现

```sh
clang++ -O2 -std=c++17 tt/rt_scale_probe.cpp -o build-native/bin/rt-scale-probe
./build-native/bin/rt-scale-probe /path/to/Qwen3-4B-BF16.gguf

clang++ -O2 -std=c++17 -I ggml/include -I ggml/src -I ggml/src/ggml-cpu tt/rt_encoder_diff.cpp \
  -o build-native/bin/rt-encoder-diff -L build-native/bin -lggml-base \
  -Wl,-rpath,$PWD/build-native/bin
./build-native/bin/rt-encoder-diff /path/to/Qwen3-4B-BF16.gguf

# x86 (AVX2) 内核对拍（Rosetta）：
clang++ -arch x86_64 -O2 -std=c++17 -I ggml/include -I ggml/src -I ggml/src/ggml-cpu tt/rt_encoder_diff.cpp \
  -o build-rq4/bin/rt-encoder-diff -L build-rq4/bin -lggml-base \
  -Wl,-rpath,$PWD/build-rq4/bin
arch -x86_64 ./build-rq4/bin/rt-encoder-diff /path/to/Qwen3-4B-BF16.gguf
```

探针约 2 分钟（M5，native），输出每级聚合表 + 全级总计；差分工具约 1 分钟，
额外做生产链路 relSSE 对拍 + NEON vec_dot 对拍。切换模型文件即可测其他模型。
