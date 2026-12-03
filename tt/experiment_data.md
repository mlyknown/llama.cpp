# R 系列实验数据汇总（2026-12-01/02）

单一数据源：本文件汇总全部实测表；每表标注原始日志（`results/` 下同名 .log，服务器
`/ic/projects/A513software/limin/fw/`）。口径：假量化 F16 路径（llama-quantize -> F16 ->
llama-perplexity），ctx 512，wikitext-2 test，chunks 16，EPYC 7T83，-t 60。结论见
`r_best_version.md`；消融过程叙事见 `wmode_ablation.md`；实验开关见 `ggml-quants.c`。

## 1. 权重形态消融（Llama-3.2-3B，Q4_R 无 imx）

日志：wmode_results.log / wmode2_results.log

| mode | 权重 | PPL |
|---|---|---|
| 0 | av+\|x\|（legacy，原默认） | 12.1900 |
| **1** | **均匀纯 SSE（生产默认）** | **12.1341** |
| 2 | (av+\|x\|)² | 12.3636 |
| 3 | sqrt(av+\|x\|) | 12.2029 |
| 4 | av+\|x\|，sigma2@128 | 12.1961 |
| 5 | L1/MAD | 12.2622 |
| 6 | 1/sqrt(av+\|x\|) | 12.1907 |
| 7 | 1/(av+\|x\|) | 12.2301 |
| 8 | 1/(1+(x/av)^2) | 18.5978 |
| 9 (imx) | raw imatrix | 12.1010（vs K 式混合 12.1035，噪声内） |

## 2. 权重形态（Qwen3-4B，Q4_R 无 imx）

日志：wq_results.log

| mode | PPL |
|---|---|
| 0 | 16.2591 |
| **1** | **16.0855** |
| 6 | 16.5102 |
| 7 | 16.8462 |
| 8 | 20.6918 |

## 3. 位宽 × 模型矩阵（uniform − legacy，负 = uniform 好）

日志：wbatch_bw_results.log / wbatch_bw2_results.log / wbatch_gbw_results.log

| | Q3 | Q4 | Q5 | Q6 |
|---|---|---|---|---|
| Llama-3.2-3B | **−0.73** | −0.056 | +0.0095 | +0.023 |
| Qwen3-4B | | −0.174 | +0.081 | +0.046 |
| gemma-3-4b | +0.31 | +0.22 | +0.164 | |
| Llama-3.1-8B | | +0.024 | | |
| Phi-3.5-mini | | −0.035 | | |

Q5 三模型全票 legacy -> 生产分档：U<=15 均匀、U>=31 av+|x|。
Qwen 细位宽参照：Q5_R 16.1488 vs Q5_K_S 16.2128（R +0.064）；Q6_R 16.2973 vs
Q6_K 16.4110（R +0.114）。

## 4. scale 窗口消融

日志：wbatch4_results.log / swin4_test.log

| 窗口 | llama PPL | qwen PPL |
|---|---|---|
| **默认 [c0-4,c0+8] @ amax/(8U)** | **12.1341** | **16.0855** |
| SWIN1 下延 [-8,+8] | 12.1341（逐位同） | 16.0855（逐位同） |
| SWIN2 上延 [-4,+16] | 12.1959 | — |
| SWIN3 覆盖锚定 | 12.2365 | 16.7544 |
| SWIN4 锚点 amax/(4U) | 12.1959 | 16.5650 |

## 5. SDBG 诊断（边缘命中，四配置）

日志：wbatch3_results.log

| 配置 | blocks | edge_lo | edge_hi | ls_win |
|---|---|---|---|---|
| llama mode0 | 22,020,096 | 0.000% | **81.831%** | 0 |
| llama mode1 | 22,020,096 | 0.000% | **71.047%** | 0 |
| qwen mode0 | 28,385,280 | 0.037% | **84.101%** | 0 |
| qwen mode1 | 28,385,280 | 0.040% | **74.006%** | 0 |

## 6. m10 按块自适应混合（否决）

日志：wbatch_m10_results.log：llama 12.1400（尚可）、qwen 16.4583 / gemma 20.4876
（均比两个纯模式差）。amax/rms 非有效路由特征。

## 7. 5 模型无 imx 终局（Q4，生产默认假量化）

日志：wfinal_results.log / wfinal_phi_fix.log / wbatch_g8_results.log / wbatch_phi_results.log

| 模型 | R | RT | K | F16/BF16 | 冠军 |
|---|---|---|---|---|---|
| Llama-3.2-3B | **12.1341** | 12.7383 | 12.2598 | 11.9730 | R |
| Qwen3-4B | **16.0855** | 16.8337 | 17.6029 | 16.2347 (bf16) | R |
| gemma-3-4b | 20.4846 | 21.5461 | **19.2618** | 19.8946* | K |
| Llama-3.1-8B | 8.7247 | **8.7035** | 8.8286 | 8.4399 | RT |
| Phi-3.5-mini | 8.4149 | **8.3530** | 8.3954 | 7.7789 | RT |

*gemma 特殊现象（gemma_verify.log 三项复检）：K 假量化 19.2618 逐位复现、原生 K
19.1755，均低于 F16 基线——重尾权重下量化噪声起正则化作用。
Llama-3B 完整对照：R imx 12.1098 / K imx 12.0691 / RT imx 12.0546 / F16 11.9730。
llama3b Q5：R 12.1797 vs Q5_K_S 11.9956（K 近无损，反超）。

## 8. imx 三方组（Q4，同 imatrix 16 chunks）

日志：rt_phase1.log / rt_phase2.log

| 模型 | R imx | RT imx | K imx | 冠军 |
|---|---|---|---|---|
| Llama-3.2-3B | 12.1098 | **12.0546** | 12.0691 | RT |
| Qwen3-4B | 16.7189 | **16.5337** | 17.4076 | RT |
| Llama-3.1-8B | **8.5489** | 8.5738 | 8.6628 | R |
| gemma-3-4b | **19.8093** | 20.0539 | 19.9872 | R |
| Phi-3.5-mini | **8.0252** | 8.0296 | 8.0588 | R |

imatrix 对 R 分裂：8B/gemma/Phi 增益（-0.18/-0.68/-0.39），Qwen 倒退 +0.63。

## 9. 权重 Fro × PPL 对照（21 组）

日志：fro_sweep2.log（工具 code 路径的 fro_tool.py）

| relFro% | Llama-3B | Qwen | gemma | Phi | Llama-8B |
|---|---|---|---|---|---|
| RT | **5.53** | **5.71** | **5.35** | **5.74** | **5.68** |
| R-均匀 | 5.82 | 5.94 | 5.60 | 6.05 | 5.99 |
| R-legacy | 5.86 | 5.98 | 5.65 | 6.09 | 6.03 |
| K | **6.74** | **6.87** | **6.52** | **6.90** | **6.91** |
| R-SWIN2 | 5.74 | — | — | — | — |

（对应 PPL 见 r_best_version.md "权重 Fro × PPL 完整对照"——Fro 与 PPL 方向不稳定。）

## 10. FP16 scale 三算法 + LSFIX 重审

日志：r16c_test.log / r16b_test.log

| 配置 | relFro% | llama PPL | qwen PPL |
|---|---|---|---|
| Q4_R（E5M3，生产） | 5.82 | **12.1341** | **16.0855** |
| R16 alg0 | 5.77 | 12.2608 | — |
| R16 alg1 | **5.64** | 12.1360 | 16.6749 |
| R16 alg2 | 5.71 | 12.2590 | — |
| Q4_R + LSFIX（修正版 LS） | 5.8178（逐位同） | 12.1341（逐位同） | 16.0852 |

FP16 scale 否决；修正版 LS 在 E5M3 网格无增益（台阶吞收益）。

## 11. 各模型 RT 学表（(pw<<4)|nw 十六进制）

日志：l8_learn2.log / gm_learn.log / ph_learn.log（学表工具 learn_table，vmax 模式）

- 3B: 42,33,63,24,44,54,84,45,65,75,36,56,47,38,68,88
- Qwen: 11,22,33,43,83,24,54,74,35,45,65,56,47,87,48,68
- 8B: 42,33,63,83,24,44,54,74,45,65,36,56,76,57,48,88
- gemma: 32,33,63,83,24,44,54,74,45,65,46,76,37,57,48,88
- Phi: 42,33,63,24,44,54,84,45,65,75,36,56,47,67,38,88

## 12. 生产验证（wfinal 22 项，零偏差）

日志：wfinal_results.log / wfinal_phi_fix.log

全部复现逐位一致：R noimx=定版均匀值（12.1341/16.0855）、Q5_R=legacy 值（12.1797，
按位宽分档默认端到端验证）、K/F16/基线全部复现。R imx 12.1098 与 2x2 时代 12.1035
差 0.0063（CI 内，中间 eval_block 提交所致，LS 已确认从源码删除）。

## 13. 基线与参照系

| 模型 | F16/BF16 PPL |
|---|---|
| Llama-3.2-3B | 11.9730 |
| Qwen3-4B | 16.2347 (bf16) |
| gemma-3-4b | 19.8946 |
| Llama-3.1-8B | 8.4399 |
| Phi-3.5-mini | 7.7789 |

复现命令模板：`llama-quantize model.gguf out.gguf Q4_R`（生产默认零参数）；
`--imatrix X.imatrix`（imx 路径）；`--rungq-table "..."`（RT）；环境开关
GGML_RQ4_WMODE / GGML_RQ4_SWIN / GGML_RQ4_LSFIX / GGML_RQ4_R16ALG / GGML_RQ4_SDBG。
