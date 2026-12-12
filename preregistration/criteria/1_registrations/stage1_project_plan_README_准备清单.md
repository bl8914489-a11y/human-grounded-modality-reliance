# 论文一 · 开工准备清单
**题目**：Human-Grounded Modality Reliance in Audio-Visual Emotion Recognition: Perceptual Alignment Analysis and Reliability-Aware Gated Fusion
〔内部备注已删去〕 ｜ **数据**：CREMA-D + RAVDESS（公开直下，零申请）
标注：[已核实] 今晚查过 ｜ ⏳ 待确认 ｜ [推算] 我的估计，Day2 实测校准

---

## 1. 基线与对比模型清单

### 1.1 复现基线（D0）—— 已读原文，目标值 [已核实]
| 编号 | 名称 | 原文设置 | 原文数字 | D0 怎么判 |
|---|---|---|---|---|
| **M1** | V-JEPA for FER（ACII 2025, arXiv:2601.09524） | 冻结 V-JEPA ViT-H，输入 224×224，16 帧/clip、帧间隔 4，attentive probe + 3 层 MLP，20 epoch，每视频每 epoch 采 8 个 clip；**CREMA-D 5 折按演员，折编号见原文 Table I（已写进 04_make_splits.py）** | **CREMA-D UAR 79.39 / WAR 78.86**；RAVDESS UAR 76.40 / WAR 72.93（PBV 投票） | CREMA-D 先跑 1 折，再跑满 5 折，均值落在 UAR 79.39 ± 1 内即通过 |
| ~~M2~~ | AVT-CA（arXiv:2407.18552） | **随机 80/20 划分，不按演员分**；表里每类条数和真实数据集对不上 | CREMA-D Acc 94.13，RAVDESS 96.11 | ❌ **不作为 D0 复现目标**：按演员划分时这个数字不可比，很可能有身份泄漏。只保留其交叉注意力结构作为 F3，在我们的协议下重跑 |
| 参照 | HiCMAE（Information Fusion 2024, vol.108, 102382） | 音视频自监督，端到端 | CREMA-D UAR 84.91 / WAR 84.89；RAVDESS 87.96 / 87.99（数字转引自 M1 论文 Table III） | 只引用报告值，作为"音视频端到端微调的上限"参照，不复现（已砍端到端微调） |

### 1.2 本文实验中的模型（全部在冻结特征上训练小头，自建）
| 编号 | 模型 | 作用 |
|---|---|---|
| U-A / U-V | 纯音频头 / 纯视觉头 | 提供单模态不确定度 u；作单模态下限 |
| F1 | 早期拼接（concat + MLP） | **强基线**，回应 arXiv:2609.31764"路由器打不过拼接"；同等计算量比较 |
| F2 | 晚期融合（logit 平均） | 最稳融合 |
| F3 | 交叉注意力融合（AVT-CA 式） | 代表注意力融合 |
| F4 | 普通门控（不含人类信息、不含 u） | 证明"可靠性感知"比普通门控多做了什么 |
| F5 | **本文：可靠性感知门控** | g = σ(f(z_A, z_V, u_A, u_V))；损失 = CE + λ·KL(g‖ρʰ)；测试时不用人类标签 |

### 1.3 消融（CREMA-D × 5 折）
| 编号 | 配置 | 证明什么 |
|---|---|---|
| A1 | 完整 F5 | 上界 |
| A2 | λ = 0 | 人类参照本身的价值 |
| A3 | 去掉 u | 单模态可靠度信号的价值 |
| **A4** | **打乱 ρʰ（片段间置换）** | **最关键：增益来自正确的人类信息，而非正则化效应** |
| A5 | 全局固定权重 = 人类平均可靠度 | 必须逐片段自适应 |

### 1.4 次数与额度 [推算]
〔内部备注已删去〕

## 2. 编码器与权重（全部公开直下）
| 用途 | 权重 | 下载 | 许可 |
|---|---|---|---|
| 视觉主干（M1 论文正文：ViT-H、224） | V-JEPA ViT-H/16-224 | dl.fbaipublicfiles.com/jepa/vith16/vith16.pth.tar [已核实] | ⏳ 看仓库 LICENSE |
| 视觉主干（M1 仓库 README 指向，与论文不一致，备查） | V-JEPA ViT-H/16-384 | dl.fbaipublicfiles.com/jepa/vith16-384/vith16-384.pth.tar [已核实] | ⏳ |
| 视觉备用（显存不够时） | V-JEPA ViT-L/16-224 | dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar [已核实] | ⏳ |
| 音频主干 | WavLM-Large | HuggingFace microsoft/wavlm-large（国内用 hf-mirror.com） | ⏳ |
| 人类评分 CREMA-D | finishedResponses.csv / summaryTable.csv | 随仓库 [已核实] | ODbL + DbCL |
| 人类评分 RAVDESS | 验证数据 | PLoS ONE 论文 Supporting Information [已核实公开] | 格式 ⏳ Day1 看 |

---

## 3. 开机配置建议
〔内部备注已删去〕

## 4. 最快路径（按顺序执行）
〔内部备注已删去〕

## 4.5 全部脚本与执行顺序
| 步骤 | 命令要点 | GPU | 预计 |
|---|---|---|---|
| 00 体检 | `bash 00_check_env.sh` | 否 | 1 分钟 |
| 01 下载 | `bash 01_download.sh`（tmux 里） | 否 | 1–4 小时 |
| 03 人类可靠度 | `python3 03_human_reliance.py ...` | 否 | 几分钟 |
| 02 帧率普查 / 04 划分 | 见上 | 否 | 几分钟 |
| **06 自检** | `pip install torch pandas scipy` 后 `python3 06_fusion_lab.py --selftest` | 可选 | <1 分钟 |
| 05 抽特征（先冒烟） | `--limit 4` 跑通后去掉 limit；视频 + 音频 × 两个库 | 是 | 视频约 2–3 小时 [推算]，音频约 10–20 分钟 |
| 06 正式实验 | `--dataset CREMA-D --human ... --cross RAVDESS --seeds 0 1 2` | 是 | 小头训练，约 3–6 小时 [推算] |
| 07 分析 | `python3 07_analyze.py --preds ... --human ... --diag ...` | 否 | 几分钟；自动给出 D1②/D2 判定 |

**简化**：M1 用整帧、不裁人脸 → 原计划的"人脸对齐"一步取消。

## 4.6 ✅ D0 已定（2026-12-01：采用冻结特征版本）
读了 M1 代码：它实际用 ViT-H/16-**384**、每视频 8 段×16 帧、评估时 3 个空间视角，配置按 **64 张卡**写。单张 4090 原样复现估算 **每折约 20 小时**（5 折约 100 小时）[推算]，超预算。
- 建议：D0 改为"**冻结特征上的视频单模态头（UV）在同一 5 折上 UAR ≥ 76**（即 M1 的 79.39 − 3）"，论文中明确写"frozen-feature probe variant, M1 reported value cited"。
- 备选：只原样复现 1 折（〔内部备注已删去〕）做旁证。
- **决定**：采用上面的建议。论文写法："we evaluate a frozen-feature variant of M1 on the same five actor-disjoint folds; the end-to-end probing result of M1 (UAR 79.39) is cited from the original paper."

## 4.7 借鉴文献 → 我们实验里的对应部件（创新点仍是"人类锚定"）
| 文献 | 借来的部件 | 我们新增的 |
|---|---|---|
| M1 V-JEPA-FER（ACII 2025） | 冻结 V-JEPA ViT-H 编码、clip 采样、注意力池化探针、公开的 5 折 | — |
| arXiv:2609.31764 | 冻结编码器协议；O/H/Δ/U/ρ；逐演员 Wilcoxon + cluster bootstrap；两阶段组合器结构；数据污染检查 | 以人类可靠度为参照约束组合器 |
| arXiv:2606.26473 | Clean/Broken 打乱诊断（我们的 A4 + 测试时打乱 u） | 打乱对象是人类可靠度 |
| arXiv:2603.12046 Dr. SHAP-AV | 两模态 Shapley 贡献 | 与人类 ρʰ 做对齐度量 |
| OGM-GE（CVPR 2022）及 2026 年模态失衡系列（PDMP、Probe-Guided 等） | F6 失衡基线；"CREMA-D 上模型偏音频"的已知现象 | 人类反而更靠画面（58.2 vs 40.9）→ 用人类做尺子检验"偏音频"是否合理 |
| Goncalves et al. OJSP 2025 | 分模态人类标签可用于 AVER | 不当训练目标，而当测量尺子；跨库验证 |

## 5. 预注册（〔内部备注已删去〕之后不得改阈值）
| 点 | 日期 | 判据 | 不通过 |
|---|---|---|---|
| D0 | 12/02 | **已定（12/01）**：冻结特征视频头 UV 在 M1 同样 5 折上 UAR ≥ 76（= M1 报告值 79.39 − 3）；07 脚本自动判定 | 检查特征抽取与采帧；再不行换 ViT-L 主干 |
| D1 | 12/04 | ① ρʰ 分半信度 ≥ 0.6（建议值）；② F1–F4 中至少 3 个与人类对齐的 Spearman < 0.5，或按情绪存在系统性偏离（建议值） | ①不过：改用单元级 ρʰ、弱化主张；②不过：去掉方法，改为纯分析论文（标题 3） |
| D2 | 12/07 | A1 显著优于 A4（配对检验 p < 0.05），且 F5 在同等计算量下不低于 F1 拼接 | 退回"测量 + 分析"型论文 |

---

## 5.5 查新结果（2026-12-01，alphaXiv + OpenAlex + Lacuna）
结论：**目前没有检索到"用人类分模态评分衡量/约束模型模态依赖"的已有工作**（不等于保证无重复，写作前再用 Scopus/Google Scholar 复核一次）。

| 最近邻 | 它做了什么 | 你的切割线 / 怎么用 |
|---|---|---|
| Goncalves et al., IEEE OJSP 6:165–174, 2025 | 用 A-only/V-only/AV 三种刺激下的标签分层**训练** AVER，仅 CREMA-D | 你把人类评分当**测量尺子**，测试时不用人类标签，并在 RAVDESS 跨库验证；OpenAlex 已查其全部 18 篇施引文献，无人做模型-人类依赖对齐 |
| arXiv:2409.10762 | 不同刺激模态标签对 SER 的影响 | 只有语音单模态 |
| arXiv:2610.10808 | 三通道冲突下的取数/弃权；CREMA-D 投票只作诊断分层 | 不比较模型与人类的依赖；其结果显示冻结编码器融合增益依编码器而变 → 支持你用强编码器并报告编码器敏感性 |
| **arXiv:2606.26473**（Dartmouth） | 训练后在测试集上**打乱可靠度分数**，发现原生可靠度常常不影响决策；只有可靠度与单模态正确性对齐时才有用 | **你的 A4 消融就是这个检验**：引用并沿用其 Clean-Q / Broken-Q 协议；同时它是 D2 的风险证据 |
| arXiv:2611.28327 AV-FLARE（IEEE SSCI 2027） | 特征级可靠度（FFN+GMM），仅 IEMOCAP，无人类参照 | 可靠度来自数据统计；你的来自人类感知 |
| arXiv:2603.12046 Dr. SHAP-AV | 用 Shapley 值量化音视频语音识别中各模态贡献 | 你的 ρᵐ 的方法先例，引用；它没有人类参照、不是情感任务 |
| arXiv:2611.28960 EmoRouter（TMLR 12/2026） | Omni-LLM 文本→音频→视觉级联早退；IEMOCAP/MELD/MOSEI/MOSI | 相关工作一句话带过 |
| ICOECA 2026 "Cross-Modal Gated Fusion with Reliability Modeling" | 名称相近；AFEW/MELD/IEMOCAP/MOSEI | 注意标题措辞避免撞名，强调 human-grounded |
| 待读 | 2611.11987（MERC 中音视频误导审计）、2605.04877（To Fuse or to Drop）、2611.28120（模块增益与路由贡献分离） | 写 Related Work 前读完 |

## 6. 相比之前方案的改进点
1. **先测最大风险**：人类可靠度信度用 CPU 今晚就验，不等 GPU。
2. **M2 改在 RAVDESS 复现**：顺应官方代码，省 0.5–1 天预处理。
3. **F1 拼接设为强基线 + A4 打乱对照**：同时堵住"不如拼接"和"只是正则化"两种质疑。
4. 〔内部备注已删去〕
5. **阈值预注册**：先写死判据再看数据，〔内部备注已删去〕。
6. **Shapley 去模态用训练集均值特征替代（不用全零）**：避免"零向量是分布外输入"的质疑。

---

## 7. 只有你能做的事
〔内部备注已删去〕
