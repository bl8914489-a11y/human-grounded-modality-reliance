> **English translation** of [`preregistration/criteria/1_registrations/stage1_project_plan_README_准备清单.md`](../../../criteria/1_registrations/stage1_project_plan_README_%E5%87%86%E5%A4%87%E6%B8%85%E5%8D%95.md).  
> SHA-256 of that file (public copy): `6c0a728a9882913d169334e75d01d449b1a3d5bcb1526ad9ead9133164223786`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Paper 1 · Start-up checklist
**Title**: Human-Grounded Modality Reliance in Audio-Visual Emotion Recognition: Perceptual Alignment Analysis and Reliability-Aware Gated Fusion
[internal remark removed] | **Data**: CREMA-D + RAVDESS (public direct download, no application needed)
Labels: [verified] checked tonight | ⏳ to be confirmed | [estimate] my estimate, to be calibrated by measurement on Day 2

---

## 1. Baselines and comparison models

### 1.1 Reproduction baseline (D0) — original paper read, target values [verified]
| ID | Name | Original setting | Original numbers | How D0 is judged |
|---|---|---|---|---|
| **M1** | V-JEPA for FER (ACII 2025, arXiv:2601.09524) | frozen V-JEPA ViT-H, input 224×224, 16 frames/clip, frame interval 4, attentive probe + 3-layer MLP, 20 epochs, 8 clips sampled per video per epoch; **CREMA-D 5 folds by actor, fold IDs as in Table I of the original paper (already written into 04_make_splits.py)** | **CREMA-D UAR 79.39 / WAR 78.86**; RAVDESS UAR 76.40 / WAR 72.93 (PBV voting) | run 1 fold of CREMA-D first, then all 5 folds; passed if the mean falls within UAR 79.39 ± 1 |
| ~~M2~~ | AVT-CA (arXiv:2407.18552) | **random 80/20 split, not by actor**; the per-class counts in its table do not match the real datasets | CREMA-D Acc 94.13, RAVDESS 96.11 | ❌ **not used as a D0 reproduction target**: under an actor-based split this number is not comparable and very likely suffers from identity leakage. Only its cross-attention structure is kept, as F3, re-run under our protocol |
| Reference | HiCMAE (Information Fusion 2024, vol.108, 102382) | audio-visual self-supervised, end-to-end | CREMA-D UAR 84.91 / WAR 84.89; RAVDESS 87.96 / 87.99 (numbers quoted from Table III of the M1 paper) | reported values cited only, as the "upper bound of end-to-end audio-visual fine-tuning"; not reproduced (end-to-end fine-tuning has been dropped) |

### 1.2 Models in our experiments (all are small heads trained on frozen features, built by us)
| ID | Model | Role |
|---|---|---|
| U-A / U-V | audio-only head / video-only head | provide the unimodal uncertainty u; serve as unimodal lower bounds |
| F1 | early concatenation (concat + MLP) | **strong baseline**, answering arXiv:2609.31764 ("routers do not beat concatenation"); compared at equal compute |
| F2 | late fusion (logit averaging) | the most stable fusion |
| F3 | cross-attention fusion (AVT-CA style) | represents attention-based fusion |
| F4 | plain gate (no human information, no u) | shows what "reliability-aware" adds beyond a plain gate |
| F5 | **ours: reliability-aware gate** | g = σ(f(z_A, z_V, u_A, u_V)); loss = CE + λ·KL(g‖ρʰ); no human labels at test time |

### 1.3 Ablations (CREMA-D × 5 folds)
| ID | Configuration | What it shows |
|---|---|---|
| A1 | full F5 | upper bound |
| A2 | λ = 0 | the value of the human reference itself |
| A3 | u removed | the value of the unimodal reliability signal |
| **A4** | **shuffled ρʰ (permuted across clips)** | **the most important one: the gain comes from correct human information, not from a regularization effect** |
| A5 | global fixed weight = human mean reliability | that per-clip adaptation is necessary |

### 1.4 Run counts and budget [estimate]
[internal remark removed]

## 2. Encoders and weights (all publicly downloadable)
| Use | Weights | Download | Licence |
|---|---|---|---|
| Visual backbone (M1 paper text: ViT-H, 224) | V-JEPA ViT-H/16-224 | dl.fbaipublicfiles.com/jepa/vith16/vith16.pth.tar [verified] | ⏳ check the repository LICENSE |
| Visual backbone (pointed to by the M1 repository README; inconsistent with the paper; kept for reference) | V-JEPA ViT-H/16-384 | dl.fbaipublicfiles.com/jepa/vith16-384/vith16-384.pth.tar [verified] | ⏳ |
| Visual fallback (if GPU memory is insufficient) | V-JEPA ViT-L/16-224 | dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar [verified] | ⏳ |
| Audio backbone | WavLM-Large | HuggingFace microsoft/wavlm-large (hf-mirror.com from mainland China) | ⏳ |
| Human ratings, CREMA-D | finishedResponses.csv / summaryTable.csv | shipped with the repository [verified] | ODbL + DbCL |
| Human ratings, RAVDESS | validation data | Supporting Information of the PLoS ONE paper [verified public] | format ⏳ to be checked on Day 1 |

---

## 3. Suggested machine configuration
[internal remark removed]

## 4. Fastest path (execute in order)
[internal remark removed]

## 4.5 All scripts and execution order
| Step | Key command | GPU | Estimated time |
|---|---|---|---|
| 00 health check | `bash 00_check_env.sh` | no | 1 minute |
| 01 download | `bash 01_download.sh` (inside tmux) | no | 1–4 hours |
| 03 human reliability | `python3 03_human_reliance.py ...` | no | a few minutes |
| 02 frame-rate census / 04 splits | see above | no | a few minutes |
| **06 self-test** | after `pip install torch pandas scipy`, run `python3 06_fusion_lab.py --selftest` | optional | <1 minute |
| 05 feature extraction (smoke test first) | run with `--limit 4`, then remove the limit; video + audio × two datasets | yes | video about 2–3 hours [estimate], audio about 10–20 minutes |
| 06 main experiment | `--dataset CREMA-D --human ... --cross RAVDESS --seeds 0 1 2` | yes | small-head training, about 3–6 hours [estimate] |
| 07 analysis | `python3 07_analyze.py --preds ... --human ... --diag ...` | no | a few minutes; outputs the D1② / D2 decisions automatically |

**Simplification**: M1 uses whole frames without face cropping → the originally planned "face alignment" step is dropped.

## 4.6 ✅ D0 fixed (2026-12-01: frozen-feature version adopted)
Having read the M1 code: it actually uses ViT-H/16-**384**, 8 segments × 16 frames per video and 3 spatial views at evaluation, with the configuration written for **64 GPUs**. Reproducing it as-is on a single 4090 is estimated at **about 20 hours per fold** (about 100 hours for 5 folds) [estimate], which is over budget.
- Proposal: change D0 to "**the frozen-feature video-only head (UV) reaches UAR ≥ 76 on the same 5 folds** (i.e., M1's 79.39 − 3)", and state explicitly in the paper "frozen-feature probe variant, M1 reported value cited".
- Alternative: reproduce only 1 fold as-is ([internal remark removed]) as supporting evidence.
- **Decision**: adopt the proposal above. Wording for the paper: "we evaluate a frozen-feature variant of M1 on the same five actor-disjoint folds; the end-to-end probing result of M1 (UAR 79.39) is cited from the original paper."

## 4.7 Borrowed from the literature → corresponding components of our experiments (the novelty remains "human anchoring")
| Work | Component borrowed | What we add |
|---|---|---|
| M1 V-JEPA-FER (ACII 2025) | frozen V-JEPA ViT-H encoding, clip sampling, attentive-pooling probe, the public 5 folds | — |
| arXiv:2609.31764 | frozen-encoder protocol; O/H/Δ/U/ρ; per-actor Wilcoxon + cluster bootstrap; two-stage combiner structure; data-contamination check | the combiner is constrained with human reliability as the reference |
| arXiv:2606.26473 | Clean/Broken shuffle diagnostic (our A4 + test-time shuffling of u) | the shuffled quantity is human reliability |
| arXiv:2603.12046 Dr. SHAP-AV | two-modality Shapley contributions | alignment measure against the human ρʰ |
| OGM-GE (CVPR 2022) and the 2026 modality-imbalance series (PDMP, Probe-Guided, etc.) | F6 imbalance baseline; the known phenomenon that "models favour audio on CREMA-D" | humans in fact rely more on the face (58.2 vs 40.9) → use humans as the yardstick to test whether "favouring audio" is reasonable |
| Goncalves et al. OJSP 2025 | per-modality human labels can be used for AVER | used not as a training target but as a measuring yardstick; cross-corpus validation |

## 5. Pre-registration ([internal remark removed]; thresholds may not be changed afterwards)
| Point | Date | Criterion | If not met |
|---|---|---|---|
| D0 | 12/02 | **fixed (12/01)**: the frozen-feature video head UV reaches UAR ≥ 76 on the same 5 folds as M1 (= M1 reported value 79.39 − 3); decided automatically by script 07 | check feature extraction and frame sampling; if still not met, switch to the ViT-L backbone |
| D1 | 12/04 | ① split-half reliability of ρʰ ≥ 0.6 (suggested value); ② at least 3 of F1–F4 have a human-alignment Spearman < 0.5, or there is a systematic deviation by emotion (suggested value) | ① not met: use cell-level ρʰ and weaken the claims; ② not met: drop the method and make it a pure analysis paper (title option 3) |
| D2 | 12/07 | A1 significantly better than A4 (paired test, p < 0.05), and F5 not lower than F1 concatenation at equal compute | fall back to a "measurement + analysis" paper |

---

## 5.5 Novelty search (2026-12-01, alphaXiv + OpenAlex + Lacuna)
Conclusion: **no existing work was found that "uses per-modality human ratings to measure/constrain a model's modality reliance"** (this does not guarantee that there is no overlap; re-check with Scopus/Google Scholar before writing).

| Nearest neighbour | What it did | Your dividing line / how to use it |
|---|---|---|
| Goncalves et al., IEEE OJSP 6:165–174, 2025 | **trains** AVER with labels stratified by the A-only/V-only/AV stimuli; CREMA-D only | you use the human ratings as a **measuring yardstick**, use no human labels at test time, and validate cross-corpus on RAVDESS; all 18 of its citing works were checked in OpenAlex, and none aligns model and human reliance |
| arXiv:2409.10762 | effect of labels from different stimulus modalities on SER | speech only (unimodal) |
| arXiv:2610.10808 | selection/abstention under three-channel conflict; CREMA-D votes used only for diagnostic stratification | does not compare model and human reliance; its results show that the fusion gain with frozen encoders varies with the encoder → supports using strong encoders and reporting encoder sensitivity |
| **arXiv:2606.26473** (Dartmouth) | after training, **shuffles the reliability scores** on the test set and finds that native reliability often does not affect decisions; it helps only when reliability is aligned with unimodal correctness | **your A4 ablation is exactly this test**: cite it and adopt its Clean-Q / Broken-Q protocol; it is also risk evidence for D2 |
| arXiv:2611.28327 AV-FLARE (IEEE SSCI 2027) | feature-level reliability (FFN+GMM), IEMOCAP only, no human reference | its reliability comes from data statistics; yours comes from human perception |
| arXiv:2603.12046 Dr. SHAP-AV | quantifies the contribution of each modality in audio-visual speech recognition with Shapley values | methodological precedent for your ρᵐ, to be cited; it has no human reference and is not an emotion task |
| arXiv:2611.28960 EmoRouter (TMLR 12/2026) | Omni-LLM text→audio→vision cascaded early exit; IEMOCAP/MELD/MOSEI/MOSI | one sentence in Related Work |
| ICOECA 2026 "Cross-Modal Gated Fusion with Reliability Modeling" | similar name; AFEW/MELD/IEMOCAP/MOSEI | word the title so as to avoid a name clash; emphasize "human-grounded" |
| To read | 2611.11987 (audit of audio-visual misleading in MERC), 2605.04877 (To Fuse or to Drop), 2611.28120 (separating module gain from routing contribution) | read before writing Related Work |

## 6. Improvements over the previous plan
1. **Test the biggest risk first**: verify the reliability of the human scores on CPU tonight, without waiting for the GPU.
2. **M2 reproduced on RAVDESS instead**: follows the official code and saves 0.5–1 day of preprocessing.
3. **F1 concatenation as a strong baseline + A4 shuffle control**: closes off both objections, "no better than concatenation" and "just regularization".
4. [internal remark removed]
5. **Pre-registered thresholds**: write the criteria down before looking at the data, [internal remark removed].
6. **Shapley modality removal uses the training-set mean feature (not all zeros)**: avoids the objection that "a zero vector is an out-of-distribution input".

---

## 7. Things only you can do
[internal remark removed]
