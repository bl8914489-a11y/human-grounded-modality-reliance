> **English translation** of [`preregistration/criteria/3_outcome_reports/v1_结果摘要_视频全局池化.md`](../../../criteria/3_outcome_reports/v1_%E7%BB%93%E6%9E%9C%E6%91%98%E8%A6%81_%E8%A7%86%E9%A2%91%E5%85%A8%E5%B1%80%E6%B1%A0%E5%8C%96.md).  
> SHA-256 of that file (public copy): `ba6d898d51f742aeb25678c78b4f48b99e69fd3339eec363413c36aa8f2f05c6`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Round 1 results (v1: video features averaged globally over space) — completed 2026-12-01 04:25 KST

Protocol: CREMA-D, the 5 public folds of M1 (by actor) × 3 seeds; frozen V-JEPA ViT-H/16-384 (video) + WavLM-Large (audio); cross-corpus = trained on CREMA-D → tested on all 1056 RAVDESS clips.

## Pre-registered criteria
| Criterion | Result | Conclusion |
|---|---|---|
| D0: UV UAR ≥ 0.76 | UV = 0.698 | ❌ not met → as planned, "check feature extraction": v1 averaged the 24×24 spatial tokens of each time step globally, losing facial detail. v2 (keeping a 4×4 spatial grid) has been started, with features re-extracted and models re-run |
| D1①: split-half reliability of ρʰ ≥ 0.6 | 0.773 [0.765, 0.780] | ✅ |
| D1②: ≥3 of F1–F4 with Spearman(ρᵐ, ρʰ) < 0.5 | 4/4 (0.25–0.35) | ✅ |
| D2: F5 significantly better than A4 (accuracy), and not worse than F1 | F5 vs A4: Δ=+0.07pp, p=0.77; F5 vs F1: Δ=+0.42pp, p=0.14 | first part ❌ / second part ✅ → **the v1 video features are weak; to be decided after the v2 results** |

## CREMA-D performance (UAR, mean over 3 seeds)
UA 0.762 | UV 0.698 | F1 concatenation 0.816 | F2 late fusion 0.801 | F3 cross-attention 0.819 | F4 gate 0.817 | **F5 ours 0.820** | F6 OGM 0.813 | A2 (λ=0) 0.816 | A3 (no u) 0.818 | A4 (shuffled ρʰ) 0.819 | A5 (fixed weight) 0.821

## Human–model modality-reliance alignment (Spearman ρᵐ vs ρʰ, actor-bootstrap 95% CI; mean reliance difference ρᵐ−ρʰ)
| Method | Spearman | Mean difference | Gate g vs ρʰ |
|---|---|---|---|
| F1 concatenation | 0.346 [0.305, 0.386] | +0.145 | — |
| F3 cross-attention | 0.335 | +0.150 | — |
| F4 plain gate | 0.308 | +0.112 | 0.198 |
| **F5 ours** | **0.395 [0.360, 0.431]** | **+0.066** | **0.494** |
| A4 shuffled ρʰ | 0.303 | +0.047 | 0.164 |
| F6 OGM | 0.430 | +0.158 | — |

**Preliminary observations (v1, to be re-checked with v2, not to be written up as conclusions)**: all fusion models rely on audio more than humans do (mean difference +0.11 to +0.16), most clearly for anger (model 0.83 vs human 0.48), sad and neutral; F5 lowers the mean difference to +0.066 and raises the agreement of the gate with humans from 0.198 (F4) to 0.494, whereas shuffling the human reference (A4) brings it back down to 0.164 → the alignment comes from "correct human information". In accuracy, however, F5 does not differ significantly from A4.

## Complementarity (metrics of arXiv:2609.31764)
CREMA-D: O=0.897, H=0.138, F5 conversion rate ρ=0.430 (F1 0.400) — consistent with the 0.39–0.55 range reported in that paper.

## Cross-corpus RAVDESS (WAR)
F5 0.634 | F1 0.619 | F4 0.611; F5 vs F4 Δ=+2.35pp, p=3.0e-5.

## Test-time shuffling of u (arXiv:2606.26473)
F5 clean 0.820 vs broken 0.820 (p=0.58) → at test time the gate does not depend on the unimodal uncertainty u.
