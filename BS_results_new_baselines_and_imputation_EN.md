> **English translation** of [`preregistration/criteria/3_outcome_reports/补充实验BS_结果.md`](../../../criteria/3_outcome_reports/%E8%A1%A5%E5%85%85%E5%AE%9E%E9%AA%8CBS_%E7%BB%93%E6%9E%9C.md).  
> SHA-256 of that file (public copy): `39bbd9cf11aeee57727c260f04d0515f029cc194e4d4ae0babe669f674eead26`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Results of supplementary experiments B (new baselines QMF, MMPareto) and S (Shapley imputation sensitivity)
Pre-registration: results/预注册_补充实验_新基线与填补敏感性_20261201.md (2026-12-01 22:25 KST, registered before the runs) [Tr.: this is the file now at criteria/1_registrations/stage4_预注册_补充实验_新基线与填补敏感性_20261201.md]
Runs: 2026-12-01 23:17–23:58 KST, server "论文1" ("Paper 1"). All numbers [measured]. Item-by-item reports in report_BS_*.txt.

## Reproducibility
After re-running the original 12 methods, the UARs in all five settings are identical to those of the original run, one by one (mean absolute difference 0.000 pp).

## Pre-registered criteria (CREMA-D ViT-H) — all met
- B2: gap of F7 +0.189 [+0.176,+0.201], of F8 +0.181 [+0.171,+0.190]; both CI lower bounds >0 → met
- B3: fusion term of F7 +0.069 [+0.059,+0.079], of F8 +0.061 [+0.051,+0.069] → met
- S1: under shuffle and under noise imputation, F1–F4 gap CI lower bounds >0 for 4/4 each → met
- S2: Spearman of the method-level gaps between 0-imputation and shuffle imputation = 0.806 (≥0.7) → met
- S3: under shuffle, F5−F4 = −0.041 [−0.045,−0.036], A4−A2 = −0.028 [−0.033,−0.024] → met

## B1 UAR (mean, 3 seeds)
| Setting | F1 concatenation | F7 QMF | F8 MMPareto | F5 ours | A5 constant gate |
|---|---|---|---|---|---|
| CREMA-D ViT-H | 0.827 | 0.834 | 0.837 | 0.837 | 0.841 |
| RAVDESS cross-corpus ViT-H | 0.711 | 0.689 | 0.701 | 0.710 | 0.721 |
| RAVDESS in-domain | 0.829 | 0.849 | 0.849 | 0.858 | 0.866 |
| CREMA-D ViT-L | 0.808 | 0.816 | 0.818 | 0.819 | 0.817 |
| RAVDESS cross-corpus ViT-L | 0.593 | 0.624 | 0.630 | 0.666 | — |

## Descriptive results
- The new baselines have gap and fusion-term CIs >0 in all 5 settings (B2 and B3 hold in every setting).
- QMF's own audio weight (no imputation needed): 0.54 (CREMA-D ViT-H), 0.57 (RAV cross-corpus), 0.60 (RAV in-domain), 0.59 (ViT-L), 0.60 (ViT-L cross-corpus); humans 0.40–0.43.
- S1 and S3 are met in all 5 settings; S2 is met on CREMA-D (0.806 with both encoders) and RAV in-domain (0.867), and not met on RAVDESS cross-corpus (ViT-H 0.455, ViT-L 0.321): cross-corpus, the ranking of the methods by gap size changes with the imputation, but "favouring audio" and "human anchoring reduces the bias" do not.
- B4 (CREMA-D ViT-H): A5−F7 +0.74pp p=0.051; A5−F8 +0.41pp p=0.12; F5−F7 +0.41pp p=0.20; F5−F8 +0.07pp p=0.48.

## Encoder terms of Table IV for CREMA-D (CIs added)
ViT-H: +0.120 [+0.109, +0.131]; ViT-L: +0.165 [+0.153, +0.177]

[Tr.: criteria S1–S3 are called I1–I3 in the paper. "Table IV" refers to a table of the draft at that time; the "encoder term" is called the unimodal term in the paper (Supplement Table IX).]
