> **English translation** of [`preregistration/criteria/1_registrations/stage4_预注册_补充实验_新基线与填补敏感性_20261201.md`](../../../criteria/1_registrations/stage4_%E9%A2%84%E6%B3%A8%E5%86%8C_%E8%A1%A5%E5%85%85%E5%AE%9E%E9%AA%8C_%E6%96%B0%E5%9F%BA%E7%BA%BF%E4%B8%8E%E5%A1%AB%E8%A1%A5%E6%95%8F%E6%84%9F%E6%80%A7_20261201.md).  
> SHA-256 of that file (public copy): `ac27894985219e17f75d2532df8c77e0d6d865b5bb660fc8e31b66c51a329f84`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Pre-registration: supplementary experiments B (new baselines QMF and MMPareto) and S (sensitivity of the Shapley scores to the imputation of the missing modality)
Registered: 2026-12-01 22:25 KST. Neither experiment had started running, and the code had not yet been uploaded to the server. The criteria are not changed because of the results, and the results are reported whatever they are.

## Common setting
- Exactly as in round 3 and supplementary experiments E and V: WavLM-Large; V-JEPA 8×8 grid, training on four views, testing on the centre view; the same fold splits; 3 seeds; AdamW, early stopping and the rest of the training recipe unchanged.
- All methods (the original 12 + 2 new ones) are re-run once in each of three settings:
  (i) CREMA-D ViT-H, five folds (including RAVDESS cross-corpus testing); (ii) RAVDESS in-domain, 6 folds; (iii) CREMA-D ViT-L, five folds (including RAVDESS cross-corpus testing).
- The numbers in the main tables of the paper keep the results of the original runs; this re-run is used only for the new baselines, the imputation sensitivity and a reproducibility check.

## B: two new baselines
- F7 = QMF (Zhang et al., ICML 2023): the logits of the two unimodal branches are summed with weights given by the energy confidence logsumexp(l)/10 (no gradient through the weights);
  loss = fusion CE + the two unimodal CEs + 0.1 × ranking regularizer (historical mean loss κ, T_s = 1, adjacent samples within the batch paired).
  The audio weight g = w_A /(w_A + w_V) is recorded.
- F8 = MMPareto (Wei & Hu, ICML 2024): concatenation fusion + two unimodal heads; for each unimodal encoder, the multimodal and unimodal gradients are simply added when their cosine is ≥ 0,
  and combined with the analytic two-objective Pareto weights when it is < 0; after normalizing the direction, the norm is set to γ‖g_m + g_u‖, γ = 1.5. The optimizer follows our AdamW recipe (the original uses SGD).
- Criteria:
  - B1 (descriptive): report UAR/WAR/F1 of F7 and F8 in the three settings.
  - B2: on CREMA-D ViT-H, the 95% cluster CI lower bounds of the mean gap mean(ρᵐ−ρʰ) of F7 and of F8 are both > 0.
  - B3: on CREMA-D ViT-H, the 95% cluster CI lower bounds of the fusion term mean(ρᵐ−ρⁱⁿᶠᵒ) of F7 and of F8 are both > 0 (ρⁱⁿᶠᵒ as defined in supplementary analysis W).
  - B4 (descriptive): per-actor accuracy Wilcoxon comparisons of A5 with F7 and with F8.

## S: sensitivity of the Shapley scores to the imputation of the missing modality
- Original approach: missing modality = training-set mean feature (0 after standardization). Two new ones:
  - shuffle: the missing modality is replaced by the same-modality features of another test clip (random permutation, mean of 3 draws; i.e., a marginal/interventional baseline);
  - noise: the missing modality is replaced by standard normal noise (in the standardized space, fixed seed).
- Criteria (CREMA-D ViT-H):
  - S1: under each of shuffle and noise imputation, at least 3 of F1–F4 have a gap CI lower bound > 0.
  - S2: the Spearman correlation of the mean gaps of the 10 fusion/gated methods between 0-imputation and shuffle imputation is ≥ 0.7 (the ranking of the methods is stable).
  - S3: under shuffle imputation, the CI upper bounds of the gap differences F5−F4 and A4−A2 are both < 0.
- The same statistics in the other two settings (RAVDESS in-domain, ViT-L) are descriptive only.

## Reproducibility check (descriptive)
Report the mean absolute difference between the UARs of the original 12 methods in the re-run and in the original run.

## Statistics
Cluster bootstrap with 10000 resamples (91 CREMA-D / 24 RAVDESS actors), 95% percentile intervals; paired accuracy comparisons use per-actor Wilcoxon tests.

[Tr.: criteria S1–S3 of this file are called I1–I3 in the paper.]
