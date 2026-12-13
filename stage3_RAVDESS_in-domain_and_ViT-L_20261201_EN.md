> **English translation** of [`preregistration/criteria/1_registrations/stage3_预注册_补充实验_RAVDESS同库与ViT-L_20261201.md`](../../../criteria/1_registrations/stage3_%E9%A2%84%E6%B3%A8%E5%86%8C_%E8%A1%A5%E5%85%85%E5%AE%9E%E9%AA%8C_RAVDESS%E5%90%8C%E5%BA%93%E4%B8%8EViT-L_20261201.md).  
> SHA-256 of that file (public copy): `52c939620d21e7db79c31b154b611cda8251ae21c430b93b7906dcd0a9595465`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Pre-registration: supplementary experiments E (RAVDESS in-domain training) and V (video encoder replaced by ViT-L)
Registered: 2026-12-01 17:45 KST; neither experiment had started running. The criteria are not changed because of the results, and the results are reported whatever they are.

## E: RAVDESS in-domain training
- Split: 6-fold actor-disjoint cross-validation (in each fold, 2 male and 2 female test actors, another 2 male and 2 female validation actors, and 16 training actors; every actor is tested exactly once), 3 seeds.
  The "single split (4 test actors)" in the original script 04 has too few samples (176 clips); it is changed to 6 folds so that all 1056 clips get out-of-fold predictions. This change was decided before running.
- Features and training: exactly as in CREMA-D round 3 (ViT-H 8×8 grid, training on the four views C/F/R1/R2, testing on the centre view; WavLM-Large).
  The human supervision of F5 uses RAVDESS's own ρʰ (PLoS ONE S5 raw ratings, split-half reliability 0.812).
- Criteria:
  - E1 (descriptive): report UAR/WAR/F1 of the 12 methods; M1's RAVDESS 76.40 uses its own split (not public), so it is only cited and is not used as a pass line.
  - E2: at least 3 of F1–F4 satisfy Spearman(ρᵐ,ρʰ) < 0.5, and at least 3 have a mean gap mean(ρᵐ−ρʰ) whose 95% cluster CI lower bound is > 0.
  - E3: the gap of F5 is lower than that of F4, and that of A4 lower than that of A2, with both paired cluster-bootstrap 95% CI upper bounds < 0.
  - E4: the accuracy of F5 is significantly higher than that of A4 (per-actor Wilcoxon, p < 0.05) — i.e., a replication of D2 in-domain.

## V: video-encoder control (V-JEPA ViT-L/16, 224 px)
- Only the video encoder is replaced; everything else is unchanged (3 segments × 16 frames, 8×8 grid, four views, WavLM, all 12 methods, M1's five folds, 3 seeds, RAVDESS cross-corpus).
- Criteria (testing whether the main conclusions depend on ViT-H):
  - V1: on CREMA-D, at least 3 of F1–F4 have Spearman < 0.5, and at least 3 have a gap CI lower bound > 0.
  - V2: on CREMA-D, the gap of F5 is lower than that of F4 and that of A4 lower than that of A2, with both CI upper bounds < 0.
  - V3 (descriptive): report the UAR of UV and of each fusion method; no threshold.

## Statistics
Cluster bootstrap with 10000 resamples (91 CREMA-D actors / 24 RAVDESS actors), 95% percentile intervals; paired accuracy comparisons use per-actor Wilcoxon tests.
