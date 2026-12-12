# Pre-registration archive — "Human-Grounded Modality Reliance in Audio-Visual Emotion Recognition"

This archive holds the decision criteria that were written down before the experiments they govern, together with the outcome reports. The registration files are in Chinese, as they were originally written; this README gives an English summary of every criterion. `MANIFEST_sha256.txt` lists the SHA-256 hash and the file-modification time (UTC, as recorded on the author's computer) of every file.

## Important note on timing (please read)

The criteria were written before the corresponding runs, and each file states when it was written. However, **this public deposit was made after the experiments of stages 1–7 had been completed**. The deposit timestamp therefore certifies that these files existed in exactly this form on the deposit date; it does not by itself independently certify when they were first written. The earlier times come from the files themselves and from the author's file system.

## Stages

| Stage | File (folder `1_registrations/`) | Written | Governs | Criteria (English summary) |
|---|---|---|---|---|
| 1 | `stage1_project_plan_README_准备清单.md` §5, and `stage1_analysis_script_07_analyze.py` (`PREREG` dict, line 18) | plan 30 Nov 2026; D0 threshold fixed 1 Dec 2026 before the first full CREMA-D run | main CREMA-D experiments | **D0**: frozen-feature video head UV reaches UAR ≥ 0.76 on the five actor-disjoint CREMA-D folds of Eing et al. (their reported 0.794 minus 3 points). **D1**: (i) split-half reliability of the human audio-reliance score ρʰ ≥ 0.6; (ii) at least 3 of F1–F4 have Spearman(ρᵐ, ρʰ) < 0.5. **D2**: the human-anchored gate F5 is significantly more accurate than the shuffled-target control A4 (paired test, p < 0.05), and F5 is not worse than concatenation F1. |
| 2 | `stage2_预注册_RAVDESS跨库对齐_20261201.md` | 1 Dec 2026, 16:55 KST, before any RAVDESS alignment statistic was computed | RAVDESS cross-corpus | **R1**: RAVDESS ρʰ split-half reliability ≥ 0.6. **R2**: at least 3 of F1–F4 have mean(ρᵐ − ρʰ) > 0 with 95% actor-cluster CI lower bound > 0. **R3**: at least 3 of F1–F4 have Spearman < 0.5. **R4**: gap of F5 < F4 and gap of A4 < A2, both paired-bootstrap CI upper bounds < 0. |
| 3 | `stage3_预注册_补充实验_RAVDESS同库与ViT-L_20261201.md` | 1 Dec 2026, 17:45 KST, before the runs | RAVDESS in-domain; ViT-L encoder | **E1** accuracy (descriptive); **E2** = D1(ii) and R2 in-domain; **E3** = R4 in-domain; **E4** = D2 in-domain. **V1** = D1(ii) and R2 on CREMA-D with ViT-L; **V2** = R4 on CREMA-D with ViT-L; **V3** accuracy (descriptive). |
| 4 | `stage4_预注册_补充实验_新基线与填补敏感性_20261201.md` | 1 Dec 2026, 22:25 KST, before the runs | new baselines QMF (F7) and MMPareto (F8); Shapley imputation sensitivity | **B1** accuracy (descriptive); **B2** gaps of F7 and F8 have CI lower bound > 0 (CREMA-D, ViT-H); **B3** fusion terms of F7 and F8 have CI lower bound > 0; **B4** A5 vs F7/F8 (descriptive). **S1** (renamed I1 in the paper) under shuffled and noise imputation, at least 3 of F1–F4 keep a gap with CI lower bound > 0; **S2** Spearman between method-level gaps under mean and shuffled imputation ≥ 0.7; **S3** R4 holds under shuffled imputation. |
| 5 | `stage5_预先设定_R1_常数门控A6A7_20261202.md` | 2 Dec 2026, 18:07 KST, before the code for A6/A7 was written | constant-gate controls A6 (validation-tuned constant) and A7 (g = 0.5) | **C1**: A6 vs A5, TOST on per-actor accuracy (±1 point). **C2**: A7 vs A5, Wilcoxon on per-actor accuracy. Pre-written interpretation rules are in the file. |
| 6 | `stage6_R3_常数门控A8_20261205.md` | 5 Dec 2026, 22:59 KST, before the code for A8 was written | constant gate A8 fixed at F4's own mean training gate output | **C3**: A8 better than F4 (Wilcoxon on per-actor accuracy) in at least 4 of 5 settings and equivalent to A5 (TOST, ±1 point) on CREMA-D with both encoders. Pre-written interpretation rules are in the file. |
| 7 | `stage7_R4_两阶段拼接与测试时固定门控_20261206.md` | 6 Dec 2026, 19:57 KST, before the code for F9/F4c was written and before the runs (started 20:14 KST) | two-stage concatenation F9, F4 with its gate fixed at test time (F4c), seeds 3–9 cross-corpus | **C4**: F9 not worse than F4 in at least 4 of 5 settings (Wilcoxon on per-actor accuracy); F9 vs F1. **C5**: F4c equivalent to A7 on CREMA-D with both encoders (TOST, ±1 point); F4c vs F4. Pre-written interpretation rules are in the file. |

## Outcomes (as reported in the paper; folder `3_outcome_reports/`)

| Criterion | Outcome |
|---|---|
| D0 | not met (UV 0.714 in the reported configuration; 0.698 in the first run) |
| D1 | met (reliability 0.773; 4/4 models below 0.5) |
| D2 | not met (F5 vs A4, p = 0.99 on CREMA-D) |
| R1–R4 | met |
| E2, E3 | met |
| E4 | not met (p = 0.075) |
| V1 | met |
| V2 | partly met (F5 < F4 met; A4 − A2 CI includes zero) |
| B2, B3 | met |
| I1–I3 (called S1–S3 in the stage-4 file) | met (I2 evaluated on CREMA-D, ViT-H: 0.806) |
| C1 | A6 equivalent to A5 in 3 of 5 settings, inconclusive in 1, A6 better in 1 (RAVDESS cross-corpus, ViT-H) |
| C2 | no difference between A7 and A5 in 5 of 5 settings (p ≥ 0.09) |
| C3 | not met: A8 significantly better than F4 in 3 of 5 settings (p ≤ 0.003); equivalent to A5 on CREMA-D with both encoders → scheme (b) "fixing and lowering both contribute" |
| C4 | met: F9 better than F4 in 5 of 5 settings (p ≤ 0.014) and than F1 in 5 of 5 (p ≤ 0.033); equivalent to A5 in 5 of 5 → advantage of the gate family attributed mainly to two-stage training |
| C5 | met: F4c equivalent to A7 on CREMA-D with both encoders; A7 better than F4c on RAVDESS in-domain and cross-corpus with ViT-H → benefit of constant gates on CREMA-D attributed mainly to removing the clip-wise variation of the gate |

Analyses outside these criteria (gap decomposition, equivalence tests, robustness to feature noise) are exploratory and are labelled as such in the paper.

## Other folders

- `2_superseded_plan/` — withheld in the public release (see REDACTIONS.md): the earlier execution plan (30 Nov 2026) for the project's original topic, whose decision points were replaced by the stage-1 criteria above before any experiment was run.
- `3_outcome_reports/` — the author's result summaries written after each run (first-round results, RAVDESS in-domain and ViT-L results, new-baseline and imputation results, exploratory analysis, stage-7 results).
