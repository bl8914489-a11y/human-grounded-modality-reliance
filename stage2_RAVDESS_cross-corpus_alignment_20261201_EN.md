> **English translation** of [`preregistration/criteria/1_registrations/stage2_预注册_RAVDESS跨库对齐_20261201.md`](../../../criteria/1_registrations/stage2_%E9%A2%84%E6%B3%A8%E5%86%8C_RAVDESS%E8%B7%A8%E5%BA%93%E5%AF%B9%E9%BD%90_20261201.md).  
> SHA-256 of that file (public copy): `cdade19ff0b2bb333fa86057cdc48ae80da0bda22f9e133dbe112e7c68599c5d`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Pre-registration: RAVDESS cross-corpus human–model reliance alignment (R1–R4)
Registered: 2026-12-01 16:55 KST (07:55 UTC), written before any statistic of the RAVDESS ρʰ and ρᵐ was computed.
Already done at the time of registration: downloaded the PLoS ONE supplementary S1 Table (s004, per-stimulus measures) and S5 Table (s008, raw correct/incorrect responses per rater), and looked only at the structure of their headers;
the RAVDESS rows in the model predictions results/cremad_v3/preds.csv already existed, but their ρᵐ had never been computed together with any human data.

## Purpose
[internal remark removed]: "Is the models' bias toward the voice only because the video branch is weak?". On RAVDESS, video is the stronger modality (model side UV 0.591 > UA 0.543, [measured]);
if models still rely on the voice more than humans do here, the bias cannot be explained by "weak video". At the same time, the exploratory finding on CREMA-D (human supervision reduces the audio bias) is tested for confirmation on new data.

## Data and definitions (exactly as for CREMA-D)
- Stimuli: RAVDESS speech (channel 01), 6 emotion classes (neutral 01, happy 03, sad 04, angry 05, fearful 06, disgust 07), i.e., the 1056 audio-visual clips used in the experiments.
- Three versions of the same performance (same emotion, intensity, statement, repetition and actor): audio-visual 01, video-only 02, audio-only 03.
- r_A / r_V / r_AV: proportion of the 10 raters of each version who identified the target emotion; empirical-Bayes Beta smoothing with prior mean = overall accuracy of that modality × that emotion, strength 4.
- ρʰ = r_A / (r_A + r_V).
- ρᵐ: as in 07_analyze.py (two-player Shapley, missing modality = training-set mean); the models are the round-3 centre-view versions (trained on CREMA-D, 3 seeds); each clip is first averaged over seeds.
- Confidence intervals: cluster bootstrap over the 24 actors, 10000 resamples, 95%.

## Criteria
- **R1 (the reference is trustworthy)**: split-half reliability of ρʰ (the 10 raters of each stimulus randomly split 5/5, Spearman–Brown corrected, mean of 200 splits) ≥ 0.6. If not met, R2–R4 are only described and no conclusions are drawn.
- **R2 (core)**: at least 3 of F1–F4 satisfy mean(ρᵐ − ρʰ) > 0 with a 95% CI lower bound > 0 → "models still favour the voice when video is stronger" holds.
  Reverse case: at least 3 with a CI upper bound < 0 → supports "the bias changes with the relative strength of the modalities" ([internal remark removed]), to be written up as it is. Any other case = inconclusive.
- **R3**: at least 3 of F1–F4 have Spearman(ρᵐ, ρʰ) < 0.5 (same as D1②).
- **R4 (confirming the exploratory CREMA-D finding)**: human supervision reduces the audio bias. Both of the following are required:
  mean(ρᵐ − ρʰ) of F5 is lower than that of F4, and that of A4 is lower than that of A2; the paired cluster-bootstrap 95% CI upper bounds of both differences are < 0.
  If either is not met → the finding remains "exploratory" in the paper.
- Multiple comparisons: R2–R4 are each reported independently, with no post-hoc selection; the criteria are not changed because of the results.
