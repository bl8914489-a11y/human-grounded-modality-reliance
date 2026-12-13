> **English translation** of [`preregistration/criteria/1_registrations/stage5_预先设定_R1_常数门控A6A7_20261202.md`](../../../criteria/1_registrations/stage5_%E9%A2%84%E5%85%88%E8%AE%BE%E5%AE%9A_R1_%E5%B8%B8%E6%95%B0%E9%97%A8%E6%8E%A7A6A7_20261202.md).  
> SHA-256 of that file (public copy): `a36b1fbbde3eb6e5a608dc0b49171a078524415c69fb43d0ff64bc552aa2613a`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Pre-specification: R1 supplementary experiment — constant-gate controls A6 / A7

Written: 2026-12-02 18:07 KST. At the time of writing, A6 and A7 had not been implemented or run, and the code had not been modified. The criteria are not changed because of the results, and the results are reported whatever they are.

## Question to answer
A5 (gate fixed at the training-set human mean ρʰ) is better than the learned gate F4 in all 5 settings. Is this because the value "human mean" itself is appropriate, or would any constant below the level of the learned gate do?

## Models
- A6: constant gate. For each (fold, seed), one g is chosen on the validation set from g ∈ {0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60} by validation UAR (ties go to the smaller g). The structure outside the gate, the second-stage classifier and the training recipe are exactly as for A5.
- A7: constant gate fixed at g = 0.5; otherwise as A5.
- A6 and A7 are trained after all existing methods, so that the random-number sequences of the existing methods are unchanged; each existing method must reproduce the accuracy of the original run (as a check).

## Settings
The same 5 settings as supplementary experiments B/S: CREMA-D ViT-H (five folds, including RAVDESS cross-corpus testing), RAVDESS in-domain (six folds), CREMA-D ViT-L (five folds, including RAVDESS cross-corpus testing); 3 seeds; no additional imputation.

## Criteria (reported separately for each setting)
- C1: equivalence test of A6 against A5 (TOST on the per-actor accuracy difference, averaged over seeds, equivalence bounds ±1 percentage point, 90% CI). The test follows the same conventions as the other per-actor tests in the paper.
- C2: Wilcoxon signed-rank test (two-sided) of per-actor accuracy, A7 against A5.
- Descriptive: mean and range of the g selected by A6 over (fold, seed); pooled UAR of A6 and A7 (same convention as Table III); pooled UAR differences A6−A5 and A7−A5.

## Interpretation rules (written in advance)
- If A6 is equivalent to A5 and the mean g selected by A6 is close to the human mean (0.40–0.43): write "the human mean gives a near-optimal global weight without tuning".
- If A6 is significantly better than A5 (the 90% CI of C1 entirely above 0): write "the human mean is not the accuracy-optimal level", and delete the claim that "the human prior improves accuracy".
- If A7 does not differ significantly from A5 (C2 p ≥ 0.05): change the Discussion to "what matters is not letting the gate learn its own weight, rather than the specific human value".
- If several rules apply at the same time, report them side by side as they are.

[Tr.: "R1", "R3" and "R4" in the titles of the stage-5, stage-6 and stage-7 files label internal work rounds (cf. the scripts r1_*.py, r3_*.py and r4_*.py in code/); they are unrelated to criteria R1–R4 of stage 2.]
