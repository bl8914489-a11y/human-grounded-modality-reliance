> **English translation** of [`preregistration/criteria/1_registrations/stage7_R4_两阶段拼接与测试时固定门控_20261206.md`](../../../criteria/1_registrations/stage7_R4_%E4%B8%A4%E9%98%B6%E6%AE%B5%E6%8B%BC%E6%8E%A5%E4%B8%8E%E6%B5%8B%E8%AF%95%E6%97%B6%E5%9B%BA%E5%AE%9A%E9%97%A8%E6%8E%A7_20261206.md).  
> SHA-256 of that file (public copy): `ad6365b41c2eb2a0eeca4c6bc5676fd9756fcd5137dcab2e9426749e41d7a4f6`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Pre-specification: R4 supplementary experiments ([internal remark removed])

Written: 2026-12-06 19:57 KST. At the time of writing, none of the models and analyses below had been implemented or run, and the code had not been modified. The criteria are not changed because of the results, and the results are reported whatever they are.

## Models
- F9 (two-stage concatenation, addresses M2): concatenation of the frozen first-stage unimodal representations hA, hV (exactly those of the UA and UV used by the F4/F5 gates), followed by a classifier head of the same width as that of the gates; training recipe as for the gate family. F9 is trained after A8, so that the random-number sequences of the existing methods are unchanged; each existing method must reproduce the accuracy of the previous round.
- F4c (gate fixed at test time, addresses M3): no retraining; the trained F4 of the same (fold, seed) is taken, and at test time its gate is fixed at F4's mean output ḡ on the training clips (the same ḡ as for A8), with all other parameters unchanged.

## Settings
The same 5 settings as for A6–A8, 3 seeds. In addition, for the cross-corpus settings (ViT-H and ViT-L), seeds 3–9 are added (10 seeds in total), for the methods UA, UV, F1, F3, F4, F5, A4, A5, A7, A8, F9 and F4c only (addresses M5; descriptive, no criteria).

## Criteria
- C4 (M2): F9 against F4, two-sided Wilcoxon on per-actor accuracy (averaged over seeds); F9 against F1, likewise. Reported separately for each setting.
- C5 (M3): F4c against A7, TOST equivalence test (per-actor accuracy difference, averaged over seeds, equivalence bounds ±1 percentage point, 90% CI); F4c against F4, two-sided Wilcoxon. Reported separately for each setting.

## Interpretation rules (written in advance)
- If F9 does not differ significantly from F4, or is significantly better, in at least 4 settings: write "the accuracy advantage of the gate family over concatenation comes mainly from two-stage training, not from the gate itself". Otherwise write "two-stage training does not explain the advantage of the gate family", and give the differences.
- If F4c is equivalent to A7 on CREMA-D with both encoders: write "the gain of constant gates comes mainly from removing the clip-wise variance of the gate at test time", and revise the corresponding argument in Section VII. Otherwise report the differences of F4c from A7 and F4 as they are.

## Descriptive analyses reported alongside (no criteria)
- Fusion terms and gaps of F9 and F4c (actor-cluster bootstrap 95% CI).
- Test-time noise robustness: save the per-clip predictions and use per-actor Wilcoxon tests instead (replacing the tests over the 15 runs).
- Relation between video-head strength and the gap: using the existing D0 diagnostic versions (different video configurations) and the two encoders, plot the UAR of UV against the gap of F1/F4 and fit a line.
- Mean and standard deviation of UAR over the 10 cross-corpus seeds.
- All alignment quantities under the human Shapley score (addresses M1; post-hoc analysis).

[Tr.: "Section VII" refers to the draft of the paper at that time. M1–M5 here label the points of the request that prompted these analyses (its source is redacted; see REDACTIONS.md); they are unrelated to the baseline paper called M1 in the stage-1 project plan.]
