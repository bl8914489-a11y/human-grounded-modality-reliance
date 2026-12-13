> **English translation** of [`preregistration/criteria/1_registrations/stage6_R3_常数门控A8_20261205.md`](../../../criteria/1_registrations/stage6_R3_%E5%B8%B8%E6%95%B0%E9%97%A8%E6%8E%A7A8_20261205.md).  
> SHA-256 of that file (public copy): `39f23328c8cdc9066c977125e78b92c6589e05e3b1aa3263e6281a72018eeb8a`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Pre-specification: R3 supplementary experiment — constant gate A8 (fixed at F4's own mean weight)

Written: 2026-12-05 22:59 KST. At the time of writing, A8 had not been implemented or run, and the code had not been modified. The criteria are not changed because of the results, and the results are reported whatever they are.

## Question to answer
Constant gates (A5, A7) are more accurate than the learned gate F4: is this because "the weight is fixed" or because "the weight is lowered"? A8 sets the constant to the mean weight learned by F4 itself, so that only the "fixed" difference remains.

## Model
- A8: constant gate. For each (fold, seed), the mean gate output ḡ of the trained F4 of the same (fold, seed) on that fold's training clips is taken as the constant; the structure outside the gate, the second-stage classifier and the training recipe are exactly as for A5.
- A8 is trained after all existing methods, so that the random-number sequences of the existing methods are unchanged; each existing method (including A6 and A7) must reproduce the accuracy of the previous round (as a check).
- RAVDESS cross-corpus uses the models trained on CREMA-D and is not trained separately; RAVDESS in-domain uses the F4 of the six RAVDESS folds.

## Settings
The same 5 settings as for A6/A7: CREMA-D ViT-H, RAVDESS cross-corpus ViT-H, RAVDESS in-domain ViT-H, CREMA-D ViT-L, RAVDESS cross-corpus ViT-L; 3 seeds.

## Criterion C3 (reported separately for each setting)
- (i) A8 against F4: two-sided Wilcoxon signed-rank test on per-actor accuracy (averaged over seeds).
- (ii) A8 against A5: TOST equivalence test on the per-actor accuracy difference (averaged over seeds), equivalence bounds ±1 percentage point, 90% CI.
- The tests follow the same conventions as C1, C2 and the other per-actor tests in the paper (per-actor accuracy; for consistency with the existing criteria, accuracy is used [internal remark removed]).
- Descriptive: mean and range of ḡ in each setting; pooled UAR of A8; pooled UAR differences A8−F4 and A8−A5; fusion term of A8 (actor-cluster bootstrap 95% CI).

## Decision rules (written in advance)
- If A8 is significantly better than F4 in at least 4 of the 5 settings (p < 0.05, with a positive pooled UAR difference) and equivalent to A5 on CREMA-D with both encoders: write "the accuracy gain of constant gates comes from fixing the weight" (scheme a).
- Otherwise: write "both fixing and lowering the weight contribute", and give the differences and p-values of A8 against F4 and A5 as they are (scheme b).

## Descriptive analyses reported alongside (no criteria)
- Mean and between-clip standard deviation of the gate g on the test clips for F4, A2, F5, A3 and A4 (first averaged over the 3 seeds).
- A5, A7 and A8 added to the test-time noise-robustness analysis (no retraining).
