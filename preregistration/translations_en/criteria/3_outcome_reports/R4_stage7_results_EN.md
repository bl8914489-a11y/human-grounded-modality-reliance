> **English translation** of [`preregistration/criteria/3_outcome_reports/补充实验R4_结果.md`](../../../criteria/3_outcome_reports/%E8%A1%A5%E5%85%85%E5%AE%9E%E9%AA%8CR4_%E7%BB%93%E6%9E%9C.md).  
> SHA-256 of that file (public copy): `fe9c13408f3e1005478d6e80dadc1bc2ca96b3d855d7aac7294484357658e8d4`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Stage 7 (R4) results: two-stage concatenation F9 and test-time fixed gate F4c

Criterion file: 1_registrations/stage7_R4_两阶段拼接与测试时固定门控_20261206.md (written 2026-12-06 19:57 KST, SHA-256 b8f8af9c…).
Runs: 2026-12-06 20:14–22:00 KST, RTX 4090 48 GB; the 17 existing models reproduced one by one, UAR difference 0.000.

## C4: F9 (two-stage concatenation) vs F4 and F1 (Wilcoxon, per-actor accuracy)
| Setting | F9−F4 (points, p) | F9−F1 (points, p) | F9−A5 TOST 90% CI |
|---|---|---|---|
| CREMA-D, ViT-H | +0.61 (0.006) | +1.42 (0.002) | [−0.24, +0.29] equivalent |
| RAVDESS cross-corpus, ViT-H | +4.16 (<0.001) | +1.47 (0.033) | [+0.05, +0.90] equivalent |
| RAVDESS in-domain, ViT-H | +1.59 (0.014) | +3.50 (<0.001) | [−0.94, +0.94] equivalent |
| CREMA-D, ViT-L | +0.89 (0.001) | +1.22 (0.005) | [−0.01, +0.58] equivalent |
| RAVDESS cross-corpus, ViT-L | +2.23 (<0.001) | +9.18 (<0.001) | [−0.74, −0.03] equivalent |
Conclusion: F9 is not worse than (and significantly better than) F4 in 5/5 settings → by the pre-specified rule, the advantage of the gate family over F1 comes mainly from two-stage training.

## C5: F4c (F4 with its gate fixed at its training mean at test time) vs A7 and F4
| Setting | F4c−A7 TOST 90% CI | F4c−F4 (points, p) |
|---|---|---|
| CREMA-D, ViT-H | [−0.55, +0.08] equivalent | +0.46 (0.020) |
| RAVDESS cross-corpus, ViT-H | [−1.99, −1.22] A7 better | +1.68 (<0.001) |
| RAVDESS in-domain, ViT-H | [−2.08, −0.13] A7 better | +0.46 (0.13) |
| CREMA-D, ViT-L | [−0.65, −0.06] equivalent | +0.25 (0.16) |
| RAVDESS cross-corpus, ViT-L | [−0.89, +0.07] equivalent | +1.33 (0.013) |
Conclusion: equivalent on CREMA-D with both encoders → by the pre-specified rule, the gain of constant gates on CREMA-D comes mainly from removing the clip-wise variation of the gate.

## Descriptive analyses (pre-specified as descriptive)
- Fusion term (difference from ρ^info): F9 −0.008 to +0.061, smaller than F1 and F4 in every setting.
- 10 cross-corpus seeds: A5−F4 +4.2 / +3.0, F9−F4 +3.7 / +2.3 (ViT-H / ViT-L, p ≤ 0.0003); F3−A5 +5.2 (p = 0.012) / −6.2 (p < 0.001).
- Robustness (per-actor Wilcoxon): under strong video noise, F1−F5 +1.4 (p = 0.009); F9 behaves the same as the constant gates.
- Video-head strength: the gap does not shrink monotonically as the video head gets stronger; linear-fit slopes CREMA-D −0.97 / −0.87 (p ≥ 0.22).

[Tr.: the hash b8f8af9c… is that of the original, unredacted stage-7 file in MANIFEST_sha256_original_criteria.txt; the public copy has a different hash, listed in MANIFEST_sha256_public.txt (see REDACTIONS.md).]
