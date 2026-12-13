> **English translation** of [`preregistration/criteria/3_outcome_reports/补充实验V_结果.md`](../../../criteria/3_outcome_reports/%E8%A1%A5%E5%85%85%E5%AE%9E%E9%AA%8CV_%E7%BB%93%E6%9E%9C.md).  
> SHA-256 of that file (public copy): `d2f328cfaae349fe66f4f3de49986ba083405f9946c66b22a408759fb648f9d2`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Supplementary experiment V: results with the video encoder replaced by V-JEPA ViT-L/16 (224 px) (pre-registered V1–V3)
Completed: 2026-12-01 09:35 UTC (18:35 KST). Only the video encoder was replaced; everything else is exactly as in round 3 (3 seeds × M1's five folds + RAVDESS cross-corpus). All numbers [measured].
Server: /root/aver/results/cremad_vitl/report.txt, report_gap_vitl_cremad.txt, report_gap_vitl_ravdess_cross.txt

## V3 performance (CREMA-D UAR; ViT-H round 3 in parentheses)
UV 0.622 (0.714) | UA 0.762 (same)
F1 0.808 (0.827) | F4 0.812 (0.835) | F5 0.819 (0.837) | A4 0.819 (0.838) | A5 0.817 (0.841)
D2 pairs: F5 vs A4 ±0.00pp p = 0.74; F5 vs F4 +0.72pp p = 0.003; F5 vs F1 +1.12pp p = 0.0075
RAVDESS cross-corpus UAR: A4 0.691 (highest), F5 0.666, F1 0.593

## V1 alignment and bias (met)
CREMA-D: Spearman of F1–F4 0.420 / 0.293 / 0.261 / 0.411 (4/4 < 0.5); gaps +0.272 / +0.166 / +0.269 / +0.243 (4/4 CI > 0)
RAVDESS cross-corpus: Spearman 4/4 < 0.5; gaps 4/4 CI > 0

## V2 human supervision reduces the audio bias (not met on CREMA-D)
CREMA-D: F5 − F4 = −0.008 [−0.014, −0.002] (met); A4 − A2 = −0.003 [−0.011, +0.004] (CI includes 0, not met)
RAVDESS cross-corpus (additional report): F5 − F4 = −0.015 [−0.019, −0.012]; A4 − A2 = −0.016 [−0.020, −0.013] (both met)

## Conclusions
1. "Models favour the voice more than humans do and do not rely on the modalities as humans do" does not depend on the encoder: it also holds with ViT-L, and the bias is larger when the video is weaker (F4 gap +0.243, vs +0.178 with ViT-H).
   — The size of the bias changes with the strength of the video, but the bias itself is present with both encoders, on both datasets, in-domain and cross-corpus.
2. "Human supervision reduces the bias" holds only partly on CREMA-D with ViT-L (F5 vs F4 holds, A4 vs A2 does not), and holds on RAVDESS cross-corpus with ViT-L. To be written in the paper as it is: the effect depends on the quality of the video encoder and becomes smaller when the video is weak.
3. F5 is significantly better than F1 and F4 (with ViT-L, F5 vs F4 has also become significant), but still not better than A4 — consistent with the D2 conclusion.
