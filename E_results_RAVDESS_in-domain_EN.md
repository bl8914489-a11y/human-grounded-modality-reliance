> **English translation** of [`preregistration/criteria/3_outcome_reports/补充实验E_结果.md`](../../../criteria/3_outcome_reports/%E8%A1%A5%E5%85%85%E5%AE%9E%E9%AA%8CE_%E7%BB%93%E6%9E%9C.md).  
> SHA-256 of that file (public copy): `596a626612056c27c6449942917f15cf6800da6c76b4cf9ed78c55cdeb1c130e`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Supplementary experiment E: results of RAVDESS in-domain training (pre-registered E1–E4)
Completed: 2026-12-01 09:12 UTC (18:12 KST). 6-fold actor-disjoint CV × 3 seeds; all 1056 clips have out-of-fold predictions. All numbers [measured].
Server: /root/aver/results/ravdess_in/report.txt, report_gap_ravdess_in.txt

## E1 performance (RAVDESS UAR, mean ± std)
UA 0.785 ± 0.011 | UV 0.689 ± 0.007
F1 0.829 | F2 0.833 | F3 0.831 | F4 0.848 | **F5 0.858** | F6 0.833
A2 0.848 | A3 0.860 | A4 0.848 | **A5 0.866 (highest)**
M1's RAVDESS 76.40 uses its own split (not public); cited only.

## E2 alignment (met)
Spearman(ρᵐ,ρʰ) of F1–F4: 0.265 / 0.299 / 0.302 / 0.286, 4/4 < 0.5
Gap mean(ρᵐ−ρʰ) of F1–F4: +0.272 / +0.130 / +0.188 / +0.173, 95% CI lower bound > 0 for 4/4

## E3 human supervision reduces the audio bias (met)
F5 − F4 = −0.055 [−0.068, −0.041]; A4 − A2 = −0.106 [−0.122, −0.089]

## E4 replication of D2 in-domain (not met)
F5 vs A4: +1.07pp, p = 0.075 (did not reach 0.05)
Other pairs: F5 vs F1 +3.54pp p = 0.0008; F5 vs A2 +1.33pp p = 0.047; F5 vs F4 +1.26pp p = 0.091; F5 vs A5 −0.44pp p = 0.22

## Appendix: gap CIs of the main CREMA-D experiment (the earlier 07 report did not compute CIs; added here)
F5 − F4 = −0.027 [−0.035, −0.019]; A4 − A2 = −0.038 [−0.045, −0.031] → also met on CREMA-D

## Conclusion
"Models favour the voice more than humans do" and "human supervision can reduce this bias" hold in all three settings: CREMA-D, RAVDESS cross-corpus and RAVDESS in-domain.
"Clip-level alignment brings additional accuracy" (D2/E4) still does not hold, but in-domain F5 is 1.07 points above A4 (p = 0.075), in the same direction.
