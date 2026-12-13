> **English translation** of [`preregistration/criteria/3_outcome_reports/补充分析W_结果.md`](../../../criteria/3_outcome_reports/%E8%A1%A5%E5%85%85%E5%88%86%E6%9E%90W_%E7%BB%93%E6%9E%9C.md).  
> SHA-256 of that file (public copy): `f2cd15cce0f102c3c6ee0a07780c46d5e94cae2a47f0c6b3e0230645e74e2d51`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

# Supplementary analysis W: gap decomposition + equivalence tests + constant gates (exploratory, not pre-registered; uses existing predictions only, no GPU)
Completed: 2026-12-01 22:40 KST. Script prep/10_robustness.py; per-setting reports report_robust_*.txt. All numbers [measured].

## 1. Gap decomposition: ρᵐ − ρʰ = encoder term (ρⁱⁿᶠᵒ − ρʰ) + fusion term (ρᵐ − ρⁱⁿᶠᵒ)
ρⁱⁿᶠᵒ = the ratio of the true-class probabilities of the unimodal heads UA and UV, with the same formula as the human ρʰ.
| Setting | Encoder term | F1 | F4 | F5 | A4 | A5 |
|---|---|---|---|---|---|---|
| CREMA-D ViT-H | +0.12 (point estimate) | +0.083 | +0.058 | +0.030 | +0.007(ns) | −0.003(ns) |
| RAVDESS cross-corpus ViT-H | +0.056 | +0.095 | +0.102 | +0.085 | +0.063 | +0.060 |
| RAVDESS in-domain | +0.117 | +0.149 | +0.054 | −0.001(ns) | −0.022 | −0.052 |
| CREMA-D ViT-L | +0.17 (point estimate) | +0.107 | +0.077 | +0.069 | +0.060 | +0.042 |
| RAVDESS cross-corpus ViT-L | +0.112 | +0.091 | +0.119 | +0.104 | +0.079 | +0.066 |
The per-clip human ratings of CREMA-D are not in the local package, so the encoder term is a point estimate computed with the mean ρʰ of 0.403; CIs can be added once finishedResponses.csv is available.

## 2. Constant gate A5 (human mean) vs learned gate F4 (per-actor Wilcoxon)
CREMA-D ViT-H +0.59pp p=0.004; RAV cross-corpus +3.28pp p=2.7e-5; RAV in-domain +1.70pp p=0.097; CREMA-D ViT-L +0.55pp p=0.008; RAV cross-corpus ViT-L +1.91pp p=2.0e-4

## 3. TOST equivalence (F5 vs A4, ±1pp, 90% CI)
CREMA-D ViT-H [−0.35,+0.21] equivalent; CREMA-D ViT-L [−0.34,+0.33] equivalent; RAV in-domain [−0.02,+2.16] inconclusive; RAV cross-corpus [−1.17,−0.05] A4 slightly better

## 4. Imputation-free corroboration: mean gate g
Without a human target (F4/A2) 0.51–0.63; with a human or shuffled-human target (F5/A4/A3) 0.41–0.48; human mean 0.40 (CREMA-D) / 0.43 (RAVDESS)

[Tr.: the "encoder term" is called the unimodal term in the paper.]
