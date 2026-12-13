> **English translation** of [`preregistration/criteria/1_registrations/stage1_analysis_script_07_analyze.py`](../../../criteria/1_registrations/stage1_analysis_script_07_analyze.py).  
> SHA-256 of that file (public copy): `76769798797073a6391b5a1ba7f7337cbfcf1dbadd05ee75f170a287987c7e21`.  
> Translated on 2026-12-13, after all experiments had been completed, for readers who do not read Chinese; the Chinese original is the authoritative record. Translator's notes are marked [Tr.: …]; "[internal remark removed]" renders the marker 〔内部备注已删去〕 (see `preregistration/REDACTIONS.md`).

The script is code; only its Chinese docstring, comments and report strings are translated here, by line number. Code, variable names and the `PREREG` thresholds (line 18) are not affected: `PREREG = dict(d0_uv_uar_min=0.76, d1_spearman_max=0.5, d1_min_methods=3, d2_alpha=0.05)`.

| Line | Translation |
|---|---|
| 2 | 07_analyze.py — turns the per-clip predictions of 06 into the paper's tables + automatic D1/D2 criteria (pure numpy/pandas/scipy) |
| 4 | Usage: |
| 8 | Outputs: report.txt, table_main.csv, table_align.csv, table_compl.csv, table_tests.csv |
| 9 | The D1/D2 thresholds are the pre-registered suggested values (README §5); [internal remark removed]. |
| 18 | (comment) D0 locked on 2026-12-01 |
| 47 | `# 07 analysis report  preds=…`; `pre-registered thresholds: {PREREG}` |
| 51 | `================ dataset {ds} (main / cross-corpus)  clips × methods × seeds = {len(p)}` |
| 52 | `## 1. Performance (all out-of-fold clips of each seed; mean/std across seeds)` |
| 54 | `WAR actor-cluster bootstrap 95% CI: …` |
| 58–59 | `>>> D0 criterion (frozen-feature UV reaches UAR ≥ {d0_uv_uar_min} on the same folds as M1; M1 original 0.7939): UV=… →` "passed" / "not passed (check feature extraction/frame sampling; if still not passed, switch to ViT-L)" |
| 61 | (comment) 2. Shapley modality reliance + human–model alignment |
| 70 | `## 2. Human–model modality-reliance alignment (ρᵐ = Shapley audio share; ρʰ = human; n_clip=…)` |
| 77 | `NaN fraction=…  \| per-emotion ρᵐ/ρʰ: ` |
| 80 | `  \| gate g vs ρʰ Spearman=…` |
| 87–88 | `>>> D1 criterion ② (≥{d1_min_methods} of F1–F4 with Spearman<{d1_spearman_max}): {hits}/4 →` "met" / "not met (check separately whether there is a systematic deviation by emotion; to be judged by a person)" |
| 89 | `    D1 criterion ① (ρʰ split-half reliability ≥0.6): see human_reliance_report.txt` |
| 91 | (comment) 3. Complementarity (arXiv:2609.31764) |
| 92 | `## 3. Complementarity O/H/Δ/U/ρ (relative to the stronger unimodal model)` |
| 103 | (comment) 4. Paired tests (per-actor accuracy, seeds pooled) |
| 104 | `## 4. Per-actor paired Wilcoxon (mean difference, p, r)` |
| 119–120 | `>>> D2 criterion: A1(F5) significantly better than A4 →` "met" / "not met" `; F5 not worse than F1 concatenation →` "met" / "not met" ` ⇒` "method holds" / "fall back, as planned, to a 'measurement + analysis' paper" |
| 124 | `## 5. Test-time shuffling of u (arXiv:2606.26473 Clean/Broken)` |
| 129 | `## 6. [Exploratory, not pre-registered] UAR after adding unimodal noise at test time (σ = multiple of the training-set standard deviation) (mean over seeds × folds)` |
| 131 | `Difference between F5 and the controls (paired over seeds × folds, n = number of folds × number of seeds; two-sided Wilcoxon):` |
| 138 | `  F5−{ref}  {mod} σ={sig}: Δ=…  wins/losses=…/…  p=…` |
| 140 | `Change of the mean gate g (audio weight) with degradation:` |
