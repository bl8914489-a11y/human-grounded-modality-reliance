# Human-Grounded Modality Reliance in Audio-Visual Emotion Recognition — code and derived data

Companion material for: K. Zhi, L. Bao, and J.-w. Kim, "Human-Grounded Modality Reliance in Audio-Visual Emotion Recognition: Measuring and Reducing Audio Over-Reliance in Fusion Models," submitted to IEEE Transactions on Multimedia.

## Contents

| Folder | What it holds |
|---|---|
| code/ | All scripts used for the paper (feature extraction, fusion models, statistics, figures). |
| code/m3/ | Reproduction of the video protocol of Eing et al. (per-epoch cropping, full-token probe) on CREMA-D fold 0 (Section VI-F). |
| data/ | Clip-level human reliance scores, fold splits and clip metadata (no media files). |
| preregistration/ | Criterion files, outcome reports, M3 reproduction material and SHA-256 hashes (see REDACTIONS.md); English translations in preregistration/translations_en/. |
| results/ | Summary tables produced by the scripts (accuracy, alignment, decomposition, criteria C4/C5, video-strength analysis, M3 report). |

The pre-specified decision criteria (stages 1-7), their outcome reports, and the plan, scripts and results of the M3 reproduction are in preregistration/ (criteria/ and m3_reproduction/). The criterion files and outcome reports are written in Chinese; English translations are in preregistration/translations_en/ (added on 2026-12-13, after the experiments; the Chinese originals are authoritative and unchanged). The SHA-256 hashes recorded when the files were written are kept in `MANIFEST_sha256_original_*.txt`. A few internal remarks unrelated to the criteria (target venues, budget, work instructions) were removed for this public copy, each marked in place; REDACTIONS.md lists every change and MANIFEST_sha256_public.txt gives the hashes of the public files. The unredacted originals are available from the authors on request. The timestamps in `MANIFEST_sha256_original_*.txt` are the files' modification times (UTC) recorded with the hashes; the registration times written inside the files are in KST. The stage-1 thresholds were fixed in the project plan before any result; the analysis script, last saved after the first video-pooling round, contains the same thresholds (PREREG). The scripts in code/ are the same programs with some comments edited for release.

## Data not included

- **CREMA-D** (https://github.com/CheyneyComputerScience/CREMA-D) and **RAVDESS** (https://zenodo.org/records/1188976): download from the original publishers. RAVDESS perceptual ratings come from the supplementary tables of Livingstone & Russo (2018).
- **Encoders**: V-JEPA ViT-H/16-384 and ViT-L/16 (https://github.com/facebookresearch/jepa) and WavLM-Large (https://huggingface.co/microsoft/wavlm-large).

## Pipeline

1. code/01_download.sh, 02_fps_census.py — data and frame-rate check.
2. code/03_human_reliance.py — human scores (Eq. 1; empirical-Bayes shrinkage, kappa = 4) -> data/human_reliance_cremad.csv; code/08_ravdess_alignment.py for RAVDESS.
3. code/04_make_splits.py — actor-disjoint folds (CREMA-D folds of Eing et al.; RAVDESS 6-fold) -> data/splits.json.
4. code/05_extract_feats.py, 05b_extract_views.py — frozen V-JEPA and WavLM features (v3: 8x8 grid, four cached training views).
5. code/06_fusion_lab.py — UA, UV, F1-F9, A2-A8, F4c; writes per-clip predictions with p(y|AV), p(y|A), p(y|V), p(y|none).
6. code/lab_stats.py, 07_analyze.py, 09_gap_tests.py, 10_robustness.py, `r1_*.py`, `r3_*.py`, `r4_*.py` — Shapley reliance, gaps, decomposition, actor-cluster bootstrap (10,000 resamples; 2,000 for the gaps and fusion terms computed with the Shapley human score and for the stage-7 controls), Wilcoxon and TOST tests, figures.
7. code/m3/ — run_m3.sh (train -> eval -> f4), m3_report.py, m3_diffs.py.

Environment: Python 3.12, PyTorch 2.x with CUDA, NumPy, pandas, SciPy, ffmpeg; one modified NVIDIA GeForce RTX 4090 GPU with 48 GB of memory. Seeds: NumPy and PyTorch generators are seeded with `100*seed + fold`. The scripts use the absolute paths of our server (/root/aver for data and results, /root/prep for the scripts); set ROOT or edit these paths before running.

## Data files

- data/human_reliance_cremad.csv — per clip: recognition rates r_A, r_V, r_AV (shrunk), rho_h, actor, emotion, level.
- data/human_reliance_ravdess.csv — the same for RAVDESS speech clips.
- data/splits.json — actor lists per fold (train / val / test).
- data/clips_metadata.csv — clip id, dataset, actor, sentence, intensity, label, gender.

## Licences

Code: MIT. Derived data follow the licences of their sources: CREMA-D derived scores under ODbL 1.0 (database) / DbCL 1.0 (contents); RAVDESS derived scores under CC BY-NC-SA 4.0.
