#!/bin/bash
# R1 E 项：κ 敏感性（探索性）
ROOT=/root/aver; P=/root/prep; W=$ROOT/work/r1_kappa; mkdir -p $W
for K in 0 2 8; do
  python3 $P/03_human_reliance.py --cremad $ROOT/data/CREMA-D --out $W/cremad_k$K --prior $K > $W/cremad_k$K.log 2>&1
  KAPPA=$K python3 $P/08k_ravdess_alignment.py --ratings $ROOT/data/ravdess_ratings --preds $ROOT/results/cremad_v3/preds.csv --out $W/ravdess_k$K --n-boot 1000 > $W/ravdess_k$K.log 2>&1
done
touch $W/done
