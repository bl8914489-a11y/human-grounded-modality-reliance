#!/bin/bash
# R4 补充实验 F9 / F4c / 跨库 10 种子 / 逐片段加噪（预先设定 2026-12-06 19:57 KST，results/预先设定_R4_两阶段拼接与测试时固定门控_20261206.md）
ROOT=/root/aver; P=/root/prep; cd $ROOT
HC=$ROOT/work/human_reliance_cremad.csv; HR=$ROOT/results/ravdess_align/human_reliance_ravdess.csv
M="--methods F1 F3 F4 F5 F6 F7 F8 A2 A3 A4 A5 A6 A7 A8 F9 F4c"
MS="--methods F1 F3 F4 F5 A4 A5 A7 A8 F9 F4c"
VH="--feats-dir $ROOT/feats_v3 --work $ROOT/work --vfeat g8t8 --vviews C,F,R1,R2"
VL="--feats-dir $ROOT/feats_vitl --work $ROOT/work --vfeat g8t8 --vviews C,F,R1,R2"
run(){ n=$1; shift; python3 $P/06_fusion_lab.py "$@" --out $ROOT/results/$n > $ROOT/logs/$n.log 2>&1 && touch $ROOT/logs/$n.done; }
echo "开始 $(date '+%F %T')"
case "$1" in
 A) run r4_vith $VH --dataset CREMA-D --human $HC --cross RAVDESS --seeds 0 1 2 --corrupt 0.5 1 2 --corrupt-clips $M
    run r4_vith_s $VH --dataset CREMA-D --human $HC --cross RAVDESS --seeds 3 4 5 6 7 8 9 $MS ;;
 B) run r4_ravin $VH --dataset RAVDESS --human $HR --seeds 0 1 2 --max-folds 6 $M
    run r4_vitl $VL --dataset CREMA-D --human $HC --cross RAVDESS --seeds 0 1 2 $M ;;
 C) run r4_vitl_s $VL --dataset CREMA-D --human $HC --cross RAVDESS --seeds 3 4 5 6 7 8 9 $MS ;;
esac
echo "完成 $1 $(date '+%F %T')"
