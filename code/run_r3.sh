#!/bin/bash
# R3 补充实验 A8（预先设定 2026-12-05 22:59 KST，results/预先设定_R3_常数门控A8_20261205.md）
ROOT=/root/aver; P=/root/prep; cd $ROOT
HC=$ROOT/work/human_reliance_cremad.csv; HR=$ROOT/results/ravdess_align/human_reliance_ravdess.csv
M="--methods F1 F3 F4 F5 F6 F7 F8 A2 A3 A4 A5 A6 A7 A8"
echo "开始 $(date '+%F %T')"
( python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_v3 --work $ROOT/work --dataset CREMA-D --vfeat g8t8 --vviews C,F,R1,R2 \
    --human $HC --cross RAVDESS --seeds 0 1 2 --corrupt 0.5 1 2 --out $ROOT/results/r3_vith $M > $ROOT/logs/r3_vith.log 2>&1 && touch $ROOT/logs/r3_vith.done ) &
( python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_v3 --work $ROOT/work --dataset RAVDESS --vfeat g8t8 --vviews C,F,R1,R2 \
    --human $HR --seeds 0 1 2 --max-folds 6 --out $ROOT/results/r3_ravin $M > $ROOT/logs/r3_ravin.log 2>&1 && touch $ROOT/logs/r3_ravin.done
  python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_vitl --work $ROOT/work --dataset CREMA-D --vfeat g8t8 --vviews C,F,R1,R2 \
    --human $HC --cross RAVDESS --seeds 0 1 2 --out $ROOT/results/r3_vitl $M > $ROOT/logs/r3_vitl.log 2>&1 && touch $ROOT/logs/r3_vitl.done ) &
wait
echo "全部完成 $(date '+%F %T')"; touch $ROOT/logs/r3_all.done
