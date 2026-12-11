#!/bin/bash
# R1 补充实验 A6/A7（预先设定 2026-12-02 18:07 KST）
ROOT=/root/aver; P=/root/prep; cd $ROOT
HC=$ROOT/work/human_reliance_cremad.csv; HR=$ROOT/results/ravdess_align/human_reliance_ravdess.csv
M="--methods F1 F3 F4 F5 F6 F7 F8 A2 A3 A4 A5 A6 A7"
echo "开始 $(date '+%F %T')"
( python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_v3 --work $ROOT/work --dataset CREMA-D --vfeat g8t8 --vviews C,F,R1,R2 \
    --human $HC --cross RAVDESS --seeds 0 1 2 --out $ROOT/results/r1_vith $M > $ROOT/logs/r1_vith.log 2>&1 && touch $ROOT/logs/r1_vith.done ) &
( python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_v3 --work $ROOT/work --dataset RAVDESS --vfeat g8t8 --vviews C,F,R1,R2 \
    --human $HR --seeds 0 1 2 --max-folds 6 --out $ROOT/results/r1_ravin $M > $ROOT/logs/r1_ravin.log 2>&1 && touch $ROOT/logs/r1_ravin.done
  python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_vitl --work $ROOT/work --dataset CREMA-D --vfeat g8t8 --vviews C,F,R1,R2 \
    --human $HC --cross RAVDESS --seeds 0 1 2 --out $ROOT/results/r1_vitl $M > $ROOT/logs/r1_vitl.log 2>&1 && touch $ROOT/logs/r1_vitl.done ) &
wait
echo "全部完成 $(date '+%F %T')"; touch $ROOT/logs/r1_all.done
