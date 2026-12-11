#!/usr/bin/env bash
# 补充实验 E：RAVDESS 同库训练（6 折演员互斥 CV × 3 种子），协议同 CREMA-D 第三轮；预注册见 预注册_补充实验_RAVDESS同库与ViT-L_20261201.md
set -u
ROOT=/root/aver; P=/root/prep; F=$ROOT/feats_v3; OUT=$ROOT/results/ravdess_in; cd $ROOT
A="--work $ROOT/work --repo $ROOT/code/vjepa-for-fer --ckpt $ROOT/weights/vith16-384.pth.tar"
H=$ROOT/results/ravdess_align/human_reliance_ravdess.csv
step(){ n=$1; shift; [ -f $ROOT/logs/$n.done ] && { echo "== [$n] 已完成，跳过"; return 0; }
  echo "===== [$n] 开始 $(date '+%F %T')"; "$@" 2>&1 | tee $ROOT/logs/$n.log
  [ ${PIPESTATUS[0]} -eq 0 ] && { touch $ROOT/logs/$n.done; echo "===== [$n] 完成 $(date '+%F %T')"; } || { echo "!!!!! [$n] 失败"; exit 1; }; }
[ -f $ROOT/work/splits_before_cv.json ] || cp $ROOT/work/splits.json $ROOT/work/splits_before_cv.json
step rin_split python3 $P/add_ravdess_cv.py $ROOT/work/splits.json
step rin_aug python3 $P/05b_extract_views.py --dataset RAVDESS $A --out $F --views F,R1,R2 --pools 8x8
step rin_06 python3 $P/06_fusion_lab.py --feats-dir $F --work $ROOT/work --dataset RAVDESS --vfeat g8t8 --vviews C,F,R1,R2 \
      --human $H --seeds 0 1 2 --max-folds 6 --corrupt 0.5 1 2 --out $OUT
step rin_07 python3 $P/07_analyze.py --preds $OUT/preds.csv --human $H --diag $OUT/diag_ushuffle.csv --corrupt $OUT/diag_corrupt.csv --out $OUT
step rin_09 python3 $P/09_gap_tests.py --preds $OUT/preds.csv --dataset RAVDESS --human $H --out $OUT --tag ravdess_in
step ref_09 python3 $P/09_gap_tests.py --preds $ROOT/results/cremad_v3/preds.csv --dataset CREMA-D --human $ROOT/work/human_reliance_cremad.csv \
      --out $ROOT/results/cremad_v3 --tag vith_cremad
echo "E 全部完成：$OUT/report.txt 与 report_gap_ravdess_in.txt"
