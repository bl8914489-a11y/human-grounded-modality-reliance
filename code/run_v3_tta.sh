#!/usr/bin/env bash
# 第三轮 (a)：M1 式测试时 3 视角平均（E0/E1/E2）。训练与验证完全同 v3（C,F,R1,R2 训练；C 验证），只改测试推理
set -u
ROOT=/root/aver; P=/root/prep; F=$ROOT/feats_v3; OUT=$ROOT/results/cremad_v3tta; cd $ROOT
A="--work $ROOT/work --repo $ROOT/code/vjepa-for-fer --ckpt $ROOT/weights/vith16-384.pth.tar"
step(){ n=$1; shift; [ -f $ROOT/logs/$n.done ] && { echo "== [$n] 已完成，跳过"; return 0; }
  echo "===== [$n] 开始 $(date '+%F %T')"; "$@" 2>&1 | tee $ROOT/logs/$n.log
  [ ${PIPESTATUS[0]} -eq 0 ] && { touch $ROOT/logs/$n.done; echo "===== [$n] 完成 $(date '+%F %T')"; } || { echo "!!!!! [$n] 失败"; exit 1; }; }
step tta_E_CREMA python3 $P/05b_extract_views.py --dataset CREMA-D $A --out $F --views E0,E1,E2 --pools 8x8
step tta_E_RAV   python3 $P/05b_extract_views.py --dataset RAVDESS $A --out $F --views E0,E1,E2 --pools 8x8
step tta_06 python3 $P/06_fusion_lab.py --feats-dir $F --work $ROOT/work --dataset CREMA-D --vfeat g8t8 --vviews C,F,R1,R2 \
      --tta-vviews E0,E1,E2 --human $ROOT/work/human_reliance_cremad.csv --cross RAVDESS --seeds 0 1 2 --corrupt 0.5 1 2 --out $OUT
step tta_07 python3 $P/07_analyze.py --preds $OUT/preds.csv --human $ROOT/work/human_reliance_cremad.csv \
      --diag $OUT/diag_ushuffle.csv --corrupt $OUT/diag_corrupt.csv --out $OUT
mkdir -p $OUT/center
step tta_07c python3 $P/07_analyze.py --preds $OUT/preds_center.csv --human $ROOT/work/human_reliance_cremad.csv --out $OUT/center
echo "TTA 全部完成：$OUT/report.txt（3 视角平均）与 $OUT/center/report.txt（同一批模型只用中心视角）"
