#!/usr/bin/env bash
# 第三轮 · 阶段 M：用 P 阶段按验证集选出的池化 VF，补抽增强视角 → 全部方法 3 种子重跑 → 预注册判定 + 探索性加噪
# 用法：bash run_v3_main.sh g8t8      （VF 必须是 P 阶段比较过的 g4t4 / g8t8 / g12t8 之一）
set -u
VF=$1; ROOT=/root/aver; P=/root/prep; F=$ROOT/feats_v3; OUT=$ROOT/results/cremad_v3; cd $ROOT
K=${VF#g}; POOL="${K%t*}x${K#*t}"   # g8t8 → 8x8
A="--work $ROOT/work --repo $ROOT/code/vjepa-for-fer --ckpt $ROOT/weights/vith16-384.pth.tar"
step(){ n=$1; shift; [ -f $ROOT/logs/$n.done ] && { echo "== [$n] 已完成，跳过"; return 0; }
  echo "===== [$n] 开始 $(date '+%F %T')"; "$@" 2>&1 | tee $ROOT/logs/$n.log
  [ ${PIPESTATUS[0]} -eq 0 ] && { touch $ROOT/logs/$n.done; echo "===== [$n] 完成 $(date '+%F %T')"; } || { echo "!!!!! [$n] 失败"; exit 1; }; }
step v3_aug_CREMA_$VF python3 $P/05b_extract_views.py --dataset CREMA-D $A --out $F --views F,R1,R2 --pools $POOL
step v3_C_RAV_$VF     python3 $P/05b_extract_views.py --dataset RAVDESS $A --out $F --views C --pools $POOL
step v3_06_$VF python3 $P/06_fusion_lab.py --feats-dir $F --work $ROOT/work --dataset CREMA-D --vfeat $VF --vviews C,F,R1,R2 \
      --human $ROOT/work/human_reliance_cremad.csv --cross RAVDESS --seeds 0 1 2 --corrupt 0.5 1 2 --out $OUT $(cat $ROOT/uv_args.txt 2>/dev/null)
step v3_07_$VF python3 $P/07_analyze.py --preds $OUT/preds.csv --human $ROOT/work/human_reliance_cremad.csv \
      --diag $OUT/diag_ushuffle.csv --corrupt $OUT/diag_corrupt.csv --out $OUT
echo "V3 全部完成：$OUT/report.txt"
