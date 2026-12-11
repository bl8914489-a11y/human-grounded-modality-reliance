#!/usr/bin/env bash
# 补充实验 V：视频编码器换成 V-JEPA ViT-L/16（224 px），其余协议与第三轮完全相同；预注册见 预注册_补充实验_RAVDESS同库与ViT-L_20261201.md
set -u
ROOT=/root/aver; P=/root/prep; F=$ROOT/feats_vitl; OUT=$ROOT/results/cremad_vitl; cd $ROOT
A="--work $ROOT/work --repo $ROOT/code/vjepa-for-fer --ckpt $ROOT/weights/vitl16.pth.tar --arch vit_large --res 224"
step(){ n=$1; shift; [ -f $ROOT/logs/$n.done ] && { echo "== [$n] 已完成，跳过"; return 0; }
  echo "===== [$n] 开始 $(date '+%F %T')"; "$@" 2>&1 | tee $ROOT/logs/$n.log
  [ ${PIPESTATUS[0]} -eq 0 ] && { touch $ROOT/logs/$n.done; echo "===== [$n] 完成 $(date '+%F %T')"; } || { echo "!!!!! [$n] 失败"; exit 1; }; }
while [ -f $ROOT/weights/vitl16.pth.tar.aria2 ] || [ ! -f $ROOT/weights/vitl16.pth.tar ]; do sleep 20; done
echo "ViT-L 权重就绪 $(ls -la $ROOT/weights/vitl16.pth.tar)"
mkdir -p $F; ln -sf $ROOT/feats/CREMA-D_audio.npz $F/CREMA-D_audio.npz; ln -sf $ROOT/feats/RAVDESS_audio.npz $F/RAVDESS_audio.npz
step vl_smoke python3 $P/05b_extract_views.py --dataset CREMA-D $A --out $F --views C --pools 8x8 --limit 4
step vl_CREMA python3 $P/05b_extract_views.py --dataset CREMA-D $A --out $F --views C,F,R1,R2 --pools 8x8
step vl_RAV   python3 $P/05b_extract_views.py --dataset RAVDESS $A --out $F --views C --pools 8x8
step vl_06 python3 $P/06_fusion_lab.py --feats-dir $F --work $ROOT/work --dataset CREMA-D --vfeat g8t8 --vviews C,F,R1,R2 \
      --human $ROOT/work/human_reliance_cremad.csv --cross RAVDESS --seeds 0 1 2 --out $OUT
step vl_07 python3 $P/07_analyze.py --preds $OUT/preds.csv --human $ROOT/work/human_reliance_cremad.csv --diag $OUT/diag_ushuffle.csv --out $OUT
step vl_09c python3 $P/09_gap_tests.py --preds $OUT/preds.csv --dataset CREMA-D --human $ROOT/work/human_reliance_cremad.csv --out $OUT --tag vitl_cremad
step vl_09r python3 $P/09_gap_tests.py --preds $OUT/preds.csv --dataset RAVDESS --human $ROOT/results/ravdess_align/human_reliance_ravdess.csv --out $OUT --tag vitl_ravdess_cross
echo "V 全部完成：$OUT/report.txt 与 report_gap_vitl_*.txt"
