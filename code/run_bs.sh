#!/bin/bash
# 补充实验 B/S（预注册 2026-12-01 22:25 KST）
ROOT=/root/aver; P=/root/prep; cd $ROOT
HC=$ROOT/work/human_reliance_cremad.csv; HR=$ROOT/results/ravdess_align/human_reliance_ravdess.csv
M="--methods F1 F3 F4 F5 F6 F7 F8 A2 A3 A4 A5 --impute shuffle noise"
UV=$(cat $ROOT/uv_args.txt 2>/dev/null)
echo "UV_ARGS=[$UV]  开始 $(date '+%F %T')"
( python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_v3 --work $ROOT/work --dataset CREMA-D --vfeat g8t8 --vviews C,F,R1,R2 \
    --human $HC --cross RAVDESS --seeds 0 1 2 --out $ROOT/results/bs_vith $UV $M > $ROOT/logs/bs_vith.log 2>&1 && touch $ROOT/logs/bs_vith.done ) &
( python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_v3 --work $ROOT/work --dataset RAVDESS --vfeat g8t8 --vviews C,F,R1,R2 \
    --human $HR --seeds 0 1 2 --max-folds 6 --out $ROOT/results/bs_ravin $M > $ROOT/logs/bs_ravin.log 2>&1 && touch $ROOT/logs/bs_ravin.done
  python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_vitl --work $ROOT/work --dataset CREMA-D --vfeat g8t8 --vviews C,F,R1,R2 \
    --human $HC --cross RAVDESS --seeds 0 1 2 --out $ROOT/results/bs_vitl $M > $ROOT/logs/bs_vitl.log 2>&1 && touch $ROOT/logs/bs_vitl.done ) &
wait
echo "训练结束 $(date '+%F %T')"
O=$ROOT/results/bs_report; mkdir -p $O
python3 $P/11_supp_BS.py --preds $ROOT/results/bs_vith/preds.csv --dataset CREMA-D --human $HC --orig $ROOT/results/cremad_v3/preds.csv --tag vith_cremad --out $O
python3 $P/11_supp_BS.py --preds $ROOT/results/bs_vith/preds.csv --dataset RAVDESS --human $HR --orig $ROOT/results/cremad_v3/preds.csv --tag vith_ravcross --out $O
python3 $P/11_supp_BS.py --preds $ROOT/results/bs_ravin/preds.csv --dataset RAVDESS --human $HR --orig $ROOT/results/ravdess_in/preds.csv --tag ravin --out $O
python3 $P/11_supp_BS.py --preds $ROOT/results/bs_vitl/preds.csv --dataset CREMA-D --human $HC --orig $ROOT/results/cremad_vitl/preds.csv --tag vitl_cremad --out $O
python3 $P/11_supp_BS.py --preds $ROOT/results/bs_vitl/preds.csv --dataset RAVDESS --human $HR --orig $ROOT/results/cremad_vitl/preds.csv --tag vitl_ravcross --out $O
python3 $P/10_robustness.py --preds $ROOT/results/cremad_v3/preds.csv --dataset CREMA-D --human $HC --tag vith_cremad_withhuman --out $O
python3 $P/10_robustness.py --preds $ROOT/results/cremad_vitl/preds.csv --dataset CREMA-D --human $HC --tag vitl_cremad_withhuman --out $O
echo "全部完成 $(date '+%F %T')"; touch $ROOT/logs/bs_all.done
