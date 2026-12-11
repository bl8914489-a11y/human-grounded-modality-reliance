#!/bin/bash
# R4 调度：显存只够 2–3 个进程，按依次释放的顺序启动剩余运行（方法与参数同 run_r4.sh，未改变判据）
ROOT=/root/aver; P=/root/prep; cd $ROOT
HC=$ROOT/work/human_reliance_cremad.csv
M="--methods F1 F3 F4 F5 F6 F7 F8 A2 A3 A4 A5 A6 A7 A8 F9 F4c"
MS="--methods F1 F3 F4 F5 A4 A5 A7 A8 F9 F4c"
VH="--feats-dir $ROOT/feats_v3 --work $ROOT/work --vfeat g8t8 --vviews C,F,R1,R2"
VL="--feats-dir $ROOT/feats_vitl --work $ROOT/work --vfeat g8t8 --vviews C,F,R1,R2"
run(){ n=$1; shift; python3 $P/06_fusion_lab.py "$@" --out $ROOT/results/$n > $ROOT/logs/$n.log 2>&1 && touch $ROOT/logs/$n.done; }
w(){ while kill -0 $1 2>/dev/null; do sleep 20; done; }
echo "sched start $(date)"
w 240; [ -f $ROOT/results/r4_vith/preds.csv ] && touch $ROOT/logs/r4_vith.done
echo "vith finished $(date)"
( run r4_vitl $VL --dataset CREMA-D --human $HC --cross RAVDESS --seeds 0 1 2 $M; echo "vitl finished $(date)" ) & PL=$!
w 565; echo "vitl_s finished $(date)"
( run r4_vith_s $VH --dataset CREMA-D --human $HC --cross RAVDESS --seeds 3 4 5 $MS; echo "vith_s finished $(date)" ) & P1=$!
wait $PL
run r4_vith_s2 $VH --dataset CREMA-D --human $HC --cross RAVDESS --seeds 6 7 8 9 $MS; echo "vith_s2 finished $(date)"
wait $P1; echo "ALL DONE $(date)"; touch $ROOT/logs/r4_all.done
