#!/usr/bin/env bash
# 第三轮 D0 修复 · 阶段 P：中心视角 × 3 种池化，只训单模态头，按“验证集”UAR 选池化（不看测试折）
set -u
ROOT=/root/aver; P=/root/prep; cd $ROOT
A="--work $ROOT/work --repo $ROOT/code/vjepa-for-fer --ckpt $ROOT/weights/vith16-384.pth.tar"
mkdir -p $ROOT/logs $ROOT/feats_v3
step(){ n=$1; shift; [ -f $ROOT/logs/$n.done ] && { echo "== [$n] 已完成，跳过"; return 0; }
  echo "===== [$n] 开始 $(date '+%F %T')"; "$@" 2>&1 | tee $ROOT/logs/$n.log
  [ ${PIPESTATUS[0]} -eq 0 ] && { touch $ROOT/logs/$n.done; echo "===== [$n] 完成 $(date '+%F %T')"; } || { echo "!!!!! [$n] 失败"; exit 1; }; }
ln -sf $ROOT/feats/CREMA-D_audio.npz $ROOT/feats_v3/CREMA-D_audio.npz
ln -sf $ROOT/feats/RAVDESS_audio.npz $ROOT/feats_v3/RAVDESS_audio.npz
step v3_C_CREMA python3 $P/05b_extract_views.py --dataset CREMA-D $A --out $ROOT/feats_v3 --views C --pools 4x4,8x8,12x8
for vf in g4t4 g8t8 g12t8; do
  step v3_pilot_$vf python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_v3 --work $ROOT/work --dataset CREMA-D \
      --vfeat $vf --vviews C --methods none --seeds 0 --out $ROOT/results/v3_pilot_$vf
done
python3 - <<'EOF' | tee $ROOT/results/v3_pilot_summary.txt
import re, pandas as pd, numpy as np
print("第三轮 P 阶段：中心视角、3 段、只训单模态头、seed 0、M1 五折")
for vf in ["g4t4", "g8t8", "g12t8"]:
    log = open(f"/root/aver/results/v3_pilot_{vf}/run_log.txt", encoding="utf-8").read()
    val = [float(x) for x in re.findall(r"  UV: best val UAR ([0-9.]+)", log)]
    p = pd.read_csv(f"/root/aver/results/v3_pilot_{vf}/preds.csv")
    u = p[p.method == "UV"]
    uar = np.mean([np.mean(u.pred[u.label == c] == c) for c in sorted(u.label.unique())])
    ua = p[p.method == "UA"]; uaa = np.mean([np.mean(ua.pred[ua.label == c] == c) for c in sorted(ua.label.unique())])
    print(f"{vf:6s}  UV 验证UAR(5折均值)={np.mean(val):.4f}  UV 测试UAR={uar:.4f}  (UA 测试UAR={uaa:.4f})")
EOF
echo "P 阶段全部完成"
