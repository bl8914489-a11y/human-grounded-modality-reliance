#!/usr/bin/env bash
# 第三轮 · 探针容量对照（与 M 阶段的增强抽取并行）：中心视角 g8t8，只训单模态头，seed 0，按验证集 UAR 选配置
set -u
ROOT=/root/aver; P=/root/prep; cd $ROOT
run(){ tag=$1; shift
  [ -f $ROOT/results/v3_probe_$tag/preds.csv ] || python3 $P/06_fusion_lab.py --feats-dir $ROOT/feats_v3 --work $ROOT/work \
     --dataset CREMA-D --vfeat g8t8 --vviews C --methods none --seeds 0 --out $ROOT/results/v3_probe_$tag "$@" > $ROOT/logs/v3_probe_$tag.log 2>&1; }
run d256h4p01  --uv-d 256  --uv-heads 4  --uv-drop 0.1
run d512h8p01  --uv-d 512  --uv-heads 8  --uv-drop 0.1
run d1024h16p01 --uv-d 1024 --uv-heads 16 --uv-drop 0.1
run d1024h16p03 --uv-d 1024 --uv-heads 16 --uv-drop 0.3
python3 - <<'EOF' | tee $ROOT/results/v3_probe_summary.txt
import re, glob, pandas as pd, numpy as np
print("探针容量对照：g8t8 中心视角，seed 0，M1 五折（基准 d256h4p03 = 先导 g8t8 行）")
for d in ["v3_pilot_g8t8"] + sorted(x.split("/")[-1] for x in glob.glob("/root/aver/results/v3_probe_*") if not x.endswith(".txt")):
    f = f"/root/aver/results/{d}"
    try:
        val = [float(x) for x in re.findall(r"  UV: best val UAR ([0-9.]+)", open(f + "/run_log.txt", encoding="utf-8").read())]
        p = pd.read_csv(f + "/preds.csv"); u = p[p.method == "UV"]
        uar = np.mean([np.mean(u.pred[u.label == c] == c) for c in sorted(u.label.unique())])
        print(f"{d:28s} UV 验证UAR={np.mean(val):.4f}  测试UAR={uar:.4f}  折数={len(val)}")
    except Exception as e:
        print(d, "未完成", e)
EOF
