#!/usr/bin/env python3
"""add_ravdess_cv.py —— 给 splits.json 加 RAVDESS 6 折演员互斥交叉验证（每折测试 2 男 2 女、验证 2 男 2 女、训练 16 人）
奇数演员 = 男，偶数 = 女（RAVDESS 约定）。确定性划分，不依赖随机数。"""
import json, sys
from pathlib import Path
f = Path(sys.argv[1]); s = json.loads(f.read_text(encoding="utf-8"))
M = [f"{i:02d}" for i in range(1, 25, 2)]; F = [f"{i:02d}" for i in range(2, 25, 2)]
grp = [M[2 * k:2 * k + 2] + F[2 * k:2 * k + 2] for k in range(6)]
cv = []
for k in range(6):
    te, va = grp[k], grp[(k + 1) % 6]
    tr = [a for a in M + F if a not in te + va]
    cv.append(dict(fold=k, test=te, val=va, train=sorted(tr)))
s["RAVDESS_CV"] = cv
f.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
for c in cv:
    print(c["fold"], "test", c["test"], "val", c["val"], "train", len(c["train"]))
