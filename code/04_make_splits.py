#!/usr/bin/env python3
"""04_make_splits.py —— 6 类映射 + 按演员划分，seed=42 写死，生成 splits.json 与元数据表

CREMA-D: 91 名演员 → 5 折 leave-subject-out，折划分沿用 M1 论文 Table I（可比性）；每折从训练演员里再留 9 人(seed=42)做验证
RAVDESS: 24 名演员 → 单划分（测试 2男2女 / 验证 2男2女 / 训练 16 人），训练时换 3 个 seed（42/43/44）
6 类: anger / disgust / fear / happy / neutral / sad
  RAVDESS: calm、surprised 默认剔除；--calm-as-neutral 把 calm 并入 neutral（敏感性分析用）

用法:
  python3 04_make_splits.py --cremad $ROOT/data/CREMA-D --ravdess $ROOT/data/RAVDESS/AV --out $ROOT/work
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

SEED = 42
CLASSES = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
CREMA = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
RAV = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "anger", "06": "fear", "07": "disgust", "08": "surprised"}

# M1 论文（arXiv:2601.09524, ACII 2025）Table I 公开的 CREMA-D 5 折演员编号（去掉前导 10 → 1001..1091）
# 用它代替随机分折：D0 复现可直接对标 UAR 79.39 / WAR 78.86，且全文结果与 M1 同折可比
M1_FOLDS = [
    [2, 3, 8, 10, 14, 16, 22, 32, 51, 54, 60, 66, 68, 70, 72, 77, 78, 86, 88],
    [4, 11, 12, 13, 19, 30, 33, 35, 39, 40, 48, 49, 53, 57, 67, 71, 73, 81],
    [5, 6, 17, 26, 28, 34, 42, 44, 50, 59, 64, 69, 82, 83, 84, 87, 90, 91],
    [7, 9, 15, 21, 23, 29, 36, 37, 38, 41, 45, 52, 55, 58, 61, 62, 74, 76],
    [1, 18, 20, 24, 25, 27, 31, 43, 46, 47, 56, 63, 65, 75, 79, 80, 85, 89],
]

def cremad(root):
    rows = []
    for p in sorted(Path(root, "VideoFlash").glob("*.flv")):
        actor, sent, emo, level = p.stem.split("_")
        wav = Path(root, "AudioWAV", p.stem + ".wav")
        rows.append(dict(dataset="CREMA-D", clip=p.stem, video=str(p), audio=str(wav) if wav.exists() else "",
                         actor=actor, sentence=sent, intensity=level, label=CREMA[emo]))
    return pd.DataFrame(rows)

def ravdess(root, calm_as_neutral):
    rows = []
    for p in sorted(Path(root).rglob("01-01-*.mp4")):  # 01=音视频, 01=语音
        mod, ch, emo, inten, stmt, rep, actor = p.stem.split("-")
        lab = RAV[emo]
        if lab == "calm" and calm_as_neutral: lab = "neutral"
        if lab not in CLASSES: continue
        rows.append(dict(dataset="RAVDESS", clip=p.stem, video=str(p), audio=str(p), actor=actor,
                         sentence=stmt, intensity=inten, label=lab, gender="M" if int(actor) % 2 else "F"))
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cremad"); ap.add_argument("--ravdess"); ap.add_argument("--out", default=".")
    ap.add_argument("--calm-as-neutral", action="store_true")
    a = ap.parse_args(); rng = np.random.default_rng(SEED)
    splits, metas, rep = {"seed": SEED, "classes": CLASSES}, [], []

    if a.cremad:
        m = cremad(a.cremad); metas.append(m)
        actors = np.array(sorted(m.actor.unique()))
        folds = [np.array([str(1000 + i) for i in f]) for f in M1_FOLDS]
        assert sorted(np.concatenate(folds)) == sorted(actors), "[1] 的折编号与数据中的演员不一致"
        splits["CREMA-D"] = []
        for k in range(5):
            test = sorted(folds[k]); rest = np.array(sorted(set(actors) - set(test)))
            val = sorted(rng.choice(rest, 9, replace=False)); train = sorted(set(rest) - set(val))
            splits["CREMA-D"].append(dict(fold=k, train=train, val=val, test=test))
            assert not (set(train) & set(test)) and not (set(val) & set(test))
        rep.append(f"CREMA-D: {len(m)} 片段 / {len(actors)} 演员；类别计数 {m.label.value_counts().to_dict()}；"
                   f"缺音频 {int((m.audio == '').sum())}")

    if a.ravdess:
        r = ravdess(a.ravdess, a.calm_as_neutral); metas.append(r)
        males = sorted(r[r.gender == "M"].actor.unique()); females = sorted(r[r.gender == "F"].actor.unique())
        rng.shuffle(males); rng.shuffle(females)
        test = sorted(males[:2] + females[:2]); val = sorted(males[2:4] + females[2:4])
        train = sorted(set(r.actor) - set(test) - set(val))
        splits["RAVDESS"] = dict(train=train, val=val, test=test, train_seeds=[42, 43, 44],
                                 calm_as_neutral=a.calm_as_neutral)
        rep.append(f"RAVDESS: {len(r)} 片段 / {r.actor.nunique()} 演员；类别计数 {r.label.value_counts().to_dict()}；"
                   f"测试演员 {test}；验证演员 {val}")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    suffix = "_calmN" if a.calm_as_neutral else ""
    Path(a.out, f"splits{suffix}.json").write_text(json.dumps(splits, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.concat(metas).to_csv(Path(a.out, f"metadata{suffix}.csv"), index=False)
    print("\n".join(rep))

if __name__ == "__main__":
    main()
