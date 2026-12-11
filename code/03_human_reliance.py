#!/usr/bin/env python3
"""03_human_reliance.py —— 从 CREMA-D 分模态人类评分构建"人类模态可靠度" ρʰ，并检验这把尺子是否可靠
纯 CPU、几分钟跑完；CREMA-D 仓库克隆下来就能跑（不需要视频、不需要 GPU）。
这是整篇论文风险最大的假设，所以最先验证：D1 判据①（分半信度）今晚就能出结果。

用法:
  python3 03_human_reliance.py --cremad $ROOT/data/CREMA-D --out $ROOT/work [--prior 4] [--iters 200]
产出:
  human_reliance_cremad.csv   每个片段: n_A/n_V/n_AV, r_A/r_V/r_AV(平滑后), rho_h, comp
  human_reliance_report.txt   解析核对、各情绪统计、分半信度

定义（论文第 3 节）:
  r_m   = 模态 m 条件下评分者认对目标情绪的比例，经验贝叶斯 Beta 平滑（先验均值=该模态×该情绪的总体正确率，强度=--prior）
  rho_h = r_A / (r_A + r_V)          → 1 表示主要靠声音认，0 表示主要靠画面认
  comp  = r_AV - max(r_A, r_V)       → >0 表示"合起来才认得出"的互补程度
分半信度: 每个片段内把评分者随机分两半，各算一个 rho_h，跨片段 Spearman，再做 Spearman-Brown 校正；重复 --iters 次
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

QT = {1: "A", 2: "V", 3: "AV"}  # README: queryType 1=voice-only, 2=face-only, 3=audio-visual
EMO = {"A": "anger", "D": "disgust", "F": "fear", "H": "happy", "N": "neutral", "S": "sad"}

def norm_emo(x):
    s = str(x).strip().upper()
    return s[:1] if s and s[:1] in EMO else None

def spearman(x, y):
    x, y = pd.Series(x).rank(), pd.Series(y).rank()
    return float(np.corrcoef(x, y)[0, 1])

def smooth(k, n, mu, m):
    return (k + m * mu) / (n + m)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cremad", required=True); ap.add_argument("--out", default=".")
    ap.add_argument("--prior", type=float, default=4.0, help="Beta 先验强度（伪评分人数）")
    ap.add_argument("--iters", type=int, default=200); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed); rep = []

    f = next(Path(a.cremad).rglob("finishedResponses.csv"), None)
    assert f is not None, "找不到 finishedResponses.csv：确认 CREMA-D 已完整克隆（git lfs pull）"
    df = pd.read_csv(f, low_memory=False)
    rep.append(f"文件: {f}\n行数: {len(df)}\n列: {list(df.columns)}")
    for c in ["queryType", "respEmo", "dispEmo"]:
        rep.append(f"{c} 取值样例: {df[c].astype(str).value_counts().head(8).to_dict()}")

    df["mod"] = pd.to_numeric(df["queryType"], errors="coerce").map(QT)
    df["resp"] = df["respEmo"].map(norm_emo)
    # 目标情绪优先取文件名（1001_DFA_ANG_XX），与 dispEmo 交叉核对
    df["clip"] = df["clipName"].astype(str).str.replace(r"\.(flv|wav|mp4|mp3)$", "", regex=True)
    df["target"] = df["clip"].str.split("_").str[2].map(norm_emo)
    mismatch = (df["target"] != df["dispEmo"].map(norm_emo)).mean()
    rep.append(f"文件名情绪 vs dispEmo 不一致比例: {mismatch:.4f}（应接近 0；否则检查解析）")
    df = df.dropna(subset=["mod", "resp", "target"])
    df["correct"] = (df["resp"] == df["target"]).astype(int)

    # 解析核对：与原论文的人类识别率比较（40.9 / 58.2 / 63.6）
    acc = df.groupby("mod")["correct"].mean().mul(100).round(1).to_dict()
    rep.append(f"人类识别率(%) 本脚本: {acc} | 原论文: A=40.9, V=58.2, AV=63.6（相差应在 1–2 点内）")

    g = df.groupby(["clip", "target", "mod"])["correct"].agg(["sum", "count"]).unstack("mod")
    k = g["sum"].fillna(0); n = g["count"].fillna(0)
    clips = g.index.to_frame(index=False)[["clip", "target"]]
    mu = {(m, e): df[(df["mod"] == m) & (df["target"] == e)]["correct"].mean() for m in QT.values() for e in EMO}
    out = clips.copy()
    for m in QT.values():
        out[f"n_{m}"] = n[m].values
        out[f"r_{m}"] = smooth(k[m].values, n[m].values, out["target"].map(lambda e: mu[(m, e)]).values, a.prior)
    out["rho_h"] = out["r_A"] / (out["r_A"] + out["r_V"] + 1e-8)
    out["comp"] = out["r_AV"] - out[["r_A", "r_V"]].max(axis=1)
    out["actor"] = out["clip"].str.split("_").str[0]
    out["emotion"] = out["target"].map(EMO)
    out["level"] = out["clip"].str.split("_").str[3]

    rep.append(f"片段数: {len(out)}（应为 7442）| 每片段评分人数中位数 A/V/AV: "
               f"{out.n_A.median()}/{out.n_V.median()}/{out.n_AV.median()} | n<5 的片段比例 A: {(out.n_A<5).mean():.3f}")
    rep.append("各情绪平均（r_A, r_V, r_AV, rho_h, comp）:\n" +
               out.groupby("emotion")[["r_A", "r_V", "r_AV", "rho_h", "comp"]].mean().round(3).to_string())

    # 分半信度
    sub = df[df["mod"].isin(["A", "V"])][["clip", "target", "mod", "correct"]].reset_index(drop=True)
    half_r = []
    for _ in range(a.iters):
        h = rng.integers(0, 2, len(sub))
        rhos = []
        for half in (0, 1):
            s = sub[h == half].groupby(["clip", "target", "mod"])["correct"].agg(["sum", "count"]).unstack("mod")
            s = s.reindex(pd.MultiIndex.from_frame(clips))
            kk, nn = s["sum"].fillna(0), s["count"].fillna(0)
            tg = clips["target"].values
            rA = smooth(kk["A"].values, nn["A"].values, np.array([mu[("A", e)] for e in tg]), a.prior)
            rV = smooth(kk["V"].values, nn["V"].values, np.array([mu[("V", e)] for e in tg]), a.prior)
            rhos.append(rA / (rA + rV + 1e-8))
        r = spearman(rhos[0], rhos[1]); half_r.append(2 * r / (1 + r))
    half_r = np.array(half_r)
    rep.append(f"rho_h 分半信度（Spearman-Brown 校正后）: 均值 {half_r.mean():.3f}, "
               f"95% 区间 [{np.percentile(half_r, 2.5):.3f}, {np.percentile(half_r, 97.5):.3f}]  ← D1 判据①（建议阈值 ≥ 0.6，以预注册为准）")
    # 汇总到"演员×情绪×强度"单元，再看一次（片段级噪声大时的退路）
    cell = out.groupby(["actor", "emotion", "level"])["rho_h"].mean()
    rep.append(f"单元级(演员×情绪×强度) 数量: {len(cell)}；单元级 rho_h 标准差: {cell.std():.3f}")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(a.out, "human_reliance_cremad.csv"), index=False)
    Path(a.out, "human_reliance_report.txt").write_text("\n\n".join(rep), encoding="utf-8")
    print("\n\n".join(rep))

if __name__ == "__main__":
    main()
