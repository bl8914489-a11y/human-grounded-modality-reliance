#!/usr/bin/env python3
"""08_ravdess_alignment.py —— 预注册 R1–R4（见 预注册_RAVDESS跨库对齐_20261201.md）：RAVDESS 跨库人机依赖对齐
纯 CPU。输入：PLoS ONE 附件 s004.xlsx（逐刺激）与 s008.xlsx（逐评分者原始正确与否）+ 第三轮 preds.csv（中心视角）。
用法：python3 08_ravdess_alignment.py --ratings DIR --preds results/cremad_v3/preds.csv --out results/ravdess_align
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_stats as L

CLASSES = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
EMO = {1: "neutral", 3: "happy", 4: "sad", 5: "anger", 6: "fear", 7: "disgust"}  # RAVDESS 情绪编码（去掉 calm / surprised）
MOD = {1: "AV", 2: "V", 3: "A"}
import os; PRIOR = float(os.environ.get("KAPPA", "4"))


def parse_name(s):
    p = [int(x) for x in str(s).split(".")[0].split("-")]
    return p  # [modality, channel, emotion, intensity, statement, repetition, actor]


def load_raw(f):
    d = pd.read_excel(f, sheet_name="Speech_RawAccuracy", header=2)
    d = d[d.iloc[:, 0].astype(str).str.match(r"^\d\d-\d\d-\d\d-\d\d-\d\d-\d\d-\d\d")].reset_index(drop=True)
    R = d.iloc[:, -10:].apply(pd.to_numeric, errors="coerce").to_numpy(float)  # 10 名评分者，1=认对 0=认错
    P = np.array([parse_name(x) for x in d.iloc[:, 0]])
    return P, R


def smooth(k, n, mu):
    return (k + PRIOR * mu) / (n + PRIOR)


def human_table(P, R, rng, iters=200):
    rep = []
    keep = (P[:, 1] == 1) & np.isin(P[:, 2], list(EMO))
    P, R = P[keep], R[keep]
    df = pd.DataFrame(dict(mod=[MOD[m] for m in P[:, 0]], emotion=[EMO[e] for e in P[:, 2]],
                           key=["-".join(f"{v:02d}" for v in row[2:]) for row in P]))
    df["k"] = np.nansum(R, 1); df["n"] = np.sum(~np.isnan(R), 1)
    acc = df.groupby("mod").apply(lambda g: g.k.sum() / g.n.sum()).mul(100).round(1).to_dict()
    rep.append(f"人类识别率（%，6 类情绪语音）: {acc}；每刺激评分人数中位数 {int(df.n.median())}")
    mu = {(m, e): g.k.sum() / g.n.sum() for (m, e), g in df.groupby(["mod", "emotion"])}
    df["r"] = smooth(df.k, df.n, np.array([mu[(m, e)] for m, e in zip(df["mod"], df.emotion)]))
    w = df.pivot_table(index=["key", "emotion"], columns="mod", values="r").dropna().reset_index()
    w["rho_h"] = w["A"] / (w["A"] + w["V"] + 1e-8)
    w["comp"] = w["AV"] - w[["A", "V"]].max(axis=1)
    w["clip"] = "01-01-" + w["key"]
    w["actor"] = w["key"].str[-2:]
    rep.append(f"刺激数（三版本齐全）: {len(w)}（应为 1056）")
    rep.append("各情绪平均（r_A, r_V, r_AV, rho_h, comp）:\n" + w.groupby("emotion")[["A", "V", "AV", "rho_h", "comp"]].mean().round(3).to_string())
    # R1 分半信度：每个刺激内把评分者随机分两半
    idx = {m: {k: i for i, k in enumerate(df.key[df["mod"] == m])} for m in ("A", "V")}
    RA = R[(df["mod"] == "A").to_numpy()][[idx["A"][k] for k in w.key]]
    RV = R[(df["mod"] == "V").to_numpy()][[idx["V"][k] for k in w.key]]
    muA = np.array([mu[("A", e)] for e in w.emotion]); muV = np.array([mu[("V", e)] for e in w.emotion])
    sb = []
    for _ in range(iters):
        halves = []
        for M, muM in ((RA, muA), (RV, muV)):
            order = np.argsort(rng.random(M.shape), 1)
            h = np.zeros(M.shape, bool); np.put_along_axis(h, order[:, :M.shape[1] // 2], True, 1)
            halves.append([smooth(np.nansum(np.where(h == s, M, np.nan), 1), np.sum(~np.isnan(np.where(h == s, M, np.nan)), 1), muM)
                           for s in (True, False)])
        r1 = halves[0][0] / (halves[0][0] + halves[1][0]); r2 = halves[0][1] / (halves[0][1] + halves[1][1])
        r = L.spearman(r1, r2); sb.append(2 * r / (1 + r))
    sb = np.array(sb)
    rep.append(f">>> R1 ρʰ 分半信度（Spearman-Brown）: {sb.mean():.3f} [{np.percentile(sb, 2.5):.3f}, {np.percentile(sb, 97.5):.3f}] → "
               f"{'满足（≥0.6）' if sb.mean() >= 0.6 else '不满足（R2–R4 仅作描述）'}")
    return w, rep, sb.mean() >= 0.6


def main(a):
    rng = np.random.default_rng(42)
    rep = ["# 08 RAVDESS 跨库人机依赖对齐（预注册 R1–R4，登记于 2026-12-01 16:55 KST）"]
    P, R = load_raw(Path(a.ratings, "s008.xlsx"))
    s4 = pd.read_excel(Path(a.ratings, "s004.xlsx"), sheet_name="Speech", header=1)
    w, hr, r1ok = human_table(P, R, rng)
    rep += hr
    # 核对：原始数据算出的正确率 vs 附件 S1 的 PropCorr
    s4 = s4[s4.Filename.astype(str).str.match(r"^\d\d-")]
    s4["k"] = s4.Filename.map(lambda s: "-".join(str(s).split(".")[0].split("-")[2:]))
    s4["mod"] = s4.Filename.map(lambda s: MOD.get(int(str(s)[:2])))
    chk = s4[s4["mod"] == "A"].set_index("k").PropCorr.astype(float)
    raw = (w.set_index("key")["A"])
    j = raw.index.intersection(chk.index)
    rep.append(f"核对：平滑前后差异之外，原始 A 正确率与 S1 PropCorr 的 Spearman = {L.spearman(raw[j].to_numpy(), chk[j].to_numpy()):.3f}（应接近 1）")
    w.to_csv(Path(a.out, "human_reliance_ravdess.csv"), index=False)

    p = pd.read_csv(a.preds, dtype={"actor": str})
    p = p[p.dataset == "RAVDESS"].copy()
    pa, pv = L.shapley_2(p.p_av.to_numpy(), p.p_a.to_numpy(), p.p_v.to_numpy(), p.p_0.to_numpy())
    p["rho_m"] = L.rho_model(pa, pv)
    per = p.groupby(["method", "clip", "actor", "label"], as_index=False)["rho_m"].mean()
    per = per.merge(w[["clip", "rho_h"]], on="clip", how="inner")
    rep.append(f"\n合并后片段数: {per["clip"].nunique()}；方法: {sorted(per.method.unique())}")
    boot = lambda fn, d, **kw: L.cluster_bootstrap(fn, d.actor.to_numpy(), a.n_boot, 0, **kw)
    rows = []
    rep.append("## 各方法：Spearman(ρᵐ,ρʰ) 与 平均偏差 mean(ρᵐ−ρʰ)（24 名演员整簇 bootstrap 95% CI）")
    for m, d in per.groupby("method"):
        if m in ("UA", "UV"):
            continue
        s = boot(lambda x, y: L.spearman(x, y), d, x=d.rho_m.to_numpy(), y=d.rho_h.to_numpy())
        g = boot(lambda x: float(np.nanmean(x)), d, x=(d.rho_m - d.rho_h).to_numpy())
        emo = d.assign(e=[CLASSES[i] for i in d.label]).groupby("e")[["rho_m", "rho_h"]].mean()
        rep.append(f"{m:3s} Spearman={s[0]:+.3f}[{s[1]:+.3f},{s[2]:+.3f}]  偏差={g[0]:+.3f}[{g[1]:+.3f},{g[2]:+.3f}]  | 分情绪 ρᵐ/ρʰ: " +
                   " ".join(f"{e}:{r.rho_m:.2f}/{r.rho_h:.2f}" for e, r in emo.iterrows()))
        rows.append(dict(method=m, spearman=s[0], s_lo=s[1], s_hi=s[2], gap=g[0], g_lo=g[1], g_hi=g[2]))
    T = pd.DataFrame(rows).set_index("method"); T.to_csv(Path(a.out, "table_ravdess_align.csv"))
    base = [m for m in ("F1", "F2", "F3", "F4") if m in T.index]
    pos = sum(T.loc[m, "g_lo"] > 0 for m in base); neg = sum(T.loc[m, "g_hi"] < 0 for m in base)
    r2 = "成立：视频更强时模型仍比人类更偏向声音" if pos >= 3 else ("反向：偏向随模态强弱而变（支持替代解释）" if neg >= 3 else "不确定")
    rep.append(f">>> R2（F1–F4 中 ≥3 个偏差 CI 下限 >0）：{pos}/4 为正，{neg}/4 为负 → {r2}")
    r3 = sum(T.loc[m, "spearman"] < 0.5 for m in base)
    rep.append(f">>> R3（F1–F4 中 ≥3 个 Spearman<0.5）：{r3}/4 → {'满足' if r3 >= 3 else '不满足'}")
    res4 = []
    for x, y in (("F5", "F4"), ("A4", "A2")):
        dx = per[per.method == x].set_index("clip"); dy = per[per.method == y].set_index("clip")
        j = dx.index.intersection(dy.index)
        diff = (dx.loc[j, "rho_m"] - dy.loc[j, "rho_m"]).to_numpy()
        b = L.cluster_bootstrap(lambda z: float(np.nanmean(z)), dx.loc[j, "actor"].to_numpy(), a.n_boot, 0, z=diff)
        res4.append(b[2] < 0)
        rep.append(f"   {x} − {y} 的偏差差值 = {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}]")
    rep.append(f">>> R4（人类监督降低音频偏向，两处 CI 上限都 <0）：{'满足 → 探索性发现在新数据上得到确认' if all(res4) else '不满足 → 保持探索性'}")
    if not r1ok:
        rep.append("注意：R1 未满足，以上 R2–R4 只作描述。")
    Path(a.out, "report.txt").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", required=True); ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True); main(a)
