#!/usr/bin/env python3
"""11_supp_BS.py —— 补充实验 B（新基线 F7 QMF / F8 MMPareto）与 S（Shapley 填补敏感性）的预注册检验
预注册：results/预注册_补充实验_新基线与填补敏感性_20261201.md（2026-12-01 22:25 KST）
用法：python3 11_supp_BS.py --preds NEW.csv --dataset CREMA-D --human H.csv --orig OLD.csv --tag T --out DIR
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_stats as L

ORIG = ["UA", "UV", "F1", "F2", "F3", "F4", "F5", "F6", "A2", "A3", "A4", "A5"]
FUS = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "A2", "A3", "A4", "A5"]


def fast_boot(x, actor, n_boot=10000, seed=0):
    """按演员整簇 bootstrap 的均值（向量化）：返回 (点估计, 2.5%, 97.5%)；忽略 NaN"""
    df = pd.DataFrame(dict(x=x, a=actor)).dropna()
    g = df.groupby("a").x.agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed); k = len(s)
    out = np.empty(n_boot)
    for i in range(0, n_boot, 1000):
        d = rng.integers(0, k, (min(1000, n_boot - i), k))
        out[i:i + len(d)] = s[d].sum(1) / c[d].sum(1)
    return s.sum() / c.sum(), np.percentile(out, 2.5), np.percentile(out, 97.5)


def uar(d):
    return np.mean([np.mean(d.pred[d.label == c] == c) for c in sorted(d.label.unique())])


def main(a):
    p = pd.read_csv(a.preds, dtype={"actor": str, "clip": str}); p = p[p.dataset == a.dataset].copy()
    R = [f"# 11 补充实验 B/S [{a.tag}] dataset={a.dataset} preds={a.preds}"]
    # ---------- B1 + 可复现性 ----------
    U = p.groupby(["method", "seed"]).apply(uar).groupby("method").agg(["mean", "std"])
    R.append("## B1 UAR（mean ± std，3 种子）")
    R += [f"{m:3s} {U.loc[m, 'mean']:.4f} ± {U.loc[m, 'std']:.4f}" for m in U.index]
    if a.orig:
        o = pd.read_csv(a.orig, dtype={"actor": str, "clip": str}, usecols=["dataset", "method", "seed", "label", "pred"])
        o = o[o.dataset == a.dataset]
        Uo = o.groupby(["method", "seed"]).apply(uar).groupby("method").mean()
        diff = (U["mean"].reindex(ORIG) - Uo.reindex(ORIG)).dropna()
        R.append(f"## 可复现性：原 12 个方法重跑 UAR − 原运行 UAR，平均绝对差 = {diff.abs().mean()*100:.3f} pp（最大 {diff.abs().max()*100:.3f} pp）")
        R.append("   " + "  ".join(f"{m}:{v*100:+.2f}" for m, v in diff.items()))
    # ---------- 依赖：三种填补 ----------
    h = pd.read_csv(a.human, dtype={"clip": str})[["clip", "rho_h"]] if a.human else None
    uni = p[p.method.isin(["UA", "UV"])].groupby(["method", "clip"]).p_av.mean().unstack(0)
    info = (uni.UA / (uni.UA + uni.UV)).rename("rho_info")
    gaps = {}
    for md in ["zero"] + [m for m in ("shuffle", "noise") if f"p_a_{m}" in p.columns]:
        suf = "" if md == "zero" else f"_{md}"
        pa, pv = L.shapley_2(p.p_av.to_numpy(), p[f"p_a{suf}"].to_numpy(), p[f"p_v{suf}"].to_numpy(), p[f"p_0{suf}"].to_numpy())
        q = p.assign(rho_m=L.rho_model(pa, pv))
        per = q[q.method.isin(FUS)].groupby(["method", "clip", "actor"], as_index=False).rho_m.mean()
        per = per.merge(info.reset_index(), on="clip", how="left")
        if h is not None:
            per = per.merge(h, on="clip", how="inner")
        R.append(f"## 填补 = {md}：mean(ρᵐ−ρʰ) [95% CI]   融合项 mean(ρᵐ−ρⁱⁿᶠᵒ) [95% CI]   Spearman(ρᵐ,ρʰ)")
        gaps[md] = {}
        for m in FUS:
            d = per[per.method == m]
            if d.empty:
                continue
            fs = fast_boot((d.rho_m - d.rho_info).to_numpy(), d.actor.to_numpy(), a.n_boot)
            line = f"{m:3s} "
            if h is not None:
                gp = fast_boot((d.rho_m - d.rho_h).to_numpy(), d.actor.to_numpy(), a.n_boot); gaps[md][m] = gp
                line += f"{gp[0]:+.3f} [{gp[1]:+.3f},{gp[2]:+.3f}]   "
            line += f"{fs[0]:+.3f} [{fs[1]:+.3f},{fs[2]:+.3f}]"
            if h is not None:
                line += f"   {L.spearman(d.rho_m.to_numpy(), d.rho_h.to_numpy()):+.3f}"
            R.append(line)
            if md == "zero" and m in ("F7", "F8"):
                gaps.setdefault("fusion_zero", {})[m] = fs
        if h is not None and md != "zero":
            n_pos = sum(gaps[md][m][1] > 0 for m in ("F1", "F2", "F3", "F4") if m in gaps[md])
            R.append(f">>> S1[{md}]：F1–F4 中偏差 CI 下限 >0 的个数 {n_pos}/4 → {'满足' if n_pos >= 3 else '不满足'}")
        if h is not None:
            for x, y in (("F5", "F4"), ("A4", "A2")):
                dx = per[per.method == x].set_index("clip"); dy = per[per.method == y].set_index("clip")
                j = dx.index.intersection(dy.index)
                b = fast_boot((dx.loc[j, "rho_m"] - dy.loc[j, "rho_m"]).to_numpy(), dx.loc[j, "actor"].to_numpy(), a.n_boot)
                gaps[md][f"{x}-{y}"] = b
                R.append(f"   {x} − {y} 偏差差值 = {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}]")
            if md == "shuffle":
                ok = all(gaps[md][k][2] < 0 for k in ("F5-F4", "A4-A2"))
                R.append(f">>> S3（shuffle 下两处 CI 上限 <0）：{'满足' if ok else '不满足'}")
    if h is not None and "shuffle" in gaps:
        ms = [m for m in ["F1", "F2", "F3", "F4", "F5", "F6", "A2", "A3", "A4", "A5"] if m in gaps["shuffle"]]
        rs = stats.spearmanr([gaps["zero"][m][0] for m in ms], [gaps["shuffle"][m][0] for m in ms]).statistic
        R.append(f">>> S2：10 个方法平均偏差在 0 填补与 shuffle 填补间的 Spearman = {rs:.3f} → {'满足' if rs >= 0.7 else '不满足'}（阈值 0.7）")
    if h is not None:
        ok2 = all(m in gaps["zero"] and gaps["zero"][m][1] > 0 for m in ("F7", "F8"))
        R.append(f">>> B2（F7、F8 偏差 CI 下限都 >0，0 填补）：{'满足' if ok2 else '不满足'}")
    fz = gaps.get("fusion_zero", {})
    ok3 = all(m in fz and fz[m][1] > 0 for m in ("F7", "F8"))
    R.append(f">>> B3（F7、F8 融合项 CI 下限都 >0）：{'满足' if ok3 else '不满足'}  " +
             "  ".join(f"{m}={v[0]:+.3f}[{v[1]:+.3f},{v[2]:+.3f}]" for m, v in fz.items()))
    # ---------- B4 ----------
    p["ok"] = (p.pred == p.label).astype(float)
    acc = p.groupby(["method", "actor", "seed"]).ok.mean().groupby(["method", "actor"]).mean().unstack(0)
    R.append("## B4 逐演员准确率 Wilcoxon（描述）")
    for x, y in (("A5", "F7"), ("A5", "F8"), ("F5", "F7"), ("F5", "F8"), ("F7", "F1"), ("F8", "F1")):
        if x in acc and y in acc:
            d = (acc[x] - acc[y]).dropna()
            R.append(f"{x}−{y}: {d.mean()*100:+.2f}pp  p={stats.wilcoxon(d).pvalue:.4g}  胜 {int((d > 0).sum())}/{len(d)}")
    g = p[p.method.isin(["F4", "F5", "F7", "A2", "A4"])].groupby("method").g.mean()
    R.append("门控/权重平均 g（音频）：" + "  ".join(f"{m}={v:.3f}" for m, v in g.items()))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"report_BS_{a.tag}.txt").write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True); ap.add_argument("--dataset", required=True)
    ap.add_argument("--human"); ap.add_argument("--orig"); ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n-boot", type=int, default=10000)
    main(ap.parse_args())
