#!/usr/bin/env python3
"""10_robustness.py —— 补充分析（探索性，未事先设定；只用已有 preds.csv，不需 GPU）

(1) 依赖差距分解：ρᵐ − ρʰ = (ρᵐ − ρⁱⁿᶠᵒ) + (ρⁱⁿᶠᵒ − ρʰ)
    ρⁱⁿᶠᵒ = r_A /(r_A + r_V)，r_m = 独立单模态头（UA / UV）对真类的概率（种子平均），
    与人类 ρʰ 的公式同构（人类用单模态识别率）。
    第一项 = 融合本身造成的音频偏移（相对模型自己的单模态证据）；
    第二项 = 编码器"听/看"能力与人类的差别。
(2) F5 与 A4 的等效性检验（TOST）：逐演员准确率差（种子平均），等效界 ±1 个百分点，
    90% CI 完全落在界内 ⇒ 等效。
用法：python3 10_robustness.py --preds P --dataset D [--human H.csv] --tag T --out DIR
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_stats as L

FUSION = ["F1", "F2", "F3", "F4", "F5", "F6", "A2", "A3", "A4", "A5"]


def tost(d, margin):
    """d: 逐演员差值。返回 mean, 90%CI, p_TOST（两个单侧 t 检验的较大 p）。"""
    n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.95, n - 1)
    lo, hi = m - t_crit * se, m + t_crit * se
    p_low = 1 - stats.t.cdf((m + margin) / se, n - 1)   # H0: m <= -margin
    p_high = stats.t.cdf((m - margin) / se, n - 1)      # H0: m >= +margin
    return m, lo, hi, max(p_low, p_high)


def main(a):
    p = pd.read_csv(a.preds, dtype={"actor": str, "clip": str})
    p = p[p.dataset == a.dataset].copy()
    rep = [f"# 10 稳健性分析 [{a.tag}]  dataset={a.dataset}  （探索性，未预注册）"]

    # ---------- (1) 依赖差距分解 ----------
    pa, pv = L.shapley_2(p.p_av.to_numpy(), p.p_a.to_numpy(), p.p_v.to_numpy(), p.p_0.to_numpy())
    p["rho_m"] = L.rho_model(pa, pv)
    uni = p[p.method.isin(["UA", "UV"])].groupby(["method", "clip"]).p_av.mean().unstack(0)
    uni["rho_info"] = uni["UA"] / (uni["UA"] + uni["UV"])
    per = p[p.method.isin(FUSION)].groupby(["method", "clip", "actor"], as_index=False).rho_m.mean()
    per = per.merge(uni[["rho_info"]].reset_index(), on="clip", how="left")
    has_h = a.human is not None
    if has_h:
        h = pd.read_csv(a.human, dtype={"clip": str})[["clip", "rho_h"]]
        per = per.merge(h, on="clip", how="inner")
    rep.append(f"片段数 {per["clip"].nunique()}，演员数 {per.actor.nunique()}")
    r_info = uni.rho_info
    rep.append(f"模型单模态证据 ρⁱⁿᶠᵒ 均值 = {r_info.mean():.3f}（UA 真类概率均值 {uni.UA.mean():.3f}，UV {uni.UV.mean():.3f}）")
    if has_h:
        hh = per.drop_duplicates(subset=["clip"])
        b = L.cluster_bootstrap(lambda z: float(np.nanmean(z)), hh.actor.to_numpy(), a.n_boot, 0,
                                z=(hh.rho_info - hh.rho_h).to_numpy())
        rep.append(f"ρʰ 均值 = {hh.rho_h.mean():.3f}；编码器项 mean(ρⁱⁿᶠᵒ−ρʰ) = {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]")
    rows = []
    rep.append("方法  ρᵐ均值  融合项 mean(ρᵐ−ρⁱⁿᶠᵒ) [95% CI]" + ("   总差距 mean(ρᵐ−ρʰ)" if has_h else ""))
    for m in FUSION:
        d = per[per.method == m]
        if d.empty:
            continue
        g = d.actor.to_numpy()
        f = L.cluster_bootstrap(lambda z: float(np.nanmean(z)), g, a.n_boot, 0, z=(d.rho_m - d.rho_info).to_numpy())
        row = dict(method=m, rho_m=float(np.nanmean(d.rho_m)), fusion_shift=f[0], fs_lo=f[1], fs_hi=f[2])
        line = f"{m:3s}  {row['rho_m']:.3f}  {f[0]:+.3f} [{f[1]:+.3f}, {f[2]:+.3f}]"
        if has_h:
            row["total_gap"] = float(np.nanmean(d.rho_m - d.rho_h))
            line += f"   {row['total_gap']:+.3f}"
        rows.append(row); rep.append(line)
    T = pd.DataFrame(rows)
    base = T[T.method.isin(["F1", "F2", "F3", "F4"])]
    rep.append(f">>> F1–F4 中融合项 CI 下限 >0 的个数：{int((base.fs_lo > 0).sum())}/4")

    # ---------- (2) TOST：F5 vs A4（并附 F5 vs F4、A5 vs F4 作参照） ----------
    p["ok"] = (p.pred == p.label).astype(float)
    acc = p.groupby(["method", "actor", "seed"]).ok.mean().groupby(["method", "actor"]).mean().unstack(0)
    rep.append(f"## TOST 等效性（逐演员准确率差，种子平均；等效界 ±{a.margin*100:.1f} 个百分点；n_actor={len(acc)}）")
    for x, y in (("F5", "A4"), ("F5", "F4"), ("F5", "F1"), ("A5", "F4")):
        if x not in acc or y not in acc:
            continue
        d = (acc[x] - acc[y]).dropna().to_numpy()
        m, lo, hi, pt = tost(d, a.margin)
        verdict = "等效" if (lo > -a.margin and hi < a.margin) else ("差异" if (lo > 0 or hi < 0) else "不确定")
        rep.append(f"{x}−{y}: Δ={m*100:+.2f}pp  90%CI [{lo*100:+.2f}, {hi*100:+.2f}]  p_TOST={pt:.4f}  → {verdict}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / f"table_robust_{a.tag}.csv", index=False)
    (out / f"report_robust_{a.tag}.txt").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True); ap.add_argument("--dataset", required=True)
    ap.add_argument("--human", default=None); ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--n-boot", type=int, default=10000)
    main(ap.parse_args())
