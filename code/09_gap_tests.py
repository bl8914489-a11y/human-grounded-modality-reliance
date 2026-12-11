#!/usr/bin/env python3
"""09_gap_tests.py —— 通用版 R2/R3/R4 检验（补充实验 E2/E3、V1/V2 用）：任意 preds.csv + 任意人类 ρʰ 表
用法：python3 09_gap_tests.py --preds P --dataset CREMA-D --human H.csv --out DIR [--tag 名称]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_stats as L


def main(a):
    p = pd.read_csv(a.preds, dtype={"actor": str})
    p = p[p.dataset == a.dataset].copy()
    pa, pv = L.shapley_2(p.p_av.to_numpy(), p.p_a.to_numpy(), p.p_v.to_numpy(), p.p_0.to_numpy())
    p["rho_m"] = L.rho_model(pa, pv)
    per = p.groupby(["method", "clip", "actor"], as_index=False)["rho_m"].mean()
    h = pd.read_csv(a.human)[["clip", "rho_h"]]
    per = per.merge(h, on="clip", how="inner")
    rep = [f"# 09 偏差检验 [{a.tag}] preds={a.preds} dataset={a.dataset} human={a.human}",
           f"片段数 {per['clip'].nunique()}，演员数 {per['actor'].nunique()}"]
    rows = []
    for m, d in per.groupby("method"):
        if m in ("UA", "UV"):
            continue
        g = d.actor.to_numpy()
        s = L.cluster_bootstrap(lambda x, y: L.spearman(x, y), g, a.n_boot, 0, x=d.rho_m.to_numpy(), y=d.rho_h.to_numpy())
        q = L.cluster_bootstrap(lambda x: float(np.nanmean(x)), g, a.n_boot, 0, x=(d.rho_m - d.rho_h).to_numpy())
        rows.append(dict(method=m, spearman=s[0], s_lo=s[1], s_hi=s[2], gap=q[0], g_lo=q[1], g_hi=q[2]))
        rep.append(f"{m:3s} Spearman={s[0]:+.3f}[{s[1]:+.3f},{s[2]:+.3f}]  偏差={q[0]:+.3f}[{q[1]:+.3f},{q[2]:+.3f}]")
    T = pd.DataFrame(rows).set_index("method"); T.to_csv(Path(a.out, f"table_gap_{a.tag}.csv"))
    base = [m for m in ("F1", "F2", "F3", "F4") if m in T.index]
    n_s = sum(T.loc[m, "spearman"] < 0.5 for m in base); n_pos = sum(T.loc[m, "g_lo"] > 0 for m in base)
    rep.append(f">>> 对齐（≥3 个 Spearman<0.5）：{n_s}/4 → {'满足' if n_s >= 3 else '不满足'}")
    rep.append(f">>> 偏向声音（≥3 个偏差 CI 下限>0）：{n_pos}/4 → {'满足' if n_pos >= 3 else '不满足'}")
    ok = []
    for x, y in (("F5", "F4"), ("A4", "A2")):
        dx = per[per.method == x].set_index("clip"); dy = per[per.method == y].set_index("clip")
        j = dx.index.intersection(dy.index)
        b = L.cluster_bootstrap(lambda z: float(np.nanmean(z)), dx.loc[j, "actor"].to_numpy(), a.n_boot, 0,
                                z=(dx.loc[j, "rho_m"] - dy.loc[j, "rho_m"]).to_numpy())
        ok.append(b[2] < 0)
        rep.append(f"   {x} − {y} 偏差差值 = {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}]")
    rep.append(f">>> 人类监督降低音频偏向（两处 CI 上限<0）：{'满足' if all(ok) else '不满足'}")
    Path(a.out, f"report_gap_{a.tag}.txt").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True); ap.add_argument("--dataset", required=True)
    ap.add_argument("--human", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="x"); ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True); main(a)
