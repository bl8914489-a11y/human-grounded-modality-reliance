#!/usr/bin/env python3
"""07_analyze.py —— 把 06 的逐片段预测变成论文表格 + D1/D2 自动判据（纯 numpy/pandas/scipy）

用法:
  python3 07_analyze.py --preds $ROOT/results/cremad/preds.csv --human $ROOT/work/human_reliance_cremad.csv \
      [--human-cross $ROOT/work/human_reliance_ravdess.csv] [--diag $ROOT/results/cremad/diag_ushuffle.csv] \
      --out $ROOT/results/cremad --n-boot 2000
产出: report.txt, table_main.csv, table_align.csv, table_compl.csv, table_tests.csv
D1/D2 阈值为事先设定值（见 preregistration/ 中的第 1 阶段文件），写在下面的 PREREG 中。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import lab_stats as L

CLASSES = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
PREREG = dict(d0_uv_uar_min=0.76, d1_spearman_max=0.5, d1_min_methods=3, d2_alpha=0.05)  # D0 于 2026-12-01 锁定
FUSION = ["F1", "F2", "F3", "F4", "F5", "F6", "A2", "A3", "A4", "A5"]


def perf_table(p):
    rows = []
    for (m, s), d in p.groupby(["method", "seed"]):
        y, q = d.label.to_numpy(), d.pred.to_numpy()
        rows.append(dict(method=m, seed=s, UAR=L.uar(y, q, 6), WAR=L.war(y, q), F1=L.macro_f1(y, q, 6)))
    t = pd.DataFrame(rows).groupby("method")[["UAR", "WAR", "F1"]].agg(["mean", "std"]).round(4)
    return t


def boot_ci(p, n_boot):
    out = {}
    for m, d in p.groupby("method"):
        ok = (d.label == d.pred).to_numpy().astype(float)
        out[m] = L.cluster_bootstrap(lambda ok: float(ok.mean()), d.actor.to_numpy(), n_boot, ok=ok)
    return out


def main(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(a.preds, dtype={"actor": str})
    hum = {}
    if a.human:
        hum["main"] = pd.read_csv(a.human)
    if a.human_cross:
        hum["cross"] = pd.read_csv(a.human_cross)
    R = [f"# 07 分析报告  preds={a.preds}", f"预注册阈值: {PREREG}"]
    main_ds = P.dataset.iloc[0] if len(P) else ""
    tests_all, align_all, compl_all = [], [], []
    for ds, p in P.groupby("dataset"):
        R.append(f"\n================ 数据集 {ds}（{'主' if ds == main_ds else '跨库'}）  片段×方法×种子 = {len(p)}")
        R.append("## 1. 性能（每种子全部折外片段，跨种子 mean/std）\n" + perf_table(p).to_string())
        ci = boot_ci(p, a.n_boot)
        R.append("WAR 演员 cluster bootstrap 95% CI: " + "; ".join(f"{m} {v[0]:.4f}[{v[1]:.4f},{v[2]:.4f}]" for m, v in ci.items()))
        perf_table(p).to_csv(out / f"table_main_{ds}.csv")
        if ds == "CREMA-D" and "UV" in set(p.method):
            uv = perf_table(p).loc["UV", ("UAR", "mean")]
            R.append(f">>> D0 判据（冻结特征 UV 在 M1 同折 UAR ≥ {PREREG['d0_uv_uar_min']}，M1 原文 0.7939）：UV={uv:.4f} → "
                     f"{'通过' if uv >= PREREG['d0_uv_uar_min'] else '不通过（检查特征抽取/采帧；再不行换 ViT-L）'}")

        # 2. Shapley 模态依赖 + 人机对齐
        p = p.copy()
        pa, pv = L.shapley_2(p.p_av.to_numpy(), p.p_a.to_numpy(), p.p_v.to_numpy(), p.p_0.to_numpy())
        p["phi_a"], p["phi_v"] = pa, pv
        p["rho_m"] = L.rho_model(pa, pv)
        h = hum.get("main" if ds == main_ds else "cross")
        if h is not None:
            per = p.groupby(["method", "clip", "actor", "label"], as_index=False)[["rho_m", "g"]].mean()
            per = per.merge(h[["clip", "rho_h"]], on="clip", how="inner")
            R.append(f"## 2. 人机模态依赖对齐（ρᵐ=Shapley 音频份额；ρʰ=人类；n_clip={per["clip"].nunique()}）")
            d1_hits = []
            for m, d in per.groupby("method"):
                emo = np.array([CLASSES[i] for i in d.label])
                rep = L.alignment_report(d.rho_m.to_numpy(), d.rho_h.to_numpy(), emo, d.actor.to_numpy(), n_boot=a.n_boot)
                s, lo, hi = rep["all"]
                line = (f"{m:3s} Spearman={s:+.3f}[{lo:+.3f},{hi:+.3f}]  mean(ρᵐ−ρʰ)={rep['mean_gap_all']:+.3f}  "
                        f"NaN比例={rep['nan_frac']:.3f}  | 分情绪 ρᵐ/ρʰ: " +
                        " ".join(f"{e}:{rep[f'gap_{e}'][0]:.2f}/{rep[f'gap_{e}'][1]:.2f}" for e in CLASSES if f"gap_{e}" in rep))
                if not d.g.isna().all():
                    line += f"  | 门控 g vs ρʰ Spearman={L.spearman(d.g.to_numpy(), d.rho_h.to_numpy()):+.3f}"
                R.append(line)
                align_all.append(dict(dataset=ds, method=m, spearman=s, lo=lo, hi=hi, gap=rep["mean_gap_all"]))
                if m in ("F1", "F2", "F3", "F4"):
                    d1_hits.append(s < PREREG["d1_spearman_max"])
            if ds == main_ds and d1_hits:
                ok = sum(d1_hits) >= PREREG["d1_min_methods"]
                R.append(f">>> D1 判据②（F1–F4 中 ≥{PREREG['d1_min_methods']} 个 Spearman<{PREREG['d1_spearman_max']}）："
                         f"{sum(d1_hits)}/4 → {'满足' if ok else '不满足（另看分情绪是否有系统性偏离，由人判断）'}")
                R.append("    D1 判据①（ρʰ 分半信度 ≥0.6）见 human_reliance_report.txt")

        # 3. 互补性（arXiv:2609.31764）
        R.append("## 3. 互补性 O/H/Δ/U/ρ（相对较强单模态）")
        key = ["seed", "clip"]
        ua = p[p.method == "UA"].set_index(key); uv = p[p.method == "UV"].set_index(key)
        for m in [x for x in FUSION if x in set(p.method)]:
            f = p[p.method == m].set_index(key)
            j = f.index.intersection(ua.index).intersection(uv.index)
            c = L.complementarity(ua.loc[j, "label"] == ua.loc[j, "pred"], uv.loc[j, "label"] == uv.loc[j, "pred"],
                                  f.loc[j, "label"] == f.loc[j, "pred"])
            R.append(f"{m:3s} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in c.items()))
            compl_all.append(dict(dataset=ds, method=m, **{k: v for k, v in c.items()}))

        # 4. 配对检验（逐演员准确率，种子合并）
        R.append("## 4. 逐演员配对 Wilcoxon（均值差, p, r）")
        def ok_of(m):
            d = p[p.method == m].sort_values(["seed", "clip"])
            return (d.label == d.pred).to_numpy().astype(float), d.actor.to_numpy()
        pairs = [("F5", "F1"), ("F5", "F4"), ("F5", "F6"), ("F5", "A4"), ("F5", "A2"), ("F5", "A3"), ("F5", "A5"), ("F1", "UV"), ("F1", "UA")]
        for x, yv in pairs:
            if {x, yv} <= set(p.method):
                o1, ac = ok_of(x); o2, _ = ok_of(yv)
                dlt, pval, r = L.paired_wilcoxon(o1, o2, ac)
                R.append(f"{x} vs {yv}: Δacc={dlt:+.4f}  p={pval:.4g}  r={r:+.3f}")
                tests_all.append(dict(dataset=ds, a=x, b=yv, delta=dlt, p=pval, r=r))
        if ds == main_ds and {"F5", "A4", "F1"} <= set(p.method):
            t = {(r["a"], r["b"]): r for r in tests_all if r["dataset"] == ds}
            c1 = t[("F5", "A4")]["delta"] > 0 and t[("F5", "A4")]["p"] < PREREG["d2_alpha"]
            c2 = t[("F5", "F1")]["delta"] >= 0 or t[("F5", "F1")]["p"] >= PREREG["d2_alpha"]
            R.append(f">>> D2 判据：A1(F5) 显著优于 A4 → {'满足' if c1 else '不满足'}；F5 不劣于 F1 拼接 → {'满足' if c2 else '不满足'}"
                     f" ⇒ {'方法成立' if c1 and c2 else '按预案退回“测量+分析”型论文'}")

    if a.diag and Path(a.diag).exists():
        dg = pd.read_csv(a.diag)
        R.append("\n## 5. 测试时打乱 u（arXiv:2606.26473 Clean/Broken）\n" +
                 dg.groupby("method")[["clean_uar", "broken_uar_mean", "p_perm"]].mean().round(4).to_string())
    if a.corrupt and Path(a.corrupt).exists():
        from scipy.stats import wilcoxon
        cd = pd.read_csv(a.corrupt)
        R.append("\n## 6. 【探索性，未预注册】测试时单模态加噪（σ=训练集标准差倍数）后的 UAR（种子×折 均值）")
        R.append(cd.pivot_table(index="method", columns=["mod", "sigma"], values="uar").round(4).to_string())
        R.append("F5 与对照的差（种子×折配对，n=折数×种子数；Wilcoxon 双侧）：")
        for ref in ("A4", "A2", "F1", "F4"):
            for (mod, sig), g in cd.groupby(["mod", "sigma"]):
                w = g.pivot_table(index=["seed", "fold"], columns="method", values="uar")
                if {"F5", ref} <= set(w.columns):
                    dlt = w["F5"] - w[ref]
                    pv = wilcoxon(dlt).pvalue if (dlt != 0).any() else 1.0
                    R.append(f"  F5−{ref}  {mod} σ={sig}: Δ={dlt.mean():+.4f}  胜/负={int((dlt > 0).sum())}/{int((dlt < 0).sum())}  p={pv:.3g}")
        if "g_mean" in cd:
            R.append("门控平均 g（音频权重）随退化的变化：\n" +
                     cd[cd.method.isin(["F4", "F5", "A2", "A4"])].pivot_table(index="method", columns=["mod", "sigma"], values="g_mean").round(3).to_string())
    pd.DataFrame(align_all).to_csv(out / "table_align.csv", index=False)
    pd.DataFrame(compl_all).to_csv(out / "table_compl.csv", index=False)
    pd.DataFrame(tests_all).to_csv(out / "table_tests.csv", index=False)
    (out / "report.txt").write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True); ap.add_argument("--human"); ap.add_argument("--human-cross")
    ap.add_argument("--diag"); ap.add_argument("--corrupt"); ap.add_argument("--out", default="."); ap.add_argument("--n-boot", type=int, default=2000)
    main(ap.parse_args())
