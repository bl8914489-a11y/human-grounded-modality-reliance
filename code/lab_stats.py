"""lab_stats.py —— 指标、Shapley 模态依赖、人机对齐、互补性与统计检验（纯 numpy/scipy，可单独测试）

借鉴并标注来源（写进论文 Method/Protocol）:
  - 2 模态精确 Shapley 量化模态贡献：Dr. SHAP-AV (arXiv:2603.12046) 的思路，本文用于情感识别并与人类参照对齐（本文新增）
  - O/H/Δ/U/ρ 互补性指标、逐演员 cluster bootstrap、逐演员配对 Wilcoxon：arXiv:2609.31764
  - 测试时打乱可靠度信号的 Clean/Broken 诊断：arXiv:2606.26473
本文独有：ρʰ（人类分模态可靠度）作为尺子，度量 ρᵐ 与 ρʰ 的一致性，并用其约束门控。
"""
import numpy as np
from scipy import stats

EPS = 1e-8


# ---------- 基础指标 ----------
def uar(y, p, n_cls):
    rec = [np.mean(p[y == c] == c) for c in range(n_cls) if np.any(y == c)]
    return float(np.mean(rec))

def war(y, p):
    return float(np.mean(y == p))

def macro_f1(y, p, n_cls):
    f = []
    for c in range(n_cls):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        if tp + fp + fn == 0:
            continue
        f.append(2 * tp / (2 * tp + fp + fn + EPS))
    return float(np.mean(f))


# ---------- 模型模态依赖（2 人博弈精确 Shapley）----------
def shapley_2(v_av, v_a, v_v, v_0):
    """v_*: 各输入子集下目标类概率。缺失模态用训练集均值特征（标准化后为 0）替代。
    返回 φ_A, φ_V（满足 φ_A + φ_V = v_av − v_0）。"""
    phi_a = 0.5 * ((v_av - v_v) + (v_a - v_0))
    phi_v = 0.5 * ((v_av - v_a) + (v_v - v_0))
    return phi_a, phi_v

def rho_model(phi_a, phi_v):
    """ρᵐ = 音频正贡献 /(音频正贡献 + 视觉正贡献)；两者都 ≤0 时记 NaN（报告其比例）。"""
    pa, pv = np.clip(phi_a, 0, None), np.clip(phi_v, 0, None)
    den = pa + pv
    out = np.full_like(den, np.nan, dtype=float)
    ok = den > 1e-6
    out[ok] = pa[ok] / den[ok]
    return out


# ---------- 人机对齐 ----------
def spearman(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 3:
        return np.nan
    return float(stats.spearmanr(x[m], y[m]).statistic)

def cluster_bootstrap(fn, groups, n_boot=10000, seed=0, **arrays):
    """按演员整簇重采样。fn(**sub_arrays)->float。返回 (点估计, 2.5%, 97.5%)。"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    point = fn(**arrays)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx_by[g] for g in pick])
        v = fn(**{k: a[ii] for k, a in arrays.items()})
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return point, np.nan, np.nan
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def alignment_report(rho_m, rho_h, emotion, actor, n_boot=10000):
    """总体与分情绪的 Spearman(ρᵐ, ρʰ)，附演员 cluster bootstrap 95% CI，以及平均依赖差。"""
    out = {}
    f = lambda a, b: spearman(a, b)
    out["all"] = cluster_bootstrap(f, actor, n_boot, a=rho_m, b=rho_h)
    out["mean_gap_all"] = float(np.nanmean(rho_m - rho_h))
    for e in np.unique(emotion):
        m = emotion == e
        out[f"emo_{e}"] = cluster_bootstrap(f, actor[m], n_boot // 5, a=rho_m[m], b=rho_h[m])
        out[f"gap_{e}"] = (float(np.nanmean(rho_m[m])), float(np.nanmean(rho_h[m])))
    out["nan_frac"] = float(np.mean(np.isnan(rho_m)))
    return out


# ---------- 互补性（arXiv:2609.31764 定义）----------
def complementarity(a_ok, v_ok, f_ok):
    """a_ok/v_ok/f_ok: 0/1 正确性。返回 O, D, H, Δ, U, ρ 与独立性预测 H_ind。以较强单模态为基准。"""
    a, v, f = map(lambda z: np.asarray(z, float), (a_ok, v_ok, f_ok))
    strong = a if a.mean() >= v.mean() else v
    weak = v if a.mean() >= v.mean() else a
    O = np.mean(np.maximum(a, v)); D = np.mean((1 - a) * (1 - v))
    H = O - strong.mean(); Delta = f.mean() - strong.mean(); U = O - f.mean()
    return dict(O=O, D=D, H=H, Delta=Delta, U=U, rho=Delta / H if H > 1e-9 else np.nan,
                H_ind=(1 - strong.mean()) * weak.mean(), stronger="audio" if strong is a else "video")


# ---------- 方法间比较 ----------
def per_actor_acc(ok, actor):
    ids = np.unique(actor)
    return ids, np.array([np.mean(ok[actor == i]) for i in ids])

def paired_wilcoxon(ok1, ok2, actor):
    """逐演员准确率配对 Wilcoxon（arXiv:2609.31764 协议）。返回 (均值差, p, 效应量 r)。"""
    _, a1 = per_actor_acc(ok1, actor); _, a2 = per_actor_acc(ok2, actor)
    d = a1 - a2
    if np.allclose(d, 0):
        return 0.0, 1.0, 0.0
    res = stats.wilcoxon(a1, a2, zero_method="wilcox")
    z = stats.norm.isf(res.pvalue / 2) * np.sign(np.median(d))
    return float(d.mean()), float(res.pvalue), float(z / np.sqrt(len(d)))
