#!/usr/bin/env python3
"""R1：CREMA-D 侧的 C/E 分析 + κ 敏感性（探索性，只用已有预测）"""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, '/root/prep'); import lab_stats as L
R = '/root/aver'
FUS = ['F1','F2','F3','F4','F5','F6','F7','F8','A2','A3','A4','A5']
BASE = ['F1','F2','F3','F4','F5','F6','F7','F8']
USE = ['dataset','method','seed','p_av','p_a','p_v','p_0','clip','actor']
cache = {}
def per_table(preds, ds):
    key = (preds, ds)
    if key in cache: return cache[key]
    p = pd.read_csv(preds, dtype={'actor': str, 'clip': str}, usecols=USE)
    p = p[p.dataset == ds].copy()
    pa, pv = L.shapley_2(p.p_av.to_numpy(), p.p_a.to_numpy(), p.p_v.to_numpy(), p.p_0.to_numpy())
    p['rho_m'] = L.rho_model(pa, pv)
    uni = p[p.method.isin(['UA','UV'])].groupby(['method','clip']).p_av.mean().unstack(0)
    uni['rho_info'] = uni.UA / (uni.UA + uni.UV)
    per = p[p.method.isin(FUS)].groupby(['method','clip','actor'], as_index=False).rho_m.mean()
    per = per.merge(uni[['rho_info']].reset_index(), on='clip')
    rel = {}
    for m in BASE:
        q = p[p.method == m].groupby(['clip','seed']).rho_m.mean().unstack()
        r1 = float(np.nanmean([L.spearman(q[i].to_numpy(), q[j].to_numpy()) for i, j in [(0,1),(0,2),(1,2)]]))
        rel[m] = 3*r1/(1+2*r1)
    cache[key] = (per, rel); return per, rel

def human_shap(h):
    a, v, av = h.r_A, h.r_V, h.r_AV
    pha = 0.5*((av - v) + (a - 1/6)); phv = 0.5*((av - a) + (v - 1/6))
    return L.rho_model(pha.to_numpy(), phv.to_numpy())

out = []
def P(*x):
    s = ' '.join(str(i) for i in x); out.append(s); print(s, flush=True)

HC = pd.read_csv(f'{R}/work/human_reliance_cremad.csv', dtype={'clip': str})
HC['rho_h_shap'] = human_shap(HC)
P(f'CREMA-D 人类 Shapley 变体：mean ρʰ_shap = {np.nanmean(HC.rho_h_shap):.3f}（原 ρʰ {HC.rho_h.mean():.3f}）；Spearman = {L.spearman(HC.rho_h.to_numpy(), HC.rho_h_shap.to_numpy()):.3f}；无定义比例 = {HC.rho_h_shap.isna().mean():.4f}')
for tag, f in [('CREMA-D ViT-H', f'{R}/results/bs_vith/preds.csv'), ('CREMA-D ViT-L', f'{R}/results/bs_vitl/preds.csv')]:
    per, rel = per_table(f, 'CREMA-D')
    per = per.merge(HC[['clip','rho_h','rho_h_shap','emotion']], on='clip', how='inner')
    P(f'\n## {tag}  片段 {per["clip"].nunique()}  ρᵐ 种子信度(3 种子)：' + ' '.join(f'{m} {v:.3f}' for m, v in rel.items()))
    P('method spearman gap nan_frac enc_all enc_def fusion within_emo ceiling | gap_shap [CI] spearman_shap')
    for m in FUS:
        d = per[per.method == m]; ok = d.rho_m.notna()
        we = [(L.spearman(g.rho_m.to_numpy(), g.rho_h.to_numpy()), g.rho_m.notna().sum()) for _, g in d.groupby('emotion')]
        within = sum(s*n for s, n in we)/sum(n for _, n in we)
        b = L.cluster_bootstrap(lambda z: float(np.nanmean(z)), d.actor.to_numpy(), 2000, 0, z=(d.rho_m - d.rho_h_shap).to_numpy())
        ceil = np.sqrt(0.773*rel[m]) if m in rel else np.nan
        P(f'{m} {L.spearman(d.rho_m.to_numpy(), d.rho_h.to_numpy()):.3f} {np.nanmean(d.rho_m-d.rho_h):+.3f} {1-ok.mean():.4f} '
          f'{(d.rho_info-d.rho_h).mean():+.3f} {(d.rho_info-d.rho_h)[ok].mean():+.3f} {np.nanmean(d.rho_m-d.rho_info):+.3f} '
          f'{within:.3f} {ceil:.3f} | {b[0]:+.3f} [{b[1]:+.3f},{b[2]:+.3f}] {L.spearman(d.rho_m.to_numpy(), d.rho_h_shap.to_numpy()):.3f}')

# ---- κ 敏感性 ----
P('\n## κ 敏感性：F1–F4 平均差距范围（ViT-H）')
def hfile(kind, K):
    if K == 4:
        return f'{R}/work/human_reliance_cremad.csv' if kind == 'c' else f'{R}/results/ravdess_align/human_reliance_ravdess.csv'
    pat = f'{R}/work/r1_kappa/cremad_k{K}/*.csv' if kind == 'c' else f'{R}/work/r1_kappa/ravdess_k{K}/human_reliance_ravdess.csv'
    fs = [x for x in glob.glob(pat) if 'human_reliance' in x]
    return fs[0]
for K in [0, 2, 4, 8]:
    row = [f'κ={K}']
    for tag, f, ds, kind in [('CREMA-D', f'{R}/results/bs_vith/preds.csv', 'CREMA-D', 'c'),
                             ('RAV cross', f'{R}/results/bs_vith/preds.csv', 'RAVDESS', 'r'),
                             ('RAV in', f'{R}/results/bs_ravin/preds.csv', 'RAVDESS', 'r')]:
        h = pd.read_csv(hfile(kind, K), dtype={'clip': str})[['clip','rho_h']]
        per, _ = per_table(f, ds); d = per.merge(h, on='clip')
        gaps = [float(np.nanmean(d[d.method == m].rho_m - d[d.method == m].rho_h)) for m in ['F1','F2','F3','F4']]
        row.append(f'{tag}: mean ρʰ {h.rho_h.mean():.3f}, gap F1–F4 {min(gaps):+.3f}..{max(gaps):+.3f}')
    P(' | '.join(row))
open(f'{R}/work/r1_server_report.txt', 'w').write('\n'.join(out))
