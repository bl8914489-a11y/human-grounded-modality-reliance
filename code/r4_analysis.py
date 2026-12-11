#!/usr/bin/env python3
"""R4 判据 C4/C5 与描述性分析（按 2026-12-06 19:57 KST 预先设定的文件）"""
import sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, '/root/prep'); import lab_stats as L
R = '/root/aver'
def hs(rA, rV, rAV):
    pA = 0.5*((rAV-rV)+(rA-1/6)); pV = 0.5*((rAV-rA)+(rV-1/6)); a = np.maximum(pA, 0); v = np.maximum(pV, 0); s = a+v
    return np.where(s > 0, a/np.where(s > 0, s, 1), np.nan)
HC = pd.read_csv(f'{R}/work/human_reliance_cremad.csv', dtype={'clip': str, 'actor': str}); HC['rho_hs'] = hs(HC.r_A, HC.r_V, HC.r_AV)
HR = pd.read_csv(f'{R}/results/ravdess_align/human_reliance_ravdess.csv', dtype={'clip': str, 'actor': str}); HR['rho_hs'] = hs(HR.A, HR.V, HR.AV)
def tost(d):
    n = len(d); m = d.mean(); se = d.std(ddof=1)/np.sqrt(n); tc = stats.t.ppf(0.95, n-1); return m, m-tc*se, m+tc*se
def verdict(lo, hi): return 'equivalent' if (lo > -0.01 and hi < 0.01) else ('first better' if lo > 0 else ('second better' if hi < 0 else 'inconclusive'))
UAR = lambda p: p.groupby(['method', 'seed']).apply(lambda z: L.uar(z.label.to_numpy(), z.pred.to_numpy(), 6))
SET = [('CREMA-D ViT-H', 'r4_vith', 'CREMA-D', 'r3_vith', HC), ('RAV cross ViT-H', 'r4_vith', 'RAVDESS', 'r3_vith', HR),
       ('RAV in ViT-H', 'r4_ravin', 'RAVDESS', 'r3_ravin', HR), ('CREMA-D ViT-L', 'r4_vitl', 'CREMA-D', 'r3_vitl', HC),
       ('RAV cross ViT-L', 'r4_vitl', 'RAVDESS', 'r3_vitl', HR)]
out = []; rows = []
def P(*x): s = ' '.join(str(i) for i in x); out.append(s); print(s, flush=True)
f = lambda z: float(np.nanmean(z))
for tag, d, ds, orig, H in SET:
    p = pd.read_csv(f'{R}/results/{d}/preds.csv', dtype={'actor': str, 'clip': str}); p = p[p.dataset == ds].copy(); p['ok'] = (p.pred == p.label).astype(float)
    U = UAR(p).groupby('method').mean(); Us = UAR(p).groupby('method').std()
    o = pd.read_csv(f'{R}/results/{orig}/preds.csv', usecols=['dataset', 'method', 'seed', 'label', 'pred']); o = o[o.dataset == ds]
    Uo = UAR(o).groupby('method').mean(); com = [m for m in Uo.index if m in U.index]; rep = max(abs(U[m]-Uo[m]) for m in com)
    acc = p.groupby(['method', 'actor', 'seed']).ok.mean().groupby(['method', 'actor']).mean().unstack(0)
    w94 = stats.wilcoxon(acc.F9, acc.F4).pvalue; w91 = stats.wilcoxon(acc.F9, acc.F1).pvalue
    m7, lo7, hi7 = tost((acc.F4c-acc.A7).dropna().to_numpy()); wc4 = stats.wilcoxon(acc.F4c, acc.F4).pvalue
    pa, pv = L.shapley_2(p.p_av.to_numpy(), p.p_a.to_numpy(), p.p_v.to_numpy(), p.p_0.to_numpy()); p['rm'] = L.rho_model(pa, pv)
    uni = p[p.method.isin(['UA', 'UV'])].groupby(['method', 'clip']).p_av.mean().unstack(0); uni['ri'] = uni.UA/(uni.UA+uni.UV)
    per = p[p.method.isin(['F1', 'F4', 'F9', 'F4c', 'A5', 'A7'])].groupby(['method', 'clip'], as_index=False).rm.mean().merge(uni[['ri']].reset_index(), on='clip').merge(H[['clip', 'rho_h', 'rho_hs', 'actor']], on='clip')
    P(f'## {tag}: 原方法复现最大差 {100*rep:.3f} pp（{len(com)} 个方法）')
    P('  UAR ' + '  '.join(f'{m} {U[m]:.4f}±{Us[m]:.4f}' for m in ['F1', 'F4', 'F9', 'F4c', 'A5', 'A7', 'A8'] if m in U.index))
    P(f'  C4 F9−F4 {100*(U.F9-U.F4):+.2f} pt, Wilcoxon p={w94:.4f}; F9−F1 {100*(U.F9-U.F1):+.2f} pt, p={w91:.4f}')
    P(f'  C5 F4c−A7 {100*(U.F4c-U.A7):+.2f} pt; TOST [{100*lo7:+.2f}, {100*hi7:+.2f}] → {verdict(lo7, hi7)}; F4c−F4 {100*(U.F4c-U.F4):+.2f} pt, Wilcoxon p={wc4:.4f}')
    r = dict(setting=tag, F9=U.F9, F4c=U.F4c, F4=U.F4, F1=U.F1, A7=U.A7, d94=U.F9-U.F4, p94=w94, d91=U.F9-U.F1, p91=w91, dc7=U.F4c-U.A7, tlo=lo7, thi=hi7, tv=verdict(lo7, hi7), dc4=U.F4c-U.F4, pc4=wc4, rep_pp=100*rep)
    for m in ['F1', 'F4', 'F9', 'F4c']:
        q = per[per.method == m]; a = q.actor.to_numpy()
        fu = L.cluster_bootstrap(f, a, 2000, 0, z=(q.rm-q.ri).to_numpy()); gs = L.cluster_bootstrap(f, a, 2000, 0, z=(q.rm-q.rho_hs).to_numpy())
        P(f'  {m}: fusion {fu[0]:+.3f} [{fu[1]:+.3f},{fu[2]:+.3f}]  gap_shap {gs[0]:+.3f} [{gs[1]:+.3f},{gs[2]:+.3f}]  undefined rho_m {q.rm.isna().mean():.3f}')
        r[f'fus_{m}'] = fu[0]; r[f'fus_{m}_lo'] = fu[1]; r[f'fus_{m}_hi'] = fu[2]; r[f'gaps_{m}'] = gs[0]
    rows.append(r)
pd.DataFrame(rows).to_csv(f'{R}/work/r4_c4c5.csv', index=False)
# ---- 跨库 10 个种子 ----
for tag, d3, ds in [('RAV cross ViT-H', ('r4_vith', 'r4_vith_s', 'r4_vith_s2'), 'RAVDESS'), ('RAV cross ViT-L', ('r4_vitl', 'r4_vitl_s'), 'RAVDESS')]:
    try:
        ps = pd.concat([pd.read_csv(f'{R}/results/{x}/preds.csv', usecols=['dataset', 'method', 'seed', 'label', 'pred', 'actor'], dtype={'actor': str}) for x in d3])
    except FileNotFoundError as e:
        P('skip', tag, e); continue
    ps = ps[ps.dataset == ds]; Us = UAR(ps).unstack(0); ms = [m for m in ['F1', 'F3', 'F4', 'F5', 'A4', 'A5', 'A7', 'A8', 'F9', 'F4c'] if m in Us]
    P(f'## {tag} 10 seeds: n_seeds={Us.shape[0]}')
    P('  ' + '  '.join(f'{m} {Us[m].mean():.4f}±{Us[m].std():.4f}' for m in ms))
    ps['ok'] = (ps.pred == ps.label).astype(float); acc = ps.groupby(['method', 'actor', 'seed']).ok.mean().groupby(['method', 'actor']).mean().unstack(0)
    for a_, b_ in [('A5', 'F4'), ('A7', 'F4'), ('A8', 'F4'), ('F3', 'A5'), ('F5', 'F1'), ('F9', 'F4')]:
        if a_ in acc and b_ in acc: P(f'  {a_}−{b_} {100*(Us[a_].mean()-Us[b_].mean()):+.2f} pt, Wilcoxon(per-actor) p={stats.wilcoxon(acc[a_], acc[b_]).pvalue:.4f}')
    Us.to_csv(f'{R}/work/r4_cross10_{tag.replace(" ", "_")}.csv')
# ---- 加噪：按演员检验 ----
try:
    c = pd.read_csv(f'{R}/results/r4_vith/diag_corrupt_clips.csv', dtype={'actor': str}); c['ok'] = (c.pred == c.label).astype(float)
    A = c.groupby(['method', 'mod', 'sigma', 'actor', 'seed']).ok.mean().groupby(['method', 'mod', 'sigma', 'actor']).mean()
    P('## 加噪（按演员 Wilcoxon，演员准确率先在种子间平均）')
    for mod in ['a', 'v']:
        for sig in sorted(c.sigma.unique()):
            for b_ in ['A2', 'A4', 'F1', 'F4', 'A5', 'A7', 'A8']:
                x = A.loc[('F5', mod, sig)]; y = A.loc[(b_, mod, sig)]
                P(f'  {mod} σ={sig}: F5−{b_} {100*(x.mean()-y.mean()):+.2f} (per-actor acc) p={stats.wilcoxon(x, y).pvalue:.4f}')
            x = A.loc[('F1', mod, sig)]; y = A.loc[('F5', mod, sig)]
            P(f'  {mod} σ={sig}: F1−F5 {100*(x.mean()-y.mean()):+.2f} p={stats.wilcoxon(x, y).pvalue:.4f}')
except FileNotFoundError as e:
    P('skip corrupt', e)
open(f'{R}/work/r4_report.txt', 'w').write('\n'.join(out))
