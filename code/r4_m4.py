#!/usr/bin/env python3
"""（探索性，事后）视频头强度与音频过度依赖差距的关系。跨既有视频配置 + 同一设置内逐演员。"""
import sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, '/root/prep'); import lab_stats as L
R = '/root/aver'
def hs(rA, rV, rAV):
    pA = 0.5*((rAV-rV)+(rA-1/6)); pV = 0.5*((rAV-rA)+(rV-1/6)); a = np.maximum(pA, 0); v = np.maximum(pV, 0); s = a+v
    return np.where(s > 0, a/np.where(s > 0, s, 1), np.nan)
HC = pd.read_csv(f'{R}/work/human_reliance_cremad.csv', dtype={'clip': str, 'actor': str}); HC['rho_hs'] = hs(HC.r_A, HC.r_V, HC.r_AV)
HR = pd.read_csv(f'{R}/results/ravdess_align/human_reliance_ravdess.csv', dtype={'clip': str, 'actor': str}); HR['rho_hs'] = hs(HR.A, HR.V, HR.AV)
RUNS = sys.argv[1:] or ['cremad', 'cremad_g4', 'cremad_v3', 'cremad_v3tta', 'cremad_vitl', 'r3_vith', 'r3_vitl', 'r3_ravin']
rows = []; act = []
for run in RUNS:
    p0 = pd.read_csv(f'{R}/results/{run}/preds.csv', dtype={'clip': str, 'actor': str})
    for ds in p0.dataset.unique():
        H = HC if ds == 'CREMA-D' else HR
        p = p0[p0.dataset == ds].copy()
        if not {'F1', 'F4', 'UV', 'UA'} <= set(p.method): continue
        pa, pv = L.shapley_2(p.p_av.to_numpy(), p.p_a.to_numpy(), p.p_v.to_numpy(), p.p_0.to_numpy()); p['rm'] = L.rho_model(pa, pv)
        p['ok'] = (p.pred == p.label).astype(float)
        U = p.groupby(['method', 'seed']).apply(lambda z: L.uar(z.label.to_numpy(), z.pred.to_numpy(), 6)).groupby('method').mean()
        uni = p[p.method.isin(['UA', 'UV'])].groupby(['method', 'clip']).p_av.mean().unstack(0); uni['ri'] = uni.UA/(uni.UA+uni.UV)
        ui = uni.reset_index().merge(H[['clip', 'rho_h', 'rho_hs', 'actor']], on='clip')
        r = dict(run=run, dataset=ds, UA=U.UA, UV=U.UV, AminusV=U.UA-U.UV, uni=float(np.nanmean(ui.ri-ui.rho_h)), n_seeds=p.seed.nunique())
        for m in ['F1', 'F4']:
            q = p[p.method == m].groupby('clip', as_index=False).rm.mean().merge(uni[['ri']].reset_index(), on='clip').merge(H[['clip', 'rho_h', 'rho_hs', 'actor']], on='clip')
            r[f'UAR_{m}'] = U[m]; r[f'gap_{m}'] = float(np.nanmean(q.rm-q.rho_hs)); r[f'fus_{m}'] = float(np.nanmean(q.rm-q.ri))
            # 同一设置内逐演员：视频头准确率 vs 该演员的差距
            accV = p[p.method == 'UV'].groupby(['actor', 'seed']).ok.mean().groupby('actor').mean()
            accA = p[p.method == 'UA'].groupby(['actor', 'seed']).ok.mean().groupby('actor').mean()
            ga = q.assign(d=q.rm-q.rho_hs).groupby('actor').d.mean()
            j = pd.concat([accV.rename('accV'), accA.rename('accA'), ga.rename('gap')], axis=1).dropna()
            s1 = stats.spearmanr(j.accV, j.gap); s2 = stats.spearmanr(j.accA-j.accV, j.gap)
            r[f'actor_sp_V_{m}'] = s1.statistic; r[f'actor_p_V_{m}'] = s1.pvalue; r[f'actor_sp_AmV_{m}'] = s2.statistic; r[f'actor_p_AmV_{m}'] = s2.pvalue; r['n_actor'] = len(j)
            for a_, z in j.iterrows(): act.append(dict(run=run, dataset=ds, method=m, actor=a_, accV=z.accV, accA=z.accA, gap=z.gap))
        rows.append(r); print(run, ds, 'UV %.3f UA %.3f gapF1 %+.3f gapF4 %+.3f' % (r['UV'], r['UA'], r['gap_F1'], r['gap_F4']), flush=True)
T = pd.DataFrame(rows); T.to_csv(f'{R}/work/r4_m4_vstrength.csv', index=False); pd.DataFrame(act).to_csv(f'{R}/work/r4_m4_actor.csv', index=False)
pd.set_option('display.width', 250); print(T.round(3).to_string(index=False))
for m in ['F1', 'F4']:
    for ds in ['CREMA-D', 'RAVDESS']:
        t = T[T.dataset == ds]
        if len(t) >= 3: print(ds, m, 'config-level Spearman(UV, gap) = %.3f (n=%d)' % (stats.spearmanr(t.UV, t[f'gap_{m}']).statistic, len(t)))
