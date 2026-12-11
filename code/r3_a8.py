#!/usr/bin/env python3
"""R3 补充实验 A8 的判据 C3 计算（按 2026-12-05 22:59 KST 预先设定的文件）"""
import sys, re, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, '/root/prep'); import lab_stats as L
R = '/root/aver'
HC = pd.read_csv(f'{R}/work/human_reliance_cremad.csv', dtype={'clip': str, 'actor': str})
HR = pd.read_csv(f'{R}/results/ravdess_align/human_reliance_ravdess.csv', dtype={'clip': str, 'actor': str})
def tost(d, margin=0.01):
    n = len(d); m = d.mean(); se = d.std(ddof=1)/np.sqrt(n); tc = stats.t.ppf(0.95, n-1)
    return m, m - tc*se, m + tc*se
SET = [('CREMA-D ViT-H','r3_vith','CREMA-D','r1_vith',HC), ('RAV cross ViT-H','r3_vith','RAVDESS','r1_vith',HR),
       ('RAV in ViT-H','r3_ravin','RAVDESS','r1_ravin',HR), ('CREMA-D ViT-L','r3_vitl','CREMA-D','r1_vitl',HC),
       ('RAV cross ViT-L','r3_vitl','RAVDESS','r1_vitl',HR)]
only = sys.argv[1:]; out = []; rows = []
def P(*x):
    s = ' '.join(str(i) for i in x); out.append(s); print(s, flush=True)
for tag, d, ds, orig, H in SET:
    if only and d not in only: continue
    p = pd.read_csv(f'{R}/results/{d}/preds.csv', dtype={'actor': str, 'clip': str})
    p = p[p.dataset == ds].copy(); p['ok'] = (p.pred == p.label).astype(float)
    U = p.groupby(['method','seed']).apply(lambda z: L.uar(z.label.to_numpy(), z.pred.to_numpy(), 6)).groupby('method').mean()
    Us = p.groupby(['method','seed']).apply(lambda z: L.uar(z.label.to_numpy(), z.pred.to_numpy(), 6)).groupby('method').std()
    o = pd.read_csv(f'{R}/results/{orig}/preds.csv', usecols=['dataset','method','seed','label','pred']); o = o[o.dataset == ds]
    Uo = o.groupby(['method','seed']).apply(lambda z: L.uar(z.label.to_numpy(), z.pred.to_numpy(), 6)).groupby('method').mean()
    com = [m for m in Uo.index if m in U.index]; rep = max(abs(U[m] - Uo[m]) for m in com)
    acc = p.groupby(['method','actor','seed']).ok.mean().groupby(['method','actor']).mean().unstack(0)
    w84 = stats.wilcoxon(acc.A8, acc.F4).pvalue
    m85, lo85, hi85 = tost((acc.A8 - acc.A5).dropna().to_numpy())
    v85 = 'equivalent' if (lo85 > -0.01 and hi85 < 0.01) else ('A8 better' if lo85 > 0 else ('A5 better' if hi85 < 0 else 'inconclusive'))
    gb = [float(x) for x in re.findall(r'A8 ḡ\(F4 训练片段均值\)=([0-9.]+)', open(f'{R}/results/{d}/run_log.txt', encoding='utf8').read())]
    # Shapley 融合项 / 差距
    pa, pv = L.shapley_2(p.p_av.to_numpy(), p.p_a.to_numpy(), p.p_v.to_numpy(), p.p_0.to_numpy()); p['rm'] = L.rho_model(pa, pv)
    uni = p[p.method.isin(['UA','UV'])].groupby(['method','clip']).p_av.mean().unstack(0); uni['ri'] = uni.UA/(uni.UA+uni.UV)
    per = p[p.method.isin(['F4','A5','A7','A8'])].groupby(['method','clip'], as_index=False).rm.mean().merge(uni[['ri']].reset_index(), on='clip').merge(H[['clip','rho_h','actor']], on='clip')
    fz = {}
    for m in ['F4','A5','A7','A8']:
        q = per[per.method == m]
        fz[m] = (L.cluster_bootstrap(lambda z: float(np.nanmean(z)), q.actor.to_numpy(), 2000, 0, z=(q.rm - q.ri).to_numpy()),
                 L.cluster_bootstrap(lambda z: float(np.nanmean(z)), q.actor.to_numpy(), 2000, 0, z=(q.rm - q.rho_h).to_numpy()))
    P(f'## {tag}: 原方法复现最大差 {100*rep:.3f} pp（{len(com)} 个方法：{",".join(com)}）')
    P('  UAR ' + '  '.join(f'{m} {U[m]:.4f}±{Us[m]:.4f}' for m in ['F1','F4','F5','A5','A6','A7','A8'] if m in U.index))
    P(f'  ḡ (各折×种子) mean {np.mean(gb):.3f} range {min(gb):.3f}–{max(gb):.3f} n={len(gb)}')
    P(f'  C3(i) A8−F4 {100*(U.A8-U.F4):+.2f} pt (pooled UAR); Wilcoxon per-actor acc p={w84:.4f}; mean per-actor acc diff {100*(acc.A8-acc.F4).mean():+.2f}')
    P(f'  C3(ii) A8−A5 {100*(U.A8-U.A5):+.2f} pt (pooled UAR); TOST per-actor acc Δ {100*m85:+.2f} [{100*lo85:+.2f}, {100*hi85:+.2f}] → {v85}')
    for m in ['F4','A5','A7','A8']:
        f, g = fz[m]; P(f'  {m}: fusion {f[0]:+.3f} [{f[1]:+.3f},{f[2]:+.3f}]  gap {g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]  test g mean {p[p.method==m].g.mean():.3f}')
    rows.append(dict(setting=tag, A8=U.A8, A8_sd=Us.A8, F4=U.F4, A5=U.A5, d84=U.A8-U.F4, p84=w84, d85=U.A8-U.A5, tost_lo=lo85, tost_hi=hi85, tost=v85,
                     gbar=np.mean(gb), gmin=min(gb), gmax=max(gb), fus=fz['A8'][0][0], fus_lo=fz['A8'][0][1], fus_hi=fz['A8'][0][2],
                     gap=fz['A8'][1][0], gap_lo=fz['A8'][1][1], gap_hi=fz['A8'][1][2], rep_pp=100*rep))
pd.DataFrame(rows).to_csv(f'{R}/work/r3_a8_{"_".join(only) or "all"}.csv', index=False)
open(f'{R}/work/r3_a8_report_{"_".join(only) or "all"}.txt', 'w').write('\n'.join(out))
