#!/usr/bin/env python3
"""R1 补充实验 A6/A7 的判据计算（按 2026-12-02 18:07 KST 预先设定的文件）"""
import sys, re, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, '/root/prep'); import lab_stats as L
R = '/root/aver'
def tost(d, margin=0.01):
    n = len(d); m = d.mean(); se = d.std(ddof=1)/np.sqrt(n); tc = stats.t.ppf(0.95, n-1)
    return m, m - tc*se, m + tc*se, max(1 - stats.t.cdf((m+margin)/se, n-1), stats.t.cdf((m-margin)/se, n-1))
SET = [('CREMA-D ViT-H','r1_vith','CREMA-D','bs_vith'), ('RAV cross ViT-H','r1_vith','RAVDESS','bs_vith'),
       ('RAV in ViT-H','r1_ravin','RAVDESS','bs_ravin'), ('CREMA-D ViT-L','r1_vitl','CREMA-D','bs_vitl'),
       ('RAV cross ViT-L','r1_vitl','RAVDESS','bs_vitl')]
only = sys.argv[1:] 
out = []
def P(*x):
    s = ' '.join(str(i) for i in x); out.append(s); print(s, flush=True)
for tag, d, ds, orig in SET:
    if only and d not in only: continue
    p = pd.read_csv(f'{R}/results/{d}/preds.csv', dtype={'actor': str, 'clip': str}, usecols=['dataset','method','seed','label','pred','g','actor'])
    p = p[p.dataset == ds]; p['ok'] = (p.pred == p.label).astype(float)
    U = p.groupby(['method','seed']).apply(lambda z: L.uar(z.label.to_numpy(), z.pred.to_numpy(), 6)).groupby('method').mean()
    o = pd.read_csv(f'{R}/results/{orig}/preds.csv', usecols=['dataset','method','seed','label','pred']); o = o[o.dataset == ds]
    Uo = o.groupby(['method','seed']).apply(lambda z: L.uar(z.label.to_numpy(), z.pred.to_numpy(), 6)).groupby('method').mean()
    com = [m for m in Uo.index if m in U.index]
    rep = max(abs(U[m] - Uo[m]) for m in com)
    acc = p.groupby(['method','actor','seed']).ok.mean().groupby(['method','actor']).mean().unstack(0)
    m6, lo6, hi6, pt6 = tost((acc.A6 - acc.A5).dropna().to_numpy())
    verdict = 'equivalent' if (lo6 > -0.01 and hi6 < 0.01) else ('A6 better' if lo6 > 0 else ('A5 better' if hi6 < 0 else 'inconclusive'))
    w7 = stats.wilcoxon(acc.A7, acc.A5).pvalue
    w6 = stats.wilcoxon(acc.A6, acc.A5).pvalue
    gA6 = p[p.method == 'A6'].groupby('seed').g.mean()
    P(f'## {tag}: 原方法复现最大差 {100*rep:.3f} pp（{len(com)} 个方法）')
    P('  UAR ' + '  '.join(f'{m} {U[m]:.4f}' for m in ['F1','F4','F5','A4','A5','A6','A7'] if m in U.index))
    P(f'  A6−A5 {100*(U.A6-U.A5):+.2f} pt (pooled UAR); TOST per-actor acc Δ {100*m6:+.2f} [{100*lo6:+.2f}, {100*hi6:+.2f}] p_TOST={pt6:.4f} → {verdict}; Wilcoxon p={w6:.3f}')
    P(f'  A7−A5 {100*(U.A7-U.A5):+.2f} pt (pooled UAR); Wilcoxon (per-actor acc) p={w7:.4f}')
    P(f'  A6−F4 {100*(U.A6-U.F4):+.2f}; A7−F4 {100*(U.A7-U.F4):+.2f}; A5−F4 {100*(U.A5-U.F4):+.2f}')
    P(f'  A6 测试片段平均 g（按种子）: ' + ' '.join(f'{v:.3f}' for v in gA6))
    sel = [float(x) for x in re.findall(r'A6 选定 g=([0-9.]+)', open(f'{R}/results/{d}/run_log.txt', encoding='utf8').read())]
    P(f'  A6 各(折,种子)选中 g: mean {np.mean(sel):.3f}, range {min(sel):.2f}–{max(sel):.2f}, n={len(sel)}')
open(f'{R}/work/r1_a6a7_report_{"_".join(only) or "all"}.txt', 'w').write('\n'.join(out))
