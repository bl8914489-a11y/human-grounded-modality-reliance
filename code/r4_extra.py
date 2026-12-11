#!/usr/bin/env python3
"""R4 描述性补充：各设置各方法 UAR/WA/macro-F1、F4 平均 g、ρm 未定义比例、ρhs 对齐（含 F9/F4c）、Bonferroni 99.75% 演员簇 CI"""
import sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, '/root/prep'); import lab_stats as L
R = '/root/aver'
def hs(rA, rV, rAV):
    pA = 0.5*((rAV-rV)+(rA-1/6)); pV = 0.5*((rAV-rA)+(rV-1/6)); a = np.maximum(pA, 0); v = np.maximum(pV, 0); s = a+v
    return np.where(s > 0, a/np.where(s > 0, s, 1), np.nan)
HC = pd.read_csv(f'{R}/work/human_reliance_cremad.csv', dtype={'clip': str, 'actor': str}); HC['rho_hs'] = hs(HC.r_A, HC.r_V, HC.r_AV)
HR = pd.read_csv(f'{R}/results/ravdess_align/human_reliance_ravdess.csv', dtype={'clip': str, 'actor': str}); HR['rho_hs'] = hs(HR.A, HR.V, HR.AV)
SET = [('CREMA-D H', 'r4_vith', 'CREMA-D', HC), ('RAV cross H', 'r4_vith', 'RAVDESS', HR), ('RAV in H', 'r4_ravin', 'RAVDESS', HR),
       ('CREMA-D L', 'r4_vitl', 'CREMA-D', HC), ('RAV cross L', 'r4_vitl', 'RAVDESS', HR)]
def f1(y, p):
    return float(np.mean([2*np.sum((p == c) & (y == c))/max(np.sum(p == c)+np.sum(y == c), 1) for c in range(6)]))
def cboot(z, groups, B=10000, seed=0, q=(0.00125, 0.99875)):
    rng = np.random.default_rng(seed); u = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in u}
    v = [np.nanmean(z[np.concatenate([idx[g] for g in rng.choice(u, len(u))])]) for _ in range(B)]
    return np.quantile(v, q)
acc_rows = []; al_rows = []; cache = {}
for tag, d, ds, H in SET:
    if d not in cache: cache[d] = pd.read_csv(f'{R}/results/{d}/preds.csv', dtype={'actor': str, 'clip': str})
    p = cache[d]; p = p[p.dataset == ds].copy()
    for (m, s), z in p.groupby(['method', 'seed']):
        y, q = z.label.to_numpy(), z.pred.to_numpy()
        acc_rows.append(dict(setting=tag, method=m, seed=s, UAR=L.uar(y, q, 6), WA=float(np.mean(y == q)), F1=f1(y, q),
                             g_mean=float(np.nanmean(z.g)) if 'g' in z and z.g.notna().any() else np.nan, g_sd=float(np.nanstd(z.g)) if 'g' in z and z.g.notna().any() else np.nan))
    pa, pv = L.shapley_2(p.p_av.to_numpy(), p.p_a.to_numpy(), p.p_v.to_numpy(), p.p_0.to_numpy()); p['rm'] = L.rho_model(pa, pv)
    uni = p[p.method.isin(['UA', 'UV'])].groupby(['method', 'clip']).p_av.mean().unstack(0); uni['ri'] = uni.UA/(uni.UA+uni.UV)
    und = p[~p.method.isin(['UA', 'UV'])].groupby('method').rm.apply(lambda x: x.isna().mean())
    per = p[~p.method.isin(['UA', 'UV'])].groupby(['method', 'clip'], as_index=False).rm.mean().merge(uni[['ri']].reset_index(), on='clip').merge(H[['clip', 'rho_h', 'rho_hs', 'actor']], on='clip')
    for m, q in per.groupby('method'):
        a = q.actor.to_numpy(); z = (q.rm-q.rho_hs).to_numpy(); fu = (q.rm-q.ri).to_numpy()
        b = cboot(z, a); bf = cboot(fu, a)
        al_rows.append(dict(setting=tag, method=m, sp_s=L.spearman(q.rm.to_numpy(), q.rho_hs.to_numpy()), gap_s=np.nanmean(z), gap_lo9975=b[0], gap_hi9975=b[1],
                            fus=np.nanmean(fu), fus_lo9975=bf[0], fus_hi9975=bf[1], undef_clip_seed=und.get(m, np.nan), undef_clip=float(q.rm.isna().mean())))
    # R4 差值的 99.75% CI
    W = per.pivot_table(index=['clip', 'actor'], columns='method', values='rm').reset_index()
    for a_, b_ in [('F5', 'F4'), ('A4', 'A2')]:
        if a_ in W and b_ in W:
            z = (W[a_]-W[b_]).to_numpy(); ci = cboot(z, W.actor.to_numpy())
            al_rows.append(dict(setting=tag, method=f'{a_}-{b_}', gap_s=np.nanmean(z), gap_lo9975=ci[0], gap_hi9975=ci[1]))
    print(tag, 'done', flush=True)
A = pd.DataFrame(acc_rows); A.to_csv(f'{R}/work/r4_acc_seed.csv', index=False)
M = A.groupby(['setting', 'method'])[['UAR', 'WA', 'F1', 'g_mean', 'g_sd']].mean(); S = A.groupby(['setting', 'method']).UAR.std().rename('UAR_sd')
M = M.join(S); M.to_csv(f'{R}/work/r4_acc_mean.csv')
AL = pd.DataFrame(al_rows); AL.to_csv(f'{R}/work/r4_align_bonf.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
print(M.round(4).to_string()); print(AL.round(4).to_string())
