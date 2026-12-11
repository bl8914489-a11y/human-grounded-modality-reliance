import json, sys, numpy as np, pandas as pd
sys.path.insert(0,'/root/prep'); import lab_stats as L
S = pd.read_csv('/root/aver/m3/run/m3_clip_scores.csv', dtype={'clip':str,'actor':str})
P = pd.read_csv('/root/aver/results/r4_vith/preds.csv', dtype={'clip':str,'actor':str}); P = P[(P.dataset=='CREMA-D')&(P.fold==0)&(P.seed<3)&P['clip'].isin(set(S['clip']))].copy()
P['rm'] = L.rho_model(*L.shapley_2(P.p_av.to_numpy(), P.p_a.to_numpy(), P.p_v.to_numpy(), P.p_0.to_numpy()))
uni = P[P.method.isin(['UA','UV'])].groupby(['method','clip']).p_av.mean().unstack(0); S['ri0'] = (uni.UA/(uni.UA+uni.UV)).reindex(S['clip']).to_numpy()
for m in ('F1','F4'): S[f'rm0_{m}'] = P[P.method==m].groupby('clip').rm.mean().reindex(S['clip']).to_numpy()
def boot(z, act, B=10000):
    ok=~np.isnan(z); z=z[ok]; a=act[ok]; u,inv=np.unique(a,return_inverse=True); Sm=np.bincount(inv,weights=z,minlength=len(u)); N=np.bincount(inv,minlength=len(u)).astype(float)
    W=np.random.default_rng(0).multinomial(len(u),np.full(len(u),1/len(u)),size=B).astype(float); m=(W@Sm)/(W@N)
    return [round(float(z.mean()),4), round(float(np.quantile(m,.025)),4), round(float(np.quantile(m,.975)),4), int(ok.sum())]
act=S.actor.to_numpy(); out={}
for m in ('F1','F4'):
    ok = ~np.isnan(S[f'rho_m_{m}']) & ~np.isnan(S[f'rm0_{m}']) & ~np.isnan(S.rho_hs)
    d_gap = np.where(ok, S[f'rho_m_{m}'] - S[f'rm0_{m}'], np.nan)          # = difference of gaps (same rho_hs)
    d_fus = np.where(ok, (S[f'rho_m_{m}']-S.rho_info) - (S[f'rm0_{m}']-S.ri0), np.nan)
    out[m] = dict(diff_gap_M3_minus_main=boot(d_gap, act), diff_fusion=boot(d_fus, act))
ok = ~np.isnan(S.rho_info) & ~np.isnan(S.ri0)
out['diff_unimodal'] = boot(np.where(ok, S.rho_info - S.ri0, np.nan), act)
out['mean_rho_info_M3_main'] = [round(float(np.nanmean(S.rho_info)),4), round(float(np.nanmean(S.ri0)),4)]
out['mean_rho_m_M3_main'] = {m:[round(float(np.nanmean(S[f'rho_m_{m}'])),4), round(float(np.nanmean(S[f'rm0_{m}'])),4)] for m in ('F1','F4')}
out['mean_rho_hs'] = round(float(np.nanmean(S.rho_hs)),4)
json.dump(out, open('/root/aver/m3/run/m3_diffs.json','w'), indent=1); print(json.dumps(out))
