import sys,numpy as np,pandas as pd
from scipy import stats
sys.path.insert(0,'/root/prep'); import lab_stats as L
exec(open('/root/prep/r4_analysis.py').read().split("SET = [")[0])
d,ds=sys.argv[1],sys.argv[2]; H=HC if ds=='CREMA-D' else HR
p=pd.read_csv(f'{R}/results/{d}/preds.csv',dtype={'actor':str,'clip':str}); p=p[p.dataset==ds].copy(); p['ok']=(p.pred==p.label).astype(float)
U=UAR(p).groupby('method').mean()
acc=p.groupby(['method','actor','seed']).ok.mean().groupby(['method','actor']).mean().unstack(0)
for a_,b_ in [('F9','F4'),('F9','F1'),('F4c','F4'),('F9','A5'),('F9','A7'),('F4c','A8')]:
    print(a_,b_, round(100*(U[a_]-U[b_]),2), 'p=%.4f'%stats.wilcoxon(acc[a_],acc[b_]).pvalue)
m,lo,hi=tost((acc.F4c-acc.A7).to_numpy()); print('F4c-A7 TOST',round(100*lo,2),round(100*hi,2),verdict(lo,hi))
m,lo,hi=tost((acc.F9-acc.A5).to_numpy()); print('F9-A5 TOST',round(100*lo,2),round(100*hi,2),verdict(lo,hi))
pa,pv=L.shapley_2(p.p_av.to_numpy(),p.p_a.to_numpy(),p.p_v.to_numpy(),p.p_0.to_numpy()); p['rm']=L.rho_model(pa,pv)
uni=p[p.method.isin(['UA','UV'])].groupby(['method','clip']).p_av.mean().unstack(0); uni['ri']=uni.UA/(uni.UA+uni.UV)
per=p[p.method.isin(['F1','F4','F9','F4c','A5','A7','A8'])].groupby(['method','clip'],as_index=False).rm.mean().merge(uni[['ri']].reset_index(),on='clip').merge(H[['clip','rho_hs']],on='clip')
print(per.assign(fus=per.rm-per.ri,gap=per.rm-per.rho_hs).groupby('method')[['fus','gap']].mean().round(3).to_string())
