import sys,numpy as np,pandas as pd
from scipy import stats
sys.path.insert(0,'/root/prep'); import lab_stats as L
d,ds=sys.argv[1],sys.argv[2]
p=pd.read_csv(f'/root/aver/results/{d}/preds.csv',dtype={'actor':str,'clip':str}); p=p[p.dataset==ds]
U=p.groupby(['method','seed']).apply(lambda z:L.uar(z.label.to_numpy(),z.pred.to_numpy(),6)).groupby('method').mean()
print(U.round(4).to_string())
o=pd.read_csv(f'/root/aver/results/{sys.argv[3]}/preds.csv',usecols=['dataset','method','seed','label','pred']); o=o[o.dataset==ds]
Uo=o.groupby(['method','seed']).apply(lambda z:L.uar(z.label.to_numpy(),z.pred.to_numpy(),6)).groupby('method').mean()
print('max repro diff', max(abs(U[m]-Uo[m]) for m in Uo.index))
print(p[p.method=='F4'].g.mean(), p[p.method=='F4c'].g.mean(), p[p.method=='A8'].g.mean())
