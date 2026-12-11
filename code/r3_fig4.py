import pandas as pd, numpy as np, sys
sys.path.insert(0,'/root/prep'); import lab_stats as L
n=pd.read_csv('/root/aver/results/r3_vith/diag_corrupt.csv'); o=pd.read_csv('/root/aver/results/cremad_v3/diag_corrupt.csv')
N=n.groupby(['method','mod','sigma']).uar.mean(); O=o.groupby(['method','mod','sigma']).uar.mean()
com=N.index.intersection(O.index); print('corrupt 复现最大差 pp', round(100*float((N[com]-O[com]).abs().max()),4), len(com))
print(N.unstack([1,2]).round(4).to_string())
# 干净 UAR（与表 III 同口径）
p=pd.read_csv('/root/aver/results/r3_vith/preds.csv',usecols=['dataset','method','seed','label','pred']); p=p[p.dataset=='CREMA-D']
print(p.groupby(['method','seed']).apply(lambda z: L.uar(z.label.to_numpy(), z.pred.to_numpy(), 6)).groupby('method').mean().round(4).to_string())
# F5 vs A5/A7/A8 at sigma=2 on video & audio: Wilcoxon over 15 fold-seed runs
from scipy import stats
for mod in ['a','v']:
  for m in ['A5','A7','A8','F4']:
    a=n[(n.method=='F5')&(n['mod']==mod)&(n.sigma==2)].sort_values(['seed','fold']).uar.to_numpy(); b=n[(n.method==m)&(n['mod']==mod)&(n.sigma==2)].sort_values(['seed','fold']).uar.to_numpy()
    print(mod,'sigma2 F5-'+m, round(100*(a.mean()-b.mean()),2), 'p', round(stats.wilcoxon(a,b).pvalue,4))
