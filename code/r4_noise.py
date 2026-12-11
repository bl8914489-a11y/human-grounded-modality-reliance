import numpy as np,pandas as pd
from scipy import stats
c=pd.read_csv('/root/aver/results/r4_vith/diag_corrupt_clips.csv',dtype={'actor':str}); c['ok']=(c.pred==c.label).astype(float)
print(c.method.unique(), c.sigma.unique(), len(c))
A=c.groupby(['method','mod','sigma','actor','seed']).ok.mean().groupby(['method','mod','sigma','actor']).mean()
def t(a,b,mod,sig):
    x=A.loc[(a,mod,sig)]; y=A.loc[(b,mod,sig)]; return f'{a}-{b} {100*(x.mean()-y.mean()):+.2f} p={stats.wilcoxon(x,y).pvalue:.4f}'
for mod in ['a','v']:
    for sig in sorted(c.sigma.unique()):
        print(mod,sig,' | '.join(t(a,b,mod,sig) for a,b in [('F5','A2'),('F5','F1'),('F5','A4'),('F1','F5'),('A5','F5'),('A7','F5'),('A8','F5'),('F9','F5'),('F9','F1'),('F4c','F4')]))
