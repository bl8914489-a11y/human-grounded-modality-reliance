import sys, numpy as np, pandas as pd
sys.path.insert(0,'/root/prep'); import lab_stats as L
R='/root/aver'; out=[]
for tag,d,ds in [('CREMA-D ViT-H','r1_vith','CREMA-D'),('RAV cross ViT-H','r1_vith','RAVDESS'),('RAV in ViT-H','r1_ravin','RAVDESS'),('CREMA-D ViT-L','r1_vitl','CREMA-D'),('RAV cross ViT-L','r1_vitl','RAVDESS')]:
    p=pd.read_csv(f'{R}/results/{d}/preds.csv',dtype={'actor':str},usecols=['dataset','method','seed','label','pred','actor'])
    p=p[(p.dataset==ds)&p.method.isin(['A6','A7'])]
    for m in ['A6','A7']:
        q=p[p.method==m]; su=q.groupby('seed').apply(lambda z: L.uar(z.label.to_numpy(),z.pred.to_numpy(),6))
        acts=q.actor.unique(); rng=np.random.default_rng(0); grp={a:g for a,g in q.groupby('actor')}; bs=[]
        for b in range(1000):
            z=pd.concat([grp[a] for a in rng.choice(acts,len(acts))])
            bs.append(np.mean([L.uar(g.label.to_numpy(),g.pred.to_numpy(),6) for _,g in z.groupby('seed')]))
        out.append(f'{tag} {m} {su.mean():.5f} sd {su.std(ddof=1):.4f} CI [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}]')
        print(out[-1], flush=True)
open(f'{R}/work/r1_a6a7_disp.txt','w').write('\n'.join(out))
