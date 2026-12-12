import json, numpy as np, pandas as pd
CL = ['anger','disgust','fear','happy','neutral','sad']
meta = pd.read_csv('/root/aver/work/metadata.csv', dtype={'actor': str}); meta = meta[meta.dataset=='CREMA-D'].reset_index(drop=True)
y = meta.label.map({c:i for i,c in enumerate(CL)}).to_numpy()
def uar(t,p): return float(np.mean([np.mean(p[t==c]==c) for c in range(6) if np.any(t==c)]))
ev, et = np.load('/root/aver/m3/run/eval_val.npz'), np.load('/root/aver/m3/run/eval_test.npz'); eps=list(et['eps'])
out={}
for k in ('uv','f1_av'):
    va=[uar(y[ev['idx']], ev[k][e].argmax(1)) for e in range(len(eps))]; te=[uar(y[et['idx']], et[k][e].argmax(1)) for e in range(len(eps))]
    s=int(np.argmax(va)); b=int(np.argmax(te))
    out[k]=dict(sel_epoch=int(eps[s]), val_at_sel=round(va[s],4), test_at_sel=round(te[s],4), test_last=round(te[-1],4), best_test_epoch=int(eps[b]), test_best=round(te[b],4), test_by_epoch=[round(x,4) for x in te])
P = pd.read_csv('/root/aver/results/r4_vith/preds.csv', dtype={'clip':str,'actor':str}); P=P[(P.dataset=='CREMA-D')&(P.fold==0)&(P.seed<3)]
main={m: round(float(np.mean([uar(g.label.to_numpy(), g.pred.to_numpy()) for _,g in P[P.method==m].groupby('seed')])),4) for m in ('UA','UV','F1','F4')}
out['main_pipeline_fold0_test']=main; out['n_test']=int(len(et['idx']))
json.dump(out, open('/root/aver/m3/run/m3_uar_interim.json','w'), indent=1); print(json.dumps(out, indent=1))
