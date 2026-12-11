import sys,numpy as np,pandas as pd
sys.path.insert(0,'/root/prep'); import lab_stats as L
exec(open('/root/prep/r4_extra.py').read().split("def f1(")[0])
rows=[]
for tag,d,ds,H in SET:
    p=pd.read_csv(f'{R}/results/{d}/preds.csv',dtype={'actor':str,'clip':str}); p=p[p.dataset==ds].copy()
    pa,pv=L.shapley_2(p.p_av.to_numpy(),p.p_a.to_numpy(),p.p_v.to_numpy(),p.p_0.to_numpy()); p['rm']=L.rho_model(pa,pv)
    uni=p[p.method.isin(['UA','UV'])].groupby(['method','clip']).p_av.mean().unstack(0); uni['ri']=uni.UA/(uni.UA+uni.UV)
    per=p[~p.method.isin(['UA','UV'])].groupby(['method','clip'],as_index=False).rm.mean().merge(uni[['ri']].reset_index(),on='clip').merge(H[['clip','rho_h','rho_hs','actor']],on='clip')
    ui=uni.reset_index().merge(H[['clip','rho_h','actor']],on='clip'); u_all=np.mean(ui.ri-ui.rho_h)
    for m,q in per.groupby('method'):
        ok=q.rm.notna()&q.rho_hs.notna(); q=q[ok]
        u=np.mean(q.ri-q.rho_h); f=np.mean(q.rm-q.ri); h=np.mean(q.rho_h-q.rho_hs); D=np.mean(q.rm-q.rho_hs)
        a=q.actor.to_numpy(); ci=L.cluster_bootstrap(lambda z: float(np.nanmean(z)),a,2000,0,z=(q.rm-q.ri).to_numpy())
        rows.append(dict(setting=tag,method=m,uni_all=u_all,uni_r=u,fus_r=f,fus_lo=ci[1],fus_hi=ci[2],hum_r=h,delta=D,chk=u+f+h-D))
T=pd.DataFrame(rows); T.to_csv(f'{R}/work/r4_decomp.csv',index=False)
O=['CREMA-D H','RAV cross H','RAV in H','CREMA-D L','RAV cross L']
pd.set_option('display.width',250)
for c in ['uni_r','fus_r','fus_lo','fus_hi','hum_r','delta']:
    print(c); print(T.pivot(index='method',columns='setting',values=c)[O].loc[['F1','F2','F3','F4','F5','F6','F7','F8','F9','F4c','A4','A5','A7','A8']].round(3).to_string())
print('uni_all', T.groupby('setting').uni_all.first().round(3).to_dict(), 'max chk', T.chk.abs().max())
