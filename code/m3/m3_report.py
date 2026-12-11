# M3 report: UAR, gap, unimodal and fusion terms on CREMA-D fold-0 test clips; side-by-side with the main pipeline (cached v3 features, ViT-H)
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/prep'); import lab_stats as L
RUN = sys.argv[1] if len(sys.argv) > 1 else '/root/aver/m3/run'
CL = ['anger', 'disgust', 'fear', 'happy', 'neutral', 'sad']
meta = pd.read_csv('/root/aver/work/metadata.csv', dtype={'actor': str}); meta = meta[meta.dataset == 'CREMA-D'].reset_index(drop=True)
y = meta.label.map({c: i for i, c in enumerate(CL)}).to_numpy()
H = pd.read_csv('/root/aver/work/human_reliance_cremad.csv', dtype={'clip': str, 'actor': str})
pA = 0.5 * ((H.r_AV - H.r_V) + (H.r_A - 1 / 6)); pV = 0.5 * ((H.r_AV - H.r_A) + (H.r_V - 1 / 6))
H['rho_hs'] = L.rho_model(pA.to_numpy(), pV.to_numpy()); H = H.set_index('clip')
def uar(t, p): return float(np.mean([np.mean(p[t == c] == c) for c in range(len(CL)) if np.any(t == c)]))
def boot(z, act, B=10000, seed=0):
    ok = ~np.isnan(z); z = z[ok]; a = act[ok]; u, inv = np.unique(a, return_inverse=True)
    S = np.bincount(inv, weights=z, minlength=len(u)); N = np.bincount(inv, minlength=len(u)).astype(float)
    W = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(float); m = (W @ S) / (W @ N)
    return float(z.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975)), int(ok.sum())
ev, et = np.load(f'{RUN}/eval_val.npz'), np.load(f'{RUN}/eval_test.npz'); eps = list(et['eps']); iv, it = ev['idx'], et['idx']
R = {'epochs_evaluated': [int(e) for e in eps]}
for k in ('uv', 'f1_av'):
    va = [uar(y[iv], ev[k][e].argmax(1)) for e in range(len(eps))]; te = [uar(y[it], et[k][e].argmax(1)) for e in range(len(eps))]
    s = int(np.argmax(va)); b = int(np.argmax(te))
    R[k] = dict(val_by_epoch=va, test_by_epoch=te, sel_epoch=int(eps[s]), test_at_sel=te[s], test_last=te[-1], best_test_epoch=int(eps[b]), test_best=te[b])
f4 = np.load(f'{RUN}/f4_test.npz'); assert (f4['idx'] == it).all()
import re; seeds = sorted({int(re.search(r'_s(\d+)$', k).group(1)) for k in f4.files if re.search(r'_s(\d+)$', k)})
yt = y[it]; tgt = lambda P: P[np.arange(len(yt)), yt]
R['f4'] = dict(test_by_seed=[uar(yt, f4[f'f4_av_s{s}'].argmax(1)) for s in seeds], ua_test_by_seed=[uar(yt, f4[f'ua_s{s}'].argmax(1)) for s in seeds], mean_g=float(np.mean([f4[f'g_s{s}'].mean() for s in seeds])), uv_epoch=int(f4['ep_sel']))
R['f4']['test_mean'] = float(np.mean(R['f4']['test_by_seed'])); R['f4']['test_pooled_probs'] = uar(yt, np.mean([f4[f'f4_av_s{s}'] for s in seeds], 0).argmax(1))
# reliance scores (clip level)
e1 = eps.index(R['f1_av']['sel_epoch']); eu = eps.index(R['uv']['sel_epoch'])
rm_f1 = L.rho_model(*L.shapley_2(tgt(et['f1_av'][e1]), tgt(et['f1_a'][e1]), tgt(et['f1_v'][e1]), tgt(et['f1_0'][e1])))
rm_f4 = np.nanmean(np.stack([L.rho_model(*L.shapley_2(tgt(f4[f'f4_av_s{s}']), tgt(f4[f'f4_a_s{s}']), tgt(f4[f'f4_v_s{s}']), tgt(f4[f'f4_0_s{s}']))) for s in seeds]), 0)
pua = np.mean([tgt(f4[f'ua_s{s}']) for s in seeds], 0); puv = tgt(et['uv'][eu]); ri = pua / (pua + puv)
clips = meta['clip'].to_numpy()[it]; act = meta.actor.to_numpy()[it]; hs = H.loc[clips, 'rho_hs'].to_numpy(); rh = H.loc[clips, 'rho_h'].to_numpy()
def terms(rm):
    ok = ~np.isnan(rm) & ~np.isnan(hs)
    return dict(gap=boot(np.where(ok, rm - hs, np.nan), act), unimodal=boot(np.where(ok, ri - rh, np.nan), act), fusion=boot(np.where(ok, rm - ri, np.nan), act), n_undefined_rho_m=int(np.isnan(rm).sum()))
R['m3_terms'] = {'F1': terms(rm_f1), 'F4': terms(rm_f4)}; R['m3_mean_rho_info'] = float(np.nanmean(ri))
# main pipeline, same clips (cached v3 features, 3 seeds)
P = pd.read_csv('/root/aver/results/r4_vith/preds.csv', dtype={'clip': str, 'actor': str}); P = P[(P.dataset == 'CREMA-D') & (P.fold == 0) & (P.seed < 3) & P["clip"].isin(set(clips))]
P['rm'] = L.rho_model(*L.shapley_2(P.p_av.to_numpy(), P.p_a.to_numpy(), P.p_v.to_numpy(), P.p_0.to_numpy()))
main = {}
for m in ('UA', 'UV', 'F1', 'F4'):
    q = P[P.method == m]; main[m] = dict(test_uar_mean_seeds=float(np.mean([uar(g.label.to_numpy(), g.pred.to_numpy()) for _, g in q.groupby('seed')])))
uni = P[P.method.isin(['UA', 'UV'])].groupby(['method', 'clip']).p_av.mean().unstack(0); ri0 = (uni.UA / (uni.UA + uni.UV)).reindex(clips).to_numpy()
for m in ('F1', 'F4'):
    rm0 = P[P.method == m].groupby('clip').rm.mean().reindex(clips).to_numpy(); ok = ~np.isnan(rm0) & ~np.isnan(hs)
    main[m].update(gap=boot(np.where(ok, rm0 - hs, np.nan), act), unimodal=boot(np.where(ok, ri0 - rh, np.nan), act), fusion=boot(np.where(ok, rm0 - ri0, np.nan), act))
R['main_pipeline_same_clips'] = main; R['n_test_clips'] = int(len(it)); R['n_test_actors'] = int(len(np.unique(act)))
json.dump(R, open(f'{RUN}/m3_report.json', 'w'), indent=1)
pd.DataFrame(dict(clip=clips, actor=act, rho_m_F1=rm_f1, rho_m_F4=rm_f4, rho_info=ri, rho_h=rh, rho_hs=hs)).to_csv(f'{RUN}/m3_clip_scores.csv', index=False)
print(json.dumps({k: v for k, v in R.items() if k not in ('uv', 'f1_av')}, indent=1))
print('UV', {k: R['uv'][k] for k in ('sel_epoch', 'test_at_sel', 'test_last', 'best_test_epoch', 'test_best')})
print('F1', {k: R['f1_av'][k] for k in ('sel_epoch', 'test_at_sel', 'test_last', 'best_test_epoch', 'test_best')})
