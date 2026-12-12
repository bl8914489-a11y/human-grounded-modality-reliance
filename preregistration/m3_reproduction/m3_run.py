# M3: reproduce the video protocol of [1] (per-epoch random cropping + on-the-fly frozen ViT-H
# encoding + attentive probe over all 8x4608 tokens) on CREMA-D fold 0, and report UV, F1, F4 UAR and gaps.
# Phases: train (resumable, time-budgeted) -> eval (val/test, 3 views, all epoch checkpoints) -> f4 -> report
import argparse, json, os, sys, time, importlib.util, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/root/aver/code/vjepa-for-fer')
spec = importlib.util.spec_from_file_location('x5b', '/root/prep/05b_extract_views.py'); x5b = importlib.util.module_from_spec(spec); spec.loader.exec_module(x5b)
spec = importlib.util.spec_from_file_location('lab', '/root/prep/06_fusion_lab.py'); lab = importlib.util.module_from_spec(spec); spec.loader.exec_module(lab)
import src.models.vision_transformer as vit
from src.models.attentive_pooler import AttentiveClassifier, AttentivePooler
from torchvision.transforms import v2 as T2
CL = lab.CLASSES; C = len(CL); DEV = torch.device('cuda'); RES = 384; NSEG = 8; D = 1280
OUT = '/root/aver/m3/run'; os.makedirs(OUT, exist_ok=True)
def log(*a):
    s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True); open(f'{OUT}/log.txt', 'a').write(s + '\n')

# ---------------- data ----------------
meta = pd.read_csv('/root/aver/work/metadata.csv', dtype={'actor': str}); meta = meta[meta.dataset == 'CREMA-D'].reset_index(drop=True)
y_all = meta.label.map({c: i for i, c in enumerate(CL)}).to_numpy()
sp = json.load(open('/root/aver/work/splits.json'))['CREMA-D'][0]
def ids(k): return np.where(meta.actor.isin(set(map(str, sp[k]))))[0]
TR, VA, TE = ids('train'), ids('val'), ids('test')
za = np.load('/root/aver/feats/CREMA-D_audio.npz', allow_pickle=True); assert (za['clips'] == meta['clip'].to_numpy()).all()
XA = torch.tensor(za['X'], dtype=torch.float32, device=DEV)
mu_a = XA[TR].mean((0, 1), keepdim=True); sd_a = XA[TR].std((0, 1), keepdim=True) + 1e-5; XA = (XA - mu_a) / sd_a
Y = torch.tensor(y_all, device=DEV)

def make_loader(idx, shuffle, seed, workers=12):
    g = torch.Generator(); g.manual_seed(seed)
    order = idx[torch.randperm(len(idx), generator=g).numpy()] if shuffle else idx
    return torch.utils.data.DataLoader(x5b.DS(meta['video'].tolist(), order, int(round(RES * 256 / 224)), NSEG), batch_size=None, shuffle=False, num_workers=workers, prefetch_factor=4)

# ---------------- encoder + augmentation ----------------
def load_encoder():
    enc = vit.vit_huge(img_size=RES, patch_size=16, num_frames=16, tubelet_size=2, uniform_power=True, use_sdpa=True, use_SiLU=False, tight_SiLU=False)
    ck = torch.load('/root/aver/weights/vith16-384.pth.tar', map_location='cpu'); sd = ck.get('target_encoder') or ck.get('encoder')
    msg = enc.load_state_dict({k.replace('module.', '').replace('backbone.', ''): v for k, v in sd.items()}, strict=False); assert not [k for k in msg.missing_keys if k != 'pos_embed']
    for p in enc.parameters(): p.requires_grad_(False)
    return enc.to(DEV).eval()
MEAN = x5b.MEAN.to(DEV); STD = x5b.STD.to(DEV)
RA = T2.RandAugment(num_ops=4, magnitude=7); RE = T2.RandomErasing(p=0.25, value=0)
def rrc_box(H, W, rng):
    area = H * W
    for _ in range(10):
        s = rng.uniform(0.08, 1.0); r = np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
        w = int(round(np.sqrt(area * s * r))); h = int(round(np.sqrt(area * s / r)))
        if 0 < w <= W and 0 < h <= H: return int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1)), h, w
    s = min(H, W); return (H - s) // 2, (W - s) // 2, s, s
def train_views(fr, rng):  # fr (S,16,H,W,3) uint8 on GPU -> (S,3,16,R,R), independent augmentation per segment as in [1]
    S, Tn, H, W, _ = fr.shape; out = []
    for s in range(S):
        y0, x0, h, w = rrc_box(H, W, rng)
        x = fr[s, :, y0:y0 + h, x0:x0 + w].permute(0, 3, 1, 2)  # (T,3,h,w) uint8
        x = F.interpolate(x.float(), size=(RES, RES), mode='bilinear', align_corners=False).round().clamp(0, 255).to(torch.uint8)
        x = RA(x)  # same random ops for all frames of the segment
        x = (x.float() / 255.).permute(1, 0, 2, 3)  # (3,T,R,R)
        x = (x - MEAN[0]) / STD[0]
        x = RE(x.reshape(3 * Tn, RES, RES)).reshape(3, Tn, RES, RES)
        out.append(x)
    return torch.stack(out)
def eval_views(fr):  # 3 spatial views (start/centre/end along the long side), as EvalVideoTransform of [1]
    S, Tn, H, W, _ = fr.shape; out = []
    for v in ('E0', 'E1', 'E2'):
        y0, x0, h, w, _ = x5b.view_box(v, H, W, RES, 'x')
        x = fr[:, :, y0:y0 + h, x0:x0 + w].permute(0, 4, 1, 2, 3).float() / 255.
        x = F.interpolate(x.reshape(S, 3 * Tn, h, w), size=(RES, RES), mode='bilinear', align_corners=False).reshape(S, 3, Tn, RES, RES)
        out.append((x - MEAN) / STD)
    return torch.stack(out)  # (3,S,3,T,R,R)
def encode(enc, x, bs=8):  # x (S,3,T,R,R) -> (S*4608, D) bf16
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        z = torch.cat([enc(x[i:i + bs]) for i in range(0, len(x), bs)])
    return z.reshape(-1, z.shape[-1]).to(torch.bfloat16)

# ---------------- heads ----------------
class F1Concat(nn.Module):  # joint concatenation: full-token video pooler (as [1]) + our audio pooler
    def __init__(s):
        super().__init__()
        s.pv = AttentivePooler(num_queries=1, embed_dim=D, num_heads=16, depth=1, complete_block=True)
        s.vproj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256))
        s.ea = lab.SeqEnc(1024, 256); s.head = lab.mlp_head(512, 256)
    def hv(s, xv): return s.vproj(s.pv(xv).squeeze(1))
    def forward(s, xa, xv=None, hv=None):
        return s.head(torch.cat([s.ea(xa), s.hv(xv) if hv is None else hv], -1))
def uv_head(): return AttentiveClassifier(embed_dim=D, num_heads=16, depth=1, num_classes=C)
def uv_pool(m, xv): return m.pooler(xv).squeeze(1)  # (B,1280) representation used by the gate
def uv_logits_from_h(m, h): return m.linear(h)

# ---------------- phase: train ----------------
def phase_train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    enc = load_encoder(); uv = uv_head().to(DEV); f1 = F1Concat().to(DEV)
    opt = torch.optim.AdamW(list(uv.parameters()) + list(f1.parameters()), lr=1e-3, weight_decay=0.01)
    n_tr = len(TR) if not a.limit else a.limit
    steps_per_ep = (n_tr + a.bs - 1) // a.bs; total = steps_per_ep * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + np.cos(np.pi * min(t, total) / total)))
    ep0, mtok, ntok = 0, torch.zeros(D, device=DEV, dtype=torch.float64), 0
    ck = f'{OUT}/state.pt'
    if os.path.exists(ck):
        st = torch.load(ck, map_location='cpu', weights_only=False)
        uv.load_state_dict(st['uv']); f1.load_state_dict(st['f1']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        ep0 = st['epoch']; mtok = st['mtok'].to(DEV); ntok = st['ntok']; log('resume from epoch', ep0)
    t_start = time.time(); ep_times = []
    for ep in range(ep0, a.epochs):
        if ep_times and (time.time() - t_start) + np.mean(ep_times) > a.budget_h * 3600:
            log(f'time budget reached before epoch {ep + 1}; stopping (resumable)'); break
        te = time.time(); rng = np.random.default_rng(1000 * a.seed + ep)
        uv.train(); f1.train(); idx = TR if not a.limit else TR[:a.limit]
        dl = make_loader(idx, True, 1000 * a.seed + ep); buf = []; nstep = 0; la = lf = 0.
        for k, (i, fr, nf) in enumerate(dl):
            if fr is None: continue
            buf.append((int(i), fr))
            if len(buf) < a.bs and k < len(idx) - 1: continue
            xs = torch.stack([encode(enc, train_views(f.to(DEV, non_blocking=True), rng)) for _, f in buf])  # (B,36864,D)
            bi = torch.tensor([j for j, _ in buf], device=DEV); buf = []
            if ep == 0:
                mtok += xs.double().sum((0, 1)); ntok += xs.shape[0] * xs.shape[1]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                l1 = F.cross_entropy(uv(xs), Y[bi]); l2 = F.cross_entropy(f1(XA[bi], xs), Y[bi])
            opt.zero_grad(set_to_none=True); (l1 + l2).backward(); opt.step(); sched.step(); nstep += 1
            la += l1.item(); lf += l2.item()
            if nstep % int(os.environ.get("LOGEVERY", 200)) == 0: log(f'ep {ep + 1} step {nstep}/{steps_per_ep} lossUV {la / nstep:.3f} lossF1 {lf / nstep:.3f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - te) / 60:.1f} min')
        ep_times.append(time.time() - te)
        torch.save({'uv': uv.state_dict(), 'f1': f1.state_dict()}, f'{OUT}/heads_ep{ep + 1:02d}.pt')
        torch.save({'uv': uv.state_dict(), 'f1': f1.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': ep + 1, 'mtok': mtok, 'ntok': ntok}, ck)
        log(f'epoch {ep + 1}/{a.epochs} done in {ep_times[-1] / 3600:.2f} h; lossUV {la / max(nstep, 1):.3f} lossF1 {lf / max(nstep, 1):.3f}')

# ---------------- phase: eval (val + test, 3 views, every saved epoch) ----------------
@torch.no_grad()
def phase_eval(a):
    enc = load_encoder(); st = torch.load(f'{OUT}/state.pt', map_location='cpu', weights_only=False)
    mean_tok = (st['mtok'] / st['ntok']).float().to(DEV)
    eps = sorted(int(f[8:10]) for f in os.listdir(OUT) if f.startswith('heads_ep'))
    H = []
    for e in eps:
        s = torch.load(f'{OUT}/heads_ep{e:02d}.pt', map_location='cpu'); u = uv_head().to(DEV).eval(); u.load_state_dict(s['uv']); f = F1Concat().to(DEV).eval(); f.load_state_dict(s['f1']); H.append((u, f))
    mtok_seq = mean_tok.to(torch.bfloat16).expand(1, NSEG * (RES // 16) ** 2, D)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        hv_mean = [f.hv(mtok_seq).float() for _, f in H]; huv_mean = [uv_pool(u, mtok_seq).float() for u, _ in H]
    for split, idx in (('val', VA), ('test', TE)):
        if a.limit: idx = idx[:a.limit]
        N = len(idx); E = len(eps)
        P = {k: np.zeros((E, N, C), np.float32) for k in ('uv', 'f1_av', 'f1_v', 'f1_a', 'f1_0')}
        HUV = np.zeros((E, N, 3, D), np.float16)
        dl = make_loader(idx, False, 0); pos = {int(j): n for n, j in enumerate(idx)}; t0 = time.time()
        for k, (i, fr, nf) in enumerate(dl):
            if fr is None: continue
            n = pos[int(i)]; xv = eval_views(fr.to(DEV)); xs = torch.stack([encode(enc, xv[v]) for v in range(3)])  # (3,36864,D)
            xa = XA[int(i)][None].expand(3, -1, -1); x0 = torch.zeros_like(xa)
            for ei, (u, f) in enumerate(H):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    h = uv_pool(u, xs).float(); P['uv'][ei, n] = uv_logits_from_h(u, h).float().softmax(-1).mean(0).cpu().numpy(); HUV[ei, n] = h.cpu().numpy()
                    hv = f.hv(xs).float()
                    P['f1_av'][ei, n] = f(xa, hv=hv).float().softmax(-1).mean(0).cpu().numpy()
                    P['f1_v'][ei, n] = f(x0, hv=hv).float().softmax(-1).mean(0).cpu().numpy()
                    P['f1_a'][ei, n] = f(xa[:1], hv=hv_mean[ei]).float().softmax(-1)[0].cpu().numpy()
                    P['f1_0'][ei, n] = f(x0[:1], hv=hv_mean[ei]).float().softmax(-1)[0].cpu().numpy()
            if k % 200 == 0: log(f'eval {split} {k}/{N} {(time.time() - t0) / 60:.1f} min')
        np.savez(f'{OUT}/eval_{split}.npz', idx=idx, eps=np.array(eps), **P); np.save(f'{OUT}/huv_{split}.npy', HUV)
        np.save(f'{OUT}/huv_mean.npy', torch.stack(huv_mean).cpu().numpy())
        log(f'eval {split} done; UV UAR by epoch:', [round(lab.uar_t(y_all[idx], P['uv'][e].argmax(1)), 4) for e in range(E)])

# ---------------- phase: f4 (two-stage gate on frozen UA and the val-selected UV) ----------------
def train_ua(seed):
    torch.manual_seed(seed); m = lab.Uni(1024).to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    best, bst, bad = -1, None, 0; tr = torch.tensor(TR, device=DEV)
    for ep in range(60):
        m.train(); perm = tr[torch.randperm(len(tr), device=DEV)]
        for b in range(0, len(perm), 128):
            j = perm[b:b + 128]; opt.zero_grad(); F.cross_entropy(m(XA[j])[0], Y[j]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): u = lab.uar_t(y_all[VA], m(XA[VA])[0].argmax(-1).cpu().numpy())
        if u > best: best, bst, bad = u, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 10: break
    m.load_state_dict(bst); m.eval(); [p.requires_grad_(False) for p in m.parameters()]; return m
class Gate(nn.Module):
    def __init__(s, da=256, dv=D, d=256):
        super().__init__(); s.PA, s.PV = nn.Linear(da, d), nn.Linear(dv, d)
        s.g = nn.Sequential(nn.Linear(da + dv, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1)); s.cls = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, C))
    def forward(s, ha, hv):
        g = torch.sigmoid(s.g(torch.cat([ha, hv], -1))); return s.cls(g * s.PA(ha) + (1 - g) * s.PV(hv)), g.squeeze(-1)
def phase_f4(a):
    ev = np.load(f'{OUT}/eval_val.npz'); eps = ev['eps']
    uv_val = [lab.uar_t(y_all[ev['idx']], ev['uv'][e].argmax(1)) for e in range(len(eps))]; e_sel = int(np.argmax(uv_val)); ep_sel = int(eps[e_sel])
    log('UV selected epoch (val UAR, 3 views):', ep_sel, round(uv_val[e_sel], 4))
    cache = f'{OUT}/huv_train_ep{ep_sel:02d}.npy'
    if not os.path.exists(cache):
        enc = load_encoder(); s = torch.load(f'{OUT}/heads_ep{ep_sel:02d}.pt', map_location='cpu'); u = uv_head().to(DEV).eval(); u.load_state_dict(s['uv'])
        idx = TR if not a.limit else TR[:a.limit]; Hc = np.zeros((a.k_views, len(idx), D), np.float16); pos = {int(j): n for n, j in enumerate(idx)}
        for v in range(a.k_views):
            rng = np.random.default_rng(777 + v); t0 = time.time()
            for k, (i, fr, nf) in enumerate(make_loader(idx, False, 0)):
                if fr is None: continue
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    Hc[v, pos[int(i)]] = uv_pool(u, encode(enc, train_views(fr.to(DEV), rng))[None]).float().cpu().numpy()
                if k % 500 == 0: log(f'f4 cache view {v + 1}/{a.k_views} {k}/{len(idx)} {(time.time() - t0) / 60:.1f} min')
        np.save(cache, Hc); del enc
    Hc = torch.tensor(np.load(cache), dtype=torch.float32, device=DEV)
    hv_val = torch.tensor(np.load(f'{OUT}/huv_val.npy')[e_sel], dtype=torch.float32, device=DEV); hv_te = torch.tensor(np.load(f'{OUT}/huv_test.npy')[e_sel], dtype=torch.float32, device=DEV)
    hv_mean = torch.tensor(np.load(f'{OUT}/huv_mean.npy')[e_sel], dtype=torch.float32, device=DEV)
    te_idx = np.load(f'{OUT}/eval_test.npz')['idx']; va_idx = ev['idx']; tr_idx = TR if not a.limit else TR[:a.limit]
    out = {}
    for seed in range(3):
        ua = train_ua(seed)
        with torch.no_grad():
            ha = ua(XA)[1]; ha0 = ua(torch.zeros_like(XA[:1]))[1]
        torch.manual_seed(seed); g = Gate().to(DEV); opt = torch.optim.AdamW(g.parameters(), lr=1e-3, weight_decay=1e-2)
        tr = torch.tensor(tr_idx, device=DEV); best, bst, bad = -1, None, 0
        def pred(hv3, idx):  # average class probabilities over the 3 test views
            return torch.stack([g(ha[idx], hv3[:, v])[0].softmax(-1) for v in range(3)]).mean(0)
        for ep in range(60):
            g.train(); perm = torch.randperm(len(tr), device=DEV)
            for b in range(0, len(perm), 128):
                j = perm[b:b + 128]; vsel = torch.randint(0, Hc.shape[0], (len(j),), device=DEV)
                opt.zero_grad(); F.cross_entropy(g(ha[tr[j]], Hc[vsel, j])[0], Y[tr[j]]).backward(); opt.step()
            g.eval()
            with torch.no_grad(): u = lab.uar_t(y_all[va_idx], pred(hv_val, torch.tensor(va_idx, device=DEV)).argmax(-1).cpu().numpy())
            if u > best: best, bst, bad = u, {k: v.clone() for k, v in g.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 10: break
        g.load_state_dict(bst); g.eval(); ti = torch.tensor(te_idx, device=DEV)
        with torch.no_grad():
            p_av = pred(hv_te, ti)
            p_v = torch.stack([g(ha0.expand(len(ti), -1), hv_te[:, v])[0].softmax(-1) for v in range(3)]).mean(0)
            p_a = g(ha[ti], hv_mean.expand(len(ti), -1))[0].softmax(-1); p_0 = g(ha0.expand(len(ti), -1), hv_mean.expand(len(ti), -1))[0].softmax(-1)
            gte = torch.stack([g(ha[ti], hv_te[:, v])[1] for v in range(3)]).mean(0)
            ua_p = ua(XA[ti])[0].softmax(-1)
        out[seed] = {k: v.cpu().numpy() for k, v in dict(f4_av=p_av, f4_v=p_v, f4_a=p_a, f4_0=p_0, g=gte, ua=ua_p).items()}
        log(f'F4 seed {seed}: val UAR {best:.4f} test UAR {lab.uar_t(y_all[te_idx], out[seed]["f4_av"].argmax(1)):.4f} mean g {out[seed]["g"].mean():.3f}')
    np.savez(f'{OUT}/f4_test.npz', idx=te_idx, ep_sel=ep_sel, **{f'{k}_s{s}': v for s, d in out.items() for k, v in d.items()})

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('phase'); ap.add_argument('--epochs', type=int, default=20); ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--budget-h', type=float, default=1e9); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--k-views', type=int, default=2)
    a = ap.parse_args()
    if a.limit: OUT = OUT + '_smoke'; os.makedirs(OUT, exist_ok=True)
    globals()['OUT'] = OUT
    log('start', a.phase, vars(a))
    {'train': phase_train, 'eval': phase_eval, 'f4': phase_f4}[a.phase](a)
    log('end', a.phase)
