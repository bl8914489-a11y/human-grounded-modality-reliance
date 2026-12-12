# M3 pilot: measure cost of reproducing [1] (per-epoch re-crop + on-the-fly ViT-H encoding + full-token attentive probe)
import sys, time, json, numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, '/root/prep'); sys.path.insert(0, '/root/aver/code/vjepa-for-fer')
import importlib.util
spec = importlib.util.spec_from_file_location('x5b', '/root/prep/05b_extract_views.py'); x5b = importlib.util.module_from_spec(spec); spec.loader.exec_module(x5b)
import src.models.vision_transformer as vit
from src.models.attentive_pooler import AttentiveClassifier
torch.manual_seed(0); np.random.seed(0)
dev = torch.device('cuda'); RES = 384; NSEG = 8
meta = pd.read_csv('/root/aver/work/metadata.csv', dtype={'actor': str}); meta = meta[meta.dataset == 'CREMA-D'].reset_index(drop=True)
sp = json.load(open('/root/aver/work/splits.json'))['CREMA-D'][0]
tr_act = set(map(str, sp['train'])); n_tr = int(meta.actor.isin(tr_act).sum()); n_va = int(meta.actor.isin(set(map(str, sp['val']))).sum()); n_te = int(meta.actor.isin(set(map(str, sp['test']))).sum())
print('fold0 clips train/val/test', n_tr, n_va, n_te, flush=True)
NV = int(sys.argv[1]) if len(sys.argv) > 1 else 48
idx = np.where(meta.actor.isin(tr_act))[0][:NV]
enc = vit.vit_huge(img_size=RES, patch_size=16, num_frames=16, tubelet_size=2, uniform_power=True, use_sdpa=True, use_SiLU=False, tight_SiLU=False)
ck = torch.load('/root/aver/weights/vith16-384.pth.tar', map_location='cpu'); sd = ck.get('target_encoder') or ck.get('encoder')
print(enc.load_state_dict({k.replace('module.', '').replace('backbone.', ''): v for k, v in sd.items()}, strict=False), flush=True)
enc = enc.to(dev).eval()
mean = x5b.MEAN.to(dev); std = x5b.STD.to(dev)
dl = torch.utils.data.DataLoader(x5b.DS(meta['video'].tolist(), idx, int(round(RES * 256 / 224)), NSEG), batch_size=None, shuffle=False, num_workers=12, prefetch_factor=4)
def rrc(fr):  # random resized crop per video (same box for all frames), GPU
    H, W = fr.shape[2], fr.shape[3]; area = H * W
    for _ in range(10):
        s = np.random.uniform(0.08, 1.0); r = np.exp(np.random.uniform(np.log(3/4), np.log(4/3)))
        w = int(round(np.sqrt(area * s * r))); h = int(round(np.sqrt(area * s / r)))
        if 0 < w <= W and 0 < h <= H:
            y0 = np.random.randint(0, H - h + 1); x0 = np.random.randint(0, W - w + 1); break
    else:
        h = w = min(H, W); y0 = (H - h) // 2; x0 = (W - w) // 2
    x = fr[:, :, y0:y0+h, x0:x0+w].permute(0, 4, 1, 2, 3).float() / 255.  # (S,3,T,h,w)
    S, C, T = x.shape[:3]
    x = F.interpolate(x.reshape(S, C * T, h, w), size=(RES, RES), mode='bilinear', align_corners=False).reshape(S, C, T, RES, RES)
    return (x - mean) / std
def views3(fr):  # eval: short side -> RES, 3 square crops along long side
    S, T, H, W, _ = fr.shape; out = []
    for v in ('E0', 'E1', 'E2'):
        y0, x0, h, w, _ = x5b.view_box(v, H, W, RES, 'x')
        x = fr[:, :, y0:y0+h, x0:x0+w].permute(0, 4, 1, 2, 3).float() / 255.
        x = F.interpolate(x.reshape(S, 3 * T, h, w), size=(RES, RES), mode='bilinear', align_corners=False).reshape(S, 3, T, RES, RES)
        out.append((x - mean) / std)
    return torch.cat(out)  # (3S,3,T,R,R)
def encode(x, bs=8):
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        return torch.cat([enc(x[i:i+bs]) for i in range(0, len(x), bs)])
res = {'n_videos': NV}
# --- decode only
t0 = time.time(); frames = []
for n, (i, fr, nf) in enumerate(dl):
    if fr is not None: frames.append(fr)
res['decode_s_per_video'] = (time.time() - t0) / len(frames); print('decode s/video', res['decode_s_per_video'], flush=True)
# --- train-mode encode (8 segments, random crop)
for fr in frames[:2]: encode(rrc(fr.to(dev)))
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
for fr in frames: z = encode(rrc(fr.to(dev)))
torch.cuda.synchronize(); res['train_encode_s_per_video'] = (time.time() - t0) / len(frames); res['tokens_per_video'] = int(z.shape[0] * z.shape[1]); res['encode_peak_GB'] = torch.cuda.max_memory_allocated() / 1e9
print('train encode s/video', res['train_encode_s_per_video'], 'tokens', res['tokens_per_video'], flush=True)
# --- eval-mode encode (8 segments x 3 views)
torch.cuda.synchronize(); t0 = time.time()
for fr in frames[:16]: z3 = encode(views3(fr.to(dev)))
torch.cuda.synchronize(); res['eval_encode_s_per_video'] = (time.time() - t0) / 16; print('eval encode s/video', res['eval_encode_s_per_video'], flush=True)
# --- full-token attentive probe, batch 4 (as in [1]); forward+backward, bf16 autocast
clf = AttentiveClassifier(embed_dim=1280, num_heads=16, depth=1, num_classes=6).to(dev)
opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=0.01)
for B in (4, 16):
    toks = torch.randn(B, res['tokens_per_video'], 1280, device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    for _ in range(5):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = F.cross_entropy(clf(toks), torch.zeros(B, dtype=torch.long, device=dev))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); res[f'probe_B{B}_s_per_step'] = (time.time() - t0) / 5; res[f'probe_B{B}_peak_GB'] = torch.cuda.max_memory_allocated() / 1e9
    del toks
print(json.dumps(res, indent=1), flush=True)
ep_train_h = n_tr * max(res['train_encode_s_per_video'], res['decode_s_per_video']) / 3600
ep_eval_h = (n_va + n_te) * res['eval_encode_s_per_video'] / 3600
res.update(n_train=n_tr, n_val=n_va, n_test=n_te, est_train_h_per_epoch=ep_train_h, est_eval_h_per_epoch=ep_eval_h, est_fold_h_20ep_eval_each=20 * (ep_train_h + ep_eval_h), est_fold_h_20ep_eval_last=20 * ep_train_h + ep_eval_h)
print('ESTIMATE', json.dumps(res, indent=1), flush=True)
json.dump(res, open('/root/aver/m3/pilot_m3_result.json', 'w'), indent=1)
