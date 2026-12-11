# halve disk use of saved per-epoch heads (fp32 -> fp16); skips files younger than 2 min
import glob, os, time, torch
for f in sorted(glob.glob('/root/aver/m3/run/heads_ep*.pt')):
    if time.time() - os.path.getmtime(f) < 120: continue
    s = torch.load(f, map_location='cpu')
    if all(v.dtype == torch.float16 for d in s.values() for v in d.values() if v.is_floating_point()): continue
    s = {k: {n: (v.half() if v.is_floating_point() else v) for n, v in d.items()} for k, d in s.items()}
    torch.save(s, f + '.tmp'); os.replace(f + '.tmp', f); print('fp16', f, os.path.getsize(f), flush=True)
