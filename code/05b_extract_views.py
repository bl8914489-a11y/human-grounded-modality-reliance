#!/usr/bin/env python3
"""05b_extract_views.py —— D0 修复用：多视角 + 多种空间/时间池化的冻结 V-JEPA 视频特征

和 05 的区别（对照 M1 代码 evals/video_classification_frozen_full_video 找出的差距）：
  1) 空间分辨率：一次前向同时输出多种池化（例如 4x4/8x8/12x12 网格），对比哪种够用；
  2) 数据增强：M1 训练时每轮随机裁剪（scale 0.3–1.0，宽高比 3/4–4/3，水平翻转）。
     冻结编码器下实时增强要 100+ GPU 小时，这里改为“预先缓存 K 个增强视角”：
       C  = 中心裁剪（测试/验证只用它，和第一、二轮一致）
       F  = C 的水平翻转
       R1 = 随机缩放裁剪（固定种子，可复现）；R2 = 随机缩放裁剪 + 翻转
       E0/E1/E2 = M1 测试时的 3 个空间视角（短边缩到 384，沿长边起/中/末取整高方块），只用于测试平均
  3) 段数：CREMA-D 片段约 2.5 s（49–132 帧），M1 的 8 段×(16帧×间隔4=64帧跨度) 起点只差 0–11 帧，几乎完全重复；
     默认改为 3 段（覆盖 ≤192 帧的全部内容），GPU 时间降到约 3/8。
输出（不分片，直接写 .npy memmap，断点续跑靠 *_done.npy）：
  {out}/{DS}_video_{VIEW}_g{k}t{tp}_X.npy  (N, nseg*(8/tp)*k*k, 1280) float16
  {out}/{DS}_video_clips.npy               (N,) 片段名（metadata 顺序）
用法：
  python3 05b_extract_views.py --dataset CREMA-D --work W --out F --repo R --ckpt CK --views C --pools 4x4,8x8,12x8
  pools 写法 kxtp：k=空间网格边长，tp=时间上合并的 tubelet 数（8 的约数；8=每段一个时间 token）
"""
import argparse, os, subprocess, sys, time, zlib
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)


def decode_full(path, short):
    """整帧解码，短边缩放到 short（保持宽高比；CREMA-D/RAVDESS 都是横屏）"""
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                         "-of", "csv=p=0", str(path)], capture_output=True, timeout=60)
    w0, h0 = [int(v) for v in pr.stdout.decode().strip().split(",")[:2]]
    if h0 <= w0:
        H = short; W = int(round(w0 * short / h0 / 2)) * 2
    else:
        W = short; H = int(round(h0 * short / w0 / 2)) * 2
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-"], capture_output=True, timeout=300)
    buf = np.frombuffer(r.stdout, np.uint8); n = buf.size // (H * W * 3)
    if n == 0:
        raise RuntimeError(f"解码失败 {path}: {r.stderr.decode()[:200]}")
    return buf[: n * H * W * 3].reshape(n, H, W, 3)


def clip_indices(n_frames, n_seg, fpc=16, step=4):
    span = fpc * step
    starts = np.linspace(0, max(n_frames - span, 0), n_seg).round().astype(int)
    return np.clip(starts[:, None] + np.arange(fpc)[None] * step, 0, n_frames - 1)


def view_box(view, H, W, crop, clip):
    """返回 (y0, x0, h, w, flip)。随机视角用 片段名+视角 做种子，可复现"""
    if view in ("C", "F"):
        return (H - crop) // 2, (W - crop) // 2, crop, crop, view == "F"
    if view in ("E0", "E1", "E2"):  # M1 测试 3 视角：短边缩到 crop，沿长边取 起/中/末 三个整高方块（EvalVideoTransform）
        side = min(H, W); Lw = int(round(max(H, W) * crop / side))
        st = int(round((int(view[1]) * ((Lw - crop) // 2)) * side / crop))
        return (0, st, side, side, False) if W >= H else (st, 0, side, side, False)
    rng = np.random.default_rng(zlib.crc32(f"{clip}|{view}".encode()))
    area = H * W
    for _ in range(10):  # torchvision RandomResizedCrop 同款逻辑，scale/ratio 与 M1 一致
        s = rng.uniform(0.3, 1.0); r = np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
        w = int(round(np.sqrt(area * s * r))); h = int(round(np.sqrt(area * s / r)))
        if 0 < w <= W and 0 < h <= H:
            return int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1)), h, w, view == "R2"
    return (H - crop) // 2, (W - crop) // 2, crop, crop, view == "R2"


class DS(torch.utils.data.Dataset):
    def __init__(s, paths, idx, short, nseg):
        s.paths, s.idx, s.short, s.nseg = paths, idx, short, nseg

    def __len__(s):
        return len(s.idx)

    def __getitem__(s, k):
        i = s.idx[k]
        try:
            fr = decode_full(s.paths[i], s.short)
            sel = clip_indices(len(fr), s.nseg)
            return i, torch.from_numpy(np.ascontiguousarray(fr[sel])), len(fr)  # (nseg,16,H,W,3) uint8
        except Exception as e:
            print(f"[跳过] {s.paths[i]}: {e}", flush=True)
            return i, None, 0


def main(a):
    dev = torch.device("cuda")
    meta = pd.read_csv(Path(a.work, "metadata.csv"), dtype={"actor": str})
    meta = meta[meta.dataset == a.dataset].reset_index(drop=True)
    if a.limit:
        meta = meta.head(a.limit)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sfx = "_smoke" if a.limit else ""
    N = len(meta); views = a.views.split(","); pools = [tuple(int(v) for v in p.split("x")) for p in a.pools.split(",")]
    g = a.res // 16
    T = {p: a.nseg * (8 // p[1]) * p[0] * p[0] for p in pools}
    np.save(out / f"{a.dataset}_video_clips{sfx}.npy", meta["clip"].to_numpy().astype(str))
    Dm = {"vit_huge": 1280, "vit_large": 1024}[a.arch]
    mm, done = {}, {}
    for v in views:
        for p in pools:
            f = out / f"{a.dataset}_video_{v}_g{p[0]}t{p[1]}{sfx}_X.npy"
            mm[v, p] = (np.lib.format.open_memmap(f, mode="r+") if f.exists() else
                        np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(N, T[p], Dm)))
        fd = out / f"{a.dataset}_video_{v}_{a.pools.replace(',', '+')}{sfx}_done.npy"
        done[v] = (fd, np.load(fd) if fd.exists() else np.zeros(N, bool))
    todo = np.where(~np.all([done[v][1] for v in views], 0))[0]
    print(f"[{a.dataset}] 视角 {views} 池化 {pools} token数 {T}；待处理 {len(todo)}/{N}", flush=True)

    sys.path.insert(0, a.repo)
    import src.models.vision_transformer as vit
    enc = getattr(vit, a.arch)(img_size=a.res, patch_size=16, num_frames=16, tubelet_size=2, uniform_power=True,
                               use_sdpa=True, use_SiLU=False, tight_SiLU=False)
    ck = torch.load(a.ckpt, map_location="cpu")
    sd = ck.get("target_encoder") or ck.get("encoder")
    msg = enc.load_state_dict({k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}, strict=False)
    print("权重加载:", msg); assert not [k for k in msg.missing_keys if k != "pos_embed"]
    enc = enc.to(dev).eval()
    mean, std = MEAN.to(dev), STD.to(dev)
    dl = torch.utils.data.DataLoader(DS(meta["video"].tolist(), todo, int(round(a.res * 256 / 224)), a.nseg),
                                     batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=4)
    t0 = time.time()
    for n, (i, fr, nf) in enumerate(dl):
        if fr is None:
            continue
        i = int(i); clip = meta["clip"][i]
        fr = fr.to(dev)  # (nseg,16,H,W,3)
        H, W = fr.shape[2], fr.shape[3]
        for v in views:
            if done[v][1][i]:
                continue
            y0, x0, h, w, flip = view_box(v, H, W, a.res, clip)
            x = fr[:, :, y0:y0 + h, x0:x0 + w].permute(0, 1, 4, 2, 3).float()  # (nseg,16,3,h,w)
            if (h, w) != (a.res, a.res):
                x = F.interpolate(x.flatten(0, 1), size=(a.res, a.res), mode="bilinear", align_corners=False,
                                  antialias=True).view(a.nseg, 16, 3, a.res, a.res)
            if flip:
                x = x.flip(-1)
            x = ((x.permute(0, 2, 1, 3, 4) / 255) - mean) / std  # (nseg,3,16,384,384)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tok = torch.cat([enc(x[j:j + a.clip_bs]) for j in range(0, a.nseg, a.clip_bs)])  # (nseg, 8*g*g, D)
            D = tok.size(-1)
            tok = tok.float().view(a.nseg, 8, g, g, D).permute(0, 1, 4, 2, 3).reshape(a.nseg * 8, D, g, g)
            for p in pools:
                k, tp = p
                t = F.adaptive_avg_pool2d(tok, k) if k < g else tok
                t = t.reshape(a.nseg, 8, D, k * k).permute(0, 1, 3, 2)
                t = t.reshape(a.nseg, 8 // tp, tp, k * k, D).mean(2).reshape(-1, D)
                mm[v, p][i] = t.to(torch.float16).cpu().numpy()
            done[v][1][i] = True
        if n % 200 == 199 or n == len(todo) - 1:
            for m in mm.values():
                m.flush()
            for v in views:
                np.save(done[v][0], done[v][1])
        if n % 100 == 0:
            el = time.time() - t0
            print(f"  {n + 1}/{len(todo)}  {el / (n + 1):.2f}s/条  预计剩余 {el / (n + 1) * (len(todo) - n - 1) / 60:.1f} 分钟  "
                  f"显存峰值 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB  帧数 {nf}  尺寸 {H}x{W}", flush=True)
    for m in mm.values():
        m.flush()
    for v in views:
        np.save(done[v][0], done[v][1])
    miss = int(sum((~done[v][1]).sum() for v in views))
    print(f"完成 {a.dataset} 视角 {views}：未完成 {miss} 条；用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--arch", default="vit_huge", choices=["vit_huge", "vit_large"], help="编码器对照：vit_large 配 --res 224 与 vitl16 权重")
    ap.add_argument("--views", default="C"); ap.add_argument("--pools", default="4x4,8x8,12x8")
    ap.add_argument("--nseg", type=int, default=3); ap.add_argument("--clip-bs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    main(ap.parse_args())
