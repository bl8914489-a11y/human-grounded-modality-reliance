#!/usr/bin/env python3
"""05_extract_feats.py —— 冻结编码器一次性抽特征（之后所有实验只训练小头，GPU 成本从 ~100h 降到 ~2h）

视频：V-JEPA ViT-H/16-384（与 M1 代码配置一致：8 段 × 16 帧、帧间隔 4、短边 438 中心裁 384、ImageNet 归一化，
      不做人脸裁剪——M1 用整帧）。每段 tokens (8×24×24) 在空间上取均值 → 每段 8 个时间 token → 每视频 64×1280。
音频：WavLM-Large（预训练语料 Libri-Light/GigaSpeech/VoxPopuli，不含 CREMA-D/RAVDESS → 无数据污染，
      见 arXiv:2609.31764 对 emotion2vec+ 污染的警告）。24 层隐藏态取平均 → 自适应池化为 32 个时间 token × 1024。
解码统一走 ffmpeg 管道（flv/mp4/wav 都能读，不依赖 decord）。

用法（先小样本冒烟，再全量；支持断点续跑）:
  python3 05_extract_feats.py --modality video --dataset CREMA-D --work $ROOT/work --out $ROOT/feats \
      --repo $ROOT/code/vjepa-for-fer --ckpt $ROOT/weights/vith16-384.pth.tar --limit 4
  python3 05_extract_feats.py --modality audio --dataset CREMA-D --work $ROOT/work --out $ROOT/feats \
      --wavlm $ROOT/weights/wavlm-large --limit 4
  去掉 --limit 即全量。两个数据集各跑一遍（RAVDESS 同理，把 --dataset 换成 RAVDESS）。
"""
import argparse, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)


# ---------------- 解码 ----------------
def decode_video(path, crop=384, short=438):
    vf = f"scale={short}:{short}:force_original_aspect_ratio=increase,crop={crop}:{crop}"
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       capture_output=True, timeout=300)
    buf = np.frombuffer(r.stdout, np.uint8)
    n = buf.size // (crop * crop * 3)
    if n == 0:
        raise RuntimeError(f"解码失败 {path}: {r.stderr.decode()[:200]}")
    return buf[: n * crop * crop * 3].reshape(n, crop, crop, 3)


def decode_audio(path, sr=16000):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       capture_output=True, timeout=300)
    x = np.frombuffer(r.stdout, np.float32)
    if x.size < sr // 10:
        raise RuntimeError(f"音频过短或解码失败 {path}: {r.stderr.decode()[:200]}")
    return x.copy()


def clip_indices(n_frames, n_seg=8, fpc=16, step=4):
    span = fpc * step
    starts = np.linspace(0, max(n_frames - span, 0), n_seg).round().astype(int)
    idx = starts[:, None] + np.arange(fpc)[None] * step
    return np.clip(idx, 0, n_frames - 1)  # 视频太短时重复末帧（同 M1）


class VidDS(torch.utils.data.Dataset):
    def __init__(s, paths, crop):
        s.paths, s.crop = paths, crop

    def __len__(s):
        return len(s.paths)

    def __getitem__(s, i):
        try:
            fr = decode_video(s.paths[i], s.crop, int(round(s.crop * 256 / 224)))
            idx = clip_indices(len(fr))
            x = torch.from_numpy(fr[idx]).permute(0, 4, 1, 2, 3)  # (8 段, 3, 16, H, W) uint8
            return i, x, len(fr)
        except Exception as e:
            print(f"[跳过] {s.paths[i]}: {e}", flush=True)
            return i, None, 0


# ---------------- 分片存取（断点续跑）----------------
def done_clips(out, stem):
    got = set()
    for f in sorted(Path(out).glob(f"{stem}_part*.npz")):
        got |= set(np.load(f, allow_pickle=True)["clips"].tolist())
    return got


def save_part(out, stem, clips, feats):
    k = len(list(Path(out).glob(f"{stem}_part*.npz")))
    np.savez(Path(out, f"{stem}_part{k:03d}.npz"), clips=np.array(clips), X=np.stack(feats).astype(np.float16))


def merge(out, stem):
    parts = sorted(Path(out).glob(f"{stem}_part*.npz"))
    C, X = [], []
    for f in parts:
        z = np.load(f, allow_pickle=True); C += z["clips"].tolist(); X.append(z["X"])
    X = np.concatenate(X)
    np.savez(Path(out, f"{stem}.npz"), clips=np.array(C), X=X)
    print(f"合并 → {stem}.npz  clips={len(C)}  X={X.shape} {X.dtype}")


# ---------------- 视频 ----------------
def run_video(a, meta, out, stem, dev):
    sys.path.insert(0, a.repo)
    import src.models.vision_transformer as vit
    enc = vit.vit_huge(img_size=a.res, patch_size=16, num_frames=16, tubelet_size=2, uniform_power=True,
                       use_sdpa=True, use_SiLU=False, tight_SiLU=False)
    ck = torch.load(a.ckpt, map_location="cpu")
    sd = ck.get("target_encoder") or ck.get("encoder")
    sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
    msg = enc.load_state_dict(sd, strict=False)
    print("权重加载:", msg)
    assert not [k for k in msg.missing_keys if k != "pos_embed"], "缺少权重键"
    enc = enc.to(dev).eval()
    g = a.res // 16
    todo = meta[~meta["clip"].isin(done_clips(out, stem))]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"[{stem}] 待处理 {len(todo)} 条")
    dl = torch.utils.data.DataLoader(VidDS(todo["video"].tolist(), a.res), batch_size=None, shuffle=False,
                                     num_workers=a.workers, prefetch_factor=4 if a.workers else None)
    clips, feats, t0 = [], [], time.time()
    names = todo["clip"].tolist()
    mean, std = MEAN.to(dev), STD.to(dev)
    for n, (i, x, nf) in enumerate(dl):
        if x is None:
            continue
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            x = (x.to(dev).float() / 255 - mean) / std
            tok = torch.cat([enc(x[j:j + a.clip_bs]) for j in range(0, x.size(0), a.clip_bs)])  # (8, 8*g*g, 1280)
            nseg, D = x.size(0), tok.size(-1)
            tok = tok.view(nseg, 8, g, g, D)
            if a.grid > 1:  # 保留 k×k 空间网格（人脸细节），时间上每 tpool 个 tubelet 合并
                t = tok.permute(0, 1, 4, 2, 3).reshape(nseg * 8, D, g, g).float()
                t = torch.nn.functional.adaptive_avg_pool2d(t, a.grid)                  # (nseg*8, D, k, k)
                t = t.reshape(nseg, 8, D, a.grid * a.grid).permute(0, 1, 3, 2)          # (nseg, 8, k*k, D)
                t = t.reshape(nseg, 8 // a.tpool, a.tpool, a.grid * a.grid, D).mean(2)  # (nseg, 8/tp, k*k, D)
                tok = t.reshape(-1, D)
            else:
                tok = tok.mean((2, 3)).reshape(-1, D)  # (8 段 × 8 时间, 1280)
        clips.append(names[i]); feats.append(tok.float().cpu().numpy())
        if len(clips) >= a.shard:
            save_part(out, stem, clips, feats); clips, feats = [], []
        if n % 100 == 0:
            el = time.time() - t0
            print(f"  {n + 1}/{len(todo)}  {el / (n + 1):.2f}s/条  预计剩余 {el / (n + 1) * (len(todo) - n - 1) / 60:.1f} 分钟  "
                  f"显存峰值 {torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else 0:.1f}GB  帧数 {nf}", flush=True)
    if clips:
        save_part(out, stem, clips, feats)


# ---------------- 音频 ----------------
def run_audio(a, meta, out, stem, dev):
    from transformers import AutoFeatureExtractor, WavLMModel
    fe = AutoFeatureExtractor.from_pretrained(a.wavlm)
    model = WavLMModel.from_pretrained(a.wavlm).to(dev).eval()
    todo = meta[~meta["clip"].isin(done_clips(out, stem))]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"[{stem}] 待处理 {len(todo)} 条")
    clips, feats, t0 = [], [], time.time()
    for n, (clip, path) in enumerate(zip(todo["clip"], todo["audio"].fillna(todo["video"]))):
        try:
            wav = decode_audio(path)
        except Exception as e:
            print(f"[跳过] {path}: {e}"); continue
        inp = fe(wav, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            hs = model(inp, output_hidden_states=True).hidden_states[1:]  # 24 层
            h = torch.stack(hs).mean(0)  # (1, L, 1024)
            h = torch.nn.functional.adaptive_avg_pool1d(h.transpose(1, 2), a.t_audio).transpose(1, 2)[0]
        clips.append(clip); feats.append(h.float().cpu().numpy())
        if len(clips) >= a.shard:
            save_part(out, stem, clips, feats); clips, feats = [], []
        if n % 500 == 0:
            el = time.time() - t0
            print(f"  {n + 1}/{len(todo)}  {el / (n + 1):.3f}s/条  预计剩余 {el / (n + 1) * (len(todo) - n - 1) / 60:.1f} 分钟", flush=True)
    if clips:
        save_part(out, stem, clips, feats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["video", "audio"], required=True)
    ap.add_argument("--dataset", required=True); ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--repo"); ap.add_argument("--ckpt"); ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--clip-bs", type=int, default=8, help="显存不够(OOM)时改成 4 或 2")
    ap.add_argument("--grid", type=int, default=1, help="空间网格 k（1=全局均值，旧版；4=保留 4×4 空间网格）")
    ap.add_argument("--tpool", type=int, default=1, help="时间上每 tpool 个 tubelet 合并（8 的约数）")
    ap.add_argument("--wavlm"); ap.add_argument("--t-audio", type=int, default=32)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--shard", type=int, default=500); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(Path(a.work, "metadata.csv"), dtype={"actor": str})
    meta = meta[meta.dataset == a.dataset].reset_index(drop=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.dataset}_{a.modality}" + ("_smoke" if a.limit else "")
    (run_video if a.modality == "video" else run_audio)(a, meta, out, stem, dev)
    merge(out, stem)
