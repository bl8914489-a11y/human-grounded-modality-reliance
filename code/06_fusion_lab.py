#!/usr/bin/env python3
"""06_fusion_lab.py —— 在冻结特征上训练全部单模态头 / 融合基线 / 本文方法 / 消融，输出逐片段预测

方法清单（论文表 3/4 对应）:
  UA, UV   单模态头（注意力池化 + MLP，M1 attentive probe 的轻量版）
  F1       嵌入级拼接（强基线；回应 arXiv:2609.31764"路由不如拼接"）
  F2       晚期融合（两单模态概率平均）
  F3       双向交叉注意力融合（AVT-CA 式结构，按演员协议重跑）
  F4       两阶段普通门控（冻结 UA/UV 倒数第二层表示上学门控；2609.31764 指出两阶段组合器是唯一稳定胜过拼接的结构）
  F5 (=A1) 本文：可靠性感知门控 = F4 + 单模态不确定度输入 u + 人类可靠度对齐损失 λ·BCE(g, ρʰ)
  F6       OGM 式梯度调制（模态失衡代表方法 OGM-GE, CVPR 2022 的投影层版本）
  F7       QMF（ICML 2023）：能量置信度加权的决策级动态融合 + 历史损失排序正则
  F8       MMPareto（ICML 2024）：拼接 + 单模态头，编码器上多模态/单模态梯度按 Pareto 合成（冲突时）并放大模长
  A2 λ=0 ｜ A3 去掉 u ｜ A4 打乱 ρʰ（片段间置换；对应 arXiv:2606.26473 的 Clean/Broken 思路）｜ A5 固定全局权重=人类平均 ρʰ
每个模型在 4 种输入下推理：(A,V)、(A,0)、(0,V)、(0,0)，缺失模态 = 训练集均值（标准化后为 0），供 Shapley 依赖分析。

用法:
  先自检（几十秒，CPU/GPU 均可）:  python3 06_fusion_lab.py --selftest
  正式:  python3 06_fusion_lab.py --feats-dir $ROOT/feats --work $ROOT/work --dataset CREMA-D \
             --human $ROOT/work/human_reliance_cremad.csv --cross RAVDESS --seeds 0 1 2 --out $ROOT/results/cremad
输入:
  {feats-dir}/{DATASET}_audio.npz, {DATASET}_video.npz : clips (N,) str, X (N,T,D) float16（05 脚本产出）
  {work}/metadata.csv, {work}/splits.json : 04 脚本产出
输出: {out}/preds.csv（逐片段）, {out}/diag_ushuffle.csv, {out}/run_log.txt
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

CLASSES = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
C = len(CLASSES)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


AUG = {"on": False}  # fit() 训练阶段置 True：VBank 每条随机取一个缓存视角（M1 式数据增强的缓存版）


ROWS_C = []  # 测试时多视角平均开启时，另存“只用中心视角”的预测，便于配对对比


class VBank:
    """多视角视频特征 (V,N,T,D) float16 常驻显存，按批标准化。
    视角 0 = 中心裁剪（验证集选模型只用它）；前 ntrain 个视角供训练随机抽取；tta = 测试时平均的视角下标（M1 式 3 视角）"""
    def __init__(s, X, mu, sd, ntrain=None, tta=()):
        s.X, s.mu, s.sd = X, mu, sd
        s.ntrain = ntrain or X.size(0); s.tta = list(tta); s.view = 0

    def __getitem__(s, j):
        if isinstance(j, slice):
            return (s.X[s.view, j].float() - s.mu) / s.sd
        if AUG["on"] and s.ntrain > 1:
            v = torch.randint(0, s.ntrain, (len(j),), device=j.device)
            x = s.X[v, j]
        else:
            x = s.X[s.view, j]
        return (x.float() - s.mu) / s.sd

    def size(s, d):
        return s.X.size(d if d < 0 else d + 1)


CORR = []  # 探索性（未预注册）：测试时模态退化鲁棒性
CORRC = []  # R4：逐片段加噪预测（按演员检验用）


class Noisy:
    """在标准化特征上加高斯噪声（σ 以训练集标准差为单位）；噪声由 seed+批首索引决定，可复现"""
    def __init__(s, base, sigma, seed):
        s.base, s.sigma, s.seed = base, sigma, seed

    def __getitem__(s, j):
        x = s.base[j]
        if isinstance(j, slice):
            return x
        g = torch.Generator(device=x.device).manual_seed(s.seed + int(j[0]))
        return x + s.sigma * torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)

    def size(s, d):
        return s.base.size(d)


def vstats(X, idx, chunk=256):
    """X:(V,N,T,D) fp16；只用中心视角的训练样本算均值/标准差（分块，省显存）"""
    n, s1, s2 = 0, 0., 0.
    for i in range(0, len(idx), chunk):
        x = X[0, idx[i:i + chunk]].float()
        s1 = s1 + x.sum((0, 1)); s2 = s2 + (x * x).sum((0, 1)); n += x.size(0) * x.size(1)
    mu = s1 / n; sd = (s2 / n - mu * mu).clamp_min(0).sqrt() + 1e-5
    return mu.view(1, 1, -1), sd.view(1, 1, -1)


# ---------------- 模型 ----------------
class SeqEnc(nn.Module):
    """投影 + 可学习查询注意力池化 → h (d)"""
    def __init__(s, d_in, d=256, p=0.3, heads=4):
        super().__init__()
        s.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(p))
        s.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        s.attn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        s.norm = nn.LayerNorm(d)

    def forward(s, x):
        t = s.proj(x)
        h, _ = s.attn(s.q.expand(x.size(0), -1, -1), t, t)
        return s.norm(h.squeeze(1))


def mlp_head(d_in, d=256, p=0.3):
    return nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, C))


class Uni(nn.Module):
    def __init__(s, d_in, d=256, d_enc=256, heads=4, p=0.3):
        super().__init__()
        s.enc = SeqEnc(d_in, d_enc, p, heads)
        if d_enc != d:  # 更宽的注意力探针，输出仍压到 d=256，保证门控等下游维度不变
            s.enc = nn.Sequential(s.enc, nn.Linear(d_enc, d), nn.LayerNorm(d))
        s.head = mlp_head(d, d)

    def forward(s, x):
        h = s.enc(x); return s.head(h), h


class Concat(nn.Module):
    def __init__(s, da, dv, d=256):
        super().__init__(); s.ea = SeqEnc(da, d); s.ev = SeqEnc(dv, d); s.head = mlp_head(2 * d, d)

    def forward(s, xa, xv):
        return s.head(torch.cat([s.ea(xa), s.ev(xv)], -1))


class CrossAttn(nn.Module):
    def __init__(s, da, dv, d=256, p=0.3):
        super().__init__()
        s.pa = nn.Sequential(nn.LayerNorm(da), nn.Linear(da, d), nn.GELU(), nn.Dropout(p))
        s.pv = nn.Sequential(nn.LayerNorm(dv), nn.Linear(dv, d), nn.GELU(), nn.Dropout(p))
        s.a2v = nn.MultiheadAttention(d, 4, dropout=p, batch_first=True)
        s.v2a = nn.MultiheadAttention(d, 4, dropout=p, batch_first=True)
        s.na, s.nv = nn.LayerNorm(d), nn.LayerNorm(d)
        s.head = mlp_head(2 * d, d)

    def forward(s, xa, xv):
        ta, tv = s.pa(xa), s.pv(xv)
        oa, _ = s.a2v(ta, tv, tv); ov, _ = s.v2a(tv, ta, ta)
        za, zv = s.na(ta + oa).mean(1), s.nv(tv + ov).mean(1)
        return s.head(torch.cat([za, zv], -1))


class OGM(nn.Module):
    """两分支 logit 相加；训练时按 OGM 规则缩放占优分支梯度"""
    def __init__(s, da, dv, d=256):
        super().__init__(); s.a = Uni(da, d); s.v = Uni(dv, d)

    def forward(s, xa, xv, parts=False):
        la, _ = s.a(xa); lv, _ = s.v(xv)
        return (la + lv, la, lv) if parts else la + lv


class QMF(nn.Module):
    """QMF：两单模态分支 logit 以能量置信度 logsumexp(l)/10（不回传梯度）加权相加（与官方实现一致）"""
    def __init__(s, da, dv, d=256):
        super().__init__(); s.a = Uni(da, d); s.v = Uni(dv, d)

    def forward(s, xa, xv, parts=False):
        la, _ = s.a(xa); lv, _ = s.v(xv)
        ca, cv = torch.logsumexp(la, -1) / 10, torch.logsumexp(lv, -1) / 10
        out = la * ca.detach()[:, None] + lv * cv.detach()[:, None]
        if parts:
            return out, la, lv, ca, cv
        pa_, pv_ = ca.clamp_min(0), cv.clamp_min(0)
        return out, pa_ / (pa_ + pv_ + 1e-8)  # 记录音频权重 g


class Pareto(nn.Module):
    """MMPareto 的网络部分：拼接融合头 + 两个单模态头（梯度合成在训练步里做）"""
    def __init__(s, da, dv, d=256):
        super().__init__(); s.ea = SeqEnc(da, d); s.ev = SeqEnc(dv, d)
        s.head = mlp_head(2 * d, d); s.ha = mlp_head(d, d); s.hv = mlp_head(d, d)

    def forward(s, xa, xv, parts=False):
        za, zv = s.ea(xa), s.ev(xv); out = s.head(torch.cat([za, zv], -1))
        return (out, s.ha(za), s.hv(zv)) if parts else out


def uncert(logits):
    p = logits.softmax(-1)
    ent = -(p * p.clamp_min(1e-8).log()).sum(-1) / np.log(C)
    return torch.stack([ent, p.max(-1).values], -1)


class Gate(nn.Module):
    """两阶段门控：输入冻结 UA/UV 的 h 与（可选）不确定度 u；g∈[0,1] 为音频权重"""
    def __init__(s, d=256, use_u=True, fixed_g=None):
        super().__init__(); s.use_u, s.fixed_g = use_u, fixed_g
        s.PA, s.PV = nn.Linear(d, d), nn.Linear(d, d)
        s.g = nn.Sequential(nn.Linear(2 * d + (4 if use_u else 0), 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
        s.cls = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, C))

    def forward(s, hA, hV, u):
        if s.fixed_g is not None:
            g = torch.full((hA.size(0), 1), float(s.fixed_g), device=hA.device)
        else:
            inp = torch.cat([hA, hV, u], -1) if s.use_u else torch.cat([hA, hV], -1)
            g = torch.sigmoid(s.g(inp))
        z = g * s.PA(hA) + (1 - g) * s.PV(hV)
        return s.cls(z), g.squeeze(1)


class TwoStageConcat(nn.Module):
    """第 7 阶段（事先设定于 2026-12-06 19:57 KST）：两阶段拼接——在冻结的第一阶段表示 hA、hV 上拼接，分类头与门控同宽"""
    def __init__(s, d=256):
        super().__init__()
        s.P = nn.Linear(2 * d, d)
        s.cls = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, C))

    def forward(s, hA, hV, u):
        return s.cls(s.P(torch.cat([hA, hV], -1))), torch.full((hA.size(0),), float("nan"), device=hA.device)


# ---------------- 训练工具 ----------------
def uar_t(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(C) if np.any(y == c)]))


def fit(model, step_fn, pred_fn, n_tr, y_val, a, log, tag):
    """通用训练：step_fn(idx)->loss（可自行处理反向）；pred_fn()->val 预测；验证 UAR 早停"""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    best, best_state, bad = -1, None, 0
    for ep in range(a.epochs):
        model.train(); AUG["on"] = True
        perm = torch.randperm(n_tr, device=DEV)
        for i in range(0, n_tr, a.bs):
            idx = perm[i:i + a.bs]
            opt.zero_grad(set_to_none=True)
            loss = step_fn(idx, model)
            if loss is not None:
                loss.backward()
            opt.step()
        model.eval(); AUG["on"] = False
        with torch.no_grad():
            u = uar_t(y_val, pred_fn(model))
        if u > best:
            best, bad = u, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state); model.eval()
    log.write(f"  {tag}: best val UAR {best:.4f} @ {ep + 1 - bad} ep\n"); log.flush()
    return best


# ---------------- 一个 (seed, fold) ----------------
def run_fold(D, tr, va, te, seed, a, log, rho_h, cross=None):
    """D: dict(xa, xv, y, clip, actor) torch/numpy; tr/va/te: np 索引; rho_h: np (N,) 或 NaN"""
    set_seed(seed)
    xa_all, xv_all, y_all = D["xa"], D["xv"], D["y"]
    # 标准化（只用训练集统计）
    def stdz(x, idx):
        idx = torch.as_tensor(idx, device=DEV)
        mu = x[idx].mean((0, 1), keepdim=True); sd = x[idx].std((0, 1), keepdim=True) + 1e-5
        return mu, sd
    ma, sa = stdz(xa_all, tr)
    if isinstance(xv_all, dict):  # 多视角缓存特征
        mv, sv = vstats(xv_all["X"], torch.as_tensor(tr, device=DEV)); XV = VBank(xv_all["X"], mv, sv, xv_all["ntrain"], xv_all["tta"])
    else:
        mv, sv = stdz(xv_all, tr); XV = (xv_all - mv) / sv
    XA = (xa_all - ma) / sa
    Y = torch.as_tensor(y_all, device=DEV)
    tr_t, va_t, te_t = (torch.as_tensor(i, device=DEV) for i in (tr, va, te))
    yv = y_all[va]
    da, dv = XA.size(-1), XV.size(-1)
    ce = nn.CrossEntropyLoss()
    rows, models = [], {}

    def batched(fn, idx, bs=512):
        return torch.cat([fn(idx[i:i + bs]) for i in range(0, len(idx), bs)])

    # ---- 单模态 ----
    for name, X, din in (("UA", XA, da), ("UV", XV, dv)):
        m = (Uni(din, d_enc=a.uv_d, heads=a.uv_heads, p=a.uv_drop) if name == "UV" else Uni(din)).to(DEV)
        fit(m, lambda idx, m, X=X: ce(m(X[tr_t[idx]])[0], Y[tr_t[idx]]),
            lambda m, X=X: batched(lambda j: m(X[j])[0], va_t).argmax(-1).cpu().numpy(),
            len(tr), yv, a, log, name)
        for p in m.parameters():
            p.requires_grad_(False)
        models[name] = m

    def uni_out(xa, xv):
        la, hA = models["UA"](xa); lv, hV = models["UV"](xv)
        return la, lv, hA, hV

    # ---- 联合模型 F1 / F3 / F6 ----
    for name, cls in (("F1", Concat), ("F3", CrossAttn), ("F6", OGM)):
        if name not in a.methods:
            continue
        m = cls(da, dv).to(DEV)
        if name == "F6":
            def step(idx, m):
                j = tr_t[idx]; out, la, lv = m(XA[j], XV[j], parts=True)
                loss = ce(out, Y[j]); loss.backward()
                with torch.no_grad():
                    sa_ = la.softmax(-1).gather(1, Y[j][:, None]).sum(); sv_ = lv.softmax(-1).gather(1, Y[j][:, None]).sum()
                    r = (sa_ / (sv_ + 1e-8)).item()
                    ca, cv = (1 - np.tanh(a.ogm_alpha * (r - 1)), 1.0) if r > 1 else (1.0, 1 - np.tanh(a.ogm_alpha * (1 / r - 1)))
                    for p in m.a.parameters():
                        if p.grad is not None: p.grad.mul_(ca)
                    for p in m.v.parameters():
                        if p.grad is not None: p.grad.mul_(cv)
                return None
        else:
            step = lambda idx, m: ce(m(XA[tr_t[idx]], XV[tr_t[idx]]), Y[tr_t[idx]])
        fit(m, step, lambda m: batched(lambda j: m(XA[j], XV[j]), va_t).argmax(-1).cpu().numpy(), len(tr), yv, a, log, name)
        models[name] = m

    # ---- 门控族 F4 / F5 / A2-A5 ----
    rho_tr = torch.as_tensor(rho_h[tr], dtype=torch.float32, device=DEV)
    has_h = ~torch.isnan(rho_tr)
    mean_rho = float(torch.nanmean(rho_tr)) if has_h.any() else 0.5
    perm_rho = rho_tr.clone()
    if has_h.any():
        g_ = torch.Generator(device="cpu").manual_seed(seed)
        ii = torch.where(has_h)[0]
        perm_rho[ii] = rho_tr[ii[torch.randperm(len(ii), generator=g_).to(DEV)]]

    def train_gate(tag, use_u=True, lam=0.0, target=None, fixed_g=None, model=None):
        m = (model if model is not None else Gate(use_u=use_u, fixed_g=fixed_g)).to(DEV)
        def step(idx, m):
            j = tr_t[idx]
            with torch.no_grad():
                la, lv, hA, hV = uni_out(XA[j], XV[j]); u = torch.cat([uncert(la), uncert(lv)], -1)
            logit, g = m(hA, hV, u)
            loss = ce(logit, Y[j])
            if lam > 0 and target is not None:
                t = target[idx]; ok = ~torch.isnan(t)
                if ok.any():
                    loss = loss + lam * F.binary_cross_entropy(g[ok].clamp(1e-4, 1 - 1e-4), t[ok])
            return loss
        def pred(m):
            def f(j):
                la, lv, hA, hV = uni_out(XA[j], XV[j]); u = torch.cat([uncert(la), uncert(lv)], -1)
                return m(hA, hV, u)[0]
            return batched(f, va_t).argmax(-1).cpu().numpy()
        best = fit(m, step, pred, len(tr), yv, a, log, tag)
        return m, best

    if "F4" in a.methods:
        models["F4"], _ = train_gate("F4", use_u=False)
    if "F5" in a.methods:
        if has_h.any():
            cands = [(train_gate(f"F5(λ={l})", True, l, rho_tr), l) for l in a.lam_grid]
            (models["F5"], _), lam_sel = max(cands, key=lambda c: c[0][1])
        else:
            models["F5"], _ = train_gate("F5(无人类参照→λ=0)", True, 0.0); lam_sel = 0.0
        log.write(f"  F5 选定 λ={lam_sel}\n")
        if "A2" in a.methods: models["A2"], _ = train_gate("A2", True, 0.0)
        if "A3" in a.methods: models["A3"], _ = train_gate("A3", False, lam_sel, rho_tr)
        if "A4" in a.methods and has_h.any(): models["A4"], _ = train_gate("A4", True, lam_sel, perm_rho)
        if "A5" in a.methods: models["A5"], _ = train_gate("A5", True, 0.0, fixed_g=mean_rho)

    # ---- F7 QMF / F8 MMPareto（放在门控族之后训练，原 12 个方法的随机数序列不受影响）----
    if "F7" in a.methods:
        m = QMF(da, dv).to(DEV)
        n_all = len(y_all)
        hist = {k: torch.zeros(n_all, device=DEV) for k in ("sa", "sv")}; hcnt = torch.zeros(n_all, device=DEV)
        ce_n = nn.CrossEntropyLoss(reduction="none")
        def rank_reg(w, kap):
            w2, k2 = torch.roll(w, -1), torch.roll(kap, -1)
            return F.relu(torch.sign(w - w2) * (kap - k2) + (w - w2).abs()).mean()
        def step(idx, m):
            j = tr_t[idx]; out, la, lv, ca, cv = m(XA[j], XV[j], parts=True)
            loss = ce(out, Y[j]) + ce(la, Y[j]) + ce(lv, Y[j])
            with torch.no_grad():
                hist["sa"][j] += ce_n(la, Y[j]); hist["sv"][j] += ce_n(lv, Y[j]); hcnt[j] += 1
            ka, kv = hist["sa"][j] / hcnt[j], hist["sv"][j] / hcnt[j]
            return loss + a.qmf_lam * (rank_reg(ca, ka) + rank_reg(cv, kv))
        fit(m, step, lambda m: batched(lambda j: m(XA[j], XV[j])[0], va_t).argmax(-1).cpu().numpy(), len(tr), yv, a, log, "F7")
        models["F7"] = m
    if "F8" in a.methods:
        m = Pareto(da, dv).to(DEV)
        def flat(gs, ps):
            return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(gs, ps)])
        def assign(vec, ps):
            o = 0
            for p in ps:
                n = p.numel(); p.grad = vec[o:o + n].view_as(p).clone(); o += n
        def step(idx, m):
            j = tr_t[idx]; out, la, lv = m(XA[j], XV[j], parts=True)
            Lm, La, Lv = ce(out, Y[j]), ce(la, Y[j]), ce(lv, Y[j])
            for enc, Lu in ((m.ea, La), (m.ev, Lv)):
                ps = [p for p in enc.parameters() if p.requires_grad]
                gm = flat(torch.autograd.grad(Lm, ps, retain_graph=True, allow_unused=True), ps)
                gu = flat(torch.autograd.grad(Lu, ps, retain_graph=True, allow_unused=True), ps)
                cos = (gm @ gu) / (gm.norm() * gu.norm() + 1e-12)
                if cos >= 0:
                    h = gm + gu
                else:  # 两目标最小范数（Pareto）解析解
                    am = ((gu - gm) @ gu / ((gm - gu).norm() ** 2 + 1e-12)).clamp(0, 1)
                    h = 2 * am * gm + 2 * (1 - am) * gu
                assign(h / (h.norm() + 1e-12) * a.pareto_gamma * (gm + gu).norm(), ps)
            hp = [p for mod in (m.head, m.ha, m.hv) for p in mod.parameters() if p.requires_grad]
            assign(flat(torch.autograd.grad(Lm + La + Lv, hp, allow_unused=True), hp), hp)
            return None
        fit(m, step, lambda m: batched(lambda j: m(XA[j], XV[j]), va_t).argmax(-1).cpu().numpy(), len(tr), yv, a, log, "F8")
        models["F8"] = m

    # ---- R1 补充：A6 验证集选常数门控 / A7 固定 g=0.5（放在最后训练，原方法随机数序列不受影响）----
    if "A6" in a.methods:
        cands = [(train_gate(f"A6(g={gg})", True, 0.0, fixed_g=gg), gg) for gg in a.a6_grid]
        best_v = max(c[0][1] for c in cands)
        (models["A6"], _), g_sel = next(c for c in cands if c[0][1] == best_v)
        log.write(f"  A6 选定 g={g_sel}\n")
    if "A7" in a.methods: models["A7"], _ = train_gate("A7", True, 0.0, fixed_g=0.5)
    # ---- R3 补充：A8 常数门控，固定为同一 (折, 种子) F4 在训练片段上的平均门控输出（预先设定 2026-12-05 22:59 KST；放在最后训练）----
    if "A8" in a.methods or "F4c" in a.methods:
        assert "F4" in models, "A8/F4c 需要先训练 F4"
        mF4 = models["F4"]; mF4.eval(); AUG["on"] = False
        with torch.no_grad():
            def gF4(j):
                la, lv, hA, hV = uni_out(XA[j], XV[j]); u = torch.cat([uncert(la), uncert(lv)], -1)
                return mF4(hA, hV, u)[1]
            g_bar = float(batched(gF4, tr_t).mean())
        log.write(f"  A8 ḡ(F4 训练片段均值)={g_bar:.4f}\n")
    if "A8" in a.methods:
        models["A8"], _ = train_gate("A8", True, 0.0, fixed_g=g_bar)
    # ---- R4 补充（预先设定 2026-12-06 19:57 KST；放在 A8 之后）：F9 两阶段拼接、F4c 测试时把 F4 门控固定为 ḡ ----
    if "F9" in a.methods:
        models["F9"], _ = train_gate("F9", True, 0.0, model=TwoStageConcat())
    if "F4c" in a.methods:
        import copy
        mF4c = copy.deepcopy(models["F4"]); mF4c.fixed_g = g_bar; mF4c.eval(); models["F4c"] = mF4c

    # ---- 推理：4 种输入条件 ----
    def predict_all(XA_, XV_, idx_np, tagset, tta=True):
        """tta=True 且视频库带 tta 视角时：对各视角的输出概率（含 g）取平均"""
        bank = XV_ if isinstance(XV_, VBank) else getattr(XV_, "base", None)
        if not (tta and isinstance(bank, VBank) and bank.tta):
            return predict_one(XA_, XV_, idx_np, tagset)
        outs = []
        for v in bank.tta:
            bank.view = v; outs.append(predict_one(XA_, XV_, idx_np, tagset))
        bank.view = 0
        return {n: {k: np.mean([o[n][k] for o in outs], 0) for k in outs[0][n]} for n in outs[0]}

    def predict_one(XA_, XV_, idx_np, tagset):
        idx = torch.as_tensor(idx_np, device=DEV)
        out = {}
        Z_A, Z_V = torch.zeros_like(XA_[:1]), torch.zeros_like(XV_[:1])
        # 填补敏感性（补充实验 S）：缺失模态 = 0（原做法）/ 另一测试片段同模态特征（shuffle，K 次）/ 标准正态噪声（noise）
        n_tot = XA_.size(0)
        gperm = torch.Generator(device="cpu").manual_seed(4242 + seed)
        def deranged():
            P = torch.arange(n_tot, device=DEV)
            pr = torch.randperm(len(idx), generator=gperm).to(DEV)
            P[idx[pr]] = idx[pr.roll(1)]  # 每个测试片段换成另一个测试片段（无自身映射）
            return P
        PERMS = {md: [(deranged(), deranged()) for _ in range(a.impute_k if md == "shuffle" else 1)] for md in a.impute}
        def fill(X_, Z_, j, md, r, which):
            if md == "zero":
                return Z_.expand(len(j), -1, -1)
            if md == "shuffle":
                return X_[PERMS[md][r][which][j]]
            g = torch.Generator(device=DEV).manual_seed(9000 + 17 * seed + 7 * which + int(j[0]))
            shp = (len(j),) + tuple(Z_.shape[1:])
            return torch.randn(shp, generator=g, device=DEV)
        def cond(j, ca, cv, md="zero", r=0):
            xa = XA_[j] if ca else fill(XA_, Z_A, j, md, r, 0)
            xv = XV_[j] if cv else fill(XV_, Z_V, j, md, r, 1)
            return xa, xv
        conds = {"av": (1, 1, "zero", 0), "a": (1, 0, "zero", 0), "v": (0, 1, "zero", 0), "0": (0, 0, "zero", 0)}
        for md in a.impute:
            for r in range(len(PERMS[md])):
                for k_, (ca_, cv_) in {"a": (1, 0), "v": (0, 1), "0": (0, 0)}.items():
                    conds[f"{k_}_{md}#{r}"] = (ca_, cv_, md, r)
        with torch.no_grad():
            for name, m in models.items():
                if name not in tagset:
                    continue
                res = {}
                for key, (ca, cv, md, r) in conds.items():
                    def f(j):
                        xa, xv = cond(j, ca, cv, md, r)
                        g = torch.full((len(j),), np.nan, device=DEV)
                        if name == "UA": lo = m(xa)[0]
                        elif name == "UV": lo = m(xv)[0]
                        elif name == "F2":
                            lo = (models["UA"](xa)[0].softmax(-1) + models["UV"](xv)[0].softmax(-1)).div(2).log()
                        elif name in ("F1", "F3", "F6", "F8"): lo = m(xa, xv)
                        elif name == "F7": lo, g = m(xa, xv)
                        else:
                            la, lv, hA, hV = uni_out(xa, xv); u = torch.cat([uncert(la), uncert(lv)], -1)
                            lo, g = m(hA, hV, u)
                        return torch.cat([lo.softmax(-1), g[:, None]], -1)
                    res[key] = batched(f, idx).cpu().numpy()
                for key in [k for k in res if "#" in k]:  # shuffle 多次抽样取平均
                    base = key.split("#")[0]
                    if base not in res:
                        ks = [k for k in res if k.split("#")[0] == base]
                        res[base] = np.mean([res[k] for k in ks], 0)
                for key in [k for k in res if "#" in k]:
                    del res[key]
                out[name] = res
        return out

    models["F2"] = None  # 晚期融合无参数
    names = [n for n in ["UA", "UV", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "F9", "F4c"] if n in models]
    def to_rows(out, idx_np, ds, ytrue, rows=rows):
        for name in names:
            r = out[name]
            P = r["av"][:, :C]; pred = P.argmax(-1); yt = ytrue
            ar = np.arange(len(idx_np))
            df = pd.DataFrame(dict(dataset=ds, method=name, seed=seed, idx=idx_np, label=yt, pred=pred,
                                   p_av=r["av"][ar, yt], p_a=r["a"][ar, yt], p_v=r["v"][ar, yt], p_0=r["0"][ar, yt],
                                   g=r["av"][:, C]))
            for key in sorted(k for k in r if k not in ("av", "a", "v", "0")):
                df[f"p_{key}"] = r[key][ar, yt]
            rows.append(df)
    out = predict_all(XA, XV, te, set(names))
    to_rows(out, te, a.dataset, y_all[te])
    tta_on = isinstance(XV, VBank) and bool(XV.tta)
    if tta_on:
        to_rows(predict_all(XA, XV, te, set(names), tta=False), te, a.dataset, y_all[te], ROWS_C)

    # ---- 探索性：测试时单模态退化（未预注册，论文中须标注）----
    for mod in ("a", "v"):
        for sig in a.corrupt:
            XA_n = Noisy(XA, sig, 7919 + seed) if mod == "a" else XA
            XV_n = Noisy(XV, sig, 7919 + seed) if mod == "v" else XV
            outc = predict_all(XA_n, XV_n, te, set(names))
            for name in names:
                P = outc[name]["av"]; pr = P[:, :C].argmax(-1)
                if a.corrupt_clips:
                    CORRC.append(pd.DataFrame(dict(seed=seed, method=name, mod=mod, sigma=sig, idx=te, label=y_all[te], pred=pr,
                                                   actor=np.asarray(D["actor"])[te])))
                CORR.append(dict(seed=seed, method=name, mod=mod, sigma=sig, uar=uar_t(y_all[te], pr),
                                 g_mean=float(np.nanmean(P[:, C])) if not np.all(np.isnan(P[:, C])) else np.nan))

    # ---- 测试时打乱 u 的诊断（arXiv:2606.26473 Clean/Broken）----
    diag = []
    with torch.no_grad():
        for name in ("F5", "A2"):
            if name not in models:
                continue
            m = models[name]; j = te_t
            la, lv, hA, hV = uni_out(XA[j], XV[j]); u = torch.cat([uncert(la), uncert(lv)], -1)
            clean = uar_t(y_all[te], m(hA, hV, u)[0].argmax(-1).cpu().numpy())
            broken = [uar_t(y_all[te], m(hA, hV, u[torch.randperm(len(j), device=DEV)])[0].argmax(-1).cpu().numpy())
                      for _ in range(a.n_perm)]
            diag.append(dict(seed=seed, method=name, clean_uar=clean, broken_uar_mean=float(np.mean(broken)),
                             p_perm=(1 + sum(b >= clean for b in broken)) / (a.n_perm + 1)))

    # ---- 跨库评估（用本折训练统计标准化）----
    if cross is not None:
        cXA = (cross["xa"] - ma) / sa
        cXV = (VBank(cross["xv"]["X"], mv, sv, cross["xv"]["ntrain"], cross["xv"]["tta"]) if isinstance(cross["xv"], dict)
               else (cross["xv"] - mv) / sv)
        cidx = np.arange(len(cross["y"]))
        out = predict_all(cXA, cXV, cidx, set(names))
        to_rows(out, cidx, cross["name"], cross["y"])
        if tta_on:
            to_rows(predict_all(cXA, cXV, cidx, set(names), tta=False), cidx, cross["name"], cross["y"], ROWS_C)
    return rows, diag


# ---------------- 数据 ----------------
def load_feats(feats_dir, ds, meta, vfeat=None, vviews=("C",), vdir=None, tta=()):
    za = np.load(Path(feats_dir, f"{ds}_audio.npz"), allow_pickle=True)
    m = meta[meta.dataset == ds].reset_index(drop=True)
    ia = {c: i for i, c in enumerate(za["clips"])}
    if vfeat:  # 05b 多视角 memmap
        vd = Path(vdir or feats_dir)
        vc = np.load(vd / f"{ds}_video_clips.npy", allow_pickle=True)
        Xs = [np.load(vd / f"{ds}_video_{v}_{vfeat}_X.npy", mmap_mode="r") for v in list(vviews) + list(tta)]
        ok = np.ones(len(vc), bool)
        for X in Xs:
            ok &= np.abs(X[:, :2].astype(np.float32)).sum((1, 2)) > 0  # 全零行 = 未抽完
        iv = {c: i for i, c in enumerate(vc) if ok[i]}
    else:
        zv = np.load(Path(feats_dir, f"{ds}_video.npz"), allow_pickle=True)
        iv = {c: i for i, c in enumerate(zv["clips"])}
    keep = m["clip"].isin(ia) & m["clip"].isin(iv)
    if (~keep).any():
        print(f"[{ds}] 缺特征 {int((~keep).sum())} 条，已跳过")
    m = m[keep].reset_index(drop=True)
    xa = torch.as_tensor(za["X"][[ia[c] for c in m["clip"]]].astype(np.float32), device=DEV)
    rows = np.array([iv[c] for c in m["clip"]])
    if vfeat:
        XV = torch.empty((len(Xs), len(rows)) + Xs[0].shape[1:], dtype=torch.float16, device=DEV)
        for k, X in enumerate(Xs):
            XV[k] = torch.as_tensor(np.ascontiguousarray(X[rows]))
        xv = dict(X=XV, ntrain=len(vviews), tta=list(range(len(vviews), len(vviews) + len(tta))))
        print(f"[{ds}] 视频 {vfeat} 训练视角 {list(vviews)} 测试平均视角 {list(tta)} → {tuple(xv['X'].shape)} fp16")
    else:
        xv = torch.as_tensor(zv["X"][rows].astype(np.float32), device=DEV)
    y = m.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    return dict(xa=xa, xv=xv, y=y, clip=m["clip"].to_numpy(), actor=m.actor.astype(str).to_numpy(), name=ds), m


def main(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "run_log.txt", "a", encoding="utf-8")
    meta = pd.read_csv(Path(a.work, "metadata.csv"), dtype={"actor": str})
    splits = json.loads(Path(a.work, "splits.json").read_text(encoding="utf-8"))
    vv = tuple(a.vviews.split(","))
    tt = tuple(a.tta_vviews.split(",")) if a.tta_vviews else ()
    D, m = load_feats(a.feats_dir, a.dataset, meta, a.vfeat, vv, a.vdir, tt)
    cross = load_feats(a.feats_dir, a.cross, meta, a.vfeat, ("C",), a.vdir, tt)[0] if a.cross else None
    rho = np.full(len(m), np.nan)
    if a.human:
        h = pd.read_csv(a.human)[["clip", "rho_h"]]
        rho = m[["clip"]].merge(h, on="clip", how="left").rho_h.to_numpy()
        log.write(f"人类参照覆盖 {np.mean(~np.isnan(rho)):.3f}\n")
    actor = D["actor"]
    if a.dataset == "CREMA-D":
        folds = [(f["train"], f["val"], f["test"]) for f in splits["CREMA-D"]][: a.max_folds]
    else:
        if "RAVDESS_CV" in splits:  # 6 折演员互斥交叉验证（每名演员恰好测试一次）
            folds = [(f["train"], f["val"], f["test"]) for f in splits["RAVDESS_CV"]][: a.max_folds]
        else:
            s = splits["RAVDESS"]; folds = [(s["train"], s["val"], s["test"])]
    all_rows, all_diag = [], []
    t0 = time.time()
    for seed in a.seeds:
        for k, (trA, vaA, teA) in enumerate(folds):
            tr, va, te = (np.where(np.isin(actor, [str(x) for x in A]))[0] for A in (trA, vaA, teA))
            log.write(f"== seed {seed} fold {k}: train {len(tr)} val {len(va)} test {len(te)}\n")
            nc0 = len(ROWS_C)
            rows, diag = run_fold(D, tr, va, te, seed * 100 + k, a, log, rho, cross)
            for r in rows + ROWS_C[nc0:]:
                r["fold"] = k; r["seed"] = seed
                src = D if r.dataset.iloc[0] == a.dataset else cross
                r["clip"] = src["clip"][r.idx.to_numpy()]; r["actor"] = src["actor"][r.idx.to_numpy()]
            all_rows += rows
            for d in diag: d["fold"] = k
            all_diag += diag
            pd.concat(all_rows).to_csv(out / "preds.csv", index=False)  # 每折落盘 = 断点保留
            if ROWS_C:
                pd.concat(ROWS_C).to_csv(out / "preds_center.csv", index=False)
            pd.DataFrame(all_diag).to_csv(out / "diag_ushuffle.csv", index=False)
            if CORR:
                cd = pd.DataFrame(CORR); cd.loc[cd.fold.isna() if "fold" in cd else slice(None), "fold"] = k
                cd.to_csv(out / "diag_corrupt.csv", index=False); CORR[:] = cd.to_dict("records")
            if CORRC:
                pd.concat(CORRC).to_csv(out / "diag_corrupt_clips.csv", index=False)
            log.write(f"   累计用时 {(time.time() - t0) / 60:.1f} 分钟；显存峰值 {torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0:.2f} GB\n"); log.flush()
    print(f"完成：{out / 'preds.csv'}；用时 {(time.time() - t0) / 60:.1f} 分钟")


def selftest():
    """合成数据端到端跑通（不代表任何真实结果）"""
    import tempfile
    tmp = Path(tempfile.mkdtemp()); rng = np.random.default_rng(0)
    rows, n_act, per = [], 30, 24
    T, da, dv = 4, 32, 48
    Xa, Xv, clips = [], [], []
    for ac in range(n_act):
        for k in range(per):
            y = rng.integers(0, C); s_a, s_v = rng.uniform(0.2, 1.5), rng.uniform(0.2, 1.5)
            ca = np.zeros(da); ca[y] = s_a; cv = np.zeros(dv); cv[y] = s_v
            Xa.append(ca + rng.normal(0, 1, (T, da))); Xv.append(cv + rng.normal(0, 1, (T, dv)))
            clip = f"{1001 + ac}_S{k}_{CLASSES[y][:3].upper()}_XX"; clips.append(clip)
            rows.append(dict(dataset="CREMA-D", clip=clip, actor=str(1001 + ac), label=CLASSES[y], rho_h=s_a / (s_a + s_v)))
    meta = pd.DataFrame(rows)
    for name, X in (("audio", Xa), ("video", Xv)):
        np.savez(tmp / f"CREMA-D_{name}.npz", clips=np.array(clips), X=np.array(X, dtype=np.float16))
    meta.drop(columns="rho_h").to_csv(tmp / "metadata.csv", index=False)
    meta[["clip", "rho_h"]].to_csv(tmp / "human.csv", index=False)
    acts = [str(1001 + i) for i in range(n_act)]
    sp = {"CREMA-D": [dict(fold=k, test=acts[k * 6:(k + 1) * 6], val=acts[((k + 1) % 5) * 6:((k + 1) % 5) * 6 + 3],
                           train=[x for x in acts if x not in acts[k * 6:(k + 1) * 6] + acts[((k + 1) % 5) * 6:((k + 1) % 5) * 6 + 3]]) for k in range(5)]}
    (tmp / "splits.json").write_text(json.dumps(sp))
    args = parser().parse_args(["--feats-dir", str(tmp), "--work", str(tmp), "--dataset", "CREMA-D", "--human", str(tmp / "human.csv"),
                                "--out", str(tmp / "out"), "--seeds", "0", "--max-folds", "2", "--epochs", "6", "--n-perm", "5",
                                "--lam-grid", "0.3", "1.0", "--impute", "shuffle", "noise",
                                "--methods", "F1", "F3", "F4", "F5", "F6", "F7", "F8", "A2", "A3", "A4", "A5"])
    main(args)
    p = pd.read_csv(tmp / "out" / "preds.csv")
    assert set(["UA", "UV", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "A2", "A3", "A4", "A5"]) <= set(p.method), p.method.unique()
    need = [f"p_{k}_{md}" for k in ("a", "v", "0") for md in ("shuffle", "noise")]
    assert all(c in p.columns for c in need), p.columns.tolist()
    assert p[need].notna().all().all() and not (p.p_a_shuffle == p.p_a).all(), "填补列异常"
    print("F7 g 均值", round(float(p[p.method == "F7"].g.mean()), 3), "| 填补列 OK", need)
    print(p.groupby("method").apply(lambda d: (d.label == d.pred).mean()).round(3).to_string())
    # 多视角 VBank 路径（05b 格式）
    Xv = np.array(Xv, dtype=np.float16)
    np.save(tmp / "CREMA-D_video_clips.npy", np.array(clips))
    for k, v in enumerate(["C", "F", "E0", "E1"]):
        np.save(tmp / f"CREMA-D_video_{v}_synth_X.npy", (Xv + rng.normal(0, 0.3, Xv.shape) * k).astype(np.float16))
    args = parser().parse_args(["--feats-dir", str(tmp), "--work", str(tmp), "--dataset", "CREMA-D", "--human", str(tmp / "human.csv"),
                                "--out", str(tmp / "out_vb"), "--seeds", "0", "--max-folds", "1", "--epochs", "4", "--n-perm", "3",
                                "--lam-grid", "0.3", "--vfeat", "synth", "--vviews", "C,F", "--cross", "CREMA-D", "--tta-vviews", "E0,E1",
                                "--corrupt", "0.5", "2"])
    main(args)
    q = pd.read_csv(tmp / "out_vb" / "preds.csv")
    qc = pd.read_csv(tmp / "out_vb" / "preds_center.csv"); assert len(qc) == len(q), (len(qc), len(q))
    print("中心视角版:", qc.groupby("method").apply(lambda d: (d.label == d.pred).mean()).round(3).to_dict())
    print(q.groupby(["dataset", "method"]).apply(lambda d: (d.label == d.pred).mean()).round(3).unstack(0).to_string())
    print(pd.read_csv(tmp / "out_vb" / "diag_corrupt.csv").pivot_table(index="method", columns=["mod", "sigma"], values="uar").round(3).to_string())
    print(f"SELFTEST OK  ({tmp / 'out'})  设备={DEV}")


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats-dir"); ap.add_argument("--work"); ap.add_argument("--dataset", default="CREMA-D")
    ap.add_argument("--human"); ap.add_argument("--cross"); ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--max-folds", type=int, default=5)
    ap.add_argument("--methods", nargs="+", default=["F1", "F3", "F4", "F5", "F6", "A2", "A3", "A4", "A5"])
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--lam-grid", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--ogm-alpha", type=float, default=0.5); ap.add_argument("--n-perm", type=int, default=50)
    ap.add_argument("--vfeat", help="用 05b 多视角特征，如 g8t8（不给则用旧 npz）")
    ap.add_argument("--vviews", default="C", help="训练时随机抽取的缓存视角，逗号分隔；第一个必须是 C")
    ap.add_argument("--vdir", help="05b 输出目录（默认 = --feats-dir）")
    ap.add_argument("--tta-vviews", default="", help="测试时平均的视角（M1 式 3 视角：E0,E1,E2）；验证仍只用 C")
    ap.add_argument("--corrupt", type=float, nargs="*", default=[], help="探索性：测试时噪声 σ 列表，如 0.5 1 2")
    ap.add_argument("--uv-d", type=int, default=256, help="视频探针注意力宽度（默认 256 = 前两轮）")
    ap.add_argument("--uv-heads", type=int, default=4); ap.add_argument("--uv-drop", type=float, default=0.3)
    ap.add_argument("--impute", nargs="*", default=[], help="补充实验 S：额外的缺失模态填补方式，如 shuffle noise")
    ap.add_argument("--impute-k", type=int, default=3, help="shuffle 填补的抽样次数")
    ap.add_argument("--qmf-lam", type=float, default=0.1); ap.add_argument("--pareto-gamma", type=float, default=1.5)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--corrupt-clips", action="store_true", help="R4：保存逐片段加噪预测")
    ap.add_argument("--a6-grid", type=float, nargs="+", default=[0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    return ap


if __name__ == "__main__":
    args = parser().parse_args()
    selftest() if args.selftest else main(args)
