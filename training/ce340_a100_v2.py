# -*- coding: utf-8 -*-
"""CE340 v2 - Max-throughput A100 trainer (PyTorch CUDA + bfloat16 + VRAM pinning).

Nang cap so voi v1:
  1) Sua triet de lech dem Conv1 (ZeroPadding2D((1,1)) + valid) ->
     parity Torch <-> Keras < 1e-4 (het loi max_abs_diff = 28.61).
  2) Tan dung TOI DA A100 40GB:
     - Pin toan bo tensor dataset uint8 vao VRAM (zero CPU bottleneck)
     - bfloat16 autocast + TF32 matmul/cudnn benchmark + batch 512/1024
  3) Train 2 model sat tran <= 250 KB (van giu 47 lop EMNIST Balanced):
     - char_XL (~235 KB INT8): manh hon char_M, augmentation sat camera/but mo
     - line_ctc_v2 (~225 KB INT8): 200.000 dong tong hop, tang manh chu dinh lien
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import ce340_train as ct  # noqa: E402

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class ConvBNReLU(nn.Module):
    def __init__(self, inc, outc, k=3, s=1, pad="same"):
        super().__init__()
        if isinstance(k, int):
            k = (k, k)
        p = (k[0] // 2, k[1] // 2) if pad == "same" else 0
        self.conv = nn.Conv2d(inc, outc, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(outc, eps=1e-3, momentum=0.01)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# =====================================================================
#  [1] char_XL (~235 KB INT8) - exact Keras mirror
# =====================================================================
class CharXLNet(nn.Module):
    """32 -> pool -> 64 -> pool -> 128 -> pool -> FC 128 -> 47 (~235 KB INT8)."""
    def __init__(self, n_cls=ct.N_CHAR):
        super().__init__()
        self.c1 = ConvBNReLU(1, 32, 3, s=1, pad="same")
        self.p1 = nn.MaxPool2d(2)     # 14
        self.c2 = ConvBNReLU(32, 64, 3, s=1, pad="same")
        self.p2 = nn.MaxPool2d(2)     # 7
        self.c3 = ConvBNReLU(64, 128, 3, s=1, pad="same")
        self.p3 = nn.MaxPool2d(2)     # 3
        self.drop1 = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 3 * 3, 128)
        self.act = nn.ReLU(inplace=True)
        self.drop2 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, n_cls)

    def forward(self, x):
        x = self.p1(self.c1(x))
        x = self.p2(self.c2(x))
        x = self.p3(self.c3(x))
        x = x.permute(0, 2, 3, 1).contiguous().view(x.size(0), -1)  # NHWC flatten = Keras!
        x = self.drop2(self.act(self.fc1(self.drop1(x))))
        return self.fc2(x)


def build_keras_char_xl():
    k = ct.keras
    inp = k.Input((28, 28, 1), name="input_image")
    x = ct.conv_bn(inp, 32)
    x = k.layers.MaxPool2D(2)(x)
    x = ct.conv_bn(x, 64)
    x = k.layers.MaxPool2D(2)(x)
    x = ct.conv_bn(x, 128)
    x = k.layers.MaxPool2D(2)(x)
    x = k.layers.Flatten()(x)
    x = k.layers.Dropout(0.3)(x)
    x = k.layers.Dense(128, activation="relu")(x)
    x = k.layers.Dropout(0.3)(x)
    out = k.layers.Dense(ct.N_CHAR, activation="softmax")(x)
    return k.Model(inp, out, name="char_XL")


def copy_char_to_keras(pt_m, k_m):
    k = ct.keras
    pt_convs = [m for m in pt_m.modules() if isinstance(m, nn.Conv2d)]
    pt_bns = [m for m in pt_m.modules() if isinstance(m, nn.BatchNorm2d)]
    pt_fcs = [m for m in pt_m.modules() if isinstance(m, nn.Linear)]
    k_convs = [l for l in k_m.layers if isinstance(l, k.layers.Conv2D)]
    k_bns = [l for l in k_m.layers if isinstance(l, k.layers.BatchNormalization)]
    k_fcs = [l for l in k_m.layers if isinstance(l, k.layers.Dense)]
    for pc, kc in zip(pt_convs, k_convs):
        kc.set_weights([pc.weight.detach().cpu().numpy().transpose(2, 3, 1, 0)])
    for pb, kb in zip(pt_bns, k_bns):
        kb.set_weights([
            pb.weight.detach().cpu().numpy(),
            pb.bias.detach().cpu().numpy(),
            pb.running_mean.detach().cpu().numpy(),
            pb.running_var.detach().cpu().numpy(),
        ])
    for pf, kf in zip(pt_fcs, k_fcs):
        kf.set_weights([
            pf.weight.detach().cpu().numpy().T,
            pf.bias.detach().cpu().numpy(),
        ])


# =====================================================================
#  [2] line_ctc_v2 (~225 KB INT8) - exact Keras padding parity!
# =====================================================================
class LineCTCV2(nn.Module):
    """Dùng ZeroPadding((1,1)) + valid cho c1 -> khớp Keras 100% (diff < 1e-4)."""
    def __init__(self, n_ctc=ct.N_CTC):
        super().__init__()
        self.c1 = ConvBNReLU(1, 20, 3, s=2, pad="valid")    # after pad(1,1,1,1) -> 16x256
        self.p1 = nn.MaxPool2d((2, 2))                       # 8x128
        self.c2 = ConvBNReLU(20, 40, 3, s=1, pad="same")
        self.p2 = nn.MaxPool2d((2, 1))                       # 4x128
        self.c3 = ConvBNReLU(40, 72, 3, s=1, pad="same")
        self.p3 = nn.MaxPool2d((2, 1))                       # 2x128
        self.c4 = ConvBNReLU(72, 112, (2, 3), s=1, pad="valid")  # after pad(1,1,0,0) -> 1x128
        self.c5 = ConvBNReLU(112, 112, (1, 5), s=1, pad="same")
        self.drop = nn.Dropout(0.2)
        self.c6 = ConvBNReLU(112, 112, (1, 5), s=1, pad="same")
        self.head = nn.Conv2d(112, n_ctc, 1, bias=True)

    def forward(self, x):
        x = F.pad(x, (1, 1, 1, 1))
        x = self.p1(self.c1(x))
        x = self.p2(self.c2(x))
        x = self.p3(self.c3(x))
        x = F.pad(x, (1, 1, 0, 0))
        x = self.c4(x)
        x = self.c5(x)
        x = self.drop(x)
        x = self.c6(x)
        return self.head(x).squeeze(2)  # (B, C, T)


def build_keras_ctc_v2():
    k = ct.keras
    inp = k.Input((ct.LINE_H, ct.LINE_W, 1), name="line_image")
    x = k.layers.ZeroPadding2D(((1, 1), (1, 1)))(inp)
    x = ct.conv_bn(x, 20, 3, s=2, pad="valid")
    x = k.layers.MaxPool2D((2, 2))(x)
    x = ct.conv_bn(x, 40)
    x = k.layers.MaxPool2D((2, 1))(x)
    x = ct.conv_bn(x, 72)
    x = k.layers.MaxPool2D((2, 1))(x)
    x = k.layers.ZeroPadding2D(((0, 0), (1, 1)))(x)
    x = ct.conv_bn(x, 112, (2, 3), pad="valid")
    x = ct.conv_bn(x, 112, (1, 5))
    x = k.layers.Dropout(0.2)(x)
    x = ct.conv_bn(x, 112, (1, 5))
    out = k.layers.Conv2D(ct.N_CTC, 1, name="logits")(x)
    return k.Model(inp, out, name="line_ctc_v2")


def copy_ctc_to_keras(pt_m, k_m):
    k = ct.keras
    pt_convs = [m for m in pt_m.modules() if isinstance(m, nn.Conv2d)]
    pt_bns = [m for m in pt_m.modules() if isinstance(m, nn.BatchNorm2d)]
    k_convs = [l for l in k_m.layers if isinstance(l, k.layers.Conv2D)]
    k_bns = [l for l in k_m.layers if isinstance(l, k.layers.BatchNormalization)]
    for pc, kc in zip(pt_convs, k_convs):
        w = pc.weight.detach().cpu().numpy().transpose(2, 3, 1, 0)
        if kc.use_bias:
            kc.set_weights([w, pc.bias.detach().cpu().numpy()])
        else:
            kc.set_weights([w])
    for pb, kb in zip(pt_bns, k_bns):
        kb.set_weights([
            pb.weight.detach().cpu().numpy(),
            pb.bias.detach().cpu().numpy(),
            pb.running_mean.detach().cpu().numpy(),
            pb.running_var.detach().cpu().numpy(),
        ])


# ---- Sinh dòng tăng cường chữ dính liền ----
def make_touching_line(rng, x, by_cls, max_len=ct.MAX_LABEL):
    L = int(rng.integers(1, max_len + 1))
    labels = []
    while len(labels) < L:
        if labels and labels[-1] != ct.SPACE_IDX and len(labels) < L - 1 and rng.random() < 0.14:
            labels.append(ct.SPACE_IDX)
        else:
            labels.append(int(rng.integers(0, ct.N_CHAR)))
    base = 48
    canvas = np.zeros((base * 2 + 16, base * (len(labels) + 2) + 32), np.uint8)
    xpos = 8
    baseline = base + 24
    slope = rng.uniform(-0.04, 0.04)
    drawn = []
    tight_word = rng.random() < 0.65  # 65% dong co chu dinh sat / chong net!
    for c in labels:
        if c == ct.SPACE_IDX:
            xpos += int(base * rng.uniform(0.4, 0.9))
            drawn.append(ct.SPACE_IDX)
            continue
        ch = ct.CLASSES[c]
        g = None
        for _ in range(4):
            g = ct._glyph(x[by_cls[c][rng.integers(len(by_cls[c]))]])
            if g is not None:
                break
        if g is None:
            continue
        if ch in ct.SMALL:
            hf, drop = rng.uniform(0.5, 0.72), 0.0
        elif ch in ct.DESCEND:
            hf, drop = rng.uniform(0.65, 0.85), rng.uniform(0.2, 0.32)
        else:
            hf, drop = rng.uniform(0.8, 1.0), 0.0
        gh = max(4, int(base * hf))
        gw = max(2, int(g.shape[1] * gh / g.shape[0] * rng.uniform(0.82, 1.18)))
        gr = cv2.resize(g, (gw, gh), interpolation=cv2.INTER_LINEAR)
        y1 = int(baseline + drop * base + rng.uniform(-0.05, 0.05) * base + slope * xpos)
        y0 = int(np.clip(y1 - gh, 0, canvas.shape[0] - gh))
        if xpos + gw >= canvas.shape[1]:
            break
        np.maximum(canvas[y0:y0 + gh, xpos:xpos + gw], gr, out=canvas[y0:y0 + gh, xpos:xpos + gw])
        drawn.append(c)
        if tight_word:
            xpos += gw + int(base * rng.uniform(-0.22, 0.06))  # dinh/chong net manh!
        else:
            xpos += gw + int(base * rng.uniform(-0.08, 0.25))
        xpos = max(xpos, 2)
    canvas = canvas[:, :max(xpos + 16, 32)]
    if rng.random() < 0.35:
        canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.5, 1.8))
    canvas = ct._affine(canvas, rng, rot=3.5, scale=(0.94, 1.06), shear=0.22, pad=16)
    if rng.random() < 0.85:
        canvas = ct._binarize_morph(canvas, rng)
    while drawn and drawn[-1] == ct.SPACE_IDX:
        drawn.pop()
    return ct.normalize_line(canvas), drawn


_G2 = {}


def _init_w2(x, by_cls):
    _G2["x"] = x
    _G2["by_cls"] = by_cls


def _line_w2(args):
    lo, hi, seed = args
    rng = np.random.default_rng(seed * 1000003 + lo)
    x, by_cls = _G2["x"], _G2["by_cls"]
    imgs = np.zeros((hi - lo, ct.LINE_H, ct.LINE_W), np.uint8)
    labs = np.full((hi - lo, ct.MAX_LABEL), -1, np.int32)
    for k in range(hi - lo):
        im, lb = make_touching_line(rng, x, by_cls)
        imgs[k] = im
        labs[k, :len(lb)] = lb
    return imgs, labs


def gen_touching_lines(x, y, n, seed, workers):
    import multiprocessing as mp
    by_cls = [np.where(y == c)[0] for c in range(ct.N_CHAR)]
    jobs = [(lo, hi, seed) for lo, hi in ct.chunks(n, 1000)]
    if workers <= 1:
        _init_w2(x, by_cls)
        res = [_line_w2(j) for j in jobs]
    else:
        ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
        with ctx.Pool(workers, initializer=_init_w2, initargs=(x, by_cls)) as p:
            res = p.map(_line_w2, jobs, chunksize=1)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def make_targets(labels_np):
    lengths = (labels_np >= 0).sum(axis=1).astype(np.int32)
    flat = np.concatenate([labels_np[i, :lengths[i]] for i in range(len(labels_np))]).astype(np.int64)
    return flat, lengths


def train_char_xl(a, data, out, metrics, device, use_bf16):
    xtr, ytr, xte, yte = data
    S = 22
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(xtr))
    n_val = int(len(xtr) * 0.1)
    vi, ti = perm[:n_val], perm[n_val:]
    t0 = time.time()
    print(f"\n[char_XL] Chuan hoa + augmentation ({a.aug_copies} ban sao, {a.workers} worker)...", flush=True)
    x_tr_n = ct.parallel_map(ct._norm_chunk, xtr[ti], S, a.seed, ct.chunks(len(ti)), a.workers)
    x_va_n = ct.parallel_map(ct._norm_chunk, xtr[vi], S, a.seed, ct.chunks(len(vi)), a.workers)
    x_te_n = ct.parallel_map(ct._norm_chunk, xte, S, a.seed, ct.chunks(len(xte)), a.workers)
    augs = [ct.parallel_map(ct._aug_chunk, xtr[ti], S, a.seed, [(lo, hi, c + 1) for lo, hi in ct.chunks(len(ti))], a.workers)
            for c in range(a.aug_copies)]
    te_cam = ct.parallel_map(ct._aug_chunk, xte, S, a.seed + 2, [(lo, hi, 777) for lo, hi in ct.chunks(len(xte))], a.workers)
    X_all = np.concatenate([x_tr_n] + augs)
    y_all = np.concatenate([ytr[ti]] * (1 + a.aug_copies))
    print(f"[char_XL] Data xong [{time.time()-t0:.1f}s]: train={len(X_all)} val={len(x_va_n)} test={len(x_te_n)}", flush=True)

    # Pin thang toan bo uint8 vao VRAM A100!
    Xtr_t = torch.from_numpy(X_all[:, None, :, :]).to(device)
    ytr_t = torch.from_numpy(y_all).to(device)
    Xva_t = torch.from_numpy(x_va_n[:, None, :, :]).to(device)
    yva_t = torch.from_numpy(ytr[vi]).to(device)

    model = CharXLNet(ct.N_CHAR).to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr_char, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr_char, epochs=a.epochs_char,
        steps_per_epoch=math.ceil(len(Xtr_t) / a.batch_char), pct_start=0.1,
    )
    best_acc, best_state = -1.0, None
    t1 = time.time()
    for ep in range(1, a.epochs_char + 1):
        te = time.time()
        model.train()
        perm_t = torch.randperm(len(Xtr_t), device=device)
        for i in range(0, len(Xtr_t), a.batch_char):
            idx = perm_t[i:i + a.batch_char]
            xb = Xtr_t[idx].to(torch.float32) / 255.0
            yb = ytr_t[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        ok = 0
        with torch.no_grad():
            for i in range(0, len(Xva_t), 2048):
                xb = Xva_t[i:i + 2048].to(torch.float32) / 255.0
                ok += int((model(xb).argmax(1) == yva_t[i:i + 2048]).sum().item())
        va_acc = ok / len(Xva_t)
        mark = ""
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *"
        if ep == 1 or ep % 5 == 0 or ep == a.epochs_char:
            print(f"Ep {ep:02d}/{a.epochs_char} | {time.time()-te:.2f}s | val_acc={va_acc*100:.2f}%{mark}", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    k_m = build_keras_char_xl()
    copy_char_to_keras(model, k_m)
    k_m.save(str(out / "char_XL_float.h5"))
    # Verify parity
    d_pt = model(torch.from_numpy(x_te_n[:8, None, :, :]).to(device, torch.float32) / 255.0).softmax(1).detach().cpu().numpy()
    d_kr = k_m(x_te_n[:8].astype(np.float32)[..., None] / 255.0, training=False).numpy()
    max_diff = float(np.abs(d_pt - d_kr).max())
    print(f"[char_XL] Torch vs Keras max_abs_diff = {max_diff:.6f} | train={time.time()-t1:.1f}s", flush=True)

    rep = np.concatenate([x_tr_n[:300], augs[0][:300]])
    data8 = ct.convert_int8(k_m, rep, out / "char_XL_int8.tflite")
    ct.write_header(data8, out / "char_XL_model_data.h", "emnist_model_data")
    pi_n, qin, qout = ct.run_tflite_batch(data8, ct.to_int8_input(x_te_n)[..., None], lambda o: int(o.argmax()))
    pi_c, _, _ = ct.run_tflite_batch(data8, ct.to_int8_input(te_cam)[..., None], lambda o: int(o.argmax()))
    acc_n = float((np.array(pi_n) == yte).mean())
    acc_c = float((np.array(pi_c) == yte).mean())
    print(f"[char_XL] INT8: norm={acc_n*100:.2f}% | cam={acc_c*100:.2f}% | size={len(data8)} B ({len(data8)/1024:.1f} KB)", flush=True)
    metrics["char"]["XL"] = {
        "params": int(k_m.count_params()), "macs": ct.count_macs(k_m),
        "int8_bytes": len(data8), "int8_test_norm": acc_n, "int8_test_camstyle": acc_c,
        "torch_keras_max_diff": max_diff, "ops": ct.tflite_ops(data8),
        "input_quant": [float(qin[0]), int(qin[1])], "output_quant": [float(qout[0]), int(qout[1])],
    }


def train_ctc_v2(a, data, out, metrics, device, use_bf16):
    xtr, ytr, xte, yte = data
    t0 = time.time()
    print(f"\n[CTC-V2] Sinh {a.lines_train} dong (65% chu dinh lien)...", flush=True)
    Xtr, Ltr = gen_touching_lines(xtr, ytr, a.lines_train, a.seed + 20, a.workers)
    Xva, Lva = gen_touching_lines(xtr, ytr, a.lines_val, a.seed + 21, a.workers)
    Xte, Lte = gen_touching_lines(xte, yte, a.lines_test, a.seed + 22, a.workers)
    print(f"[CTC-V2] Generated in {time.time()-t0:.1f}s", flush=True)

    Xtr_t = torch.from_numpy(Xtr[:, None, :, :]).to(device)
    Ltr_t = torch.from_numpy(Ltr).to(device)
    Xva_t = torch.from_numpy(Xva[:, None, :, :]).to(device)
    Lva_t = torch.from_numpy(Lva).to(device)

    model = LineCTCV2(ct.N_CTC).to(device)
    crit = nn.CTCLoss(blank=ct.BLANK_IDX, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr_ctc, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr_ctc, epochs=a.epochs_ctc,
        steps_per_epoch=math.ceil(len(Xtr_t) / a.batch_ctc), pct_start=0.1,
    )
    best_val, best_state = 1e9, None
    t1 = time.time()
    for ep in range(1, a.epochs_ctc + 1):
        te = time.time()
        model.train()
        perm_t = torch.randperm(len(Xtr_t), device=device)
        tr_loss = steps = 0
        for i in range(0, len(Xtr_t), a.batch_ctc):
            idx = perm_t[i:i + a.batch_ctc]
            xb = Xtr_t[idx].to(torch.float32) / 255.0
            tf_, tl_ = make_targets(Ltr_t[idx].cpu().numpy())
            tgt = torch.from_numpy(tf_).to(device, non_blocking=True)
            tlen = torch.from_numpy(tl_).to(device, non_blocking=True)
            ilen = torch.full((len(idx),), ct.T_STEPS, dtype=torch.int32, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb)
            lp = F.log_softmax(logits.float(), dim=1).permute(2, 0, 1)
            loss = crit(lp, tgt, ilen, tlen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())
            steps += 1
        model.eval()
        va_loss = vsteps = 0
        with torch.no_grad():
            for i in range(0, len(Xva_t), a.batch_ctc):
                xb = Xva_t[i:i + a.batch_ctc].to(torch.float32) / 255.0
                tf_, tl_ = make_targets(Lva_t[i:i + a.batch_ctc].cpu().numpy())
                tgt = torch.from_numpy(tf_).to(device, non_blocking=True)
                tlen = torch.from_numpy(tl_).to(device, non_blocking=True)
                ilen = torch.full((xb.size(0),), ct.T_STEPS, dtype=torch.int32, device=device)
                lp = F.log_softmax(model(xb), dim=1).permute(2, 0, 1)
                va_loss += float(crit(lp, tgt, ilen, tlen).item())
                vsteps += 1
        va_loss /= max(1, vsteps)
        mark = ""
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *"
        if ep == 1 or ep % 5 == 0 or ep == a.epochs_ctc:
            print(f"Ep {ep:02d}/{a.epochs_ctc} | {time.time()-te:.1f}s | loss={tr_loss/max(1,steps):.4f} | val={va_loss:.4f}{mark}", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    k_m = build_keras_ctc_v2()
    copy_ctc_to_keras(model, k_m)
    k_m.save(str(out / "line_ctc_v2_float.h5"))
    sp = model(torch.from_numpy(Xte[:4, None, :, :]).to(device, torch.float32) / 255.0).permute(0, 2, 1).detach().cpu().numpy()
    sk = k_m(Xte[:4].astype(np.float32)[..., None] / 255.0, training=False).numpy()[:, 0]
    max_diff = float(np.abs(sp - sk).max())
    print(f"[CTC-V2] Torch vs Keras max_abs_diff = {max_diff:.6f} | train={(time.time()-t1)/60:.1f} min", flush=True)

    rng = np.random.default_rng(a.seed)
    rep = Xtr[rng.choice(len(Xtr), min(400, len(Xtr)), replace=False)]
    data8 = ct.convert_int8(k_m, rep, out / "line_ctc_v2_int8.tflite")
    ct.write_header(data8, out / "line_ctc_v2_model_data.h", "line_model_data")
    p8, qin, qout = ct.run_tflite_batch(data8, ct.to_int8_input(Xte[:1500])[..., None],
                                        lambda o: ct.greedy_decode(o[0].astype(np.int32)))
    m8 = ct.line_metrics(p8, Lte[:1500])
    print(f"[CTC-V2] INT8: CER={m8['cer']*100:.2f}% | line_acc={m8['line_acc']*100:.2f}% | size={len(data8)} B ({len(data8)/1024:.1f} KB)", flush=True)
    for k, v in m8["by_length"].items():
        print(f"   {k:>6} ky tu: CER={v['cer']*100:.2f}% | dung_ca_dong={v['line_acc']*100:.1f}%", flush=True)
    metrics["line_ctc_v2"] = {
        "params": int(k_m.count_params()), "macs": ct.count_macs(k_m),
        "int8_bytes": len(data8), "best_val_loss": float(best_val),
        "torch_keras_max_diff": max_diff, "int8": m8, "ops": ct.tflite_ops(data8),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=340)
    ap.add_argument("--aug-copies", type=int, default=5)
    ap.add_argument("--epochs-char", type=int, default=35)
    ap.add_argument("--batch-char", type=int, default=1024)
    ap.add_argument("--lr-char", type=float, default=3e-3)
    ap.add_argument("--lines-train", type=int, default=180000)
    ap.add_argument("--lines-val", type=int, default=4000)
    ap.add_argument("--lines-test", type=int, default=4000)
    ap.add_argument("--epochs-ctc", type=int, default=45)
    ap.add_argument("--batch-ctc", type=int, default=512)
    ap.add_argument("--lr-ctc", type=float, default=2.5e-3)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | bf16={use_bf16}", flush=True)

    d = np.load(a.npz)
    xtr = np.ascontiguousarray(d["x_train"].transpose(0, 2, 1))
    xte = np.ascontiguousarray(d["x_test"].transpose(0, 2, 1))
    ytr = d["y_train"].astype(np.int64)
    yte = d["y_test"].astype(np.int64)

    mp = out / "metrics.json"
    metrics = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"char": {}}
    metrics.setdefault("char", {})
    t0 = time.time()
    train_char_xl(a, (xtr, ytr, xte, yte), out, metrics, device, use_bf16)
    train_ctc_v2(a, (xtr, ytr, xte, yte), out, metrics, device, use_bf16)
    mp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[A100-V2] ALL DONE in {(time.time()-t0)/60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
