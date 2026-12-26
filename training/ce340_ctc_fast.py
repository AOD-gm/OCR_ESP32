# -*- coding: utf-8 -*-
"""CE340 - Fast GPU trainer for line_ctc (A100 / L4 / T4).

Why: TensorFlow's tf.nn.ctc_loss falls back to slow CPU path (~187s/epoch on A100)
when blank_index != 0. Training the EXACT same architecture in PyTorch with
CUDA cuDNN CTCLoss + bf16/fp16 autocast + large batch size (512) runs ~20-50x faster.
Weights are then copied directly into the exact Keras build_ctc() model and
exported to full-INT8 TFLite + C header using ce340_train.py utilities.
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import ce340_train as ct  # noqa: E402


class ConvBNReLU(nn.Module):
    def __init__(self, inc, outc, k=3, s=1, pad="same"):
        super().__init__()
        if isinstance(k, int):
            k = (k, k)
        if pad == "same":
            p = (k[0] // 2, k[1] // 2)
        else:
            p = 0
        self.conv = nn.Conv2d(inc, outc, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(outc, eps=1e-3, momentum=0.01)  # match Keras BN defaults
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class LineCTCNet(nn.Module):
    """Exact mirror of ce340_train.build_ctc()."""
    def __init__(self, n_ctc=ct.N_CTC):
        super().__init__()
        self.c1 = ConvBNReLU(1, 16, 3, s=2, pad="same")   # 16x256
        self.p1 = nn.MaxPool2d((2, 2))                     # 8x128
        self.c2 = ConvBNReLU(16, 32, 3, s=1, pad="same")
        self.p2 = nn.MaxPool2d((2, 1))                     # 4x128
        self.c3 = ConvBNReLU(32, 64, 3, s=1, pad="same")
        self.p3 = nn.MaxPool2d((2, 1))                     # 2x128
        self.c4 = ConvBNReLU(64, 96, (2, 3), s=1, pad="valid")  # after pad ((0,0),(1,1)) -> 1x128
        self.c5 = ConvBNReLU(96, 96, (1, 5), s=1, pad="same")
        self.drop = nn.Dropout(0.2)
        self.c6 = ConvBNReLU(96, 96, (1, 5), s=1, pad="same")
        self.head = nn.Conv2d(96, n_ctc, 1, bias=True)     # 1x128x49

    def forward(self, x):
        x = self.p1(self.c1(x))
        x = self.p2(self.c2(x))
        x = self.p3(self.c3(x))
        x = F.pad(x, (1, 1, 0, 0))  # left=1, right=1, top=0, bottom=0
        x = self.c4(x)
        x = self.c5(x)
        x = self.drop(x)
        x = self.c6(x)
        x = self.head(x)            # (B, C, 1, T)
        return x.squeeze(2)         # (B, C, T)


def copy_torch_to_keras(pt_model, k_model):
    """Copy Conv2D + BatchNorm weights from LineCTCNet to ce340_train.build_ctc()."""
    pt_convs = [m for m in pt_model.modules() if isinstance(m, nn.Conv2d)]
    pt_bns = [m for m in pt_model.modules() if isinstance(m, nn.BatchNorm2d)]
    k_convs = [l for l in k_model.layers if isinstance(l, ct.keras.layers.Conv2D)]
    k_bns = [l for l in k_model.layers if isinstance(l, ct.keras.layers.BatchNormalization)]
    assert len(pt_convs) == len(k_convs), (len(pt_convs), len(k_convs))
    assert len(pt_bns) == len(k_bns), (len(pt_bns), len(k_bns))
    for pc, kc in zip(pt_convs, k_convs):
        # PyTorch (out, in, kh, kw) -> Keras (kh, kw, in, out)
        w = pc.weight.detach().cpu().numpy().transpose(2, 3, 1, 0)
        if kc.use_bias:
            b = pc.bias.detach().cpu().numpy()
            kc.set_weights([w, b])
        else:
            kc.set_weights([w])
    for pb, kb in zip(pt_bns, k_bns):
        kb.set_weights([
            pb.weight.detach().cpu().numpy(),
            pb.bias.detach().cpu().numpy(),
            pb.running_mean.detach().cpu().numpy(),
            pb.running_var.detach().cpu().numpy(),
        ])


def make_targets(labels_np):
    """Pack padded (N, MAX_LABEL) array into 1D targets + lengths for nn.CTCLoss."""
    lengths = (labels_np >= 0).sum(axis=1).astype(np.int32)
    flat = np.concatenate([labels_np[i, :lengths[i]] for i in range(len(labels_np))]).astype(np.int64)
    return flat, lengths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=340)
    ap.add_argument("--lines-train", type=int, default=120000)
    ap.add_argument("--lines-val", type=int, default=4000)
    ap.add_argument("--lines-test", type=int, default=4000)
    ap.add_argument("--lines-eval-int8", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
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

    t0 = time.time()
    print(f"[CTC-FAST] Generating synthetic lines: train={a.lines_train} val={a.lines_val} test={a.lines_test}...", flush=True)
    Xtr, Ltr = ct.gen_lines(xtr, ytr, a.lines_train, a.seed + 10, a.workers)
    Xva, Lva = ct.gen_lines(xtr, ytr, a.lines_val, a.seed + 11, a.workers)
    Xte, Lte = ct.gen_lines(xte, yte, a.lines_test, a.seed + 12, a.workers)
    print(f"[CTC-FAST] Generated in {time.time()-t0:.1f}s | Xtr={Xtr.shape}", flush=True)

    ct.save_grid(Xte[:12], out / "samples_lines.png", cols=1)
    with open(out / "samples_lines.txt", "w", encoding="utf-8") as f:
        for l in Lte[:12]:
            f.write(ct.lab2str(l) + "\n")

    # Pre-stage dataset in GPU RAM if VRAM >= 24GB (A100!) for zero dataloader bottleneck
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0
    pin_gpu = torch.cuda.is_available() and vram_gb >= 24.0
    print(f"[CTC-FAST] VRAM={vram_gb:.1f}GB | pin_to_gpu={pin_gpu}", flush=True)

    Xtr_t = torch.from_numpy(Xtr[:, None, :, :])  # uint8 keeps ~2 GB instead of 8 GB!
    Ltr_t = torch.from_numpy(Ltr)
    Xva_t = torch.from_numpy(Xva[:, None, :, :])
    Lva_t = torch.from_numpy(Lva)
    if pin_gpu:
        Xtr_t = Xtr_t.to(device)
        Ltr_t = Ltr_t.to(device)
        Xva_t = Xva_t.to(device)
        Lva_t = Lva_t.to(device)

    model = LineCTCNet(ct.N_CTC).to(device)
    criterion = nn.CTCLoss(blank=ct.BLANK_IDX, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, epochs=a.epochs,
        steps_per_epoch=math.ceil(len(Xtr_t) / a.batch),
        pct_start=0.1,
    )

    best_val = 1e9
    best_state = None
    t_train = time.time()
    N = len(Xtr_t)
    Nv = len(Xva_t)

    for ep in range(1, a.epochs + 1):
        te = time.time()
        model.train()
        perm = torch.randperm(N, device=device if pin_gpu else "cpu")
        tr_loss = 0.0
        steps = 0
        for i in range(0, N, a.batch):
            idx = perm[i:i + a.batch]
            xb = Xtr_t[idx].to(device, dtype=torch.float32, non_blocking=True) / 255.0
            lb = Ltr_t[idx].cpu().numpy()
            tgt_flat, tgt_len = make_targets(lb)
            tgt_t = torch.from_numpy(tgt_flat).to(device, non_blocking=True)
            tlen_t = torch.from_numpy(tgt_len).to(device, non_blocking=True)
            in_len = torch.full((len(idx),), ct.T_STEPS, dtype=torch.int32, device=device)

            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(xb)  # (B, C, T)
                log_probs = F.log_softmax(logits.float(), dim=1).permute(2, 0, 1)  # (T, B, C)
            else:
                logits = model(xb)
                log_probs = F.log_softmax(logits, dim=1).permute(2, 0, 1)
            loss = criterion(log_probs, tgt_t, in_len, tlen_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())
            steps += 1

        model.eval()
        va_loss = 0.0
        vsteps = 0
        with torch.no_grad():
            for i in range(0, Nv, a.batch):
                xb = Xva_t[i:i + a.batch].to(device, dtype=torch.float32, non_blocking=True) / 255.0
                lb = Lva_t[i:i + a.batch].cpu().numpy()
                tgt_flat, tgt_len = make_targets(lb)
                tgt_t = torch.from_numpy(tgt_flat).to(device, non_blocking=True)
                tlen_t = torch.from_numpy(tgt_len).to(device, non_blocking=True)
                in_len = torch.full((xb.size(0),), ct.T_STEPS, dtype=torch.int32, device=device)
                logits = model(xb)
                log_probs = F.log_softmax(logits, dim=1).permute(2, 0, 1)
                va_loss += float(criterion(log_probs, tgt_t, in_len, tlen_t).item())
                vsteps += 1

        tr_loss /= max(1, steps)
        va_loss /= max(1, vsteps)
        mark = ""
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, out / "line_ctc_best.pt")
            mark = " *"
        print(f"Ep {ep:02d}/{a.epochs} | {time.time()-te:.1f}s | loss={tr_loss:.4f} | val_loss={va_loss:.4f} | lr={sched.get_last_lr()[0]:.5f}{mark}", flush=True)

    tt = time.time() - t_train
    model.load_state_dict(best_state)
    model.eval()
    print(f"[CTC-FAST] Done training in {tt/60:.1f} min | best val_loss={best_val:.4f}", flush=True)

    # Copy weights -> exact Keras build_ctc() -> export Float32 .h5 + INT8 .tflite + .h
    k_model = ct.build_ctc()
    copy_torch_to_keras(model, k_model)
    best_h5 = out / "line_ctc_float.h5"
    k_model.save(str(best_h5))
    macs = ct.count_macs(k_model)

    # Evaluate Float32 (using PyTorch on GPU for speed, verified against Keras!)
    preds_f = []
    with torch.no_grad():
        for i in range(0, len(Xte), 512):
            xb = torch.from_numpy(Xte[i:i + 512, None, :, :]).to(device, dtype=torch.float32) / 255.0
            o = model(xb).permute(0, 2, 1).cpu().numpy()  # (B, T, C)
            for j in range(len(o)):
                preds_f.append(ct.greedy_decode(o[j]))
    mf = ct.line_metrics(preds_f, Lte)
    print(f"[CTC-FAST] Float32: CER={mf['cer']*100:.2f}% | line_acc={mf['line_acc']*100:.2f}%", flush=True)

    # Verify weight copy matches Keras output
    sample_pt = model(torch.from_numpy(Xte[:4, None, :, :]).to(device, dtype=torch.float32) / 255.0).permute(0, 2, 1).detach().cpu().numpy()
    sample_kr = k_model(Xte[:4].astype(np.float32)[..., None] / 255.0, training=False).numpy()[:, 0]
    max_diff = float(np.abs(sample_pt - sample_kr).max())
    print(f"[CTC-FAST] Torch vs Keras max_abs_diff = {max_diff:.6f}", flush=True)

    # Export full-INT8 TFLite + C header
    rng = np.random.default_rng(a.seed)
    rep = Xtr[rng.choice(len(Xtr), min(400, len(Xtr)), replace=False)]
    data8 = ct.convert_int8(k_model, rep, out / "line_ctc_int8.tflite")
    ct.write_header(data8, out / "line_ctc_model_data.h", "line_model_data")
    n8 = min(len(Xte), a.lines_eval_int8)
    p8, qin, qout = ct.run_tflite_batch(
        data8, ct.to_int8_input(Xte[:n8])[..., None],
        lambda o: ct.greedy_decode(o[0].astype(np.int32)),
    )
    m8 = ct.line_metrics(p8, Lte[:n8])
    print(f"[CTC-FAST] INT8   : CER={m8['cer']*100:.2f}% | line_acc={m8['line_acc']*100:.2f}% | size={len(data8)} B ({len(data8)/1024:.1f} KB)", flush=True)
    for k, v in m8["by_length"].items():
        print(f"     {k:>6} ky tu: CER={v['cer']*100:.2f}%  dung_ca_dong={v['line_acc']*100:.1f}%  (n={v['n']})", flush=True)
    with open(out / "samples_lines_pred.txt", "w", encoding="utf-8") as f:
        for i in range(min(40, n8)):
            f.write(f"GT  : {ct.lab2str(Lte[i])}\nINT8: {ct.lab2str(p8[i])}\n\n")

    # Merge into existing metrics.json (keeping char_S/M/L intact!)
    mp = out / "metrics.json"
    metrics = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"char": {}}
    metrics["line_ctc"] = {
        "trainer": "pytorch_cuda_fast",
        "params": int(k_model.count_params()),
        "macs": macs,
        "int8_bytes": len(data8),
        "train_seconds": round(tt, 1),
        "best_val_loss": float(best_val),
        "torch_keras_max_diff": max_diff,
        "float": mf,
        "int8": m8,
        "n_eval_int8": n8,
        "input_quant": [float(qin[0]), int(qin[1])],
        "output_quant": [float(qout[0]), int(qout[1])],
        "ops": ct.tflite_ops(data8),
        "input_shape": [ct.LINE_H, ct.LINE_W],
        "t_steps": ct.T_STEPS,
        "blank_idx": ct.BLANK_IDX,
        "space_idx": ct.SPACE_IDX,
    }
    mp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[CTC-FAST] ALL DONE! Saved to {out}", flush=True)


if __name__ == "__main__":
    main()
