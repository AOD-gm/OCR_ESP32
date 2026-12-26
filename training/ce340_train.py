# -*- coding: utf-8 -*-
"""CE340 - Train model nhan dien chu viet tay cho ESP32-S3 (TFLM INT8).

Mot script duy nhat, chay duoc tren Google Colab (GPU) va tren laptop (CPU,
che do --quick de kiem tra loi). Gom 2 phan:

  [A] Model KY TU (28x28 -> 47 lop EMNIST Balanced), ho LeNet, 3 bien the S/M/L.
      - Du lieu duoc chuan hoa bang CUNG thuat toan voi firmware
        (normalize_char: bbox -> co canh dai ve S px -> giua 28x28 -> trong tam).
      - Augmentation mo phong anh camera (xoay/nghieng/co gian, nhi phan hoa,
        doi do day net) de thu hep khoang cach EMNIST <-> camera.
  [B] Model DONG (CRNN-CTC thuan tich chap, 32x512 -> 128 buoc x 49 lop),
      train tren dong chu tong hop ghep tu ky tu EMNIST.

Quy uoc anh: chu SANG (255) tren nen TOI (0), anh DUNG (upright).
Anh trong npz EMNIST bi chuyen vi -> upright = raw.T.

Input model INT8: int8 = u8 - 128 (scale 1/255, zp -128), giong firmware.

Dau ra (thu muc --out):
  char_{S,M,L}_float.h5, char_{S,M,L}_int8.tflite, char_{S,M,L}_model_data.h
  line_ctc_float.h5, line_ctc_int8.tflite, line_ctc_model_data.h
  metrics.json, confusion_char_*.csv, per_class_char_*.csv, train_log.txt,
  samples_*.png, config.json (seed, phien ban thu vien, tham so)
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

def _need_legacy_keras():
    """TF>=2.16 mac dinh Keras 3 -> chuyen ve Keras 2 (goi tf_keras)."""
    try:
        from importlib.metadata import version
        v = version("tensorflow") if True else ""
    except Exception:
        try:
            from importlib.metadata import version
            v = version("tensorflow-cpu")
        except Exception:
            return False
    major, minor = (int(p) for p in v.split(".")[:2])
    return (major, minor) >= (2, 16)


if _need_legacy_keras():
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import cv2  # noqa: E402
import tensorflow as tf  # noqa: E402

keras = tf.keras
try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")
N_CHAR = 47
SPACE_IDX = 47
BLANK_IDX = 48
N_CTC = 49
LINE_H, LINE_W = 32, 512
T_STEPS = LINE_W // 4  # 128
MAX_LABEL = 32

SMALL = set("aenr")      # chu thuong khong co phan dau/duoi
ASCEND = set("bdfht")    # chu thuong co phan dau
DESCEND = set("gq")      # chu thuong co phan duoi

LOG_FILE = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(s + "\n")


# =====================================================================
#  CHUAN HOA DUNG CHUNG VOI FIRMWARE
# =====================================================================
def _round_away(v):
    """Giong firmware: (int)(d + (d>=0 ? 0.5 : -0.5))."""
    return int(v + 0.5) if v >= 0 else int(v - 0.5)


def normalize_char(img, S=22, com=True, thr=30):
    """Anh xam/mask (chu sang) bat ky -> 28x28 uint8 dung nhu firmware.

    1) bbox cac pixel > thr  2) co canh dai ve S (giu ti le, INTER_AREA,
    canh ngan = (w*S)//h nhu C)  3) dat giua 28x28  4) dich trong tam ve
    (14,14) bang so nguyen."""
    m = img > thr
    if not m.any():
        return np.zeros((28, 28), np.uint8)
    ys = np.where(m.any(1))[0]
    xs = np.where(m.any(0))[0]
    crop = img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].astype(np.float32)
    h, w = crop.shape
    if h > w:
        th, tw = S, max(1, (w * S) // h)
    else:
        tw, th = S, max(1, (h * S) // w)
    interp = cv2.INTER_AREA if (h >= th and w >= tw) else cv2.INTER_LINEAR
    r = cv2.resize(crop, (tw, th), interpolation=interp)
    out = np.zeros((28, 28), np.float32)
    oy, ox = (28 - th) // 2, (28 - tw) // 2
    out[oy:oy + th, ox:ox + tw] = r
    if com:
        tot = out.sum()
        if tot > 0:
            yy, xx = np.mgrid[0:28, 0:28]
            cy = float((out * yy).sum() / tot)
            cx = float((out * xx).sum() / tot)
            sy, sx = _round_away(14.0 - cy), _round_away(14.0 - cx)
            if sy or sx:
                M = np.float32([[1, 0, sx], [0, 1, sy]])
                out = cv2.warpAffine(out, M, (28, 28), flags=cv2.INTER_NEAREST,
                                     borderValue=0)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def normalize_line(img, H=LINE_H, W=LINE_W, thr=30, margin=2):
    """Dai chu (chu sang) -> HxW uint8: bbox -> co cao ve H-2*margin
    (giu ti le; neu qua rong thi co theo chieu ngang) -> can giua doc,
    can trai ngang tai x=margin. Firmware lam y het."""
    out = np.zeros((H, W), np.uint8)
    m = img > thr
    if not m.any():
        return out
    ys = np.where(m.any(1))[0]
    xs = np.where(m.any(0))[0]
    crop = img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].astype(np.float32)
    h, w = crop.shape
    th = H - 2 * margin
    tw = max(1, (w * th) // h)
    if tw > W - 2 * margin:
        tw = W - 2 * margin
        th = max(1, (h * tw) // w)
    interp = cv2.INTER_AREA if (h >= th and w >= tw) else cv2.INTER_LINEAR
    r = cv2.resize(crop, (tw, th), interpolation=interp)
    oy = (H - th) // 2
    out[oy:oy + th, margin:margin + tw] = np.clip(r + 0.5, 0, 255).astype(np.uint8)
    return out


# =====================================================================
#  AUGMENTATION MO PHONG CAMERA
# =====================================================================
def _affine(img, rng, rot=12, scale=(0.85, 1.15), shear=0.25, pad=None):
    h, w = img.shape
    if pad is None:
        pad = max(h, w) // 4
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    H, W = big.shape
    c = (W / 2.0, H / 2.0)
    M = cv2.getRotationMatrix2D(c, rng.uniform(-rot, rot), rng.uniform(*scale))
    sh = rng.uniform(-shear, shear)
    S = np.float32([[1, sh, -sh * c[1]], [0, 1, 0], [0, 0, 1]])
    M = (np.vstack([M, [0, 0, 1]]) @ S)[:2].astype(np.float32)
    return cv2.warpAffine(big, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)


def _binarize_morph(img, rng):
    """Nhi phan hoa nguong ngau nhien + doi do day net (giong mask firmware)."""
    t = rng.uniform(50, 170)
    b = ((img > t) * 255).astype(np.uint8)
    k = rng.integers(0, 6)
    k3 = np.ones((3, 3), np.uint8)
    if k == 1:
        e = cv2.erode(b, k3)
        if e.sum() > 0.35 * b.sum():
            b = e
    elif k == 2:
        b = cv2.dilate(b, k3)
    elif k == 3:
        b = cv2.dilate(b, k3, iterations=2)
    elif k == 4:
        b = cv2.dilate(b, np.ones((2, 2), np.uint8))
    return b


def camera_render(img28, rng, S=22):
    """1 anh EMNIST upright 28x28 -> 1 anh 28x28 kieu camera da chuan hoa."""
    big = cv2.resize(img28, (84, 84), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3:
        big = cv2.GaussianBlur(big, (0, 0), rng.uniform(0.5, 2.0))
    w = _affine(big, rng)
    if rng.random() < 0.8:
        w = _binarize_morph(w, rng)
    s = int(np.clip(S + rng.integers(-2, 3), 14, 26))
    out = normalize_char(w, S=s)
    if out.max() == 0:
        out = normalize_char(img28, S=S)
    return out


# ---- worker cho multiprocessing (Windows spawn -> phai o top-level) ----
_G = {}


def _init_worker(x, S, seed):
    _G["x"] = x
    _G["S"] = S
    _G["seed"] = seed


def _aug_chunk(args):
    lo, hi, copy_id = args
    rng = np.random.default_rng(_G["seed"] * 1000003 + copy_id * 7919 + lo)
    x, S = _G["x"], _G["S"]
    return np.stack([camera_render(x[i], rng, S) for i in range(lo, hi)])


def _norm_chunk(args):
    lo, hi = args
    x, S = _G["x"], _G["S"]
    return np.stack([normalize_char(x[i], S=S) for i in range(lo, hi)])


def parallel_map(fn, x, S, seed, jobs, n_workers):
    import multiprocessing as mp
    if n_workers <= 1:
        _init_worker(x, S, seed)
        return np.concatenate([fn(j) for j in jobs])
    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
    with ctx.Pool(n_workers, initializer=_init_worker, initargs=(x, S, seed)) as p:
        return np.concatenate(p.map(fn, jobs, chunksize=1))


def chunks(n, size=2000):
    return [(i, min(n, i + size)) for i in range(0, n, size)]


# =====================================================================
#  [A] MODEL KY TU
# =====================================================================
def conv_bn(x, f, k=3, s=1, pad="same", name=None):
    x = keras.layers.Conv2D(f, k, strides=s, padding=pad, use_bias=False, name=name)(x)
    x = keras.layers.BatchNormalization()(x)
    return keras.layers.ReLU()(x)


def build_char(variant):
    """Ho LeNet (conv-pool x2 + FC). BN duoc gop vao conv khi xuat TFLite.
    S ~1.9M MAC/103K tham so, M ~4.4M/198K, L ~7.4M/210K (INT8 < 250 KB)."""
    cfg = {"S": (16, 32, 64, 128), "M": (24, 48, 96, 160), "L": (32, 64, 128, 96)}[variant]
    c1, c2, c3, fc = cfg
    inp = keras.Input((28, 28, 1), name="input_image")
    x = conv_bn(inp, c1)
    x = keras.layers.MaxPool2D(2)(x)        # 14
    x = conv_bn(x, c2)
    x = keras.layers.MaxPool2D(2)(x)        # 7
    x = conv_bn(x, c3)
    x = keras.layers.MaxPool2D(2)(x)        # 3
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dropout(0.3)(x)
    x = keras.layers.Dense(fc, activation="relu")(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(N_CHAR, activation="softmax")(x)
    return keras.Model(inp, out, name=f"char_{variant}")


def count_macs(model):
    macs = 0
    for l in model.layers:
        if isinstance(l, keras.layers.Conv2D):
            oh, ow, oc = l.output_shape[1:]
            kh, kw = l.kernel_size
            ic = l.input_shape[-1]
            macs += oh * ow * oc * kh * kw * ic
        elif isinstance(l, keras.layers.Dense):
            macs += int(np.prod(l.kernel.shape))
    return int(macs)


def lr_schedule(epochs, base, warm=1):
    def f(ep, lr):
        if ep < warm:
            return base * (ep + 1) / (warm + 1)
        p = (ep - warm) / max(1, epochs - warm)
        return base * 0.5 * (1 + math.cos(math.pi * p)) + 1e-5
    return keras.callbacks.LearningRateScheduler(f, verbose=0)


def make_ds(x_u8, y, batch, shuffle, seed):
    ds = tf.data.Dataset.from_tensor_slices((x_u8, y))
    if shuffle:
        ds = ds.shuffle(min(len(y), 60000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch).map(
        lambda a, b: (tf.cast(a, tf.float32)[..., None] / 255.0, b),
        num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def to_int8_input(x_u8):
    return (x_u8.astype(np.int16) - 128).astype(np.int8)


def convert_int8(model, rep_u8, out_path):
    def rep():
        for i in range(len(rep_u8)):
            yield [rep_u8[i:i + 1].astype(np.float32)[..., None] / 255.0]
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    data = conv.convert()
    Path(out_path).write_bytes(data)
    return data


def tflite_ops(data):
    it = tf.lite.Interpreter(model_content=data)
    try:
        ops = sorted({d["op_name"] for d in it._get_ops_details()})
    except Exception:
        ops = []
    return ops


def run_tflite_batch(data, x_int8, out_fn=None):
    it = tf.lite.Interpreter(model_content=data, num_threads=os.cpu_count())
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    res = []
    for i in range(len(x_int8)):
        it.set_tensor(inp["index"], x_int8[i:i + 1])
        it.invoke()
        o = it.get_tensor(out["index"])[0]
        res.append(out_fn(o) if out_fn else o)
    return res, inp["quantization"], out["quantization"]


def write_header(data, path, sym):
    lines = [f"// Sinh tu dong boi ce340_train.py - {len(data)} bytes",
             "#pragma once", "#include <stdint.h>", "",
             f"const unsigned int {sym}_len = {len(data)};",
             f"alignas(16) const uint8_t {sym}[] = {{"]
    for i in range(0, len(data), 16):
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in data[i:i + 16]) + ",")
    lines += ["};", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8", newline="\n")


def confusion(y, p, n):
    cm = np.zeros((n, n), np.int64)
    np.add.at(cm, (y, p), 1)
    return cm


def save_cm(cm, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("true\\pred," + ",".join(CLASSES) + "\n")
        for i, c in enumerate(CLASSES):
            f.write(c + "," + ",".join(str(int(v)) for v in cm[i]) + "\n")


def per_class(cm, path):
    rows = []
    with open(path, "w", encoding="utf-8") as f:
        f.write("class,support,recall,precision\n")
        for i, c in enumerate(CLASSES):
            sup = int(cm[i].sum())
            rec = cm[i, i] / sup if sup else 0.0
            pt = int(cm[:, i].sum())
            pre = cm[i, i] / pt if pt else 0.0
            f.write(f"{c},{sup},{rec:.4f},{pre:.4f}\n")
            rows.append((c, rec))
    return sorted(rows, key=lambda r: r[1])[:8]


def save_grid(imgs, path, cols=16):
    imgs = list(imgs)
    h, w = imgs[0].shape
    rows = int(math.ceil(len(imgs) / cols))
    g = np.full((rows * (h + 2), cols * (w + 2)), 60, np.uint8)
    for k, im in enumerate(imgs):
        r, c = divmod(k, cols)
        g[r * (h + 2):r * (h + 2) + h, c * (w + 2):c * (w + 2) + w] = im
    cv2.imwrite(str(path), g)


def train_char_models(a, data, out, metrics):
    xtr, ytr, xte, yte = data
    S = a.char_size
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(xtr))
    n_val = int(len(xtr) * 0.1)
    vi, ti = perm[:n_val], perm[n_val:]
    x_tr_raw, y_tr = xtr[ti], ytr[ti]
    x_va_raw, y_va = xtr[vi], ytr[vi]

    t0 = time.time()
    nw = a.workers
    log(f"[A] Chuan hoa + augmentation (S={S}, {a.aug_copies} ban sao, {nw} worker)...")
    x_tr_n = parallel_map(_norm_chunk, x_tr_raw, S, a.seed, chunks(len(x_tr_raw)), nw)
    x_va_n = parallel_map(_norm_chunk, x_va_raw, S, a.seed, chunks(len(x_va_raw)), nw)
    x_te_n = parallel_map(_norm_chunk, xte, S, a.seed, chunks(len(xte)), nw)
    augs = []
    for c in range(a.aug_copies):
        jobs = [(lo, hi, c + 1) for lo, hi in chunks(len(x_tr_raw))]
        augs.append(parallel_map(_aug_chunk, x_tr_raw, S, a.seed, jobs, nw))
    va_cam = parallel_map(_aug_chunk, x_va_raw, S, a.seed + 1,
                          [(lo, hi, 999) for lo, hi in chunks(len(x_va_raw))], nw)
    te_cam = parallel_map(_aug_chunk, xte, S, a.seed + 2,
                          [(lo, hi, 777) for lo, hi in chunks(len(xte))], nw)
    x_train = np.concatenate([x_tr_n] + augs)
    y_train = np.concatenate([y_tr] * (1 + a.aug_copies))
    log(f"[A] Xong du lieu: train {len(x_train)} | val {len(x_va_n)} | test {len(x_te_n)}"
        f" [{time.time()-t0:.0f}s]")
    save_grid(np.concatenate([x_tr_n[:16]] + [g[:16] for g in augs[:3]]), out / "samples_char.png")

    ds_tr = make_ds(x_train, y_train, a.batch, True, a.seed)
    ds_va = make_ds(np.concatenate([x_va_n, va_cam]), np.concatenate([y_va, y_va]),
                    1024, False, a.seed)
    rep = np.concatenate([x_tr_n[:300], augs[0][:300] if augs else x_tr_n[300:600]])

    for v in a.variants:
        log(f"\n[A] ===== Train char_{v} =====")
        tf.keras.utils.set_random_seed(a.seed)
        m = build_char(v)
        macs = count_macs(m)
        log(f"  params={m.count_params()}  MACs={macs/1e6:.2f}M")
        m.compile(optimizer=keras.optimizers.Adam(a.lr),
                  loss=keras.losses.SparseCategoricalCrossentropy(),
                  metrics=["accuracy"])
        best = out / f"char_{v}_float.h5"
        cbs = [lr_schedule(a.epochs_char, a.lr),
               keras.callbacks.ModelCheckpoint(str(best), monitor="val_accuracy",
                                               save_best_only=True, verbose=0)]
        t1 = time.time()
        h = m.fit(ds_tr, validation_data=ds_va, epochs=a.epochs_char, callbacks=cbs,
                  verbose=2)
        m = keras.models.load_model(str(best), compile=False)
        tt = time.time() - t1

        def acc_float(x):
            p = m.predict(x.astype(np.float32)[..., None] / 255.0, batch_size=2048, verbose=0)
            return p.argmax(1)
        pf_norm = acc_float(x_te_n)
        pf_cam = acc_float(te_cam)
        pf_raw = acc_float(xte)  # anh EMNIST upright goc, khong chuan hoa
        acc = lambda p: float((p == yte).mean())
        log(f"  Float32 test: chuan_hoa={acc(pf_norm)*100:.2f}%  kieu_camera={acc(pf_cam)*100:.2f}%"
            f"  goc={acc(pf_raw)*100:.2f}%")

        data8 = convert_int8(m, rep, out / f"char_{v}_int8.tflite")
        write_header(data8, out / f"char_{v}_model_data.h", "char_model_data")
        pi_norm, qin, qout = run_tflite_batch(data8, to_int8_input(x_te_n)[..., None],
                                              lambda o: int(o.argmax()))
        pi_norm = np.array(pi_norm)
        pi_cam, _, _ = run_tflite_batch(data8, to_int8_input(te_cam)[..., None],
                                        lambda o: int(o.argmax()))
        pi_cam = np.array(pi_cam)
        log(f"  INT8  test: chuan_hoa={acc(pi_norm)*100:.2f}%  kieu_camera={acc(pi_cam)*100:.2f}%"
            f"  size={len(data8)} B  in_q={qin} out_q={qout}")
        cm = confusion(yte, pi_norm, N_CHAR)
        save_cm(cm, out / f"confusion_char_{v}_int8.csv")
        save_cm(confusion(yte, pf_norm, N_CHAR), out / f"confusion_char_{v}_float.csv")
        worst = per_class(cm, out / f"per_class_char_{v}_int8.csv")
        metrics["char"][v] = {
            "params": int(m.count_params()), "macs": macs,
            "int8_bytes": len(data8), "train_seconds": round(tt, 1),
            "float_test_norm": acc(pf_norm), "float_test_camstyle": acc(pf_cam),
            "float_test_raw_upright": acc(pf_raw),
            "int8_test_norm": acc(pi_norm), "int8_test_camstyle": acc(pi_cam),
            "drop_pp_norm": (acc(pf_norm) - acc(pi_norm)) * 100,
            "best_val_acc": float(max(h.history["val_accuracy"])),
            "input_quant": [float(qin[0]), int(qin[1])],
            "output_quant": [float(qout[0]), int(qout[1])],
            "ops": tflite_ops(data8), "worst_classes_int8": worst,
        }
        save_metrics(metrics, out)


# =====================================================================
#  [B] DONG CHU TONG HOP + CRNN-CTC
# =====================================================================
def _glyph(img28):
    m = img28 > 30
    if not m.any():
        return None
    ys = np.where(m.any(1))[0]
    xs = np.where(m.any(0))[0]
    return img28[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def make_line(rng, x, by_cls, max_len=MAX_LABEL):
    """Ghep 1..max_len ky tu EMNIST thanh 1 dong (co dau cach, dinh net,
    lech baseline, chu thuong thap hon) -> (anh 32x512 uint8, nhan list)."""
    L = int(rng.integers(1, max_len + 1))
    labels = []
    while len(labels) < L:
        if labels and labels[-1] != SPACE_IDX and len(labels) < L - 1 and rng.random() < 0.15:
            labels.append(SPACE_IDX)
        else:
            labels.append(int(rng.integers(0, N_CHAR)))
    base = 48
    canvas = np.zeros((base * 2 + 16, base * (len(labels) + 2) + 32), np.uint8)
    xpos = 8
    baseline = base + 24
    slope = rng.uniform(-0.04, 0.04)
    drawn = []
    for c in labels:
        if c == SPACE_IDX:
            xpos += int(base * rng.uniform(0.45, 0.9))
            drawn.append(SPACE_IDX)
            continue
        ch = CLASSES[c]
        g = None
        for _ in range(4):
            g = _glyph(x[by_cls[c][rng.integers(len(by_cls[c]))]])
            if g is not None:
                break
        if g is None:
            continue
        if ch in SMALL:
            hf, drop = rng.uniform(0.5, 0.7), 0.0
        elif ch in DESCEND:
            hf, drop = rng.uniform(0.65, 0.85), rng.uniform(0.2, 0.32)
        else:  # chu hoa, so, chu thuong co phan dau
            hf, drop = rng.uniform(0.8, 1.0), 0.0
        gh = max(4, int(base * hf))
        gw = max(2, int(g.shape[1] * gh / g.shape[0] * rng.uniform(0.85, 1.15)))
        gr = cv2.resize(g, (gw, gh), interpolation=cv2.INTER_LINEAR)
        y1 = int(baseline + drop * base + rng.uniform(-0.05, 0.05) * base + slope * xpos)
        y0 = y1 - gh
        y0 = int(np.clip(y0, 0, canvas.shape[0] - gh))
        if xpos + gw >= canvas.shape[1]:
            break
        reg = canvas[y0:y0 + gh, xpos:xpos + gw]
        np.maximum(reg, gr, out=reg)
        drawn.append(c)
        xpos += gw + int(base * rng.uniform(-0.12, 0.28))
        xpos = max(xpos, 2)
    canvas = canvas[:, :max(xpos + 16, 32)]
    # bien dang ca dong + mo phong camera (giong ky tu)
    if rng.random() < 0.3:
        canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.5, 1.8))
    canvas = _affine(canvas, rng, rot=3, scale=(0.95, 1.05), shear=0.2, pad=16)
    if rng.random() < 0.8:
        canvas = _binarize_morph(canvas, rng)
    labels = drawn
    while labels and labels[-1] == SPACE_IDX:
        labels.pop()
    return normalize_line(canvas), labels


def _line_worker(args):
    lo, hi, seed = args
    rng = np.random.default_rng(seed * 1000003 + lo)
    x, by_cls = _G["x"], _G["S"]  # dung lai _G: S = by_cls
    imgs = np.zeros((hi - lo, LINE_H, LINE_W), np.uint8)
    labs = np.full((hi - lo, MAX_LABEL), -1, np.int32)
    for k in range(hi - lo):
        im, lb = make_line(rng, x, by_cls)
        imgs[k] = im
        labs[k, :len(lb)] = lb
    return imgs, labs


def gen_lines(x, y, n, seed, workers):
    by_cls = [np.where(y == c)[0] for c in range(N_CHAR)]
    jobs = [(lo, hi, seed) for lo, hi in chunks(n, 1000)]
    import multiprocessing as mp
    if workers <= 1:
        _init_worker(x, by_cls, seed)
        res = [_line_worker(j) for j in jobs]
    else:
        ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(x, by_cls, seed)) as p:
            res = p.map(_line_worker, jobs, chunksize=1)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def build_ctc():
    """CRNN thuan tich chap (khong LSTM -> TFLM/ESP-NN chay tot).
    32x512x1 -> 1x128x49 logits. ~32M MAC, ~157K tham so."""
    inp = keras.Input((LINE_H, LINE_W, 1), name="line_image")
    x = conv_bn(inp, 16, 3, s=2)                       # 16x256
    x = keras.layers.MaxPool2D((2, 2))(x)              # 8x128
    x = conv_bn(x, 32)
    x = keras.layers.MaxPool2D((2, 1))(x)              # 4x128
    x = conv_bn(x, 64)
    x = keras.layers.MaxPool2D((2, 1))(x)              # 2x128
    x = keras.layers.ZeroPadding2D(((0, 0), (1, 1)))(x)
    x = conv_bn(x, 96, (2, 3), pad="valid")            # 1x128
    x = conv_bn(x, 96, (1, 5))
    x = keras.layers.Dropout(0.2)(x)
    x = conv_bn(x, 96, (1, 5))
    out = keras.layers.Conv2D(N_CTC, 1, name="logits")(x)  # 1x128x49
    return keras.Model(inp, out, name="line_ctc")


def ctc_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.int32)
    logits = tf.squeeze(y_pred, 1)  # B x T x C
    lab_len = tf.reduce_sum(tf.cast(y_true >= 0, tf.int32), 1)
    B = tf.shape(logits)[0]
    logit_len = tf.fill([B], T_STEPS)
    dense = tf.where(y_true >= 0, y_true, 0)  # phan dem bi bo qua nho label_length
    loss = tf.nn.ctc_loss(labels=dense, logits=logits, label_length=lab_len,
                          logit_length=logit_len, logits_time_major=False,
                          blank_index=BLANK_IDX)
    return tf.reduce_mean(loss)


def greedy_decode(logits_tc):
    best = logits_tc.argmax(-1)
    out, prev = [], -1
    for b in best:
        if b != prev and b != BLANK_IDX:
            out.append(int(b))
        prev = b
    while out and out[-1] == SPACE_IDX:
        out.pop()
    while out and out[0] == SPACE_IDX:
        out.pop(0)
    return out


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def line_metrics(preds, labels):
    tot_e = tot_n = exact = 0
    buckets = {}
    for p, l in zip(preds, labels):
        l = [int(v) for v in l if v >= 0]
        e = edit_distance(p, l)
        tot_e += e
        tot_n += len(l)
        exact += (p == l)
        nchar = len([v for v in l if v != SPACE_IDX])
        k = f"{((nchar-1)//8)*8+1}-{((nchar-1)//8+1)*8}"
        bk = buckets.setdefault(k, [0, 0, 0, 0])
        bk[0] += e
        bk[1] += len(l)
        bk[2] += (p == l)
        bk[3] += 1
    res = {"cer": tot_e / max(1, tot_n), "line_acc": exact / max(1, len(labels)),
           "by_length": {k: {"cer": v[0] / max(1, v[1]), "line_acc": v[2] / v[3], "n": v[3]}
                         for k, v in sorted(buckets.items(), key=lambda kv: int(kv[0].split('-')[0]))}}
    return res


def lab2str(l):
    return "".join(" " if v == SPACE_IDX else CLASSES[v] for v in l if v >= 0)


def train_ctc(a, data, out, metrics):
    xtr, ytr, xte, yte = data
    t0 = time.time()
    log(f"\n[B] Sinh dong chu tong hop: train {a.lines_train}, val {a.lines_val}, test {a.lines_test}...")
    Xtr, Ltr = gen_lines(xtr, ytr, a.lines_train, a.seed + 10, a.workers)
    Xva, Lva = gen_lines(xtr, ytr, a.lines_val, a.seed + 11, a.workers)
    Xte, Lte = gen_lines(xte, yte, a.lines_test, a.seed + 12, a.workers)  # ky tu tap TEST
    log(f"[B] Xong [{time.time()-t0:.0f}s]")
    save_grid(Xte[:12], out / "samples_lines.png", cols=1)
    with open(out / "samples_lines.txt", "w", encoding="utf-8") as f:
        for l in Lte[:12]:
            f.write(lab2str(l) + "\n")

    tf.keras.utils.set_random_seed(a.seed)
    m = build_ctc()
    macs = count_macs(m)
    log(f"[B] line_ctc params={m.count_params()} MACs={macs/1e6:.1f}M")
    m.compile(optimizer=keras.optimizers.Adam(a.lr_ctc, clipnorm=5.0), loss=ctc_loss)

    def ds(X, L, shuffle):
        d = tf.data.Dataset.from_tensor_slices((X, L))
        if shuffle:
            d = d.shuffle(20000, seed=a.seed, reshuffle_each_iteration=True)
        d = d.batch(a.batch_ctc).map(
            lambda u, l: (tf.cast(u, tf.float32)[..., None] / 255.0, l),
            num_parallel_calls=tf.data.AUTOTUNE)
        return d.prefetch(tf.data.AUTOTUNE)

    best = out / "line_ctc_float.h5"
    cbs = [lr_schedule(a.epochs_ctc, a.lr_ctc, warm=2),
           keras.callbacks.ModelCheckpoint(str(best), monitor="val_loss", save_best_only=True)]
    t1 = time.time()
    m.fit(ds(Xtr, Ltr, True), validation_data=ds(Xva, Lva, False), epochs=a.epochs_ctc,
          callbacks=cbs, verbose=2)
    tt = time.time() - t1
    m = keras.models.load_model(str(best), compile=False)

    lf = m.predict(Xte.astype(np.float32)[..., None] / 255.0, batch_size=256, verbose=0)
    pf = [greedy_decode(o[0]) for o in lf]
    mf = line_metrics(pf, Lte)
    log(f"[B] Float32: CER={mf['cer']*100:.2f}%  dung_ca_dong={mf['line_acc']*100:.2f}%")

    rng = np.random.default_rng(a.seed)
    rep = Xtr[rng.choice(len(Xtr), min(400, len(Xtr)), replace=False)]
    data8 = convert_int8(m, rep, out / "line_ctc_int8.tflite")
    write_header(data8, out / "line_ctc_model_data.h", "line_model_data")
    n8 = min(len(Xte), a.lines_eval_int8)
    p8, qin, qout = run_tflite_batch(data8, to_int8_input(Xte[:n8])[..., None],
                                     lambda o: greedy_decode(o[0].astype(np.int32)))
    m8 = line_metrics(p8, Lte[:n8])
    log(f"[B] INT8   : CER={m8['cer']*100:.2f}%  dung_ca_dong={m8['line_acc']*100:.2f}%"
        f"  size={len(data8)} B")
    for k, v in m8["by_length"].items():
        log(f"     {k:>6} ky tu: CER={v['cer']*100:.2f}%  dung_ca_dong={v['line_acc']*100:.1f}%  (n={v['n']})")
    with open(out / "samples_lines_pred.txt", "w", encoding="utf-8") as f:
        for i in range(min(40, n8)):
            f.write(f"GT : {lab2str(Lte[i])}\nINT8: {lab2str(p8[i])}\n\n")
    metrics["line_ctc"] = {
        "params": int(m.count_params()), "macs": macs, "int8_bytes": len(data8),
        "train_seconds": round(tt, 1), "float": mf, "int8": m8, "n_eval_int8": n8,
        "input_quant": [float(qin[0]), int(qin[1])],
        "output_quant": [float(qout[0]), int(qout[1])],
        "ops": tflite_ops(data8), "input_shape": [LINE_H, LINE_W], "t_steps": T_STEPS,
        "blank_idx": BLANK_IDX, "space_idx": SPACE_IDX,
    }
    save_metrics(metrics, out)


# =====================================================================
def save_metrics(metrics, out):
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=340)
    ap.add_argument("--part", default="all", choices=["all", "char", "ctc"])
    ap.add_argument("--variants", default="S,M,L")
    ap.add_argument("--char-size", type=int, default=22)
    ap.add_argument("--aug-copies", type=int, default=4)
    ap.add_argument("--epochs-char", type=int, default=30)
    ap.add_argument("--epochs-ctc", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--batch-ctc", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-ctc", type=float, default=1.5e-3)
    ap.add_argument("--lines-train", type=int, default=100000)
    ap.add_argument("--lines-val", type=int, default=4000)
    ap.add_argument("--lines-test", type=int, default=4000)
    ap.add_argument("--lines-eval-int8", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--quick", action="store_true", help="chay thu nhanh de bat loi")
    a = ap.parse_args()
    a.variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    if a.quick:
        a.aug_copies, a.epochs_char, a.epochs_ctc = 1, 1, 1
        a.lines_train, a.lines_val, a.lines_test, a.lines_eval_int8 = 2000, 200, 200, 100

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    global LOG_FILE
    LOG_FILE = out / "train_log.txt"

    kv = getattr(keras, "__version__", "?")
    log(f"TF {tf.__version__} | Keras {kv} | numpy {np.__version__} | cv2 {cv2.__version__}"
        f" | Python {platform.python_version()} | GPU {tf.config.list_physical_devices('GPU')}")
    if str(kv).startswith("3"):
        raise SystemExit("Dang dung Keras 3. Hay 'pip install tf-keras' va dat TF_USE_LEGACY_KERAS=1.")

    d = np.load(a.npz)
    xtr = np.ascontiguousarray(d["x_train"].transpose(0, 2, 1))  # -> upright
    xte = np.ascontiguousarray(d["x_test"].transpose(0, 2, 1))
    ytr = d["y_train"].astype(np.int64)
    yte = d["y_test"].astype(np.int64)
    assert "".join(str(c) for c in d["classes"]) == "".join(CLASSES)
    if a.quick:
        xtr, ytr = xtr[:6000], ytr[:6000]
        xte, yte = xte[:2000], yte[:2000]

    cfg = dict(vars(a))
    cfg.update(tf=tf.__version__, keras=str(kv), numpy=np.__version__, cv2=cv2.__version__,
               python=platform.python_version(),
               gpu=[g.name for g in tf.config.list_physical_devices("GPU")],
               orientation="upright (= raw_npz.T)", input_int8="u8 - 128",
               classes="".join(CLASSES))
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    metrics = {"char": {}, "config": cfg}
    data = (xtr, ytr, xte, yte)
    t0 = time.time()
    if a.part in ("all", "char"):
        train_char_models(a, data, out, metrics)
    if a.part in ("all", "ctc"):
        train_ctc(a, data, out, metrics)
    metrics["total_seconds"] = round(time.time() - t0, 1)
    save_metrics(metrics, out)
    log(f"\nHOAN TAT sau {metrics['total_seconds']/60:.1f} phut. Ket qua: {out}")


if __name__ == "__main__":
    main()
