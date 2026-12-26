# -*- coding: utf-8 -*-
"""CE340 - Fine-tune char_M (hoac char_*) tren anh camera that + EMNIST replay.

Muc tieu:
  - Giam khoang cach domain giua EMNIST Balanced va anh camera that tu ESP32-S3.
  - Tranh quen (catastrophic forgetting) bang cach tron anh camera da tang cuong
    voi mot tap con EMNIST Balanced da chuan hoa giong firmware.
  - Xuat bao cao TRUC TIEP truoc vs sau fine-tune tren tap hold-out camera that
    (KHONG dung de train) va tren tap con EMNIST test.

Dau vao:
  --dataset     Thu muc dataset camera (chua metadata.jsonl do capture_dataset.py tao)
  --base-model  File .h5 goc (vd: out/char_M_float.h5)
  --base-tflite (Tuy chon) File .tflite goc de so sanh INT8 truoc/sau
  --npz         File emnist_balanced.npz
  --out         Thu muc luu ket qua fine-tune

Dau ra (trong --out):
  <name>_float.h5, <name>_int8.tflite, <name>_model_data.h (symbol emnist_model_data),
  finetune_metrics.json, per_class_cam_compare.csv, samples_cam_train.png
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# Dam bao import duoc ce340_train.py cung thu muc
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ce340_train as ct  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

keras = tf.keras
CLASSES = ct.CLASSES
CHAR_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
N_CHAR = ct.N_CHAR


def log(*a):
    print(*a, flush=True)


def write_esp32_header(data: bytes, path: Path, sym: str = "emnist_model_data"):
    """Ghi file header dung format main/model_data.h cua firmware OCR_ESP32."""
    len_sym = "emnist_model_len" if sym == "emnist_model_data" else f"{sym}_len"
    lines = [
        f"// Sinh tu dong boi ce340_finetune_cam.py - {len(data)} bytes",
        "#ifndef EMNIST_MODEL_DATA_H_",
        "#define EMNIST_MODEL_DATA_H_",
        "",
        "#include <stdint.h>",
        "",
        f"const unsigned int {len_sym} = {len(data)};",
        f"const uint8_t {sym}[] __attribute__((aligned(4))) = {{",
    ]
    for i in range(0, len(data), 16):
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in data[i:i + 16]) + ",")
    lines += ["};", "", "#endif  // EMNIST_MODEL_DATA_H_", ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def decode_preview_784(preview_str: str):
    """Chuyen chuoi 784 ky tu '0'/'1' (tu /result cua ESP32) -> (28, 28) uint8."""
    if not isinstance(preview_str, str) or len(preview_str) != 784:
        return None
    if any(ch not in ("0", "1") for ch in preview_str):
        return None
    arr = np.frombuffer(preview_str.encode("ascii"), dtype=np.uint8) - ord("0")
    img = (arr.reshape(28, 28) * 255).astype(np.uint8)
    if img.max() == 0:
        return None
    return img


def load_raw_fallback(img_path: Path, char_size: int = 22):
    """Fallback neu thieu preview: doc JPEG goc -> Otsu -> chuan hoa 28x28."""
    if not img_path.exists():
        return None
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return None
    # Gia su giay sang, chu toi -> dao nguoc neu nen sang
    if gray.mean() > 127:
        gray = 255 - gray
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Lay thanh phan lien thong lon nhat de giam nhieu
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n_lab > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + int(np.argmax(areas))
        if stats[keep, cv2.CC_STAT_AREA] >= 16:
            bw = np.where(labels == keep, 255, 0).astype(np.uint8)
    out = ct.normalize_char(bw, S=char_size)
    if out.max() == 0:
        return None
    return out


def load_camera_dataset(dataset_dir: Path, char_size: int = 22):
    """Doc metadata.jsonl -> (imgs_u8, labels_int, sources, stats)."""
    meta_path = dataset_dir / "metadata.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Khong tim thay {meta_path}")

    imgs, labels, meta_rows = [], [], []
    n_preview = 0
    n_raw = 0
    n_skip = 0

    with meta_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                n_skip += 1
                continue

            lbl = str(rec.get("label", ""))
            if lbl not in CHAR_TO_IDX:
                n_skip += 1
                continue

            img = decode_preview_784(rec.get("preview", ""))
            src = "preview"
            if img is None:
                rel = rec.get("file", "")
                if rel:
                    img = load_raw_fallback(dataset_dir / rel, char_size=char_size)
                    src = "raw"
            if img is None:
                n_skip += 1
                continue

            if src == "preview":
                n_preview += 1
            else:
                n_raw += 1
            imgs.append(img)
            labels.append(CHAR_TO_IDX[lbl])
            meta_rows.append(rec)

    if not imgs:
        raise RuntimeError(f"Khong load duoc mau hop le nao tu {meta_path}")

    x = np.stack(imgs, axis=0)
    y = np.array(labels, dtype=np.int64)
    stats = {
        "total": int(len(y)),
        "from_preview": n_preview,
        "from_raw": n_raw,
        "skipped": n_skip,
        "classes_present": int(len(set(y.tolist()))),
    }
    return x, y, meta_rows, stats


def stratified_split(y: np.ndarray, val_frac: float, seed: int):
    """Chia train/val theo tung lop. Lop chi co 1 mau -> chi dua vao train."""
    rng = np.random.default_rng(seed)
    by_cls = defaultdict(list)
    for i, c in enumerate(y.tolist()):
        by_cls[c].append(i)

    tr_idx, va_idx = [], []
    single_classes = []
    for c in sorted(by_cls.keys()):
        idxs = np.array(by_cls[c], dtype=np.int64)
        rng.shuffle(idxs)
        n = len(idxs)
        if n < 2:
            tr_idx.extend(idxs.tolist())
            single_classes.append(CLASSES[c])
            continue
        nv = max(1, int(round(n * val_frac)))
        nv = min(nv, n - 1)
        va_idx.extend(idxs[:nv].tolist())
        tr_idx.extend(idxs[nv:].tolist())

    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)
    return np.array(tr_idx, dtype=np.int64), np.array(va_idx, dtype=np.int64), single_classes


def light_cam_aug(img28: np.ndarray, rng: np.random.Generator, char_size: int = 22):
    """Augmentation nhe cho anh mask 28x28 that tu camera ESP32-S3."""
    big = cv2.resize(img28, (84, 84), interpolation=cv2.INTER_LINEAR)
    w = ct._affine(big, rng, rot=8.0, scale=(0.90, 1.10), shear=0.15)
    # Nhi phan hoa + thay doi nhe do day net
    t = rng.uniform(90, 160)
    b = ((w > t) * 255).astype(np.uint8)
    k = rng.integers(0, 6)
    k2 = np.ones((2, 2), np.uint8)
    if k == 1:
        b = cv2.dilate(b, k2, iterations=1)
    elif k == 2:
        e = cv2.erode(b, k2, iterations=1)
        if e.sum() > 0.4 * b.sum():
            b = e
    s = int(np.clip(char_size + rng.integers(-2, 3), 16, 25))
    out = ct.normalize_char(b, S=s)
    if out.max() == 0:
        return img28.copy()
    return out


def build_cam_train_pool(x_cam_tr, y_cam_tr, repeat: int, seed: int, char_size: int = 22):
    """Giu 1 ban goc + `repeat` ban tang cuong nhe cua tap camera train."""
    rng = np.random.default_rng(seed)
    xs = [x_cam_tr]
    ys = [y_cam_tr]
    for _ in range(max(0, repeat)):
        aug = np.stack([light_cam_aug(im, rng, char_size=char_size) for im in x_cam_tr])
        xs.append(aug)
        ys.append(y_cam_tr)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def eval_float(model, x_u8: np.ndarray, y: np.ndarray):
    probs = model.predict(x_u8.astype(np.float32)[..., None] / 255.0, batch_size=512, verbose=0)
    preds = probs.argmax(axis=1)
    return float((preds == y).mean()), preds


def eval_int8(tflite_bytes: bytes, x_u8: np.ndarray, y: np.ndarray):
    preds, qin, qout = ct.run_tflite_batch(
        tflite_bytes,
        ct.to_int8_input(x_u8)[..., None],
        lambda o: int(o.argmax()),
    )
    preds = np.array(preds, dtype=np.int64)
    return float((preds == y).mean()), preds, qin, qout


def save_per_class_compare(y, pred_before, pred_after, out_csv: Path):
    """Ghi do chinh xac tung lop tren hold-out camera truoc vs sau fine-tune."""
    present = sorted(set(y.tolist()))
    lines = ["class,support,acc_before,acc_after,delta_pp"]
    for c in present:
        m = (y == c)
        sup = int(m.sum())
        ab = float((pred_before[m] == y[m]).mean())
        aa = float((pred_after[m] == y[m]).mean())
        lines.append(f"{CLASSES[c]},{sup},{ab:.4f},{aa:.4f},{(aa - ab) * 100:+.2f}")
    out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Fine-tune char_M tren anh camera that + EMNIST replay")
    ap.add_argument("--dataset", required=True, help="Thu muc dataset camera (chua metadata.jsonl)")
    ap.add_argument("--base-model", required=True, help="File .h5 goc (vd: out/char_M_float.h5)")
    ap.add_argument("--base-tflite", default="", help="File .tflite goc de so sanh INT8 truoc/sau")
    ap.add_argument("--npz", required=True, help="File emnist_balanced.npz")
    ap.add_argument("--out", default="out_ft", help="Thu muc xuat ket qua")
    ap.add_argument("--name", default="char_M_ft", help="Ten tien to file dau ra")
    ap.add_argument("--char-size", type=int, default=22)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--emnist-mix", type=int, default=20000, help="So mau EMNIST train tron vao")
    ap.add_argument("--emnist-test", type=int, default=5000, help="So mau EMNIST test de do forgetting")
    ap.add_argument("--cam-repeat", type=int, default=12, help="So ban augment moi mau camera train")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 2)))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(args.seed)

    kv = getattr(keras, "__version__", "?")
    log(f"TF {tf.__version__} | Keras {kv} | GPU {tf.config.list_physical_devices('GPU')}")
    if str(kv).startswith("3"):
        raise SystemExit("Dang dung Keras 3. Hay dat TF_USE_LEGACY_KERAS=1 va cai tf-keras.")

    # 1. Load dataset camera
    log(f"\n[1] Doc dataset camera: {args.dataset}")
    x_cam, y_cam, _, cam_stats = load_camera_dataset(Path(args.dataset), char_size=args.char_size)
    log(f"    total={cam_stats['total']} (preview={cam_stats['from_preview']}, raw={cam_stats['from_raw']}, "
        f"skip={cam_stats['skipped']}) | classes={cam_stats['classes_present']}/{N_CHAR}")

    tr_idx, va_idx, single_cls = stratified_split(y_cam, args.val_frac, args.seed)
    if single_cls:
        log(f"    [CANH BAO] Lop chi co 1 mau (chi dua vao train): {''.join(single_cls)}")
    if len(va_idx) == 0:
        raise RuntimeError("Tap hold-out camera rong! Can it nhat 2 mau/lop.")
    x_cam_tr, y_cam_tr = x_cam[tr_idx], y_cam[tr_idx]
    x_cam_va, y_cam_va = x_cam[va_idx], y_cam[va_idx]
    log(f"    split: cam_train={len(y_cam_tr)} | cam_val_holdout={len(y_cam_va)}")

    # 2. Load & chuan hoa EMNIST replay
    log(f"\n[2] Doc EMNIST replay: {args.npz}")
    d = np.load(args.npz)
    assert "".join(str(c) for c in d["classes"]) == "".join(CLASSES), "Thu tu lop EMNIST khong khop!"
    rng = np.random.default_rng(args.seed)

    x_em_tr_all = np.ascontiguousarray(d["x_train"].transpose(0, 2, 1))
    y_em_tr_all = d["y_train"].astype(np.int64)
    n_mix = min(args.emnist_mix, len(y_em_tr_all))
    mix_idx = rng.choice(len(y_em_tr_all), size=n_mix, replace=False)
    x_em_tr_raw = x_em_tr_all[mix_idx]
    y_em_tr = y_em_tr_all[mix_idx]

    x_em_te_all = np.ascontiguousarray(d["x_test"].transpose(0, 2, 1))
    y_em_te_all = d["y_test"].astype(np.int64)
    n_test = min(args.emnist_test, len(y_em_te_all))
    te_idx = rng.choice(len(y_em_te_all), size=n_test, replace=False)
    x_em_te_raw = x_em_te_all[te_idx]
    y_em_te = y_em_te_all[te_idx]

    t0 = time.time()
    x_em_tr = ct.parallel_map(ct._norm_chunk, x_em_tr_raw, args.char_size, args.seed,
                              ct.chunks(len(x_em_tr_raw)), args.workers)
    x_em_te = ct.parallel_map(ct._norm_chunk, x_em_te_raw, args.char_size, args.seed,
                              ct.chunks(len(x_em_te_raw)), args.workers)
    log(f"    emnist_mix={len(y_em_tr)} | emnist_test={len(y_em_te)} [{time.time() - t0:.1f}s]")

    # 3. Tao pool camera train co augment
    x_cam_pool, y_cam_pool = build_cam_train_pool(
        x_cam_tr, y_cam_tr, repeat=args.cam_repeat, seed=args.seed, char_size=args.char_size
    )
    ct.save_grid(x_cam_pool[:min(64, len(x_cam_pool))], out / "samples_cam_train.png", cols=8)
    ratio = len(y_cam_pool) / max(1, len(y_cam_pool) + len(y_em_tr))
    log(f"    cam_pool={len(y_cam_pool)} (ti le camera trong batch ~{ratio*100:.1f}%)")

    x_train = np.concatenate([x_cam_pool, x_em_tr], axis=0)
    y_train = np.concatenate([y_cam_pool, y_em_tr], axis=0)
    ds_tr = ct.make_ds(x_train, y_train, args.batch, shuffle=True, seed=args.seed)
    ds_va_cam = ct.make_ds(x_cam_va, y_cam_va, max(32, min(256, len(y_cam_va))), shuffle=False, seed=args.seed)

    # 4. Load base model & danh gia TRUOC fine-tune
    log(f"\n[3] Load base model: {args.base_model}")
    model = keras.models.load_model(args.base_model, compile=False)
    model.compile(
        optimizer=keras.optimizers.Adam(args.lr),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    f_cam_before, pf_cam_before = eval_float(model, x_cam_va, y_cam_va)
    f_em_before, _ = eval_float(model, x_em_te, y_em_te)
    log(f"    TRUOC (Float32): cam_val={f_cam_before*100:.2f}% | emnist_test={f_em_before*100:.2f}%")

    i_cam_before = None
    i_em_before = None
    pi_cam_before = None
    if args.base_tflite and Path(args.base_tflite).exists():
        base_bytes = Path(args.base_tflite).read_bytes()
        i_cam_before, pi_cam_before, _, _ = eval_int8(base_bytes, x_cam_va, y_cam_va)
        i_em_before, _, _, _ = eval_int8(base_bytes, x_em_te, y_em_te)
        log(f"    TRUOC (INT8)   : cam_val={i_cam_before*100:.2f}% | emnist_test={i_em_before*100:.2f}% | size={len(base_bytes)} B")

    # 5. Fine-tune
    log(f"\n[4] Fine-tune {args.epochs} epochs | lr={args.lr} | batch={args.batch}")
    best_path = out / f"{args.name}_float.h5"

    def lr_fn(ep, lr):
        p = ep / max(1, args.epochs - 1)
        return float(args.lr * 0.5 * (1.0 + math.cos(math.pi * p)) + 1e-6)

    cbs = [
        keras.callbacks.LearningRateScheduler(lr_fn, verbose=0),
        keras.callbacks.ModelCheckpoint(
            str(best_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=0,
        ),
    ]
    t1 = time.time()
    hist = model.fit(ds_tr, validation_data=ds_va_cam, epochs=args.epochs, callbacks=cbs, verbose=2)
    train_s = time.time() - t1

    best_model = keras.models.load_model(str(best_path), compile=False)
    f_cam_after, pf_cam_after = eval_float(best_model, x_cam_va, y_cam_va)
    f_em_after, _ = eval_float(best_model, x_em_te, y_em_te)
    log(f"    SAU (Float32)  : cam_val={f_cam_after*100:.2f}% ({(f_cam_after-f_cam_before)*100:+.2f}pp) "
        f"| emnist_test={f_em_after*100:.2f}% ({(f_em_after-f_em_before)*100:+.2f}pp) | {train_s:.1f}s")

    # 6. Export full-INT8 TFLite + C header
    log("\n[5] Xuat INT8 TFLite + C header...")
    n_rep_cam = min(300, len(x_cam_pool))
    n_rep_em = min(300, len(x_em_tr))
    rep = np.concatenate([
        x_cam_pool[rng.choice(len(x_cam_pool), size=n_rep_cam, replace=False)],
        x_em_tr[rng.choice(len(x_em_tr), size=n_rep_em, replace=False)],
    ], axis=0)
    tflite_path = out / f"{args.name}_int8.tflite"
    header_path = out / f"{args.name}_model_data.h"
    data8 = ct.convert_int8(best_model, rep, tflite_path)
    write_esp32_header(data8, header_path, sym="emnist_model_data")

    i_cam_after, pi_cam_after, qin, qout = eval_int8(data8, x_cam_va, y_cam_va)
    i_em_after, _, _, _ = eval_int8(data8, x_em_te, y_em_te)
    size_kb = len(data8) / 1024.0
    log(f"    SAU (INT8)     : cam_val={i_cam_after*100:.2f}% | emnist_test={i_em_after*100:.2f}% "
        f"| size={len(data8)} B ({size_kb:.1f} KB)")
    if i_cam_before is not None:
        log(f"    DELTA INT8     : cam_val={(i_cam_after-i_cam_before)*100:+.2f}pp "
            f"| emnist_test={(i_em_after-i_em_before)*100:+.2f}pp")
    if size_kb > 250.0:
        log(f"    [CANH BAO] Kich thuoc {size_kb:.1f} KB vuot KPI 250 KB!")

    # Luu bang so sanh tung lop
    pred_b = pi_cam_before if pi_cam_before is not None else pf_cam_before
    save_per_class_compare(y_cam_va, pred_b, pi_cam_after, out / "per_class_cam_compare.csv")

    metrics = {
        "name": args.name,
        "base_model": str(args.base_model),
        "base_tflite": str(args.base_tflite),
        "dataset": str(args.dataset),
        "camera_stats": cam_stats,
        "split": {
            "cam_train": int(len(y_cam_tr)),
            "cam_val_holdout": int(len(y_cam_va)),
            "cam_pool_aug": int(len(y_cam_pool)),
            "emnist_mix": int(len(y_em_tr)),
            "emnist_test": int(len(y_em_te)),
            "single_sample_classes": single_cls,
        },
        "train": {
            "epochs": args.epochs,
            "batch": args.batch,
            "lr": args.lr,
            "cam_repeat": args.cam_repeat,
            "seconds": round(train_s, 1),
            "best_val_acc": float(max(hist.history["val_accuracy"])),
        },
        "float32": {
            "cam_val_before": f_cam_before,
            "cam_val_after": f_cam_after,
            "cam_val_delta_pp": (f_cam_after - f_cam_before) * 100.0,
            "emnist_test_before": f_em_before,
            "emnist_test_after": f_em_after,
            "emnist_test_delta_pp": (f_em_after - f_em_before) * 100.0,
        },
        "int8": {
            "bytes": len(data8),
            "kb": round(size_kb, 1),
            "cam_val_before": i_cam_before,
            "cam_val_after": i_cam_after,
            "cam_val_delta_pp": None if i_cam_before is None else (i_cam_after - i_cam_before) * 100.0,
            "emnist_test_before": i_em_before,
            "emnist_test_after": i_em_after,
            "emnist_test_delta_pp": None if i_em_before is None else (i_em_after - i_em_before) * 100.0,
            "input_quant": [float(qin[0]), int(qin[1])],
            "output_quant": [float(qout[0]), int(qout[1])],
            "ops": ct.tflite_ops(data8),
        },
        "class_counts_cam": {CLASSES[k]: int(v) for k, v in sorted(Counter(y_cam.tolist()).items())},
    }
    (out / "finetune_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log(f"\n[DONE] Da luu vao {out}:")
    log(f"  - {tflite_path.name}")
    log(f"  - {header_path.name} (san sang chep vao main/model_data.h)")
    log(f"  - finetune_metrics.json & per_class_cam_compare.csv")


if __name__ == "__main__":
    main()
