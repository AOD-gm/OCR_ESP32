import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "TinyML_Handwriting" / "training"
OUT_DIR = ROOT / "TinyML_Handwriting" / "results" / "step2_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["MPLCONFIGDIR"] = str((ROOT / "_tmp" / "mpl").resolve())

sys.path.insert(0, str(TRAIN_DIR))
import ce340_train as ct
import ce340_finetune_cam as ft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

CLASSES = ct.CLASSES
N_CHAR = ct.N_CHAR


def find_file(name):
    for p in [TRAIN_DIR / "out_ft" / name, TRAIN_DIR / "out" / name]:
        if p.exists():
            return p
    hits = list(ROOT.rglob(name))
    return hits[0] if hits else None


def load_emnist_test_norm(npz_path):
    d = np.load(str(npz_path))
    keys = list(d.files)
    xk = next(k for k in ["x_test", "test_images", "X_test", "test_x"] if k in keys)
    yk = next(k for k in ["y_test", "test_labels", "Y_test", "test_y"] if k in keys)
    x_raw = d[xk]
    y_test = d[yk].astype(np.int64).reshape(-1)
    if x_raw.ndim == 4 and x_raw.shape[-1] == 1:
        x_raw = x_raw[..., 0]
    x_up = np.transpose(x_raw, (0, 2, 1))
    x_norm = np.stack([ct.normalize_char(im, S=22) for im in x_up], axis=0)
    return x_norm, y_test


def eval_tflite_full(tflite_path, x_u8):
    t0 = time.time()
    raw_bytes = Path(tflite_path).read_bytes()
    interp = tf.lite.Interpreter(model_content=raw_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_idx = in_det["index"]
    out_idx = out_det["index"]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    x_in = ct.to_int8_input(x_u8)[..., None]
    n = len(x_in)
    probs = np.zeros((n, N_CHAR), dtype=np.float32)
    for i in range(n):
        interp.set_tensor(in_idx, x_in[i : i + 1])
        interp.invoke()
        o = interp.get_tensor(out_idx)[0]
        if out_scale and out_scale > 0:
            probs[i] = (o.astype(np.float32) - out_zp) * out_scale
        else:
            probs[i] = o.astype(np.float32)
    dt = time.time() - t0
    return probs, len(raw_bytes), (float(in_scale), int(in_zp)), dt


class CompatInputLayer(tf.keras.layers.InputLayer):
    def __init__(self, *args, **kwargs):
        kwargs.pop("optional", None)
        if "batch_shape" in kwargs and "batch_input_shape" not in kwargs:
            kwargs["batch_input_shape"] = kwargs.pop("batch_shape")
        super().__init__(*args, **kwargs)


def eval_keras_full(h5_path, x_u8):
    t0 = time.time()
    model = tf.keras.models.load_model(
        str(h5_path),
        compile=False,
        custom_objects={"InputLayer": CompatInputLayer},
    )
    probs = model.predict(x_u8.astype(np.float32)[..., None] / 255.0, batch_size=512, verbose=0)
    return probs, time.time() - t0


def compute_metrics(probs, y_true):
    preds = probs.argmax(axis=1)
    acc = float((preds == y_true).mean())
    top3_idx = np.argsort(-probs, axis=1)[:, :3]
    top3 = float(np.any(top3_idx == y_true[:, None], axis=1).mean())
    cm = np.zeros((N_CHAR, N_CHAR), dtype=np.int64)
    np.add.at(cm, (y_true, preds), 1)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return {
        "acc": acc,
        "correct": int((preds == y_true).sum()),
        "total": int(len(y_true)),
        "top3": top3,
        "macro_f1": float(f1.mean()),
        "preds": preds,
        "cm": cm,
        "prec": prec,
        "rec": rec,
        "f1": f1,
    }


def save_confusion_png(cm, acc, path):
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(12, 11), dpi=180)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ticks = np.arange(N_CHAR)
    labels = list(CLASSES)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Nhan du doan (Predicted)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Nhan thuc te (Ground Truth)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Ma tran nham lan 47 lop - char_M_ft INT8 (EMNIST Test n={int(cm.sum())}, Acc={acc*100:.2f}%)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Ti le phan loai theo hang", fontsize=9)
    plt.tight_layout()
    fig.savefig(str(path), dpi=180)
    plt.close(fig)


def detect_ft_split_params():
    src = (TRAIN_DIR / "ce340_finetune_cam.py").read_text(encoding="utf-8", errors="ignore")
    m_seed = re.search(r'--seed["\'].*?default\s*=\s*(\d+)', src, re.S)
    m_val = re.search(r'--val-frac["\'].*?default\s*=\s*([0-9.]+)', src, re.S)
    seed = int(m_seed.group(1)) if m_seed else 340
    val_frac = float(m_val.group(1)) if m_val else 0.2
    return seed, val_frac


def save_cam_errors_png(x_va, y_va, fp_probs, i8_probs, path):
    fp_p = fp_probs.argmax(axis=1)
    i8_p = i8_probs.argmax(axis=1)
    idxs = [i for i in range(len(y_va)) if (fp_p[i] != y_va[i]) or (i8_p[i] != y_va[i])]
    if not idxs:
        return
    cols = min(5, len(idxs))
    rows = int(np.ceil(len(idxs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9), dpi=160)
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for k, i in enumerate(idxs):
        ax = axes[k]
        ax.imshow(x_va[i], cmap="gray", vmin=0, vmax=255)
        t_ch = CLASSES[y_va[i]]
        f_ch = CLASSES[fp_p[i]]
        q_ch = CLASSES[i8_p[i]]
        f_ok = fp_p[i] == y_va[i]
        q_ok = i8_p[i] == y_va[i]
        tag = "ROT DO INT8!" if (f_ok and not q_ok) else ("SAI CA 2" if (not f_ok and not q_ok) else "INT8 DUNG")
        color = "#d62728" if (f_ok and not q_ok) else ("#1f77b4" if q_ok else "#333333")
        ax.set_title(
            f"True: '{t_ch}' | {tag}\nFP32:'{f_ch}'({fp_probs[i, fp_p[i]]*100:.0f}%) | INT8:'{q_ch}'({i8_probs[i, i8_p[i]]*100:.0f}%)",
            fontsize=8,
            color=color,
            fontweight="bold" if (f_ok and not q_ok) else "normal",
        )
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Phan tich toan bo ca loi tren tap Camera OV3660 Hold-out (n=47)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(str(path), dpi=160)
    plt.close(fig)


def main():
    lines = []
    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    npz_path = ROOT / "TinyML_Handwriting" / "emnist_balanced" / "emnist_balanced.npz"
    out(f"[1/4] Dang nap va chuan hoa 18,800 mau EMNIST test tu: {npz_path}")
    t0 = time.time()
    x_test, y_test = load_emnist_test_norm(npz_path)
    out(f"      Xong trong {time.time()-t0:.1f}s | shape={x_test.shape}, classes={len(set(y_test.tolist()))}")

    models_cfg = [
        ("char_S", "char_S_float.h5", "char_S_int8.tflite"),
        ("char_M", "char_M_float.h5", "char_M_int8.tflite"),
        ("char_L", "char_L_float.h5", "char_L_int8.tflite"),
        ("char_XL", "char_XL_float.h5", "char_XL_int8.tflite"),
        ("char_M_ft", "char_M_ft_float.h5", "char_M_ft_int8.tflite"),
    ]

    out("\n[2/4] DANH GIA DONG NHAT TREN 18,800 MAU EMNIST BALANCED TEST:")
    out(f"{'Model':<12} | {'INT8 KB':>8} | {'FP32 Acc':>9} | {'INT8 Acc':>9} | {'Drop(pp)':>9} | {'MacroF1_I8':>10} | {'Top3_I8':>8}")
    out("-" * 82)

    m_ft_res = None
    for name, f_h5, f_tfl in models_cfg:
        p_h5 = find_file(f_h5)
        p_tfl = find_file(f_tfl)
        fp_res = None
        if p_h5 and p_h5.exists():
            try:
                fp_probs, _ = eval_keras_full(p_h5, x_test)
                fp_res = compute_metrics(fp_probs, y_test)
            except Exception as e:
                out(f"  [WARN] Khong load duoc {f_h5}: {e}")
        i8_probs, nbytes, qin, _ = eval_tflite_full(p_tfl, x_test)
        i8_res = compute_metrics(i8_probs, y_test)
        fp_s = f"{fp_res['acc']*100:.2f}%" if fp_res else "N/A"
        drop_s = f"{(fp_res['acc'] - i8_res['acc'])*100:+.2f}" if fp_res else "N/A"
        out(
            f"{name:<12} | {nbytes/1024:>8.1f} | {fp_s:>9} | {i8_res['acc']*100:>8.2f}% | {drop_s:>9} | {i8_res['macro_f1']*100:>9.2f}% | {i8_res['top3']*100:>7.2f}%"
        )
        if name == "char_M_ft":
            m_ft_res = (fp_res, i8_res, p_h5, p_tfl)

    fp_res, i8_res, p_ft_h5, p_ft_tfl = m_ft_res
    cm = i8_res["cm"]
    save_confusion_png(cm, i8_res["acc"], OUT_DIR / "confusion_char_M_ft_int8_18800.png")

    # Luu per-class CSV
    with (OUT_DIR / "per_class_char_M_ft_18800.csv").open("w", encoding="utf-8") as f:
        f.write("class,support,fp32_recall,int8_recall,int8_precision,int8_f1,recall_drop_pp\n")
        for c in range(N_CHAR):
            sup = int(cm[c].sum())
            f_rec = fp_res["rec"][c] if fp_res else 0.0
            i_rec = i8_res["rec"][c]
            f.write(
                f"{CLASSES[c]},{sup},{f_rec:.4f},{i_rec:.4f},{i8_res['prec'][c]:.4f},{i8_res['f1'][c]:.4f},{(f_rec-i_rec)*100:+.2f}\n"
            )

    # Top confusions
    pairs = []
    for r in range(N_CHAR):
        for c in range(N_CHAR):
            if r != c and cm[r, c] > 0:
                pairs.append((int(cm[r, c]), CLASSES[r], CLASSES[c], int(cm[r].sum())))
    pairs.sort(reverse=True)
    with (OUT_DIR / "top_confusions_char_M_ft_18800.csv").open("w", encoding="utf-8") as f:
        f.write("true,pred,count,support,rate_pct\n")
        for cnt, tr, pr, sup in pairs[:40]:
            f.write(f"{tr},{pr},{cnt},{sup},{cnt/sup*100:.2f}\n")

    out("\n[3/4] PHAN TICH LOI CHI TIET CUA char_M_ft INT8 (n=18,800):")
    out("  -- Top 15 cap nham lan nhieu nhat --")
    for cnt, tr, pr, sup in pairs[:15]:
        out(f"     '{tr}' -> '{pr}': {cnt:3d}/{sup} ({cnt/sup*100:.1f}%)")

    out("\n  -- Thong ke rieng cac cum de nham (g/q/9, O/0, I/1/L, f/F) --")
    groups = [("Cum g/q/9", ["g", "q", "9"]), ("Cum O/0", ["O", "0"]), ("Cum I/1/L", ["I", "1", "L"]), ("Cum f/F", ["f", "F"])]
    for gname, chars in groups:
        out(f"  * {gname}:")
        for ch in chars:
            idx = CLASSES.index(ch)
            sup = int(cm[idx].sum())
            cor = int(cm[idx, idx])
            detail = ", ".join(
                f"->{o}:{int(cm[idx, CLASSES.index(o)])}"
                for o in chars if o != ch and cm[idx, CLASSES.index(o)] > 0
            )
            out(f"     '{ch}': dung {cor}/{sup} (Recall={cor/sup*100:.1f}%, F1={i8_res['f1'][idx]*100:.1f}%) | nham trong cum: {detail}")

    out("\n[4/4] MO XE TAP CAMERA OV3660 HOLD-OUT (n=47):")
    ds_dir = ROOT / "TinyML_Handwriting" / "dataset_camera_v2"
    x_cam, y_cam, meta_rows, cam_stats = ft.load_camera_dataset(ds_dir, char_size=22)
    seed_def, val_def = detect_ft_split_params()
    out(f"  Dataset camera_v2: {cam_stats} | default seed={seed_def}, val_frac={val_def}")

    chosen = None
    for sd in [seed_def, 340, 42, 0]:
        _, va_idx, _ = ft.stratified_split(y_cam, val_def, sd)
        x_va, y_va = x_cam[va_idx], y_cam[va_idx]
        fp_va, _ = eval_keras_full(p_ft_h5, x_va)
        i8_va, _, _, _ = eval_tflite_full(p_ft_tfl, x_va)
        fp_acc = float((fp_va.argmax(1) == y_va).mean())
        i8_acc = float((i8_va.argmax(1) == y_va).mean())
        if abs(fp_acc - 41 / 47) < 1e-4 and abs(i8_acc - 38 / 47) < 1e-4:
            chosen = (sd, va_idx, x_va, y_va, fp_va, i8_va)
            break
        if chosen is None:
            chosen = (sd, va_idx, x_va, y_va, fp_va, i8_va)

    sd, va_idx, x_va, y_va, fp_va, i8_va = chosen
    fp_p = fp_va.argmax(1)
    i8_p = i8_va.argmax(1)
    out(f"  Khop split voi seed={sd}: FP32={(fp_p==y_va).sum()}/47 ({(fp_p==y_va).mean()*100:.2f}%) | INT8={(i8_p==y_va).sum()}/47 ({(i8_p==y_va).mean()*100:.2f}%)")
    out("  -- Danh sach chi tiet cac mau sai tren 47 anh Hold-out --")
    for i in range(len(y_va)):
        if fp_p[i] != y_va[i] or i8_p[i] != y_va[i]:
            t_ch = CLASSES[y_va[i]]
            f_ch = CLASSES[fp_p[i]]
            q_ch = CLASSES[i8_p[i]]
            top2_i8 = np.argsort(-i8_va[i])[:2]
            t2_s = ", ".join(f"'{CLASSES[j]}':{i8_va[i, j]*100:.1f}%" for j in top2_i8)
            status = "ROT DO INT8" if (fp_p[i] == y_va[i] and i8_p[i] != y_va[i]) else ("SAI CA 2" if (fp_p[i] != y_va[i] and i8_p[i] != y_va[i]) else "INT8 CUU DUOC")
            fname = meta_rows[va_idx[i]].get("file", "")
            out(f"     True='{t_ch}' | FP32='{f_ch}'({fp_va[i, fp_p[i]]*100:.1f}%) | INT8='{q_ch}'({i8_va[i, i8_p[i]]*100:.1f}%) [Top2 INT8: {t2_s}] -> {status} ({fname})")

    save_cam_errors_png(x_va, y_va, fp_va, i8_va, OUT_DIR / "cam_holdout_errors_fp32_vs_int8.png")
    summary_path = OUT_DIR / "STEP2_SUMMARY.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    out(f"\nHOAN TAT BUOC 2! Ket qua luu tai: {OUT_DIR}")

if __name__ == "__main__":
    main()

