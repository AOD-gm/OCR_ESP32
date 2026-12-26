# -*- coding: utf-8 -*-
"""Danh gia cong bang tren tap test EMNIST Balanced (18.800 anh):
  1) Float32 (Keras .h5)          - input x/255.0, shape (N,28,28,1)
  2) INT8 moi (PTQ .tflite)       - input int8 = x_u8 - 128 (dung nhu firmware)
  3) INT8 cu (model trong BaoCao) - thu ca 8 phep bien doi dihedral (xoay/lat)
     de kiem tra dinh huong truoc khi ket luan.

Xuat ra results/:
  emnist_eval_float_vs_int8.json, per_class_float_vs_int8.csv,
  confusion_float.csv, confusion_int8.csv, confusion_float.png,
  confusion_int8.png, old_model_dihedral.json
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]  # ...\TinyML_Handwriting
NPZ = ROOT / "emnist_balanced" / "emnist_balanced.npz"
FLOAT_H5 = ROOT / "emnist_balanced" / "output" / "emnist_balanced_float.h5"
NEW_TFLITE = ROOT / "emnist_balanced" / "output" / "emnist_balanced_int8.tflite"
OLD_TFLITE = ROOT / "BaoCao_GiuaKy_Nhom1" / "SoLieu_KyThuat" / "emnist_model.tflite"
OUT = ROOT / "results"


def load_data():
    d = np.load(NPZ, allow_pickle=False)
    x = d["x_test"].astype(np.uint8)
    y = d["y_test"].astype(np.int64)
    classes = [str(c) for c in d["classes"]]
    return x, y, classes


def predict_float(model, x_u8, batch=512):
    n = len(x_u8)
    preds = np.empty(n, dtype=np.int64)
    probs = np.empty((n, model.output_shape[-1]), dtype=np.float32)
    for i in range(0, n, batch):
        xb = x_u8[i : i + batch].astype(np.float32)[..., None] / 255.0
        p = model(xb, training=False).numpy()
        probs[i : i + batch] = p
        preds[i : i + batch] = p.argmax(axis=1)
    return preds, probs


def run_tflite(interp, x_int8):
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    n = len(x_int8)
    preds = np.empty(n, dtype=np.int64)
    logits = np.empty((n, out["shape"][-1]), dtype=np.float32)
    for i in range(n):
        interp.set_tensor(inp["index"], x_int8[i : i + 1])
        interp.invoke()
        o = interp.get_tensor(out["index"])[0].astype(np.float32)
        logits[i] = o
        preds[i] = int(o.argmax())
    return preds, logits


def make_tflite(path):
    it = tf.lite.Interpreter(model_path=str(path), num_threads=4)
    it.allocate_tensors()
    return it


def confusion(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_stats(cm):
    out = []
    for i in range(cm.shape[0]):
        tp = int(cm[i, i])
        support = int(cm[i].sum())
        pred_total = int(cm[:, i].sum())
        rec = tp / support if support else 0.0
        prec = tp / pred_total if pred_total else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out.append(
            {"class": i, "support": support, "correct": tp,
             "recall": rec, "precision": prec, "f1": f1}
        )
    return out


def top_confusions(cm, classes, k=25):
    rows = []
    n = cm.shape[0]
    for t in range(n):
        for p in range(n):
            if t != p and cm[t, p] > 0:
                rows.append({"true": classes[t], "pred": classes[p],
                             "count": int(cm[t, p])})
    rows.sort(key=lambda r: -r["count"])
    return rows[:k]


def save_confusion_png(cm, classes, path, title=""):
    n = len(classes)
    cell = 22
    left, top, right, bottom = 46, 70, 20, 46
    w = left + n * cell + right
    h = top + n * cell + bottom
    img = Image.new("RGB", (w, h), "white")
    dr = ImageDraw.Draw(img)
    # Chuan hoa theo hang (recall) de nhin ro nham lan
    row_sum = cm.sum(axis=1, keepdims=True).astype(np.float64)
    norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=np.float64),
                     where=row_sum > 0)
    for r in range(n):
        for c in range(n):
            v = norm[r, c]
            # trang -> do dam
            col = (255, int(255 * (1 - v)), int(255 * (1 - v)))
            x0 = left + c * cell
            y0 = top + r * cell
            dr.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=col,
                         outline=(235, 235, 235))
    dr.rectangle([left, top, left + n * cell, top + n * cell], outline="black")
    dr.text((left, 8), title or "Confusion matrix (normalized by true class, row)",
            fill="black")
    for i, ch in enumerate(classes):
        dr.text((left + i * cell + 6, top - 14), ch, fill="black")
        dr.text((left - 14, top + i * cell + 5), ch, fill="black")
    dr.text((left, top + n * cell + 8),
            "True class = row, predicted class = column", fill="black")
    img.save(path)


def write_confusion_csv(cm, classes, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["true\\pred"] + classes)
        for i, ch in enumerate(classes):
            wr.writerow([ch] + [int(v) for v in cm[i]])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x_u8, y, classes = load_data()
    n_classes = len(classes)
    print(f"Test set: {len(x_u8)} anh, {n_classes} lop")
    print("Classes:", "".join(classes))
    assert len(classes) == 47 and y.min() == 0 and y.max() == 46

    # ---------- 1) Float32 ----------
    t0 = time.time()
    model = tf.keras.models.load_model(str(FLOAT_H5), compile=False)
    xf = x_u8[:512].astype(np.float32)[..., None] / 255.0
    acc_sample = float((model(xf, training=False).numpy().argmax(1) == y[:512]).mean())
    print(f"[check] Float32 /255 tren 512 anh dau: {acc_sample*100:.2f}%")
    if acc_sample < 0.5:
        print("[check] /255 cho ket qua thap -> thu input tho 0..255")
        acc_raw = float((model(x_u8[:512].astype(np.float32)[..., None], training=False)
                         .numpy().argmax(1) == y[:512]).mean())
        print(f"[check] Float32 raw 0..255: {acc_raw*100:.2f}%")
        raise SystemExit("Model float khong nhan input [0,1] -> can kiem tra lai preprocessing")
    pred_f, probs_f = predict_float(model, x_u8)
    acc_f = float((pred_f == y).mean())
    print(f"Float32 accuracy: {acc_f*100:.2f}% ({int((pred_f==y).sum())}/{len(y)}) [{time.time()-t0:.1f}s]")

    # ---------- 2) INT8 moi ----------
    t0 = time.time()
    interp = make_tflite(NEW_TFLITE)
    inp = interp.get_input_details()[0]
    scale, zp = inp["quantization"]
    print(f"INT8 moi input quant: scale={scale:.9f} zp={zp} dtype={inp['dtype']}")
    # float_input = x_u8/255; int8 = round(float_input/scale) + zp
    # Voi scale=1/255, zp=-128: x_int8 == x_u8 - 128 (giong firmware to_int8)
    x_int8 = np.clip(
        np.round((x_u8.astype(np.float32) / 255.0) / scale) + zp, -128, 127
    ).astype(np.int8)[..., None]
    diff_fw = int(np.abs(x_int8.astype(np.int16)
                         - (x_u8.astype(np.int16) - 128)[..., None]).max())
    print(f"Chenh lech toi da so voi cong thuc firmware (x-128): {diff_fw}")
    pred_i, logits_i = run_tflite(interp, x_int8)
    acc_i = float((pred_i == y).mean())
    print(f"INT8 moi accuracy: {acc_i*100:.2f}% ({int((pred_i==y).sum())}/{len(y)}) [{time.time()-t0:.1f}s]")

    # ---------- 3) INT8 cu: 8 phep bien doi dihedral ----------
    t0 = time.time()
    interp_old = make_tflite(OLD_TFLITE)
    x_int8_old_base = (x_u8.astype(np.int16) - 128).astype(np.int8)[..., None]
    dihedral_results = []
    for k in range(4):
        for flip in (False, True):
            if k == 0 and not flip:
                xt = x_int8_old_base
            else:
                arr = x_u8.astype(np.float32)
                if k:
                    arr = np.rot90(arr, k=k, axes=(1, 2))
                if flip:
                    arr = np.flip(arr, axis=2)
                xt = (np.ascontiguousarray(arr).astype(np.int16) - 128).astype(np.int8)[..., None]
            # Voi input int8, chi can doi dau argmax -> chay tung anh
            po, _ = run_tflite(interp_old, xt)
            a = float((po == y).mean())
            name = f"rot{k*90}{'_flipH' if flip else ''}"
            dihedral_results.append({"transform": name, "accuracy": a})
            print(f"  old INT8 {name:14s}: {a*100:.2f}%")
    dihedral_results.sort(key=lambda r: -r["accuracy"])
    best_old = dihedral_results[0]
    print(f"Old INT8 tot nhat: {best_old['transform']} = {best_old['accuracy']*100:.2f}% "
          f"[{time.time()-t0:.1f}s]")

    # ---------- 4) Metrics ----------
    cm_f = confusion(y, pred_f, n_classes)
    cm_i = confusion(y, pred_i, n_classes)
    stats_f = per_class_stats(cm_f)
    stats_i = per_class_stats(cm_i)
    # accuracy per class (recall)
    worst = sorted(stats_i, key=lambda r: r["recall"])[:10]
    print("\n10 lop thap nhat (INT8 moi):")
    for r in worst:
        print(f"  '{classes[r['class']]}': recall={r['recall']*100:5.1f}% "
              f"prec={r['precision']*100:5.1f}% support={r['support']}")

    write_confusion_csv(cm_f, classes, OUT / "confusion_float.csv")
    write_confusion_csv(cm_i, classes, OUT / "confusion_int8.csv")
    save_confusion_png(cm_f, classes, OUT / "confusion_float.png",
                       f"Float32 - acc {acc_f*100:.2f}%")
    save_confusion_png(cm_i, classes, OUT / "confusion_int8.png",
                       f"INT8 new - acc {acc_i*100:.2f}%")

    with open(OUT / "per_class_float_vs_int8.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["class", "support", "float_correct", "float_recall",
                     "float_precision", "float_f1", "int8_correct",
                     "int8_recall", "int8_precision", "int8_f1", "recall_drop_pp"])
        for rf, ri in zip(stats_f, stats_i):
            wr.writerow([
                classes[rf["class"]], rf["support"], rf["correct"],
                f"{rf['recall']:.4f}", f"{rf['precision']:.4f}", f"{rf['f1']:.4f}",
                ri["correct"], f"{ri['recall']:.4f}", f"{ri['precision']:.4f}",
                f"{ri['f1']:.4f}", f"{(rf['recall']-ri['recall'])*100:.2f}",
            ])

    result = {
        "dataset": {
            "name": "EMNIST Balanced (test split)",
            "npz": str(NPZ.relative_to(ROOT)),
            "n_test": int(len(y)),
            "n_classes": n_classes,
            "classes": classes,
        },
        "float32": {
            "model": str(FLOAT_H5.relative_to(ROOT)),
            "input_preprocess": "x_u8 / 255.0, shape (N,28,28,1)",
            "accuracy": acc_f,
            "correct": int((pred_f == y).sum()),
            "per_class": [{**r, "class": classes[r["class"]]} for r in stats_f],
        },
        "int8_new": {
            "model": str(NEW_TFLITE.relative_to(ROOT)),
            "model_bytes": NEW_TFLITE.stat().st_size,
            "input_quant": {"scale": float(scale), "zero_point": int(zp)},
            "input_preprocess": "int8 = round(x_u8/scale)+zp == x_u8-128 (giong firmware)",
            "accuracy": acc_i,
            "correct": int((pred_i == y).sum()),
            "per_class": [{**r, "class": classes[r["class"]]} for r in stats_i],
            "top_confusions": top_confusions(cm_i, classes, 25),
        },
        "drop_pp": float((acc_f - acc_i) * 100.0),
        "target": {"float32_min": 0.80, "int8_drop_max_pp": 5.0},
        "pass_float32": bool(acc_f >= 0.80),
        "pass_int8_drop": bool((acc_f - acc_i) * 100.0 <= 5.0),
        "old_int8_dihedral": {
            "model": str(OLD_TFLITE.relative_to(ROOT)),
            "model_bytes": OLD_TFLITE.stat().st_size,
            "results": dihedral_results,
            "best": best_old,
        },
    }
    with open(OUT / "emnist_eval_float_vs_int8.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(OUT / "old_model_dihedral.json", "w", encoding="utf-8") as f:
        json.dump(result["old_int8_dihedral"], f, ensure_ascii=False, indent=2)

    print("\n=== TOM TAT ===")
    print(f"Float32 : {acc_f*100:.2f}%  (muc tieu >=80% -> {'DAT' if acc_f>=0.8 else 'CHUA DAT'})")
    print(f"INT8 moi: {acc_i*100:.2f}%  (giam {result['drop_pp']:.2f} diem % so voi Float32, "
          f"muc tieu <=5 -> {'DAT' if result['drop_pp']<=5 else 'CHUA DAT'})")
    print(f"Old INT8 tot nhat sau dihedral: {best_old['transform']} = {best_old['accuracy']*100:.2f}%")
    print("Da ghi:", OUT / "emnist_eval_float_vs_int8.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
