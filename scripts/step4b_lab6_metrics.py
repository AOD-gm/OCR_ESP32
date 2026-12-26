import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FW_DIR = ROOT / "TinyML_Handwriting" / "OCR_ESP32-main"
TRAIN_DIR = ROOT / "TinyML_Handwriting" / "training"
OUT_DIR = ROOT / "TinyML_Handwriting" / "results" / "step4b_lab6"
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
sys.path.insert(0, str(TRAIN_DIR))
import ce340_train as ct
import numpy as np
import tensorflow as tf


class CompatInputLayer(tf.keras.layers.InputLayer):
    def __init__(self, *args, **kwargs):
        kwargs.pop("optional", None)
        if "batch_shape" in kwargs and "batch_input_shape" not in kwargs:
            kwargs["batch_input_shape"] = kwargs.pop("batch_shape")
        super().__init__(*args, **kwargs)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_idf_size():
    env = os.environ.copy()
    env["IDF_TOOLS_PATH"] = r"D:\02_CongCu_MoiTruong\Embedded\Espressif"
    env["IDF_PATH"] = r"D:\02_CongCu_MoiTruong\Embedded\Espressif\frameworks\esp-idf-v5.5.6"
    bat = OUT_DIR / "_run_size.bat"
    bat.write_text(
        "@echo off\r\n"
        'set "IDF_TOOLS_PATH=D:\\02_CongCu_MoiTruong\\Embedded\\Espressif"\r\n'
        'set "IDF_PATH=D:\\02_CongCu_MoiTruong\\Embedded\\Espressif\\frameworks\\esp-idf-v5.5.6"\r\n'
        'call "%IDF_PATH%\\export.bat" >nul 2>&1\r\n'
        f'cd /d "{FW_DIR}"\r\n'
        "idf.py size\r\n",
        encoding="utf-8",
    )
    proc = subprocess.run(["cmd.exe", "/c", str(bat)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    return proc.stdout


def main():
    out_lines = []
    def out(s=""):
        print(s, flush=True)
        out_lines.append(s)

    out("=== 1. SHA-256 MODEL & FIRMWARE ARTIFACTS (PROVENANCE) ===")
    files = [
        ("char_S_int8.tflite", TRAIN_DIR / "out" / "char_S_int8.tflite"),
        ("char_M_ft_int8.tflite", TRAIN_DIR / "out_ft" / "char_M_ft_int8.tflite"),
        ("char_L_int8.tflite", TRAIN_DIR / "out" / "char_L_int8.tflite"),
        ("char_XL_int8.tflite", TRAIN_DIR / "out" / "char_XL_int8.tflite"),
        ("emnist_esp32s3.bin", FW_DIR / "build" / "emnist_esp32s3.bin"),
    ]
    for label, p in files:
        if p.exists():
            out(f"  {label:<24} | {p.stat().st_size:>8} B | sha256={sha256_file(p)[:16]}... (full: {sha256_file(p)})")

    out("\n=== 2. MODEL CONTRACT CHI TIET (char_M_ft_int8.tflite) ===")
    tfl_path = TRAIN_DIR / "out_ft" / "char_M_ft_int8.tflite"
    interp = tf.lite.Interpreter(model_path=str(tfl_path))
    interp.allocate_tensors()
    in_d = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]
    ops = sorted({op["op_name"] for op in interp._get_ops_details()})
    out(f"  Input : shape={list(in_d['shape'])}, dtype={in_d['dtype'].__name__}, scale={in_d['quantization'][0]:.10f}, zp={in_d['quantization'][1]}")
    out(f"  Output: shape={list(out_d['shape'])}, dtype={out_d['dtype'].__name__}, scale={out_d['quantization'][0]:.10f}, zp={out_d['quantization'][1]}")
    out(f"  Ops ({len(ops)}): {', '.join(ops)}")

    out("\n=== 3. GOLDEN METRICS: FP32 vs INT8 HOST (char_M_ft, EMNIST n=18,800) ===")
    d = np.load(str(ROOT / "TinyML_Handwriting" / "emnist_balanced" / "emnist_balanced.npz"))
    xk = next(k for k in ["x_test", "test_images", "X_test", "test_x"] if k in d.files)
    yk = next(k for k in ["y_test", "test_labels", "Y_test", "test_y"] if k in d.files)
    x_raw = d[xk][..., 0] if d[xk].ndim == 4 else d[xk]
    y_test = d[yk].astype(np.int64).reshape(-1)
    x_norm = np.stack([ct.normalize_char(im, S=22) for im in np.transpose(x_raw, (0, 2, 1))], axis=0)

    model = tf.keras.models.load_model(str(TRAIN_DIR / "out_ft" / "char_M_ft_float.h5"), compile=False, custom_objects={"InputLayer": CompatInputLayer})
    p_fp32 = model.predict(x_norm.astype(np.float32)[..., None] / 255.0, batch_size=512, verbose=0)

    x_i8 = ct.to_int8_input(x_norm)[..., None]
    p_i8 = np.zeros_like(p_fp32)
    in_idx, out_idx = in_d["index"], out_d["index"]
    os_s, os_z = out_d["quantization"]
    for i in range(len(x_i8)):
        interp.set_tensor(in_idx, x_i8[i:i+1])
        interp.invoke()
        p_i8[i] = (interp.get_tensor(out_idx)[0].astype(np.float32) - os_z) * os_s

    diff = np.abs(p_fp32 - p_i8)
    agree = float((p_fp32.argmax(1) == p_i8.argmax(1)).mean())
    changed = int((p_fp32.argmax(1) != p_i8.argmax(1)).sum())
    out(f"  MaxAbs={diff.max():.6f} | MAE={diff.mean():.6f} | RMSE={np.sqrt(np.mean(diff**2)):.6f}")
    out(f"  Top-1 Agreement (FP32 vs INT8): {agree*100:.2f}% ({len(y_test)-changed}/{len(y_test)}, doi nhan {changed} mau)")
    out(f"  FP32 Acc={float((p_fp32.argmax(1)==y_test).mean())*100:.2f}% | INT8 Acc={float((p_i8.argmax(1)==y_test).mean())*100:.2f}%")

    # Luu 10 mau golden test (dung neu muon doi chieu MCU vs Host)
    g_idxs = [0, 100, 500, 1000, 2500, 4000, 6000, 8000, 10000, 15000]
    np.savez(OUT_DIR / "golden_10_samples.npz", x_u8=x_norm[g_idxs], y=y_test[g_idxs], p_i8=p_i8[g_idxs], idxs=np.array(g_idxs))

    out("\n=== 4. PHAN RA BO NHO FIRMWARE (idf.py size) ===")
    out(run_idf_size())

    (OUT_DIR / "STEP4B_LAB6_METRICS.txt").write_text("\n".join(out_lines), encoding="utf-8")
    print(f"\nDA LUU TAI: {OUT_DIR / 'STEP4B_LAB6_METRICS.txt'}", flush=True)

if __name__ == "__main__":
    main()
