import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FW_DIR = ROOT / "TinyML_Handwriting" / "OCR_ESP32-main"
MAIN_DIR = FW_DIR / "main"
BKP_DIR = ROOT / "TinyML_Handwriting" / "results" / "step3_hw_bench" / "backup_v15"
OUT_DIR = ROOT / "TinyML_Handwriting" / "results" / "step4b_lab6"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COM_PORT = "COM5"
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

GOLDEN_SNIPPET = r'''
  // === [STEP4C_GOLDEN_MCU] ===
  {
    printf("[GOLDEN_CONTRACT] in_scale=%.10f in_zp=%d out_scale=%.10f out_zp=%d arena_cfg=%d arena_used=%u\n",
           input_tensor->params.scale, (int)input_tensor->params.zero_point,
           output_tensor->params.scale, (int)output_tensor->params.zero_point,
           kTensorArenaSize, (unsigned)s_interpreter->arena_used_bytes());
    for (int s = 0; s < kGoldenCount; s++) {
      for (int i = 0; i < 784; i++) {
        input_tensor->data.int8[i] = (int8_t)((int)kGoldenImgs[s][i] - 128);
      }
      int64_t t0 = esp_timer_get_time();
      TfLiteStatus gst = s_interpreter->Invoke();
      int64_t dt_us = esp_timer_get_time() - t0;
      printf("[GOLDEN_MCU] s=%d st=%d us=%lld q=", s, (int)gst, (long long)dt_us);
      for (int c = 0; c < NUM_CLASSES; c++) {
        printf("%d%s", (int)output_tensor->data.int8[c], (c + 1 < NUM_CLASSES) ? "," : "\n");
      }
      fflush(stdout);
      vTaskDelay(1);
    }
  }
'''

HEAP_SNIPPET = r'''
  vTaskDelay(pdMS_TO_TICKS(250));
  printf("[LAB6_HEAP] free_int=%u largest_int=%u min_int=%u free_psram=%u largest_psram=%u\n",
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
         (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
         (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
         (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
         (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
  fflush(stdout);
'''

READER_PY = OUT_DIR / "_read_golden.py"
READER_PY.write_text(r'''
import sys, time, serial

port, out_file, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
ser = serial.Serial()
ser.port = port
ser.baudrate = 115200
ser.timeout = 0.2
ser.dtr = False
ser.rts = True
ser.open()
time.sleep(0.12)
ser.rts = False
ser.dtr = False

t0 = time.time()
n_golden = 0
got_heap = False
with open(out_file, "w", encoding="utf-8", errors="replace") as f:
    while time.time() - t0 < timeout_s:
        raw = ser.readline()
        if not raw:
            continue
        s = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        f.write(s + "\n")
        f.flush()
        if "[GOLDEN_CONTRACT]" in s or "[LAB6_HEAP]" in s:
            print("  " + s, flush=True)
        if "[GOLDEN_MCU]" in s:
            n_golden += 1
        if "[LAB6_HEAP]" in s:
            got_heap = True
        if n_golden >= 10 and got_heap:
            time.sleep(0.3)
            break
ser.close()
''', encoding="utf-8")


def run_idf(cmd_tail: str, log_path: Path) -> int:
    env = os.environ.copy()
    env["IDF_TOOLS_PATH"] = r"D:\02_CongCu_MoiTruong\Embedded\Espressif"
    env["IDF_PATH"] = r"D:\02_CongCu_MoiTruong\Embedded\Espressif\frameworks\esp-idf-v5.5.6"
    bat = OUT_DIR / "_run_idf_4c.bat"
    bat.write_text(
        "@echo off\r\n"
        'set "IDF_TOOLS_PATH=D:\\02_CongCu_MoiTruong\\Embedded\\Espressif"\r\n'
        'set "IDF_PATH=D:\\02_CongCu_MoiTruong\\Embedded\\Espressif\\frameworks\\esp-idf-v5.5.6"\r\n'
        'call "%IDF_PATH%\\export.bat" >nul 2>&1\r\n'
        "if errorlevel 1 exit /b %errorlevel%\r\n"
        f'cd /d "{FW_DIR}"\r\n'
        f"{cmd_tail}\r\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["cmd.exe", "/c", str(bat)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        print("\n".join(proc.stdout.splitlines()[-20:]), flush=True)
    return proc.returncode


def write_golden_header(x_u8: np.ndarray, dst: Path):
    lines = [
        "#pragma once",
        "#include <stdint.h>",
        f"static constexpr int kGoldenCount = {len(x_u8)};",
        f"static const uint8_t kGoldenImgs[{len(x_u8)}][784] = {{",
    ]
    for img in x_u8:
        flat = img.reshape(-1).tolist()
        lines.append("  {" + ",".join(str(int(v)) for v in flat) + "},")
    lines.append("};")
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    npz = np.load(OUT_DIR / "golden_10_samples.npz")
    x_u8 = npz["x_u8"]
    y_true = npz["y"]
    p_host = npz["p_i8"]
    g_idxs = npz["idxs"]

    golden_h = MAIN_DIR / "golden_samples_tmp.h"
    vision_cpp = MAIN_DIR / "vision_app.cpp"
    model_h = MAIN_DIR / "model_data.h"

    shutil.copy2(BKP_DIR / "model_data.h", model_h)
    base_cpp = (BKP_DIR / "vision_app.cpp").read_text(encoding="utf-8")
    serial_log = OUT_DIR / "serial_golden_mcu.log"

    try:
        write_golden_header(x_u8, golden_h)
        cpp = '#include "golden_samples_tmp.h"\n' + base_cpp
        anchor1 = 'ESP_LOGI(TAG, "TFLite Micro OK (arena %dKB, input 28x28 int8, %d classes)",\n           kTensorArenaSize / 1024, NUM_CLASSES);'
        cpp = cpp.replace(anchor1, anchor1 + "\n" + GOLDEN_SNIPPET, 1)
        cpp = cpp.replace("constexpr int kBenchN = 100;", "constexpr int kBenchN = 100;\n" + HEAP_SNIPPET, 1)
        vision_cpp.write_text(cpp, encoding="utf-8", newline="\n")

        print("[1/3] Dang build & nap firmware Golden Test len COM5...", flush=True)
        if run_idf(f"idf.py -p {COM_PORT} flash", OUT_DIR / "build_golden.log") != 0:
            print("[LOI] Flash Golden Test that bai!", flush=True)
            return

        print("[2/3] Dang doc ket qua 10 mau Golden & Heap tu ESP32-S3...", flush=True)
        run_idf(f'python "{READER_PY}" {COM_PORT} "{serial_log}" 30', OUT_DIR / "reader_golden.log")
    finally:
        shutil.copy2(BKP_DIR / "vision_app.cpp", vision_cpp)
        shutil.copy2(BKP_DIR / "model_data.h", model_h)
        if golden_h.exists():
            golden_h.unlink()

    print("[3/3] Dang nap tra lai firmware v15 sach nguyen ban len COM5...", flush=True)
    run_idf(f"idf.py -p {COM_PORT} flash", OUT_DIR / "restore_v15_flash.log")

    # Phan tich ket qua MCU vs Host
    stxt = serial_log.read_text(encoding="utf-8", errors="replace") if serial_log.exists() else ""
    out_lines = []
    def out(s=""):
        print(s, flush=True)
        out_lines.append(s)

    m_c = re.search(r"\[GOLDEN_CONTRACT\]\s+in_scale=([0-9.eE+-]+)\s+in_zp=(-?\d+)\s+out_scale=([0-9.eE+-]+)\s+out_zp=(-?\d+)\s+arena_cfg=(\d+)\s+arena_used=(\d+)", stxt)
    m_h = re.search(r"\[LAB6_HEAP\]\s+free_int=(\d+)\s+largest_int=(\d+)\s+min_int=(\d+)\s+free_psram=(\d+)\s+largest_psram=(\d+)", stxt)

    out("\n=== 1. RUNTIME CONTRACT & HEAP REPORT (v15 - char_M_ft tren ESP32-S3) ===")
    out_scale, out_zp = 1.0 / 256.0, -128
    if m_c:
        out_scale, out_zp = float(m_c.group(3)), int(m_c.group(4))
        out(f"  Input quant  : scale={m_c.group(1)}, zp={m_c.group(2)}")
        out(f"  Output quant : scale={m_c.group(3)}, zp={m_c.group(4)}")
        out(f"  Tensor Arena : reserved={int(m_c.group(5))/1024:.1f} KB | used={int(m_c.group(6))/1024:.1f} KB ({int(m_c.group(6))} B)")
    if m_h:
        fi, li, mi, fp, lp = [int(m_h.group(k)) for k in range(1, 6)]
        out(f"  Internal SRAM: free={fi/1024:.1f} KB ({fi} B) | largest_free_block={li/1024:.1f} KB ({li} B) | min_free={mi/1024:.1f} KB ({mi} B)")
        out(f"  Octal PSRAM  : free={fp/1048576:.2f} MB ({fp} B) | largest_free_block={lp/1048576:.2f} MB ({lp} B)")

    mcu_q = {}
    mcu_us = {}
    for m in re.finditer(r"\[GOLDEN_MCU\]\s+s=(\d+)\s+st=(\d+)\s+us=(\d+)\s+q=([-0-9,]+)", stxt):
        s_id = int(m.group(1))
        mcu_us[s_id] = int(m.group(3))
        mcu_q[s_id] = np.array([int(v) for v in m.group(4).split(",")], dtype=np.int32)

    out("\n=== 2. GOLDEN TEST: ESP32-S3 MCU (TFLM + ESP-NN) vs TFLite HOST INT8 (n=10) ===")
    if len(mcu_q) != len(x_u8):
        out(f"  [WARN] Chi nhan duoc {len(mcu_q)}/{len(x_u8)} mau tu Serial. Xem {serial_log}")
    else:
        q_mcu_all = np.stack([mcu_q[i] for i in range(len(x_u8))], axis=0)
        p_mcu_all = (q_mcu_all.astype(np.float32) - out_zp) * out_scale
        q_host_all = np.round(p_host / out_scale + out_zp).astype(np.int32)

        diff_p = np.abs(p_mcu_all - p_host)
        diff_q = np.abs(q_mcu_all - q_host_all)
        agree = float((p_mcu_all.argmax(1) == p_host.argmax(1)).mean())
        acc_mcu = float((p_mcu_all.argmax(1) == y_true).mean())
        acc_host = float((p_host.argmax(1) == y_true).mean())

        out(f"  MCU vs Host INT8 : MaxAbs={diff_p.max():.6f} | MAE={diff_p.mean():.6f} | RMSE={np.sqrt(np.mean(diff_p**2)):.6f} | MaxRawLSB={int(diff_q.max())}")
        out(f"  Top-1 Agreement  : {agree*100:.2f}% ({int((p_mcu_all.argmax(1)==p_host.argmax(1)).sum())}/{len(x_u8)})")
        out(f"  Acc tren 10 mau  : Host={acc_host*100:.1f}% | MCU={acc_mcu*100:.1f}%")
        out("")
        out(f"  {'#':>2} | {'EMNIST_ID':>9} | {'True':>4} | {'Host_Pred':>14} | {'MCU_Pred':>14} | {'MaxAbs':>8} | {'LSB':>3} | {'Time ms':>7}")
        out("  " + "-" * 78)
        for i in range(len(x_u8)):
            hp = int(p_host[i].argmax())
            mp = int(p_mcu_all[i].argmax())
            out(
                f"  {i:>2} | {int(g_idxs[i]):>9} |  '{CLASSES[y_true[i]]}' | "
                f"'{CLASSES[hp]}' ({p_host[i,hp]*100:5.1f}%) | "
                f"'{CLASSES[mp]}' ({p_mcu_all[i,mp]*100:5.1f}%) | "
                f"{diff_p[i].max():>8.5f} | {int(diff_q[i].max()):>3} | {mcu_us[i]/1000.0:>7.2f}"
            )

    out_path = OUT_DIR / "STEP4C_GOLDEN_MCU_SUMMARY.txt"
    out_path.write_text("\n".join(out_lines), encoding="utf-8")
    print(f"\nHOAN TAT! Da luu tai: {out_path} | Mach da duoc tra ve firmware v15 sach!", flush=True)

if __name__ == "__main__":
    main()

