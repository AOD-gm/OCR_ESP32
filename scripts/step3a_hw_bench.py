import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FW_DIR = ROOT / "TinyML_Handwriting" / "OCR_ESP32-main"
MAIN_DIR = FW_DIR / "main"
TRAIN_DIR = ROOT / "TinyML_Handwriting" / "training"
OUT_DIR = ROOT / "TinyML_Handwriting" / "results" / "step3_hw_bench"
BKP_DIR = OUT_DIR / "backup_v15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BKP_DIR.mkdir(parents=True, exist_ok=True)

COM_PORT = "COM5"
IDF_INIT = r"D:\02_CongCu_MoiTruong\Embedded\Espressif\idf_cmd_init.bat"

MODELS = [
    ("char_S",    TRAIN_DIR / "out" / "char_S_model_data.h",        64),
    ("char_M_ft", TRAIN_DIR / "out_ft" / "char_M_ft_model_data.h",  96),
    ("char_L",    TRAIN_DIR / "out" / "char_L_model_data.h",       112),
    ("char_XL",   TRAIN_DIR / "out" / "char_XL_model_data.h",      112),
]

BENCH_SNIPPET = r'''
  // === [STEP3A_AUTO_BENCH] ===
  {
    size_t used_arena = s_interpreter->arena_used_bytes();
    if (input_tensor && input_tensor->data.int8) {
      for (int i = 0; i < 28 * 28; i++) input_tensor->data.int8[i] = (int8_t)((i % 3 == 0) ? 100 : -128);
    }
    for (int w = 0; w < 5; w++) { s_interpreter->Invoke(); }
    constexpr int kBenchReps = 100;
    uint32_t t_us[kBenchReps];
    for (int r = 0; r < kBenchReps; r++) {
      int64_t t0 = esp_timer_get_time();
      s_interpreter->Invoke();
      t_us[r] = (uint32_t)(esp_timer_get_time() - t0);
      if ((r & 3) == 3) vTaskDelay(1);
    }
    std::sort(t_us, t_us + kBenchReps);
    double sum_us = 0.0;
    for (int r = 0; r < kBenchReps; r++) sum_us += t_us[r];
    printf("[STEP3_MODEL_BENCH] arena_cfg=%d arena_used=%u invoke_mean=%.2fms invoke_p50=%.2fms invoke_p95=%.2fms invoke_min=%.2fms invoke_max=%.2fms\n",
           kTensorArenaSize, (unsigned)used_arena,
           (sum_us / kBenchReps) / 1000.0,
           t_us[kBenchReps / 2] / 1000.0,
           t_us[(kBenchReps * 95) / 100] / 1000.0,
           t_us[0] / 1000.0,
           t_us[kBenchReps - 1] / 1000.0);
    fflush(stdout);
  }
'''

SERIAL_READER_PY = OUT_DIR / "_read_serial.py"
SERIAL_READER_PY.write_text(r'''
import sys, time, serial

port = sys.argv[1]
out_file = sys.argv[2]
timeout_s = float(sys.argv[3])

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
lines = []
got_bench = False
got_vtask = False

with open(out_file, "w", encoding="utf-8", errors="replace") as f:
    while time.time() - t0 < timeout_s:
        raw = ser.readline()
        if not raw:
            continue
        s = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        f.write(s + "\n")
        f.flush()
        lines.append(s)
        if "[STEP3_MODEL_BENCH]" in s:
            got_bench = True
            print("  " + s, flush=True)
        elif "AllocateTensors that bai" in s:
            print("  [ERROR] " + s, flush=True)
            break
        elif "[vision_task] free internal=" in s:
            got_vtask = True
            print("  " + s, flush=True)
        if got_bench and got_vtask:
            time.sleep(0.5)
            break
ser.close()
''', encoding="utf-8")


def normalize_model_header(src_path: Path, dst_path: Path) -> int:
    txt = src_path.read_text(encoding="utf-8", errors="replace")
    txt = txt.replace("char_model_data_len", "emnist_model_len")
    txt = txt.replace("emnist_model_data_len", "emnist_model_len")
    txt = txt.replace("char_model_data", "emnist_model_data")
    dst_path.write_text(txt, encoding="utf-8", newline="\n")
    m = re.search(r"emnist_model_len\s*=\s*(\d+)", txt)
    return int(m.group(1)) if m else 0


def patch_vision_cpp(orig_cpp: str, arena_kb: int) -> str:
    cpp = re.sub(
        r"constexpr\s+int\s+kTensorArenaSize\s*=\s*\d+\s*\*\s*1024\s*;",
        f"constexpr int kTensorArenaSize = {arena_kb} * 1024;",
        orig_cpp,
        count=1,
    )
    anchor = 'ESP_LOGI(TAG, "TFLite Micro OK (arena %dKB, input 28x28 int8, %d classes)",\n           kTensorArenaSize / 1024, NUM_CLASSES);'
    if anchor in cpp:
        cpp = cpp.replace(anchor, anchor + "\n" + BENCH_SNIPPET, 1)
    else:
        cpp = re.sub(
            r'(ESP_LOGI\(TAG,\s*"TFLite Micro OK[^\n]*\n[^\n]*NUM_CLASSES\);)',
            r"\1\n" + BENCH_SNIPPET,
            cpp,
            count=1,
        )
    return cpp


def run_idf_cmd(cmd_tail: str, log_path: Path) -> int:
    env = os.environ.copy()
    env["IDF_TOOLS_PATH"] = r"D:\02_CongCu_MoiTruong\Embedded\Espressif"
    env["IDF_PATH"] = r"D:\02_CongCu_MoiTruong\Embedded\Espressif\frameworks\esp-idf-v5.5.6"
    bat_path = OUT_DIR / "_run_idf.bat"
    bat_path.write_text(
        "@echo off\r\n"
        'set "IDF_TOOLS_PATH=D:\\02_CongCu_MoiTruong\\Embedded\\Espressif"\r\n'
        'set "IDF_PATH=D:\\02_CongCu_MoiTruong\\Embedded\\Espressif\\frameworks\\esp-idf-v5.5.6"\r\n'
        'call "%IDF_PATH%\\export.bat"\r\n'
        "if errorlevel 1 exit /b %errorlevel%\r\n"
        f'cd /d "{FW_DIR}"\r\n'
        f"{cmd_tail}\r\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-15:])
        print("  --- LOG CUOI ---\n" + tail, flush=True)
    return proc.returncode


def parse_log(log_text: str):
    res = {}
    m = re.search(r"\[boot\]\s+free internal=(\d+)", log_text)
    if m: res["boot_free_int"] = int(m.group(1))
    m = re.search(r"\[vision_init\]\s+free internal=(\d+)", log_text)
    if m: res["vinit_free_int"] = int(m.group(1))
    m = re.search(r"\[vision_task\]\s+free internal=(\d+)\s+total=(\d+)", log_text)
    if m:
        res["vtask_free_int"] = int(m.group(1))
        res["vtask_free_tot"] = int(m.group(2))
    m = re.search(
        r"\[STEP3_MODEL_BENCH\]\s+arena_cfg=(\d+)\s+arena_used=(\d+)\s+invoke_mean=([0-9.]+)ms\s+invoke_p50=([0-9.]+)ms\s+invoke_p95=([0-9.]+)ms",
        log_text,
    )
    if m:
        res["arena_cfg"] = int(m.group(1))
        res["arena_used"] = int(m.group(2))
        res["mean_ms"] = float(m.group(3))
        res["p50_ms"] = float(m.group(4))
        res["p95_ms"] = float(m.group(5))
    if "AllocateTensors that bai" in log_text:
        res["error"] = "AllocateTensors FAILED"
    return res


def main():
    orig_model_h = MAIN_DIR / "model_data.h"
    orig_vision_cpp = MAIN_DIR / "vision_app.cpp"

    if not (BKP_DIR / "model_data.h").exists():
        shutil.copy2(orig_model_h, BKP_DIR / "model_data.h")
    if not (BKP_DIR / "vision_app.cpp").exists():
        shutil.copy2(orig_vision_cpp, BKP_DIR / "vision_app.cpp")

    base_cpp = (BKP_DIR / "vision_app.cpp").read_text(encoding="utf-8")
    rows = []

    try:
        for name, hdr_path, arena_kb in MODELS:
            print(f"\n================ [{name}] (arena_cfg={arena_kb}KB) ================", flush=True)
            model_bytes = normalize_model_header(hdr_path, orig_model_h)
            patched_cpp = patch_vision_cpp(base_cpp, arena_kb)
            orig_vision_cpp.write_text(patched_cpp, encoding="utf-8", newline="\n")

            build_log = OUT_DIR / f"build_flash_{name}.log"
            serial_log = OUT_DIR / f"serial_{name}.log"

            print(f"  Dang build & flash len {COM_PORT}...", flush=True)
            rc = run_idf_cmd(f"idf.py -p {COM_PORT} flash", build_log)
            if rc != 0:
                print(f"  [LOI] Build/Flash that bai (rc={rc}). Xem {build_log}", flush=True)
                rows.append((name, model_bytes, arena_kb, {"error": f"flash rc={rc}"}))
                continue

            bin_path = FW_DIR / "build" / "emnist_esp32s3.bin"
            bin_kb = bin_path.stat().st_size / 1024.0 if bin_path.exists() else 0.0

            print(f"  Dang hung log Serial (cho ~20s cho WiFi timeout + 100x Invoke)...", flush=True)
            rc2 = run_idf_cmd(f'python "{SERIAL_READER_PY}" {COM_PORT} "{serial_log}" 35', OUT_DIR / f"reader_{name}.log")
            stxt = serial_log.read_text(encoding="utf-8", errors="replace") if serial_log.exists() else ""
            parsed = parse_log(stxt)
            parsed["bin_kb"] = bin_kb
            rows.append((name, model_bytes, arena_kb, parsed))

    finally:
        print("\n[CLEANUP] Dang khoi phuc nguyen trang model_data.h va vision_app.cpp cua v15...", flush=True)
        shutil.copy2(BKP_DIR / "model_data.h", orig_model_h)
        shutil.copy2(BKP_DIR / "vision_app.cpp", orig_vision_cpp)

    summary = []
    summary.append("BANG DO DOI CHUNG PHAN CUNG THUC TE TREN ESP32-S3-N16R8 (CPU 240MHz, -O2, ESP-NN, n=100, KHONG CACHE)")
    summary.append(f"{'Model':<10} | {'Model KB':>8} | {'Bin KB':>8} | {'ArenaCfg':>8} | {'ArenaUsed':>10} | {'BootFree':>9} | {'RunFree':>9} | {'Mean ms':>8} | {'p50 ms':>7} | {'p95 ms':>7}")
    summary.append("-" * 108)
    for name, mbytes, acfg, d in rows:
        if "error" in d:
            summary.append(f"{name:<10} | {mbytes/1024:>8.1f} | {'ERR':>8} | {acfg:>6}KB | {d['error']}")
            continue
        au = f"{d.get('arena_used', 0)/1024:.1f}KB" if "arena_used" in d else "N/A"
        bf = f"{d.get('boot_free_int', 0)/1024:.1f}KB" if "boot_free_int" in d else "N/A"
        rf = f"{d.get('vtask_free_int', 0)/1024:.1f}KB" if "vtask_free_int" in d else "N/A"
        summary.append(
            f"{name:<10} | {mbytes/1024:>8.1f} | {d.get('bin_kb', 0):>8.1f} | {acfg:>6}KB | {au:>10} | {bf:>9} | {rf:>9} | "
            f"{d.get('mean_ms', 0):>8.2f} | {d.get('p50_ms', 0):>7.2f} | {d.get('p95_ms', 0):>7.2f}"
        )

    out_txt = "\n".join(summary)
    print("\n" + out_txt, flush=True)
    (OUT_DIR / "STEP3A_SUMMARY.txt").write_text(out_txt, encoding="utf-8")
    print(f"\nDA LUU TAI: {OUT_DIR / 'STEP3A_SUMMARY.txt'}", flush=True)

if __name__ == "__main__":
    main()


