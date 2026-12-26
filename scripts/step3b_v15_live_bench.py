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
OUT_DIR = ROOT / "TinyML_Handwriting" / "results" / "step3_hw_bench"
BKP_DIR = OUT_DIR / "backup_v15"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COM_PORT = "COM5"
LOG_FILE = OUT_DIR / "step3b_v15_live.log"

LIVE_READER = OUT_DIR / "_live_monitor.py"
LIVE_READER.write_text(r'''
import sys, time, serial

port = sys.argv[1]
out_file = sys.argv[2]

ser = serial.Serial()
ser.port = port
ser.baudrate = 115200
ser.timeout = 0.25
ser.dtr = False
ser.rts = True
ser.open()
time.sleep(0.12)
ser.rts = False
ser.dtr = False

print("==========================================================================")
print("DANG HUNG LOG LIVE TU ESP32-S3 (v15 - char_M_ft - VGA 640x480)...")
print("Huong dan thao tac:")
print("  1. Cho khoi dong xong (~7s), man TFT len hinh live.")
print("  2. Lan luot dua vao khung xanh (moi mau giu yen 5-8s):")
print("     - Mau 1: 1 chu (vd: E)")
print("     - Mau 2: 5 chu (vd: CE340)")
print("     - Mau 3: 10-12 chu (vd: HELLO WORLD)")
print("     - Mau 4: 15-25 chu (vd: THAY QUAN DEP TRAI / HELLO WORLD)")
print("  3. Dat mach co dinh truoc 1 to giay cho chay ~10 phut de log [BENCH] & [MEM].")
print("  4. Xong viec bam Ctrl+C de dung va xuat bang tong ket!")
print("==========================================================================\n", flush=True)

t0 = time.time()
try:
    with open(out_file, "w", encoding="utf-8", errors="replace") as f:
        while True:
            raw = ser.readline()
            if not raw:
                continue
            s = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            el = time.time() - t0
            f.write(f"[{el:6.1f}s] {s}\n")
            f.flush()
            if any(k in s for k in ["[boot]", "[vision_task]", "TFLite Micro OK", "ILI9341 OK", "=== DAY:", "[BENCH", "[MEM]", "ERROR", "Guru"]):
                print(f"[{el:6.1f}s] {s}", flush=True)
except KeyboardInterrupt:
    print("\nDa dung ghi log theo yeu cau (Ctrl+C).", flush=True)
finally:
    ser.close()
''', encoding="utf-8")


def run_idf(cmd_tail: str, stream: bool = False) -> int:
    env = os.environ.copy()
    env["IDF_TOOLS_PATH"] = r"D:\02_CongCu_MoiTruong\Embedded\Espressif"
    env["IDF_PATH"] = r"D:\02_CongCu_MoiTruong\Embedded\Espressif\frameworks\esp-idf-v5.5.6"
    bat = OUT_DIR / "_run_idf_3b.bat"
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
    if stream:
        return subprocess.call(["cmd.exe", "/c", str(bat)], env=env)
    proc = subprocess.run(
        ["cmd.exe", "/c", str(bat)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    (OUT_DIR / "build_flash_v15_3b.log").write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        print("\n".join(proc.stdout.splitlines()[-20:]), flush=True)
    return proc.returncode


def main():
    vision_cpp = MAIN_DIR / "vision_app.cpp"
    model_h = MAIN_DIR / "model_data.h"
    shutil.copy2(BKP_DIR / "model_data.h", model_h)
    base_cpp = (BKP_DIR / "vision_app.cpp").read_text(encoding="utf-8")

    # Chen them 1 dong log [MEM] trong bench_log_100 va them tot_ms vao === DAY:
    cpp = base_cpp.replace(
        '           mc, c50, c95, md, d50, d95, mp, p50, p95, mi, i50, i95, mt, t50, t95);\n  };',
        '           mc, c50, c95, md, d50, d95, mp, p50, p95, mi, i50, i95, mt, t50, t95);\n'
        '    printf("[MEM] up=%llds free_int=%u min_int=%u free_psram=%u\\n",\n'
        '           (long long)(esp_timer_get_time() / 1000000),\n'
        '           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),\n'
        '           (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),\n'
        '           (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));\n'
        '  };',
        1,
    )
    cpp = cpp.replace(
        'printf("=== DAY: \\"%s\\"  (%d chu, conf TB %.1f%%, infer %dms) ===\\n",\n                   final_str, n_cls, avg_conf, infer_ms);',
        'printf("=== DAY: \\"%s\\"  (%d chu, conf TB %.1f%%, infer %dms, tot %dms) ===\\n",\n                   final_str, n_cls, avg_conf, infer_ms, tot_ms);',
        1,
    )

    try:
        vision_cpp.write_text(cpp, encoding="utf-8", newline="\n")
        print("[1/2] Dang build & nap lai firmware v15 (char_M_ft) kem log [MEM]/tot_ms len COM5...", flush=True)
        rc = run_idf(f"idf.py -p {COM_PORT} flash", stream=False)
        if rc != 0:
            print(f"[LOI] Flash that bai (rc={rc})", flush=True)
            return
        print("[2/2] Nap thanh cong! Dang mo bo ghi log live...", flush=True)
        run_idf(f'python "{LIVE_READER}" {COM_PORT} "{LOG_FILE}"', stream=True)
    finally:
        shutil.copy2(BKP_DIR / "vision_app.cpp", vision_cpp)
        shutil.copy2(BKP_DIR / "model_data.h", model_h)
        print(f"\n[DONE] Da khoi phuc file code sach v15. Log luu tai: {LOG_FILE}", flush=True)

if __name__ == "__main__":
    main()
