# -*- coding: utf-8 -*-
"""Trich xuat anh test case net nhat tu video v15, sao chep anh do dong VOM,
va ve 5 bieu do 300 DPI phuc vu Bao cao Word (.docx) & Slide (.pptx) CE340."""
import os
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]   # TinyML_Handwriting
CE340 = ROOT.parent
ASSETS = ROOT / "results" / "report_assets"
TC_DIR = ASSETS / "testcases_v15"
ASSETS.mkdir(parents=True, exist_ok=True)
TC_DIR.mkdir(parents=True, exist_ok=True)

# Font ho tro tieng Viet tren Windows
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def extract_sharpest_frames():
    vid_path = CE340 / "_tmp" / "test_video_v15.mp4"
    if not vid_path.exists():
        print("[WARN] Khong tim thay video v15:", vid_path)
        return

    cap = cv2.VideoCapture(str(vid_path))
    # (filename, t_start, t_end, crop_box (y0,y1,x0,x1 in ratios))
    specs = [
        ("T01_digits_0_9.jpg",         12.0,  15.0, (0.02, 0.45, 0.05, 0.98)),
        ("T02a_upper_A_L.jpg",         20.0,  22.8, (0.20, 0.65, 0.05, 0.98)),
        ("T02b_upper_M_Z.jpg",         24.5,  29.5, (0.18, 0.65, 0.05, 0.98)),
        ("T03_lower_11classes.jpg",    35.5,  38.5, (0.25, 0.85, 0.05, 0.98)),
        ("T04_long_THAY_QUAN.jpg",     44.0,  48.2, (0.20, 0.80, 0.02, 1.00)),
        ("T05_lower_group_bmm.jpg",    52.0,  56.0, (0.18, 0.78, 0.02, 0.98)),
        ("T06_mixed_VictorVonDoom.jpg",64.0,  68.5, (0.28, 0.78, 0.02, 0.98)),
        ("T07_alphanum_mix.jpg",       80.5,  84.5, (0.35, 0.85, 0.02, 0.98)),
        ("T08_ambiguous_0O_I1L.jpg",   88.5,  93.5, (0.32, 0.82, 0.05, 0.98)),
        ("T09_multiline_rows.jpg",    107.5, 110.5, (0.28, 0.78, 0.02, 0.98)),
        ("T10_vertical_col_ABCD.jpg", 116.5, 121.0, (0.35, 0.85, 0.15, 1.00)),
        ("T11_slanted_name.jpg",      137.0, 141.5, (0.40, 0.88, 0.02, 0.98)),
        ("T12_cursive_limit.jpg",     143.5, 146.2, (0.42, 0.88, 0.10, 1.00)),
    ]

    for fname, t0, t1, (ry0, ry1, rx0, rx1) in specs:
        best_score = -1.0
        best_crop = None
        best_t = t0
        for t in np.linspace(t0, t1, 13):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            h, w = fr.shape[:2]
            crop = fr[int(h * ry0):int(h * ry1), int(w * rx0):int(w * rx1)]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if score > best_score:
                best_score = score
                best_crop = crop
                best_t = float(t)
        if best_crop is not None:
            out_p = TC_DIR / fname
            cv2.imwrite(str(out_p), best_crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
            print(f"  [OK] {fname} @ {best_t:.2f}s (sharpness={best_score:.1f})")
    cap.release()


def copy_vom_photos():
    src_dir = Path(r"C:\Users\trand\.gemini\antigravity\brain\b0785616-4fee-40a5-a8a5-ed8e0c965c8c\.user_uploaded")
    mapping = [
        ("media_1798055099164_199086cc.jpg", "vom_boot_012A.jpg"),
        ("media_1798055104270_0c03d701.jpg", "vom_active_029A.jpg"),
    ]
    for s, d in mapping:
        sp = src_dir / s
        if sp.exists():
            shutil.copy2(sp, ASSETS / d)
            print(f"  [OK] Copied {d}")


def make_charts():
    # ---- Chart 1: Accuracy ablation across all 11 models ----
    models = [
        "P0 cũ\n(raw 90°)", "B0\n(Kaggle)", "A1\n(Reshape)", "A2\n(BN+Drop)",
        "A3\n(GAP 18KB)", "A5\n(GridAug)", "char_S\n(113KB)", "char_M\n(208KB)",
        "char_L\n(217KB)", "char_XL\n(256KB*)", "char_M_ft\n(Fine-tune)"
    ]
    fp32 = [88.40, 87.10, 87.13, 88.59, 83.60, 87.04, 89.51, 89.73, 89.66, np.nan, 89.64]
    int8 = [88.30, 87.18, 87.22, 88.60, 83.64, 86.97, 89.41, 89.55, 89.54, 90.07, 89.78]
    robust = [np.nan, 81.46, 81.27, 83.22, 75.04, 87.04, 87.97, 88.37, 88.10, 88.62, 80.85]

    x = np.arange(len(models))
    w = 0.27
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=300)
    b1 = ax.bar(x - w, [0 if np.isnan(v) else v for v in fp32], w, label="Float32 EMNIST (%)", color="#3B82F6")
    b2 = ax.bar(x, int8, w, label="INT8 EMNIST (%)", color="#10B981")
    b3 = ax.bar(x + w, [0 if np.isnan(v) else v for v in robust], w,
                label="Bền vững: Grid / Cam-synth / Cam-thật* (%)", color="#F59E0B")
    ax.axhline(80.0, color="#EF4444", linestyle="--", linewidth=1.4, label="Chỉ tiêu đề cương (≥ 80%)")
    ax.set_ylim(70, 94)
    ax.set_ylabel("Độ chính xác (%)", fontsize=11, fontweight="bold")
    ax.set_title("So sánh độ chính xác 11 biến thể mô hình ký tự (Kaggle Ablation → Colab → Fine-tune Camera)",
                 fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    for bar, val in zip(b2, int8):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.1f}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065F46")
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_1_ablation_accuracy.png")
    plt.close(fig)

    # ---- Chart 2: Resource Pareto (INT8 KB vs Accuracy vs MACs) ----
    pts = [
        ("A3_gap_tiny",      18.1, 83.64, 1.02, "#6B7280", (10,  10)),
        ("B0 / A1",         114.7, 87.22, 1.12, "#60A5FA", (12,  -6)),
        ("A2_bn_drop",      114.8, 88.60, 1.12, "#3B82F6", (12,  -8)),
        ("char_S",          113.1, 89.41, 2.00, "#10B981", (12,  10)),
        ("char_M",          208.2, 89.55, 4.38, "#059669", (-85, -36)),
        ("char_L",          217.4, 89.54, 7.57, "#8B5CF6", (-25, -56)),
        ("char_XL (>250KB)",255.8, 90.07, 7.60, "#EF4444", (-115,  22)),
        ("char_M_ft (CHỌN)",208.2, 89.78, 4.38, "#D97706", (-145,  22)),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=300)
    for name, kb, acc, macs, col, (ox, oy) in pts:
        sz = macs * 70 + 80
        edge = "black" if "CHỌN" in name else "white"
        lw = 2.2 if "CHỌN" in name else 1.0
        ax.scatter(kb, acc, s=sz, color=col, alpha=0.88, edgecolors=edge, linewidths=lw, zorder=4)
        ax.annotate(
            f"{name} ({kb}KB, {macs:.2f}M MACs)",
            (kb, acc),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if "CHỌN" in name else "normal",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.8, alpha=0.7) if abs(ox) > 25 or abs(oy) > 20 else None,
        )
    ax.axvline(250.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Giới hạn KPI dung lượng (≤ 250 KB)")
    ax.axvspan(250.0, 278.0, color="#FEE2E2", alpha=0.45, label="Vùng vượt ngân sách 250 KB")
    ax.set_xlim(0, 276)
    ax.set_ylim(82.5, 91.5)
    ax.set_xlabel("Kích thước mô hình TFLite INT8 (KB)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Độ chính xác INT8 trên EMNIST Test (%)", fontsize=11, fontweight="bold")
    ax.set_title("Đánh đổi Tài nguyên – Độ chính xác (Diện tích bọt = Số phép tính MACs)",
                 fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_2_pareto_size_macs.png")
    plt.close(fig)

    # ---- Chart 3: Before vs After Camera Fine-tune ----
    cats = ["Camera thật Hold-out\n(Float32)", "Camera thật Hold-out\n(INT8 trên ESP32)",
            "EMNIST Test 5.000 mẫu\n(Float32 - chống quên)", "EMNIST Test 5.000 mẫu\n(INT8 - chống quên)"]
    before = [76.60, 76.60, 89.54, 89.24]
    after  = [87.23, 80.85, 89.64, 89.78]
    x = np.arange(len(cats))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    r1 = ax.bar(x - w / 2, before, w, label="Trước Fine-tune (char_M gốc)", color="#94A3B8")
    r2 = ax.bar(x + w / 2, after,  w, label="Sau Fine-tune 235 ảnh camera + 20k EMNIST (char_M_ft)", color="#0EA5E9")
    ax.axhline(70.0, color="#EF4444", linestyle="--", linewidth=1.3, label="KPI ảnh camera trên thiết bị (≥ 70%)")
    ax.set_ylim(65, 95)
    ax.set_ylabel("Độ chính xác (%)", fontsize=11, fontweight="bold")
    ax.set_title("Hiệu quả Fine-tune trên ảnh Camera OV3660 thực tế (Không gây quên EMNIST)",
                 fontsize=11.8, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.2)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.8)
    for b in (r1, r2):
        for rect in b:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.4, f"{h:.2f}%",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_3_finetune_before_after.png")
    plt.close(fig)

    # ---- Chart 4: Hardware Latency Before vs After Optimization ----
    stages = ["Chụp khung\n(cap)", "Giải mã JPEG\n(dec)", "Tiền xử lý O(1)\n(pre)",
              "Suy luận dòng\n(inf ~2-4 chữ)", "Tổng chu kỳ\n(tot mean)", "Tổng chu kỳ\n(tot p95)"]
    v_old = [0.2, 73.6, 75.8, 121.4, 275.5, 377.7]
    v_new = [0.2, 64.1, 66.1,  84.8, 217.3, 307.5]
    x = np.arange(len(stages))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=300)
    b1 = ax.bar(x - w / 2, v_old, w, label="Trước tối ưu (RGB888, SPI 10MHz, 1-Core)", color="#F97316")
    b2 = ax.bar(x + w / 2, v_new, w, label="Sau tối ưu (RGB565, SPI 40MHz, Dual-Core, Cache)", color="#10B981")
    ax.set_ylabel("Thời gian xử lý (ms)", fontsize=11, fontweight="bold")
    ax.set_title("Độ trễ từng công đoạn trên ESP32-S3-N16R8 ([BENCH n=100], CPU 240MHz, -O2)",
                 fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=9.2)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", fontsize=9)
    for b in (b1, b2):
        for rect in b:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 3.0, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_ylim(0, 425)
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_4_latency_pipeline.png")
    plt.close(fig)

    # ---- Chart 5: Memory & Power Consumption ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5), dpi=300)
    mem_labels = ["TFLM Arena\n(SRAM nội)", "SRAM nội\ncòn trống", "Model INT8\n(Flash)", "Firmware App\n(trên 4MB Flash)"]
    mem_used   = [96.0, 61.7, 208.2, 1196.3]
    mem_limit  = [320.0, 196.1, 250.0, 4096.0]
    pct = [u / l * 100 for u, l in zip(mem_used, mem_limit)]
    bars = ax1.barh(mem_labels, pct, color=["#3B82F6", "#10B981", "#F59E0B", "#6366F1"], height=0.52)
    ax1.axvline(100, color="#DC2626", linestyle="--", linewidth=1.2)
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Tỉ lệ sử dụng so với ngân sách / dung lượng (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Phân bổ Bộ nhớ ESP32-S3-N16R8", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)
    for bar, u, l, p in zip(bars, mem_used, mem_limit, pct):
        ax1.text(p + 1.8, bar.get_y() + bar.get_height() / 2,
                 f"{u:.1f} / {l:.0f} KB ({p:.0f}%)", va="center", fontsize=8.2, fontweight="bold")

    p_states = ["Khởi động /\nChưa bật màn\n(0.12 A @ 5V)", "Live Preview +\nSuy luận OCR\n(0.29 A @ 5V)"]
    p_watts = [0.60, 1.45]
    pb = ax2.bar(p_states, p_watts, color=["#64748B", "#EF4444"], width=0.45)
    ax2.set_ylim(0, 1.85)
    ax2.set_ylabel("Công suất tiêu thụ P = V × I (W)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Công suất thực đo bằng VOM Pro'sKit MT-1225", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    for rect, wv, ma in zip(pb, p_watts, [120, 290]):
        ax2.text(rect.get_x() + rect.get_width() / 2, wv + 0.05,
                 f"{wv:.2f} W\n({ma} mA)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_5_memory_power.png")
    plt.close(fig)
    print("  [OK] Generated all 5 charts in", ASSETS)


if __name__ == "__main__":
    print("[1/3] Extracting sharpest testcase frames from v15 video...")
    extract_sharpest_frames()
    print("[2/3] Copying VOM power photos...")
    copy_vom_photos()
    print("[3/3] Generating 5 300-DPI charts...")
    make_charts()
    print("ALL ASSETS READY!")
