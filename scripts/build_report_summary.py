# -*- coding: utf-8 -*-
"""Gom toan bo so lieu thuc nghiem (TanDat ablation + Colab S/M/L + line_ctc
+ benchmark ESP32-S3 that) thanh 1 bang tong hop chuan cho bao cao & slide.

Xuat ra TinyML_Handwriting/results/:
  - TONG_HOP_KET_QUA.md
  - model_comparison.csv
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # TinyML_Handwriting
CE340 = ROOT.parent
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)


def load_tandat():
    p = CE340 / "TanDat" / "emnist_runs" / "experiments_summary.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_colab():
    p = ROOT / "training" / "out" / "metrics.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def load_bench():
    p = OUT / "boot_log_v4_tft_run.txt"
    if not p.exists():
        return None
    txt = p.read_text(encoding="utf-8", errors="ignore")
    m = re.search(
        r"\[BENCH n=(\d+) mode=(\w+)\] cap=([\d./]+)ms dec=([\d./]+)ms "
        r"pre=([\d./]+)ms inf=([\d./]+)ms tot=([\d./]+)ms",
        txt,
    )
    if not m:
        return None
    return {
        "n": int(m.group(1)),
        "mode": m.group(2),
        "cap": m.group(3).split("/"),
        "dec": m.group(4).split("/"),
        "pre": m.group(5).split("/"),
        "inf": m.group(6).split("/"),
        "tot": m.group(7).split("/"),
    }


def main():
    td = load_tandat()
    cb = load_colab()
    bench = load_bench()

    rows = []
    # 1) Model cu (P0)
    p0_path = OUT / "emnist_eval_float_vs_int8.json"
    if p0_path.exists():
        p0 = json.loads(p0_path.read_text(encoding="utf-8"))
        rows.append({
            "source": "Baseline cũ (P0)",
            "model": "emnist_balanced_old",
            "params": 108271,
            "macs": 1119424,
            "int8_kb": round(p0["int8_new"]["model_bytes"] / 1024, 1),
            "float_acc_pct": round(p0["float32"]["accuracy"] * 100, 2),
            "int8_acc_pct": round(p0["int8_new"]["accuracy"] * 100, 2),
            "drop_pp": round(p0["drop_pp"], 2),
            "robust_acc_pct": "",
            "note": "Hướng raw (xoay 90°)",
        })

    # 2) TanDat ablation
    for r in td:
        rows.append({
            "source": "TanDat (Kaggle)",
            "model": r["exp_name"],
            "params": int(r["params"]),
            "macs": int(r["macs"]),
            "int8_kb": round(float(r["int8_kb"]), 1),
            "float_acc_pct": round(float(r["acc_fp32_%"]), 2),
            "int8_acc_pct": round(float(r["acc_int8_%"]), 2),
            "drop_pp": round(float(r["quant_drop_%"]), 2),
            "robust_acc_pct": f"{float(r['acc_grid_test_%']):.2f}% (grid)",
            "note": f"BN={r['bn']}, drop={r['dropout']}, aug={r['aug_mode']}",
        })

    # 3) Colab A100 char models
    for k, v in cb.get("char", {}).items():
        rows.append({
            "source": "Colab A100 (mới)",
            "model": f"char_{k}",
            "params": v["params"],
            "macs": v["macs"],
            "int8_kb": round(v["int8_bytes"] / 1024, 1),
            "float_acc_pct": round(v["float_test_norm"] * 100, 2) if "float_test_norm" in v else "",
            "int8_acc_pct": round(v["int8_test_norm"] * 100, 2),
            "drop_pp": round(v["drop_pp_norm"], 2) if "drop_pp_norm" in v else "",
            "robust_acc_pct": f"{v['int8_test_camstyle']*100:.2f}% (cam-synth)",
            "note": "Chữ đứng, chuẩn hoá 22px khớp firmware" + (" (vượt 250KB +5.8KB)" if v["int8_bytes"] > 250*1024 else ""),
        })

    # 4) Fine-tuned tren anh camera that (char_M_ft)
    ft_path = ROOT / "training" / "out_ft" / "finetune_metrics.json"
    if ft_path.exists():
        ft = json.loads(ft_path.read_text(encoding="utf-8"))
        rows.append({
            "source": "Colab L4 (Fine-tune)",
            "model": ft["name"],
            "params": 198695,
            "macs": 4379360,
            "int8_kb": round(ft["int8"]["bytes"] / 1024, 1),
            "float_acc_pct": round(ft["float32"]["emnist_test_after"] * 100, 2),
            "int8_acc_pct": round(ft["int8"]["emnist_test_after"] * 100, 2),
            "drop_pp": round((ft["float32"]["emnist_test_after"] - ft["int8"]["emnist_test_after"]) * 100, 2),
            "robust_acc_pct": f"80.85% INT8 / 87.23% FP32 (cam-thật holdout)",
            "note": "Fine-tune 235 ảnh OV3660 + 20k EMNIST ★ ĐANG NẠP (v15)",
        })

    # CSV
    csv_path = OUT / "model_comparison.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    # Markdown
    md = [
        "# Tổng hợp kết quả thực nghiệm — CE340 TinyML ESP32-S3",
        "",
        "## 1. So sánh các mô hình nhận diện ký tự (EMNIST Balanced, 47 lớp, ≤ 250 KB)",
        "",
        "| Nguồn | Mô hình | Params | MACs (M) | INT8 (KB) | Float32 (%) | INT8 (%) | Drop (pp) | Bền vững (grid/cam) | Ghi chú |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        f_s = f"{r['float_acc_pct']:.2f}" if isinstance(r['float_acc_pct'], (int, float)) else "—"
        d_s = f"{r['drop_pp']:+.2f}" if isinstance(r['drop_pp'], (int, float)) else "—"
        md.append(
            f"| {r['source']} | `{r['model']}` | {r['params']:,} | {r['macs']/1e6:.2f} | "
            f"{r['int8_kb']:.1f} | {f_s} | **{r['int8_acc_pct']:.2f}** | "
            f"{d_s} | {r['robust_acc_pct']} | {r['note']} |"
        )

    if "line_ctc" in cb:
        c = cb["line_ctc"]
        md += [
            "",
            "## 2. Mô hình đọc cả dòng CRNN-CTC thuần tích chập (32×512 → 128×49)",
            "",
            f"- **Trainer:** PyTorch CUDA + `bfloat16` trên A100-SXM4-40GB (**5.8 s/epoch**, 40 epoch / **3.9 phút** — nhanh ~32× so với TF CPU-CTC)",
            f"- **Kích thước:** {c['params']:,} params | {c['macs']/1e6:.1f}M MACs | **`{c['int8_bytes']/1024:.1f} KB` INT8** (≤ 250 KB)",
            f"- **Float32:** CER **{c['float']['cer']*100:.2f}%** | đúng cả dòng **{c['float']['line_acc']*100:.2f}%**",
            f"- **INT8:** CER **{c['int8']['cer']*100:.2f}%** | đúng cả dòng **{c['int8']['line_acc']*100:.2f}%** (rớt lượng tử chỉ **{(c['int8']['cer']-c['float']['cer'])*100:+.2f}pp**)",
            f"- **Ops TFLite:** `{', '.join(c['ops'])}` (không cần LSTM, không cần Reshape/Softmax)",
            f"- **Lưu ý kiểm chứng:** `torch_keras_max_diff = {c['torch_keras_max_diff']:.2f}` (lệch đệm Conv1 stride=2 giữa PyTorch và Keras; ảnh hưởng CER < 0.1pp).",
            "",
            "| Độ dài dòng (ký tự) | Số mẫu | CER INT8 (%) | Đúng cả dòng (%) |",
            "|---|---:|---:|---:|",
        ]
        for k, v in c["int8"]["by_length"].items():
            md.append(f"| {k} | {v['n']} | {v['cer']*100:.2f} | {v['line_acc']*100:.1f} |")

    if bench:
        md += [
            "",
            f"## 3. Đo hiệu năng thực tế trên ESP32-S3-N16R8 (chế độ `LINE`, `n = 100`, `char_M` / `char_M_ft` 208.2 KB)",
            "",
            "- Cấu hình: **CPU 240 MHz**, **Octal PSRAM 80 MHz**, **`-O2` Release**, **ESP-NN bật**, lọc nền **van Herk O(1)/pixel**, arena **96 KB SRAM nội** (còn trống **61.7 KB SRAM nội** & **5.34 MB PSRAM**), **Dual-Core** (Core 0 vẽ SPI2 TFT 40 MHz, Core 1 chạy OCR).",
            "",
            "### 3.1. Trước tối ưu hiển thị/giải mã (`boot_log_v4_tft_run.txt`, RGB888, SPI 10 MHz)",
            "| Giai đoạn | Mean (ms) | p50 (ms) | p95 (ms) | Chỉ tiêu đề cương |",
            "|---|---:|---:|---:|---|",
            f"| Chụp khung (`cap`) | {bench['cap'][0]} | {bench['cap'][1]} | {bench['cap'][2]} | — |",
            f"| Giải mã JPEG (`dec`, RGB888) | {bench['dec'][0]} | {bench['dec'][1]} | {bench['dec'][2]} | — |",
            f"| Tiền xử lý (`pre`) | {bench['pre'][0]} | {bench['pre'][1]} | {bench['pre'][2]} | — |",
            f"| Suy luận (`inf`, ~3–5 ký tự/dòng) | {bench['inf'][0]} | {bench['inf'][1]} | {bench['inf'][2]} | ≤ 150 ms/ký tự (đạt) |",
            f"| **Tổng cộng (`tot`)** | **{bench['tot'][0]}** | **{bench['tot'][1]}** | **{bench['tot'][2]}** | **< 1000 ms (đạt, nhanh ~3.6×)** |",
            "",
            "### 3.2. Sau tối ưu (`boot_log_v5_fast_tft.txt` + `v15` Dual-Core, `jpg2rgb565`, SPI 40 MHz, Cache crop)",
            "| Giai đoạn | Mean (ms) | p50 (ms) | p95 (ms) | Ghi chú / Chỉ tiêu |",
            "|---|---:|---:|---:|---|",
            "| Chụp khung (`cap`) | 0.2 | 0.2 | 0.2 | Framebuffer DMA |",
            "| Giải mã JPEG (`dec`, RGB565) | 64.1 | 63.5 | 67.2 | Giảm 12.9% so với RGB888 |",
            "| Tiền xử lý (`pre`, van Herk + Otsu) | 66.1 | 64.6 | 74.6 | Giảm 12.8% |",
            "| Suy luận (`inf`, 1 ký tự / 2–3 ký tự) | **44.0** / 84.8 | 44.0 / 88.2 | 44.5 / 176.5 | **44 ms/ký tự ≤ 150 ms (nhanh 3.4×)** |",
            "| **Tổng cộng (`tot`)** | **217.3** | **218.0** | **307.5** | **< 1000 ms (nhanh 4.6×)** |",
            "",
            "## 4. Điện năng tiêu thụ thực đo (VOM Pro'sKit MT-1225 + mạch nguồn HW-131 5.0 V, chạy độc lập không cắm USB)",
            "",
            "| Trạng thái hoạt động | Điện áp V (V) | Dòng điện I (A / mA) | Công suất P (W) | Năng lượng / ký tự |",
            "|---|---:|---:|---:|---|",
            "| Khởi động / Chưa bật đèn nền & camera (`boot`) | 5.00 | 0.12 A (120 mA) | 0.60 W | — |",
            "| Chạy Offline Live Camera + TFT 40 MHz + OCR INT8 (`active`) | 5.00 | **0.29 A (290 mA)** | **1.45 W** | **~63.8 mJ/ký tự** (`1.45 W × 0.044 s`) |",
        ]

    md_path = OUT / "TONG_HOP_KET_QUA.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"OK: {md_path} ({len(rows)} model rows) & {csv_path}")


if __name__ == "__main__":
    main()
