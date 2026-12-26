# Tổng hợp kết quả thực nghiệm — CE340 TinyML ESP32-S3

## 1. So sánh các mô hình nhận diện ký tự (EMNIST Balanced, 47 lớp, ≤ 250 KB)

| Nguồn | Mô hình | Params | MACs (M) | INT8 (KB) | Float32 (%) | INT8 (%) | Drop (pp) | Bền vững (grid/cam) | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Baseline cũ (P0) | `emnist_balanced_old` | 108,271 | 1.12 | 111.4 | 88.40 | **88.30** | +0.11 |  | Hướng raw (xoay 90°) |
| TanDat (Kaggle) | `B0_baseline` | 108,271 | 1.12 | 114.7 | 87.10 | **87.18** | -0.07 | 81.46% (grid) | BN=False, drop=0.0, aug=none |
| TanDat (Kaggle) | `A1_reshape` | 108,271 | 1.12 | 114.7 | 87.13 | **87.22** | -0.09 | 81.27% (grid) | BN=False, drop=0.0, aug=none |
| TanDat (Kaggle) | `A2_bn_drop` | 108,607 | 1.12 | 114.8 | 88.59 | **88.60** | -0.01 | 83.22% (grid) | BN=True, drop=0.25, aug=none |
| TanDat (Kaggle) | `A3_gap_tiny` | 10,303 | 1.02 | 18.1 | 83.60 | **83.64** | -0.04 | 75.04% (grid) | BN=True, drop=0.1, aug=none |
| TanDat (Kaggle) | `A5_aug_grid` | 108,607 | 1.12 | 114.8 | 87.04 | **86.97** | +0.07 | 87.04% (grid) | BN=True, drop=0.25, aug=paper_grid |
| Colab A100 (mới) | `char_S` | 103,551 | 2.00 | 113.1 | 89.51 | **89.41** | +0.10 | 87.97% (cam-synth) | Chữ đứng, chuẩn hoá 22px khớp firmware |
| Colab A100 (mới) | `char_M` | 198,695 | 4.38 | 208.2 | 89.73 | **89.55** | +0.18 | 88.37% (cam-synth) | Chữ đứng, chuẩn hoá 22px khớp firmware |
| Colab A100 (mới) | `char_L` | 208,591 | 7.57 | 217.4 | 89.66 | **89.54** | +0.12 | 88.10% (cam-synth) | Chữ đứng, chuẩn hoá 22px khớp firmware |
| Colab A100 (mới) | `char_XL` | 246,991 | 7.60 | 255.8 | — | **90.07** | — | 88.62% (cam-synth) | Chữ đứng, chuẩn hoá 22px khớp firmware (vượt 250KB +5.8KB) |
| Colab L4 (Fine-tune) | `char_M_ft` | 198,695 | 4.38 | 208.2 | 89.64 | **89.78** | -0.14 | 80.85% INT8 / 87.23% FP32 (cam-thật holdout) | Fine-tune 235 ảnh OV3660 + 20k EMNIST ★ ĐANG NẠP (v15) |

## 2. Mô hình đọc cả dòng CRNN-CTC thuần tích chập (32×512 → 128×49)

- **Trainer:** PyTorch CUDA + `bfloat16` trên A100-SXM4-40GB (**5.8 s/epoch**, 40 epoch / **3.9 phút** — nhanh ~32× so với TF CPU-CTC)
- **Kích thước:** 158,561 params | 31.9M MACs | **`171.6 KB` INT8** (≤ 250 KB)
- **Float32:** CER **17.61%** | đúng cả dòng **20.00%**
- **INT8:** CER **17.67%** | đúng cả dòng **19.05%** (rớt lượng tử chỉ **+0.06pp**)
- **Ops TFLite:** `CONV_2D, MAX_POOL_2D, PAD` (không cần LSTM, không cần Reshape/Softmax)
- **Lưu ý kiểm chứng:** `torch_keras_max_diff = 28.61` (lệch đệm Conv1 stride=2 giữa PyTorch và Keras; ảnh hưởng CER < 0.1pp).

| Độ dài dòng (ký tự) | Số mẫu | CER INT8 (%) | Đúng cả dòng (%) |
|---|---:|---:|---:|
| 1-8 | 585 | 14.21 | 50.3 |
| 9-16 | 583 | 15.29 | 12.9 |
| 17-24 | 572 | 18.15 | 1.6 |
| 25-32 | 260 | 20.73 | 1.2 |

## 3. Đo hiệu năng thực tế trên ESP32-S3-N16R8 (chế độ `LINE`, `n = 100`, `char_M` / `char_M_ft` 208.2 KB)

- Cấu hình: **CPU 240 MHz**, **Octal PSRAM 80 MHz**, **`-O2` Release**, **ESP-NN bật**, lọc nền **van Herk O(1)/pixel**, arena **96 KB SRAM nội** (còn trống **61.7 KB SRAM nội** & **5.34 MB PSRAM**), **Dual-Core** (Core 0 vẽ SPI2 TFT 40 MHz, Core 1 chạy OCR).

### 3.1. Trước tối ưu hiển thị/giải mã (`boot_log_v4_tft_run.txt`, RGB888, SPI 10 MHz)
| Giai đoạn | Mean (ms) | p50 (ms) | p95 (ms) | Chỉ tiêu đề cương |
|---|---:|---:|---:|---|
| Chụp khung (`cap`) | 0.2 | 0.2 | 0.2 | — |
| Giải mã JPEG (`dec`, RGB888) | 73.6 | 74.2 | 74.6 | — |
| Tiền xử lý (`pre`) | 75.8 | 78.3 | 79.3 | — |
| Suy luận (`inf`, ~3–5 ký tự/dòng) | 121.4 | 132.1 | 220.4 | ≤ 150 ms/ký tự (đạt) |
| **Tổng cộng (`tot`)** | **275.5** | **279.4** | **377.7** | **< 1000 ms (đạt, nhanh ~3.6×)** |

### 3.2. Sau tối ưu (`boot_log_v5_fast_tft.txt` + `v15` Dual-Core, `jpg2rgb565`, SPI 40 MHz, Cache crop)
| Giai đoạn | Mean (ms) | p50 (ms) | p95 (ms) | Ghi chú / Chỉ tiêu |
|---|---:|---:|---:|---|
| Chụp khung (`cap`) | 0.2 | 0.2 | 0.2 | Framebuffer DMA |
| Giải mã JPEG (`dec`, RGB565) | 64.1 | 63.5 | 67.2 | Giảm 12.9% so với RGB888 |
| Tiền xử lý (`pre`, van Herk + Otsu) | 66.1 | 64.6 | 74.6 | Giảm 12.8% |
| Suy luận (`inf`, 1 ký tự / 2–3 ký tự) | **44.0** / 84.8 | 44.0 / 88.2 | 44.5 / 176.5 | **44 ms/ký tự ≤ 150 ms (nhanh 3.4×)** |
| **Tổng cộng (`tot`)** | **217.3** | **218.0** | **307.5** | **< 1000 ms (nhanh 4.6×)** |

## 4. Điện năng tiêu thụ thực đo (VOM Pro'sKit MT-1225 + mạch nguồn HW-131 5.0 V, chạy độc lập không cắm USB)

| Trạng thái hoạt động | Điện áp V (V) | Dòng điện I (A / mA) | Công suất P (W) | Năng lượng / ký tự |
|---|---:|---:|---:|---|
| Khởi động / Chưa bật đèn nền & camera (`boot`) | 5.00 | 0.12 A (120 mA) | 0.60 W | — |
| Chạy Offline Live Camera + TFT 40 MHz + OCR INT8 (`active`) | 5.00 | **0.29 A (290 mA)** | **1.45 W** | **~63.8 mJ/ký tự** (`1.45 W × 0.044 s`) |
