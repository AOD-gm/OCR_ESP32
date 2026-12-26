# CE340 – Ứng dụng TinyML Nhận Diện Chữ Viết Tay Trên ESP32-S3 (Nhóm 01)

Hệ thống nhận diện chữ viết tay tiếng Anh (47 lớp **EMNIST Balanced**, hỗ trợ chuỗi dài tới 32 ký tự và văn bản đa dòng) hoạt động **100% ngoại tuyến** trên vi điều khiển **ESP32-S3-N16R8-CAM** (cảm biến **OV3660**, màn hình **TFT 2.8" ILI9341** SPI2 DMA 40 MHz).

- **Môn học:** CE340.R11 – Trí tuệ nhân tạo cho hệ thống nhúng (UIT – ĐHQG-HCM)
- **GVHD:** ThS. Phạm Minh Quân
- **Nhóm 01:** Lê Văn Tấn Đạt (24520272), Nguyễn Tiến Đạt (24520283), Trần Quang Đạt (24520291)
- **Video Demo:** [Google Drive](https://drive.google.com/file/d/1RKzXY6nUeY8xWeFEcc6Bs2UDGlB_d4Cr/view?usp=drive_link)

## Cấu trúc kho mã nguồn
- `main/`, `CMakeLists.txt`, `partitions.csv`, `sdkconfig.defaults`: Firmware **v15** (ESP-IDF v5.5.6, Dual-Core FreeRTOS, van Herk O(1), Otsu, TFLite Micro + ESP-NN SIMD, mô hình `char_M_ft`).
- `training/`: Mã huấn luyện/tinh chỉnh (`ce340_train.py`, `ce340_a100_v2.py`, `ce340_ctc_fast.py`, `ce340_finetune_cam.py`) và mô hình INT8 (`.tflite`, `_model_data.h`).
- `ablation_kaggle/`: Kết quả nghiên cứu cắt giảm 5 cấu hình (`B0_baseline` – `A5_aug_grid`).
- `dataset_camera_v2/`: Bộ 235 mẫu ảnh thu trực tiếp từ cảm biến OV3660 (5 mẫu/lớp × 47 lớp).
- `scripts/` & `results/`: Kịch bản và nhật ký kiểm chứng (Audit 18,800 mẫu, Benchmark 4 mô hình trên MCU, Stress Test 17 phút, Golden Test MCU vs Host).

## Tóm tắt kết quả chính (Firmware v15 – `char_M_ft`)
- **Độ chính xác EMNIST Test (18,800 mẫu):** `89.65%` FP32 | `89.57%` INT8 (Drop `+0.07 pp`, Top-3 `99.10%`).
- **Độ chính xác Camera Hold-out (47 mẫu):** `87.23%` FP32 | `80.85%` INT8 (`+10.63 pp` / `+4.25 pp` sau Fine-tune).
- **Golden Test (ESP32-S3 MCU vs TFLite Host):** `100%` Top-1 Agreement (`9/10` mẫu `0 LSB`, `MaxRawLSB = 1`).
- **Hiệu năng & Tài nguyên:** Model `208.2 KB` (SHA-256: `c63d4924b0d8a291...`), `44.78 ms/ký tự` (`p95 = 45.35 ms`), Arena `44.4 KB / 96 KB` Internal SRAM, Stress Test 17 phút (`1,300 khung`) **0 byte rò rỉ**, công suất `1.45 W` (`0.29 A @ 5.0 V`).

## Biên dịch & Nạp (ESP-IDF v5.5.6)

    idf.py set-target esp32s3
    idf.py build
    idf.py -p COM5 flash monitor
