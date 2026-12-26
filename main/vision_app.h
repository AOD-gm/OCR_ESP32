#pragma once

#include <stdbool.h>

/**
 * Engine TFLite Micro: nạp model EMNIST 47 nhãn (input 28x28 int8).
 */
bool vision_app_init(void);

/**
 * Vòng lặp nhận diện chạy nền (FreeRTOS task).
 * Chụp -> giải mã xám -> ROI/binarize -> Invoke -> ghi kết quả vào result_store.
 */
void vision_task(void *arg);

/**
 * Thống kê khung gần nhất của pipeline nhận diện (soi qua /diag).
 */
typedef struct {
  int ink_px;  // số điểm mực sau ngưỡng (mask thô)
  int cc_area; // 1 chữ: diện tích CC lớn nhất / 1 dòng: nhóm to nhất
  int bbox_w;  // bề rộng chữ trong ROI
  int bbox_h;  // bề cao chữ trong ROI
  int thin;    // 1 = nét mảnh -> bỏ qua erode/dilate (chữ in từ Word)
  int n_chars; // chế độ 1 dòng: số ký tự tách được trong khung gần nhất
} vision_stats_t;

/**
 * Lấy thống kê gần nhất (chỉ các int nhỏ, đọc trực tiếp không cần khoá).
 */
void vision_get_stats(vision_stats_t *out);

/**
 * Đặt ngưỡng tự động phát hiện nét mảnh (10..90). Mặc định = THIN_STROKE_PCT_DEFAULT.
 * Lưu tam thời trong RAM (mất khi reset), dùng để tinh chỉnh mà không cần nạp lại.
 */
void vision_set_thin_pct(int pct);

/**
 * Lấy ngưỡng nét mảnh hiện đang dùng.
 */
int vision_get_thin_pct(void);

/**
 * Chọn chế độ xử lý: 0 = viết tay (bỏ qua erode/dilate), 1 = in từ Word.
 */
void vision_set_mode(int mode);

/**
 * Lấy chế độ hiện tại (0 hoặc 1).
 */
int vision_get_mode(void);

/**
 * Đặt ngưỡng mực THRESH_INK (50..110). Giảm xuống để bắt nét viết tay nhạt.
 */
void vision_set_thresh_ink(int v);

/**
 * Lấy ngưỡng mực hiện tại.
 */
int vision_get_thresh_ink(void);

/**
 * Lật ngang ảnh đầu vào TRƯỚC khi tiền xử lý (áp lên ảnh xám 320×240 trước khi cắt ROI).
 * 0 = bình thường, 1 = lật ngang. Dùng khi chữ bị ngược so với hướng camera.
 */
void vision_set_input_flip_h(int v);

/**
 * Lấy trạng thái lật ngang đầu vào (0 hoặc 1).
 */
int vision_get_input_flip_h(void);

/**
 * Chế độ nhận diện: OCR_MODE_SINGLE (1 chữ ô vuông) hoặc OCR_MODE_LINE
 * (1 dòng nhiều chữ - tách CC rồi lắp chuỗi). Đổi chế độ tự xoá kết quả cũ.
 */
void vision_set_ocr_mode(int mode);

/**
 * Lấy chế độ nhận diện hiện tại (OCR_MODE_SINGLE hoặc OCR_MODE_LINE).
 */
int vision_get_ocr_mode(void);

/**
 * Yêu cầu "chụp": xử lý nốt 1 khung có chữ rồi ĐÓNG BĂNG kết quả
 * (vision_task dừng cập nhật tới khi vision_unfreeze()). Dùng cho nút
 * "Nhận diện" trên web.
 */
void vision_capture_request(void);

/**
 * Bỏ đóng băng -> nhận diện live trở lại.
 */
void vision_unfreeze(void);

/**
 * Trạng thái đóng băng hiện tại (true = đang giữ kết quả chụp).
 */
bool vision_is_frozen(void);
