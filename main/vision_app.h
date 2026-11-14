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
  int cc_area; // diện tích component lớn nhất
  int bbox_w;  // bề rộng chữ trong ROI
  int bbox_h;  // bề cao chữ trong ROI
  int thin;    // 1 = nét mảnh -> bỏ qua erode/dilate (chữ in từ Word)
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
