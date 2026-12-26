#pragma once

#include <stdbool.h>

#include "esp_camera.h"

/**
 * Camera: khởi tạo OV3660 ở chế độ JPEG (chuẩn CameraWebServer) và
 * cung cấp bộ đệm/converter để giải mã khung JPEG về ảnh xám cho model.
 */
bool camera_app_init(void);
bool camera_app_alloc_decode_buffers(void);

/**
 * Giải mã khung JPEG của camera về ảnh xám 320x240.
 * @return con trỏ tới bộ đệm ảnh xám (dùng chung nội bộ), hoặc NULL nếu lỗi.
 */
uint8_t *camera_app_decode_to_gray(camera_fb_t *fb);

/**
 * Lật ảnh bằng thanh ghi sensor: ảnh stream VÀ ảnh cho model cùng thay đổi.
 * (khác với orient_t.flip_h/vflip chỉ áp cho ảnh 28x28 của model)
 */
void camera_app_apply_sensor_flip(int hmirror, int vflip);

// Thống kê để chẩn đoán qua /diag trên web
typedef struct {
  bool ready;       // camera đã init và đã có khung đầu tiên
  uint32_t fb_ok;   // số khung lấy được (vision + stream)
  uint32_t fb_fail; // số lần esp_camera_fb_get() = NULL
  int last_len;     // độ dài khung JPEG gần nhất (byte)
} camera_stats_t;

void camera_app_stats(camera_stats_t *out);

// Tinh chinh sensor (brightness/contrast/sharpness -3..3, denoise 0..8, ae -5..5)
typedef struct {
  int brightness;
  int contrast;
  int sharpness;
  int denoise;
  int ae_level;
} camera_tuning_t;

void camera_app_get_tuning(camera_tuning_t *out);
// Ap dung + luu lai; gia tri duoc clamp ve mien hop le
void camera_app_set_tuning(const camera_tuning_t *in);

// Task gọi sau mỗi lần esp_camera_fb_get() để cập nhật thống kê
void camera_app_note_fb(bool ok);
