#pragma once

#include <stdbool.h>
#include <stdint.h>

// ===================== ILI9341 3.2" SPI TFT (320x240) =====================
// Chạy hoàn toàn offline qua breadboard, dùng ESP-IDF spi_master + DMA.
// Không cần LVGL, không phụ thuộc PSRAM.

#define TFT_W 320
#define TFT_H 240

// Khởi tạo SPI2 + ILI9341. Trả false nếu lỗi SPI/RAM (không làm treo hệ thống).
bool tft_app_init(void);

// Đã khởi tạo thành công hay chưa
bool tft_app_ready(void);

// Bật/tắt đèn nền (BLK)
void tft_app_set_backlight(bool on);

// Xoá toàn màn hình với màu RGB565
void tft_app_fill(uint16_t color565);

// Vẽ ảnh xám từ camera vào vùng trên màn hình (0, 0, TFT_W, view_h) kèm khung ROI.
// Tự co/cắt tỉ lệ để vừa khung 320xview_h.
void tft_app_draw_cam_preview(const uint8_t *gray, int src_w, int src_h,
                              int roi_x, int roi_y, int roi_w, int roi_h,
                              int view_h);

// Vẽ thanh kết quả phía dưới (y = top_y .. TFT_H-1)
void tft_app_show_result(int top_y, const char *text, float conf_pct,
                         int infer_ms, int total_ms, const char *mode_label,
                         bool frozen);
