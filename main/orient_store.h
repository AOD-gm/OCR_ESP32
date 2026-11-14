#pragma once

#include <stdint.h>

/**
 * Hướng ảnh của pipeline:
 *  - cam_hmirror/cam_vflip : lật bằng thanh ghi sensor (ảnh stream + model cùng thay)
 *  - flip_h/flip_v/rot     : chỉ áp lên ảnh 28x28 đưa vào model (để "khớp"
 *                            với hướng dữ liệu EMNIST lúc luyện model)
 * Đổi ngay bằng nút trên web (GET /orient?toggle=...), có thể ép vĩnh viễn
 * bằng các macro MODEL_FLIP_H / MODEL_FLIP_V / MODEL_ROT trong config.h.
 */
typedef struct {
  uint8_t flip_h;      // 0/1 - lật ngang ảnh model
  uint8_t flip_v;      // 0/1 - lật dọc ảnh model
  uint8_t rot;         // 0=không, 1=90° phải, 2=180°, 3=90° trái
  uint8_t cam_hmirror; // 0/1 - lật ngang toàn khung camera
  uint8_t cam_vflip;   // 0/1 - lật dọc toàn khung camera
} orient_t;

void orient_store_init(void);
orient_t orient_get(void);
void orient_set(const orient_t *o);
void orient_toggle(uint8_t flip_h_delta, uint8_t flip_v_delta,
                   uint8_t rot_plus, uint8_t cam_flip_pair);
