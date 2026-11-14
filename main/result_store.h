#pragma once

#include <stdbool.h>
#include <stdint.h>

/**
 * Kho lưu kết quả nhận diện dùng chung giữa vision_task (người ghi)
 * và web server (người đọc), bảo vệ bằng mutex.
 */
#define PREVIEW_BYTES (28 * 28)

typedef struct {
  bool ok;                    // có kết quả nhận diện hợp lệ
  char pred;                  // ký tự dự đoán ('A', '3', ...)
  float conf;                 // độ tin cậy 0..100
  int infer_ms;               // thời gian suy luận
  uint32_t seq;               // số thứ tự kết quả (mỗi lần ok = +1)
  char img[PREVIEW_BYTES];    // ảnh 28x28 dạng chuỗi '0'/'1' cho web
} vision_result_t;

bool result_store_init(void);

// Ghi kết quả ok (img = 784 ký tự '0'/'1')
void result_store_write(char pred, float conf, int infer_ms,
                        const char *img);

// Đánh dấu "không có chữ" (giữ nguyên ảnh cũ để web không lộ thông tin trống)
void result_store_write_none(void);

// Lấy bản sao dữ liệu hiện tại (bản copy an toàn)
vision_result_t result_store_read(void);
