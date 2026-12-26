#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "config.h"

/**
 * Kho lưu kết quả nhận diện dùng chung giữa vision_task (người ghi)
 * và web server (người đọc), bảo vệ bằng mutex.
 *
 * Hỗ trợ 2 chế độ:
 *  - 1 chữ : pred/conf/img có ý nghĩa, is_line=false
 *  - 1 dòng: text/n_chars có chuỗi đầy đủ, is_line=true
 *            (pred = ký tự đầu, conf = conf trung bình)
 */
#define PREVIEW_BYTES (28 * 28)

typedef struct {
  bool ok;                    // có kết quả nhận diện hợp lệ
  char pred;                  // 1 chữ: ký tự / 1 dòng: ký tự đầu tiên
  float conf;                 // 1 chữ: tin cậy / 1 dòng: trung bình
  int infer_ms;               // thời gian suy luận (1 dòng = tổng các ký tự)
  uint32_t seq;               // số thứ tự kết quả (mỗi lần ok = +1)
  char img[PREVIEW_BYTES];    // ảnh 28x28 dạng chuỗi '0'/'1' cho web
  // --- riêng cho chế độ 1 dòng ---
  bool is_line;               // true = kết quả là chuỗi nhiều ký tự
  int n_chars;                // số ký tự (không tính dấu cách)
  char text[MAX_LINE_TEXT + 1]; // chuỗi null-terminated (gồm cả space & '\n')
} vision_result_t;

bool result_store_init(void);

// Ghi kết quả 1 chữ (img = 784 ký tự '0'/'1')
void result_store_write(char pred, float conf, int infer_ms,
                        const char *img);

// Ghi kết quả 1 dòng nhiều chữ (text null-terminated, n_chars = số ký tự)
void result_store_write_line(const char *text, int n_chars, float avg_conf,
                             int infer_ms, const char *img);

// Đánh dấu "không có chữ" (giữ nguyên ảnh cũ để web không lộ thông tin trống)
void result_store_write_none(void);

// Lấy bản sao dữ liệu hiện tại (bản copy an toàn)
vision_result_t result_store_read(void);
