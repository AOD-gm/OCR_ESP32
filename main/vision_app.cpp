#include "vision_app.h"

#include <algorithm>
#include <stdio.h>
#include <string.h>

#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "camera_app.h"
#include "config.h"
#include "model_data.h"
#include "orient_store.h"
#include "result_store.h"

static const char *TAG = "VISION";

// Bảng 47 nhãn EMNIST Balanced (10 số + 26 chữ hoa + 11 chữ thường)
static const char LABELS[NUM_CLASSES] = {
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B',
    'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N',
    'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't'};

// ================= TFLM =================
constexpr int kTensorArenaSize = 80 * 1024;
alignas(16) static uint8_t s_tensor_arena[kTensorArenaSize];

static const tflite::Model *model = nullptr;
static tflite::MicroInterpreter *s_interpreter = nullptr;
static TfLiteTensor *input_tensor = nullptr;
static TfLiteTensor *output_tensor = nullptr;

bool vision_app_init(void) {
  model = tflite::GetModel(emnist_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(TAG, "Model schema version %d khac TFLITE_SCHEMA_VERSION %d!",
             (int)model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  // Chỉ khai báo các op mà model dùng (tiết kiệm RAM hơn AllOpsResolver)
  static tflite::MicroMutableOpResolver<12> resolver;
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddFullyConnected();
  resolver.AddReshape();
  resolver.AddSoftmax();
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddShape();
  resolver.AddStridedSlice();
  resolver.AddPack();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, s_tensor_arena, kTensorArenaSize);
  s_interpreter = &static_interpreter;

  if (s_interpreter->AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(TAG, "AllocateTensors that bai! Tang kTensorArenaSize?");
    return false;
  }

  input_tensor = s_interpreter->input(0);
  output_tensor = s_interpreter->output(0);
  ESP_LOGI(TAG, "TFLite Micro OK (arena %dKB, input 28x28 int8, %d classes)",
           kTensorArenaSize / 1024, NUM_CLASSES);
  return true;
}

// ================= ĐÁNH HƯỚNG ẢNH 28x28 CHO MODEL =================
// Chỉnh lật/xoay để khớp với hướng dữ liệu EMNIST lúc luyện model.
static void apply_model_orient(uint8_t img[28][28], const orient_t *o) {
  if (!o || (o->rot == 0 && !o->flip_h && !o->flip_v))
    return;

  uint8_t out[28][28];
  for (int dy = 0; dy < 28; dy++) {
    for (int dx = 0; dx < 28; dx++) {
      // ánh xạ điểm nguồn theo kiểu xoay (đực chắc trung tâm 28x28 không đổi)
      int sx = dx, sy = dy;
      switch (o->rot) {
      case 1: // 90° theo chiều kim đồng hồ
        sx = dy;
        sy = 27 - dx;
        break;
      case 2: // 180°
        sx = 27 - dx;
        sy = 27 - dy;
        break;
      case 3: // 90° ngược chiều kim đồng hồ
        sx = 27 - dy;
        sy = dx;
        break;
      default: // 0°
        break;
      }
      if (o->flip_h)
        sx = 27 - sx;
      if (o->flip_v)
        sy = 27 - sy;
      out[dy][dx] = img[sy][sx];
    }
  }
  memcpy(img, out, sizeof(out));
}

// ================= TIỀN XỬ LÝ: ROI 112x112 -> 28x28 INT8 =================
// Port của script Python "ôm sát chữ" đã kiểm chứng thành công trên ảnh vở ô ly:
//  1) Khử bóng/lưới: bg = blur(maxfilter(ROI, BG_DILATE), BG_BLUR)
//     norm = 255 - raw/bg*255  (nền sáng dịu, lưới mờ gần như biến mất)
//  2) Ngưỡng cứng: norm >= THRESH_INK -> mực (bút bi ~ >95, lưới < ~70)
//  3) Erode 2x2 (bẻ gãy điểm dính 1px giữa chữ và đường kẻ)
//     + Dilate 3x3 x2 (làm đậm lại nét chữ như ban đầu)
//  4) Connected component LỚN NHẤT -> chỉ giữ chữ B, loại vạch lưới rời rạc
//  5) Ôm sát bbox -> co về 20x20 -> căn giữa 28x28 -> dịch trọng tâm về (14,14)
// Trả preview 784 ký tự '0'/'1' (kèm DEBUG_ASCII_CAMERA thì in ra serial).

// Bảng tổng: dùng cho box blur; sau đó tái sử dụng làm nhãn + stack cho CC
static uint32_t s_sat[(ROI_SIZE + 1) * (ROI_SIZE + 1)];
static uint8_t s_ink[ROI_SIZE * ROI_SIZE];  // mask mực cuối cùng
static uint8_t s_bg[ROI_SIZE * ROI_SIZE];   // nền khử bóng
static uint8_t s_tmp[ROI_SIZE * ROI_SIZE];  // bộ đệm trung gian
static vision_stats_t s_vstats = {0};       // thống kê cho /diag
static int s_thin_stroke_pct = THIN_STROKE_PCT_DEFAULT; // ngưỡng nét mảnh (runtime)
static int s_vision_mode = VISION_MODE_DEFAULT;         // 0=viết tay, 1=in Word
static int s_thresh_ink = THRESH_INK_DEFAULT;           // ngưỡng mực (runtime)
static int s_flip_input_h = CAM_INPUT_FLIP_H_DEFAULT;     // lật ngang ảnh đầu vào trước xử lý
static uint8_t s_flip[ROI_SIZE * ROI_SIZE];               // bản sao ROI đã flip (nếu cần)


static uint32_t sat_at(int y, int x) {
  return s_sat[y * (ROI_SIZE + 1) + x];
}

// mean cửa sổ vuông cỡ k trên ảnh s_tmp (tận dụng bảng tổng)
static void box_blur_tmp_to_bg(const uint8_t *src, int k) {
  const int W = ROI_SIZE, half = k / 2;
  for (int x = 0; x <= W; x++)
    s_sat[x] = 0;
  for (int y = 0; y < W; y++) {
    uint32_t row_sum = 0;
    s_sat[(y + 1) * (W + 1)] = 0;
    for (int x = 0; x < W; x++) {
      row_sum += src[y * W + x];
      s_sat[(y + 1) * (W + 1) + (x + 1)] =
          s_sat[y * (W + 1) + (x + 1)] + row_sum;
    }
  }
  for (int y = 0; y < W; y++) {
    int y0 = (y - half < 0) ? 0 : y - half;
    int y1 = (y + half >= W) ? W - 1 : y + half;
    uint32_t col_cnt = (uint32_t)(y1 - y0 + 1);
    for (int x = 0; x < W; x++) {
      int x0 = (x - half < 0) ? 0 : x - half;
      int x1 = (x + half >= W) ? W - 1 : x + half;
      uint32_t area = sat_at(y1 + 1, x1 + 1) - sat_at(y0, x1 + 1) -
                      sat_at(y1 + 1, x0) + sat_at(y0, x0);
      s_bg[y * W + x] =
          (uint8_t)(area / (col_cnt * (uint32_t)(x1 - x0 + 1)));
    }
  }
}

// Tìm connected component lớn nhất (8-liền kề, BFS như cv2.connectedComponentsWithStats)
// Nhãn của từng pixel nằm tạm trong s_sat (đã khỏi cần bảng tổng ở bước này).
static bool find_largest_cc(const uint8_t *mask, int &out_area, int &out_x0,
                            int &out_y0, int &out_x1, int &out_y1,
                            int &out_lbl) {
  const int W = ROI_SIZE;
  uint16_t *lbl = (uint16_t *)s_sat;      // tái sử dụng bộ nhớ bảng tổng
  uint16_t *stk = (uint16_t *)s_sat + W * W; // stack BFS trong phần còn lại
  memset(lbl, 0, (size_t)W * W * sizeof(uint16_t));

  int n_lbl = 0, best = 0, best_area = 0;
  int bx0 = 0, by0 = 0, bx1 = 0, by1 = 0;

  for (int i0 = 0; i0 < W * W; i0++) {
    if (!mask[i0] || lbl[i0])
      continue;
    int cur = ++n_lbl;
    int area = 0, x0 = W, x1 = 0, y0 = W, y1 = 0;
    int top = 0;
    stk[top++] = (uint16_t)i0;
    lbl[i0] = (uint16_t)cur;
    while (top > 0) {
      int i = stk[--top];
      area++;
      int x = i % W, y = i / W;
      if (x < x0)
        x0 = x;
      if (x > x1)
        x1 = x;
      if (y < y0)
        y0 = y;
      if (y > y1)
        y1 = y;
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          if (!dx && !dy)
            continue;
          int nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= W || ny >= W)
            continue;
          int ni = ny * W + nx;
          if (mask[ni] && !lbl[ni]) {
            lbl[ni] = (uint16_t)cur;
            stk[top++] = (uint16_t)ni;
          }
        }
      }
    }
    if (area > best_area) {
      best_area = area;
      best = cur;
      bx0 = x0;
      by0 = y0;
      bx1 = x1;
      by1 = y1;
    }
  }

  if (best == 0)
    return false;

  out_area = best_area;
  out_x0 = bx0;
  out_y0 = by0;
  out_x1 = bx1;
  out_y1 = by1;
  out_lbl = best;
  return true;
}

static bool process_roi_to_28x28(const uint8_t *fb, int8_t *out_int8,
                                 char *preview) {
  const int roi_x = (CAM_W - ROI_SIZE) / 2;
  const int roi_y = (CAM_H - ROI_SIZE) / 2;
  const int W = ROI_SIZE;

  // Nếu bật lật ngang đầu vào: copy ROI đã lật vào s_flip, dùng làm nguồn
  const uint8_t *src = fb;
  if (s_flip_input_h) {
    for (int y = 0; y < W; y++) {
      const uint8_t *row = fb + (roi_y + y) * CAM_W + roi_x;
      uint8_t *dst = s_flip + y * W;
      for (int x = 0; x < W; x++)
        dst[x] = row[W - 1 - x];
    }
    src = s_flip;
  }

  // ---- 1) Nền khử bóng: max-filter 19x19 (tách 2 lượt ngang/dọc) + blur ----
  for (int y = 0; y < W; y++) {
    const uint8_t *row = src + y * W;
    for (int x = 0; x < W; x++) {
      uint8_t m = 0;
      for (int d = -BG_DILATE / 2; d <= BG_DILATE / 2; d++) {
        int xx = x + d;
        if (xx < 0 || xx >= W)
          continue;
        if (row[xx] > m)
          m = row[xx];
      }
      s_bg[y * W + x] = m;
    }
  }
  for (int x = 0; x < W; x++) {
    for (int y = 0; y < W; y++) {
      uint8_t m = 0;
      for (int d = -BG_DILATE / 2; d <= BG_DILATE / 2; d++) {
        int yy = y + d;
        if (yy < 0 || yy >= W)
          continue;
        if (s_bg[yy * W + x] > m)
          m = s_bg[yy * W + x];
      }
      s_tmp[y * W + x] = m;
    }
  }
  box_blur_tmp_to_bg(s_tmp, BG_BLUR); // nền mượt -> s_bg

  // ---- 2) Ngưỡng: norm = 255 - raw*255/bg >= THRESH_INK -> mực ----
  // (norm >= T  <=>  raw*255/bg <= 255 - T; viết theo số nguyên để khỏi chia)
  const uint32_t rhs_k = 255u - (uint32_t)s_thresh_ink;
  for (int y = 0; y < W; y++) {
    const uint8_t *bgrow = s_bg + y * W;
    uint8_t *orow = s_ink + y * W;
    for (int x = 0; x < W; x++) {
      uint32_t bgv = bgrow[x];
      if (bgv == 0)
        bgv = 1;
      orow[x] = ((uint32_t)src[y * W + x] * 255u <= bgv * rhs_k) ? 255 : 0;
    }
  }

  // ---- 3) Erode 2x2: bẻ gãy điểm dính 1px giữa chữ và đường kẻ ----
  int ink_cnt = 0;
  for (int i = 0; i < W * W; i++)
    ink_cnt += (s_ink[i] != 0);

  for (int y = 0; y < W; y++) {
    for (int x = 0; x < W; x++) {
      int i = y * W + x;
      if (x + 1 >= W || y + 1 >= W) {
        s_tmp[i] = 0;
        continue;
      }
      s_tmp[i] = (s_ink[i] && s_ink[i + 1] && s_ink[i + W] && s_ink[i + W + 1])
                     ? 255
                     : 0;
    }
  }

  // Thích ứng nét mảnh: chữ IN TỪ WORD (không lưới) có nét chỉ 2-3px, erode 2x2
  // xoá gần sạch nét -> bỏ qua erode/dilate, dùng mask thô luôn.
  int er_cnt = 0;
  for (int i = 0; i < W * W; i++)
    er_cnt += (s_tmp[i] != 0);
  int thin = 0;
  if (s_vision_mode == VISION_MODE_PRINTED) {
    int er_cnt = 0;
    for (int i = 0; i < W * W; i++)
      er_cnt += (s_tmp[i] != 0);
    thin = (er_cnt * 100 < ink_cnt * s_thin_stroke_pct);
  }

  if (!thin) {
    // ---- 3b) Dilate 3x3 x2: làm đậm lại nét chữ ----
    for (int pass = 0; pass < 2; pass++) {
      const uint8_t *src = (pass == 0) ? s_tmp : s_ink;
      uint8_t *dst = (pass == 0) ? (uint8_t *)s_ink : s_tmp;
      for (int y = 0; y < W; y++) {
        int y0 = (y > 0) ? y - 1 : 0;
        int y1 = (y + 1 < W) ? y + 1 : W - 1;
        for (int x = 0; x < W; x++) {
          int x0 = (x > 0) ? x - 1 : 0;
          int x1 = (x + 1 < W) ? x + 1 : W - 1;
          uint8_t v = 0;
          for (int yy = y0; yy <= y1 && !v; yy++)
            for (int xx = x0; xx <= x1; xx++) {
              if (src[yy * W + xx]) {
                v = 255;
                break;
              }
            }
          dst[y * W + x] = v;
        }
      }
    }
    // mask đã làm sạch nằm trong s_tmp
    memcpy(s_ink, s_tmp, (size_t)W * W);
  }
  // (nếu thin: mask thô vẫn nằm trong s_ink, không đụng vào)

  // ---- 4) Chỉ giữ connected component lớn nhất (chữ), bỏ vạch lưới ----
  int area = 0, cx0 = 0, cy0 = 0, cx1 = 0, cy1 = 0, win_lbl = 0;
  if (!find_largest_cc(s_ink, area, cx0, cy0, cx1, cy1, win_lbl) ||
      area < MIN_INK_PIXELS) {
    return false; // không có chữ nào đáng kể
  }
  // Chỉ trích pixel thuộc thành phần thắng (nhãn vẫn nằm trong s_sat)
  {
    const uint16_t *lbl = (const uint16_t *)s_sat;
    for (int i = 0; i < W * W; i++)
      s_ink[i] = (lbl[i] == win_lbl) ? 255 : 0;
  }

  // Đổ thống kê cho /diag (đúng khung này)
  s_vstats.ink_px = ink_cnt;
  s_vstats.thin = thin;
  s_vstats.cc_area = area;

  int bw = cx1 - cx0 + 1;
  int bh = cy1 - cy0 + 1;
  if (bw < MIN_CHAR_W || bh < MIN_CHAR_H) {
    return false; // nhiễu nhỏ
  }
  s_vstats.bbox_w = bw;
  s_vstats.bbox_h = bh;

  // 5. Co chữ về khoảng 20x20 (giữ tỉ lệ) bằng trung bình khối (INTER_AREA)
  int target_w, target_h;
  if (bh > bw) {
    target_h = TARGET_CHAR_SIZE;
    target_w = std::max(1, (bw * TARGET_CHAR_SIZE) / bh);
  } else {
    target_w = TARGET_CHAR_SIZE;
    target_h = std::max(1, (bh * TARGET_CHAR_SIZE) / bw);
  }

  uint8_t temp_char[TARGET_CHAR_SIZE][TARGET_CHAR_SIZE] = {0};
  for (int ty = 0; ty < target_h; ty++) {
    int sy0 = (ty * bh) / target_h;
    int sy1 = ((ty + 1) * bh) / target_h;
    if (sy1 <= sy0)
      sy1 = sy0 + 1;
    if (sy1 > bh)
      sy1 = bh;
    for (int tx = 0; tx < target_w; tx++) {
      int sx0 = (tx * bw) / target_w;
      int sx1 = ((tx + 1) * bw) / target_w;
      if (sx1 <= sx0)
        sx1 = sx0 + 1;
      if (sx1 > bw)
        sx1 = bw;
      // trung bình pixel khối nguồn (giá trị 0/255) = độ phủ nét
      uint32_t acc = 0;
      for (int sy = sy0; sy < sy1; sy++)
        for (int sx = sx0; sx < sx1; sx++)
          acc += s_ink[(cy0 + sy) * W + cx0 + sx];
      uint32_t cnt = (uint32_t)(sy1 - sy0) * (sx1 - sx0);
      temp_char[ty][tx] = (uint8_t)(cnt ? acc / cnt : 0);
    }
  }

  // 4. Căn giữa vào 28x28
  uint8_t final_28[28][28] = {0};
  int offset_y = (28 - target_h) / 2;
  int offset_x = (28 - target_w) / 2;
  for (int y = 0; y < target_h; y++) {
    for (int x = 0; x < target_w; x++) {
      final_28[offset_y + y][offset_x + x] = temp_char[y][x];
    }
  }

  // 4.3 Căn trọng tâm (center of mass) về (14,14) — đúng như script mẫu
  uint32_t m00 = 0, m10 = 0, m01 = 0;
  for (int y = 0; y < 28; y++) {
    for (int x = 0; x < 28; x++) {
      uint32_t v = final_28[y][x];
      m00 += v;
      m10 += v * (uint32_t)x;
      m01 += v * (uint32_t)y;
    }
  }
  if (m00 > 0) {
    float cx = (float)m10 / (float)m00;
    float cy = (float)m01 / (float)m00;
    int shift_x = (int)((14.0f - cx) + ((14.0f - cx) >= 0 ? 0.5f : -0.5f));
    int shift_y = (int)((14.0f - cy) + ((14.0f - cy) >= 0 ? 0.5f : -0.5f));
    if (shift_x != 0 || shift_y != 0) {
      uint8_t moved[28][28] = {0};
      for (int y = 0; y < 28; y++) {
        int sy = y - shift_y;
        if (sy < 0 || sy >= 28)
          continue;
        for (int x = 0; x < 28; x++) {
          int sx = x - shift_x;
          if (sx >= 0 && sx < 28)
            moved[y][x] = final_28[sy][sx];
        }
      }
      memcpy(final_28, moved, sizeof(moved));
    }
  }

  // 4.5. Đánh hướng (lật/xoay) cho khớp dữ liệu EMNIST lúc luyện model
  orient_t o = orient_get();
  apply_model_orient(final_28, &o);

  // 5. Chuẩn hóa sang int8 (0..255 -> -128..127, nền = -128)
  for (int y = 0; y < 28; y++) {
    for (int x = 0; x < 28; x++) {
      out_int8[y * 28 + x] = (int8_t)((int16_t)final_28[y][x] - 128);
      if (preview)
        preview[y * 28 + x] = final_28[y][x] ? '1' : '0';
    }
  }
  return true;
}

// ================= VÒNG LẶP NHẬN DIỆN =================
static void log_result(char c, float conf, int64_t infer_us) {
  printf("=== KQ: '%c'  tin cay %.1f%%  infer %lldms ===\n", c, conf,
         (long long)(infer_us / 1000));
}

// In ảnh 28x28 đưa vào model (dạng #/.) — chỉ gọi lúc kết quả đổi
static void log_preview_ascii(const char *preview) {
  printf("--- ANH 28x28 DUA VAO MODEL ---\n");
  for (int y = 0; y < 28; y++) {
    for (int x = 0; x < 28; x++)
      printf("%c", preview[y * 28 + x] == '1' ? '#' : '.');
    printf("\n");
  }
}

void vision_task(void *arg) {
  (void)arg;
  int64_t last_detect_us = 0;
  char preview[PREVIEW_BYTES];
  memset(preview, '0', PREVIEW_BYTES);

  char last_c = 0; // nhãn đã đổ ra web lần trước
  char hist[PRED_STABLE_WINDOW] = {0}; // lịch sử nhãn gần nhất (đếm không liên tiếp)
  int hpos = 0;

  for (;;) {
    camera_fb_t *fb = esp_camera_fb_get();
    camera_app_note_fb(fb != NULL);
    if (!fb) {
      ESP_LOGW(TAG, "Khong chup duoc khung (cam bussy)");
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }

    uint8_t *gray = camera_app_decode_to_gray(fb);
    esp_camera_fb_return(fb);
    if (!gray) {
      vTaskDelay(pdMS_TO_TICKS(150));
      continue;
    }

    int8_t *model_in = input_tensor->data.int8;
    bool has_text = process_roi_to_28x28(gray, model_in, preview);

    if (!has_text) {
      // Khung miss chỉ "giảm dần" lịch sử nhãn (đẩy 0), KHÔNG reset cứng ->
      // kết quả không bị xoá chỉ vì một vài khung lỗi thoáng qua
      hist[hpos] = 0;
      hpos = (hpos + 1) % PRED_STABLE_WINDOW;
      if (esp_timer_get_time() - last_detect_us > INK_SAFETY_MS * 1000) {
        result_store_write_none();
      }
      vTaskDelay(pdMS_TO_TICKS(150));
      continue;
    }

    int64_t t0 = esp_timer_get_time();
    TfLiteStatus st = s_interpreter->Invoke();
    int64_t infer_us = esp_timer_get_time() - t0;

    if (st != kTfLiteOk) {
      ESP_LOGW(TAG, "Invoke that bai!");
      vTaskDelay(pdMS_TO_TICKS(300));
      continue;
    }

    // Lấy nhãn điểm cao nhất
    int best_idx = 0;
    int8_t max_score = -128;
    const int8_t *preds = output_tensor->data.int8;
    for (int i = 0; i < NUM_CLASSES; i++) {
      if (preds[i] > max_score) {
        max_score = preds[i];
        best_idx = i;
      }
    }

    float conf = ((float)max_score + 128.0f) / 256.0f * 100.0f;
    char c = LABELS[best_idx];

    // Chống nhấp nháy: đếm số lần nhãn này xuất hiện trong vòng khung gần
    // nhất (không cần liên tiếp) -> chịu được vài khung miss xen giữa
    hist[hpos] = c;
    hpos = (hpos + 1) % PRED_STABLE_WINDOW;
    int same = 0;
    for (int i = 0; i < PRED_STABLE_WINDOW; i++)
      same += (hist[i] == c);
    bool confirmed = (same >= PRED_STABLE_FRAMES);

    if (confirmed) {
      result_store_write(c, conf, (int)(infer_us / 1000), preview);
      last_detect_us = esp_timer_get_time();
      if (c != last_c) {
        log_result(c, conf, infer_us);
#if DEBUG_ASCII_CAMERA
        log_preview_ascii(preview);
        vision_stats_t vs;
        vision_get_stats(&vs);
        printf("muc=%d cc=%d bbox=%dx%d thin=%d\n", vs.ink_px, vs.cc_area,
               vs.bbox_w, vs.bbox_h, vs.thin);
#endif
        last_c = c;
      }
    }

    vTaskDelay(pdMS_TO_TICKS(700)); // nhịp nhận diện khi có chữ
  }
}

void vision_get_stats(vision_stats_t *out) {
  if (out)
    *out = s_vstats;
}

void vision_set_thin_pct(int pct) {
  if (pct < THIN_STROKE_PCT_MIN)
    pct = THIN_STROKE_PCT_MIN;
  if (pct > THIN_STROKE_PCT_MAX)
    pct = THIN_STROKE_PCT_MAX;
  s_thin_stroke_pct = pct;
  ESP_LOGI(TAG, "nguong net manh = %d%%", pct);
}

int vision_get_thin_pct(void) {
  return s_thin_stroke_pct;
}

void vision_set_mode(int mode) {
  if (mode != VISION_MODE_HANDWRITTEN && mode != VISION_MODE_PRINTED)
    return;
  s_vision_mode = mode;
  ESP_LOGI(TAG, "che do xu ly = %d (%s)", mode,
           mode == VISION_MODE_HANDWRITTEN ? "viet tay" : "in tu Word");
}

int vision_get_mode(void) {
  return s_vision_mode;
}

void vision_set_thresh_ink(int v) {
  if (v < THRESH_INK_MIN)
    v = THRESH_INK_MIN;
  if (v > THRESH_INK_MAX)
    v = THRESH_INK_MAX;
  s_thresh_ink = v;
  ESP_LOGI(TAG, "nguong muc = %d", v);
}

int vision_get_thresh_ink(void) {
  return s_thresh_ink;
}

void vision_set_input_flip_h(int v) {
  s_flip_input_h = v ? 1 : 0;
  ESP_LOGI(TAG, "lat nganh dau vao truoc xu ly = %d", s_flip_input_h);
}

int vision_get_input_flip_h(void) {
  return s_flip_input_h;
}
