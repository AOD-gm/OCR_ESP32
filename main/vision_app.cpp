#include "vision_app.h"

#include <algorithm>
#include <stdio.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "camera_app.h"
#include "config.h"
#include "model_data.h"
#include "orient_store.h"
#include "result_store.h"
#include "tft_app.h"

static const char *TAG = "VISION";

// Định nghĩa nằm ở khu khai báo buffer (sau) -> cần forward declaration
static bool alloc_preproc_buffers(void);

// Bảng 47 nhãn EMNIST Balanced (10 số + 26 chữ hoa + 11 chữ thường)
static const char LABELS[NUM_CLASSES] = {
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B',
    'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N',
    'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't'};

// ================= TFLM =================
// char_M (208.2KB <= 250KB, 4.38M MACs, 89.55% INT8, 88.37% cam) -> arena 96KB
constexpr int kTensorArenaSize = 96 * 1024;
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

  // Buffer tiền xử lý ~101KB phải nằm trong PSRAM (RAM nội bộ để dành
  // cho stack các task: httpd-stream 8KB, vision_task 10KB...)
  if (!alloc_preproc_buffers()) {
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
  // Áp dụng ngưỡng mực cho chế độ mặc định (LINE=50)
  vision_set_ocr_mode(OCR_MODE_LINE);
  return true;
}

// ================= ĐÁNH HƯỚNG ẢNH 28x28 CHO MODEL =================
// Chỉnh lật/xoay để khớp với hướng dữ liệu EMNIST lúc luyện model.
// Ảnh dùng chung dạng phẳng 784 byte (row-major 28x28).
static void apply_model_orient(uint8_t *img, const orient_t *o) {
  if (!o || (o->rot == 0 && !o->flip_h && !o->flip_v))
    return;

  uint8_t out[28 * 28];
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
      out[dy * 28 + dx] = img[sy * 28 + sx];
    }
  }
  memcpy(img, out, 28 * 28);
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

// ===================== BUFFER + TRẠNG THÁI =====================
// Buffer tiền xử lý dùng chung cho cả 2 chế độ:
//   - 1 chữ : ô vuông ROI_SIZE×ROI_SIZE (112×112 = 12544 px)
//   - 1 dòng: dải LINE_ROI_W×LINE_ROI_H (304×72 = 21888 px)
// Cấp phát trong PSRAM (8MB còn trống). Nếu đặt static (RAM nội bộ) sẽ ăn
// hết RAM nội bộ -> stack httpd-stream (8KB) + vision_task (10KB) không tạo
// được (ESP_ERR_HTTPD_TASK / xTaskCreate fail) -> app_main thoát sớm.
static uint32_t *s_sat = NULL; // bảng tổng (box blur) + nhãn CC + stack BFS
static uint8_t *s_ink = NULL;  // mask mực cuối cùng
static uint8_t *s_bg = NULL;   // nền khử bóng
static uint8_t *s_tmp = NULL;  // bộ đệm trung gian
static uint8_t *s_flip = NULL; // ROI đã lật (luôn copy qua đây cho đúng stride)
static uint8_t *s_grp = NULL;  // pixel -> nhóm ký tự (chế độ 1 dòng)

// Cache kết quả infer theo từng vị trí ký tự (chế độ 1 dòng): chữ đứng yên
// thì dùng lại nhãn, chỉ Invoke() khi crop 28x28 thay đổi -> tăng tốc mạnh,
// không đổi độ chính xác (nhãn cũ chính là kết quả model trên cùng ảnh).
typedef struct {
  uint8_t crop[28 * 28]; // ảnh u8 đã orient, đúng thứ tự đưa vào model
  char label;
  float conf;
} line_cache_entry_t;

static line_cache_entry_t *s_line_cache = NULL; // cấp trong PSRAM
static int s_line_cache_n = 0; // số slot hợp lệ của khung trước

// Kích thước khung xử lý HIỆN TẠI (đổi theo chế độ) + stride bảng tổng
static int s_pw = ROI_SIZE;
static int s_ph = ROI_SIZE;
static int s_stride = ROI_SIZE + 1;

static vision_stats_t s_vstats = {};          // thống kê cho /diag (zero-init toàn bộ field)
static int s_thin_stroke_pct = THIN_STROKE_PCT_DEFAULT; // ngưỡng nét mảnh (runtime)
static int s_vision_mode = VISION_MODE_DEFAULT;         // 0=viết tay, 1=in Word
static int s_thresh_ink = THRESH_INK_DEFAULT;           // ngưỡng mực (runtime)
static int s_flip_input_h = CAM_INPUT_FLIP_H_DEFAULT;     // lật ngang ảnh đầu vào trước xử lý

// Chế độ nhận diện + trạng thái "chụp" (điều khiển từ trang web)
static volatile int s_ocr_mode = OCR_MODE_DEFAULT; // 0=1 chữ, 1=1 dòng
static volatile bool s_freeze = false;      // 1 = đóng băng kết quả (đã bấm chụp)
static volatile bool s_capture_req = false; // yêu cầu chụp đang chờ xử lý

// Cấp phát buffer tiền xử lý trong PSRAM (thất bại -> trả false)
static bool alloc_preproc_buffers(void) {
  const size_t img_sq = (size_t)ROI_SIZE * ROI_SIZE;
  const size_t img_line = (size_t)LINE_ROI_W * LINE_ROI_H;
  const size_t img_bytes = std::max(img_sq, img_line);
  // Bảng tổng phải chứa cả (W+1)*(H+1)*4 cho box blur lẫn lbl(2B) + stk(4B)/pixel
  // cho find_ccs() (VGA 608x120 = 72,960 px > 65,535 -> bắt buộc stack 32-bit!).
  const size_t sat_sq = (size_t)(ROI_SIZE + 1) * (ROI_SIZE + 1) * 4;
  const size_t sat_line = (size_t)(LINE_ROI_W + 1) * (LINE_ROI_H + 1) * 4;
  const size_t cc_line = img_line * 6 + 16; // lbl (2B) + stack DFS (4B) / pixel
  const size_t sat_bytes = std::max({sat_sq, sat_line, cc_line});
  const uint32_t caps_ps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
  // Ở VGA (608x120 = 71.3KB/buffer), đặt buffer trong Octal PSRAM 80MHz
  // (SRAM nội giữ cho TFLM arena 64KB + TFT DMA + WiFi/FreeRTOS).
  s_ink = (uint8_t *)heap_caps_malloc(img_bytes, caps_ps);
  s_tmp = (uint8_t *)heap_caps_malloc(img_bytes, caps_ps);
  s_sat = (uint32_t *)heap_caps_malloc(sat_bytes, caps_ps);
  s_bg = (uint8_t *)heap_caps_malloc(img_bytes, caps_ps);
  s_flip = (uint8_t *)heap_caps_malloc(img_bytes, caps_ps);
  s_grp = (uint8_t *)heap_caps_malloc(img_bytes, caps_ps);
  const size_t cache_bytes = sizeof(line_cache_entry_t) * (size_t)MAX_LINE_CHARS;
  s_line_cache = (line_cache_entry_t *)heap_caps_malloc(cache_bytes, caps_ps);
  if (!s_sat || !s_ink || !s_bg || !s_tmp || !s_flip || !s_grp ||
      !s_line_cache) {
    ESP_LOGE(TAG, "Het PSRAM cho buffer tien xu ly!");
    return false;
  }
  // heap_caps_malloc khong zero-init -> chot dich cho an toan
  memset(s_sat, 0, sat_bytes);
  memset(s_ink, 0, img_bytes);
  memset(s_bg, 0, img_bytes);
  memset(s_tmp, 0, img_bytes);
  memset(s_flip, 0, img_bytes);
  memset(s_grp, 0, img_bytes);
  memset(s_line_cache, 0, cache_bytes);
  ESP_LOGI(TAG, "Buffer tien xu ly: SAT %u + 5x%u byte + cache %u byte -> PSRAM OK",
           (unsigned)sat_bytes, (unsigned)img_bytes, (unsigned)cache_bytes);
  return true;
}


static uint32_t sat_at(int y, int x) {
  return s_sat[y * s_stride + x];
}

// mean cửa sổ vuông cỡ k trên ảnh src (tận dụng bảng tổng) -> s_bg
static void box_blur_tmp_to_bg(const uint8_t *src, int k) {
  const int W = s_pw, H = s_ph, S = s_stride, half = k / 2;
  for (int x = 0; x <= W; x++)
    s_sat[x] = 0;
  for (int y = 0; y < H; y++) {
    uint32_t row_sum = 0;
    s_sat[(y + 1) * S] = 0;
    for (int x = 0; x < W; x++) {
      row_sum += src[y * W + x];
      s_sat[(y + 1) * S + (x + 1)] =
          s_sat[y * S + (x + 1)] + row_sum;
    }
  }
  for (int y = 0; y < H; y++) {
    int y0 = (y - half < 0) ? 0 : y - half;
    int y1 = (y + half >= H) ? H - 1 : y + half;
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

// ================= CONNECTED COMPONENTS =================
// Nhãn từng pixel nằm tạm trong s_sat (tái sử dụng bảng tổng):
//   lbl = uint16 ở W*H đầu, stack BFS chiếm W*H uint16 tiếp theo.
typedef struct {
  int area, x0, y0, x1, y1;
  uint16_t lbl; // nhãn pixel (1..n, khớp thứ tự khám phá)
} cc_t;

static cc_t s_ccs[MAX_ALL_CC]; // chi tiết các CC (static: khỏi hao stack task)

// Tìm TẤT CẢ connected component (8-liền kề, DFS stack như
// cv2.connectedComponentsWithStats). Trả về số CC (capped MAX_ALL_CC),
// chi tiết trong s_ccs, nhãn pixel còn nguyên trong s_sat.
// Phát hiện theo quét raster -> s_ccs[i].lbl == i+1 với i < số trả về.
static int find_ccs(const uint8_t *mask, int W, int H) {
  uint16_t *lbl = (uint16_t *)s_sat; // nhãn pixel (uint16)
  // Căn 4 byte cho stack DFS uint32 (VGA 608x120 = 72,960 px > 65,535)
  uintptr_t stk_addr = (uintptr_t)(lbl + (size_t)W * H);
  stk_addr = (stk_addr + 3u) & ~(uintptr_t)3u;
  uint32_t *stk = (uint32_t *)stk_addr;
  memset(lbl, 0, (size_t)W * H * sizeof(uint16_t));

  int n_lbl = 0, n_out = 0;
  for (int i0 = 0; i0 < W * H; i0++) {
    if (!mask[i0] || lbl[i0])
      continue;
    int cur = ++n_lbl;
    int area = 0, x0 = W, x1 = 0, y0 = H, y1 = 0;
    int top = 0;
    stk[top++] = (uint32_t)i0;
    lbl[i0] = (uint16_t)cur;
    while (top > 0) {
      int i = (int)stk[--top];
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
          if (nx < 0 || ny < 0 || nx >= W || ny >= H)
            continue;
          int ni = ny * W + nx;
          if (mask[ni] && !lbl[ni]) {
            lbl[ni] = (uint16_t)cur;
            stk[top++] = (uint32_t)ni;
          }
        }
      }
    }
    if (n_out < MAX_ALL_CC) {
      cc_t *c = &s_ccs[n_out++];
      c->area = area;
      c->x0 = x0;
      c->y0 = y0;
      c->x1 = x1;
      c->y1 = y1;
      c->lbl = (uint16_t)cur;
    }
  }
  return n_out;
}

// ================= CẮT ROI + TIỀN XỬ LÝ DÙNG CHUNG =================
// Cắt ROI theo chế độ hiện tại, copy vào s_flip (lật ngang nếu bật).
// FIX: bản cũ khi KHÔNG lật vẫn trỏ thẳng vào fb với stride sai -> đọc
// nhầm vùng; giờ luôn copy vào s_flip cho đúng stride ở cả 2 chế độ.
static const uint8_t *extract_roi_src(const uint8_t *fb) {
  int roi_x, roi_y, w, h;
  if (s_ocr_mode == OCR_MODE_LINE) {
    roi_x = LINE_ROI_X;
    roi_y = LINE_ROI_Y;
    w = LINE_ROI_W;
    h = LINE_ROI_H;
  } else {
    roi_x = (CAM_W - ROI_SIZE) / 2;
    roi_y = (CAM_H - ROI_SIZE) / 2;
    w = ROI_SIZE;
    h = ROI_SIZE;
  }
  s_pw = w;
  s_ph = h;
  s_stride = w + 1;
  for (int y = 0; y < h; y++) {
    const uint8_t *row = fb + (roi_y + y) * CAM_W + roi_x;
    uint8_t *dst = s_flip + y * w;
    if (s_flip_input_h) {
      for (int x = 0; x < w; x++)
        dst[x] = row[w - 1 - x];
    } else {
      memcpy(dst, row, (size_t)w);
    }
  }
  return s_flip;
}

// Tiền xử lý: nguồn s_pw x s_ph -> mask mực cuối cùng trong s_ink.
//   1) khử bóng: max-filter BG_DILATE (ngang rồi dọc) + box blur BG_BLUR
//   2) ngưỡng: norm = 255 - raw*255/bg >= THRESH_INK -> mực
//   3) erode 2x2 + dilate 3x3 x2 (tự bỏ qua nếu nét mảnh - chữ in Word)
// Cập nhật luôn s_vstats.ink_px + s_vstats.thin.
// ---- 1) Nền khử bóng: max-filter tách chiều O(1)/pixel (van Herk–Gil–Werman) ----
// Thay thế vòng lặp brute-force BG_DILATE so sánh/pixel -> giảm mạnh thời gian
// tiền xử lý mà cho kết quả toán học giống hệt nhau.
static void max_filter_1d(const uint8_t *in, int stride_in, uint8_t *out,
                          int stride_out, int len, int k) {
  static uint8_t pref[640];
  static uint8_t suff[640];
  if (len <= 0 || len > 640)
    return;
  const int r = k / 2;
  // Tính prefix max theo từng khối dài k
  for (int i = 0; i < len; i++) {
    uint8_t v = in[i * stride_in];
    pref[i] = (i % k == 0 || v > pref[i - 1]) ? v : pref[i - 1];
  }
  // Tính suffix max theo từng khối dài k
  for (int i = len - 1; i >= 0; i--) {
    uint8_t v = in[i * stride_in];
    suff[i] = (i == len - 1 || (i + 1) % k == 0 || v > suff[i + 1]) ? v : suff[i + 1];
  }
  // Kết hợp cửa sổ [i-r .. i+r] đã kẹp biên
  for (int i = 0; i < len; i++) {
    int a = (i - r < 0) ? 0 : (i - r);
    int b = (i + r >= len) ? (len - 1) : (i + r);
    uint8_t m;
    if (a / k == b / k) {
      m = in[a * stride_in];
      for (int j = a + 1; j <= b; j++) {
        uint8_t v = in[j * stride_in];
        if (v > m)
          m = v;
      }
    } else {
      m = (suff[a] > pref[b]) ? suff[a] : pref[b];
    }
    out[i * stride_out] = m;
  }
}

static void preprocess_mask(const uint8_t *src) {
  const int W = s_pw, H = s_ph;

  // ---- 1) Nền khử bóng: tính trên lưới thu nhỏ 2x (nhanh gấp ~4x ở VGA!) ----
  const int bw = (W + 1) / 2;
  const int bh = (H + 1) / 2;
  for (int y = 0; y < bh; y++) {
    int sy = y * 2;
    const uint8_t *r0 = src + sy * W;
    const uint8_t *r1 = (sy + 1 < H) ? (src + (sy + 1) * W) : r0;
    uint8_t *d = s_ink + y * bw; // tạm giữ ảnh 2x2 max trong s_ink
    for (int x = 0; x < bw; x++) {
      int sx = x * 2;
      uint8_t m = r0[sx];
      if (sx + 1 < W && r0[sx + 1] > m) m = r0[sx + 1];
      if (r1[sx] > m) m = r1[sx];
      if (sx + 1 < W && r1[sx + 1] > m) m = r1[sx + 1];
      d[x] = m;
    }
  }
  const int old_w = s_pw, old_h = s_ph, old_s = s_stride;
  s_pw = bw; s_ph = bh; s_stride = bw + 1;
  for (int y = 0; y < bh; y++)
    max_filter_1d(s_ink + y * bw, 1, s_bg + y * bw, 1, bw, BG_DILATE);
  for (int x = 0; x < bw; x++)
    max_filter_1d(s_bg + x, bw, s_tmp + x, bw, bh, BG_DILATE);
  box_blur_tmp_to_bg(s_tmp, BG_BLUR); // nền mượt 2x thu nhỏ -> s_bg
  s_pw = old_w; s_ph = old_h; s_stride = old_s;

  // ---- 2) Chuẩn hoá nền + ngưỡng thích ứng Otsu (tự bám ánh sáng/bút mờ) ----
  uint32_t hist[256] = {0};
  int ink_max = 0;
  for (int y = 0; y < H; y++) {
    const uint8_t *bgrow = s_bg + (y >> 1) * bw;
    const uint8_t *srow = src + y * W;
    uint8_t *orow = s_ink + y * W;
    for (int x = 0; x < W; x++) {
      uint32_t bgv = bgrow[x >> 1];
      if (bgv == 0) bgv = 1;
      uint32_t sv = srow[x];
      int norm = (sv >= bgv) ? 0 : (int)(255u - (sv * 255u) / bgv);
      orow[x] = (uint8_t)norm;
      hist[norm]++;
      if (norm > ink_max) ink_max = norm;
    }
  }

  // Tính ngưỡng Otsu chỉ khi ROI có độ tương phản mực thật (tránh giấy trắng tạo nhiễu)
  int thr = s_thresh_ink;
  const uint32_t total_px = (uint32_t)W * (uint32_t)H;
  if (ink_max >= 35) {
    uint64_t sum_all = 0;
    for (int i = 0; i < 256; i++) sum_all += (uint64_t)i * hist[i];
    uint64_t sum_b = 0;
    uint32_t w_b = 0;
    double best_var = -1.0;
    int best_t = thr;
    for (int t = 0; t < 256; t++) {
      w_b += hist[t];
      if (w_b == 0) continue;
      uint32_t w_f = total_px - w_b;
      if (w_f == 0) break;
      sum_b += (uint64_t)t * hist[t];
      double m_b = (double)sum_b / (double)w_b;
      double m_f = (double)(sum_all - sum_b) / (double)w_f;
      double diff = m_b - m_f;
      double var = (double)w_b * (double)w_f * diff * diff;
      if (var > best_var) {
        best_var = var;
        best_t = t;
      }
    }
    // Giảm nhẹ 10% ngưỡng Otsu và kẹp [28, 85] để nét ngang mảnh (H trong THAY, R trong TRAI) không bị đứt
    int soft_t = (best_t * 90) / 100;
    if (soft_t >= 28 && soft_t <= 85 && ink_max - soft_t >= 16)
      thr = soft_t;
  }

  int ink_cnt = 0;
  for (int i = 0; i < W * H; i++) {
    s_ink[i] = (s_ink[i] >= thr) ? 255 : 0;
    ink_cnt += (s_ink[i] != 0);
  }

  // ---- 3) Erode 2x2: bẻ gãy điểm dính 1px giữa chữ và đường kẻ ----
  int er_cnt = 0;
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      int i = y * W + x;
      if (x + 1 >= W || y + 1 >= H) {
        s_tmp[i] = 0;
        continue;
      }
      s_tmp[i] = (s_ink[i] && s_ink[i + 1] && s_ink[i + W] && s_ink[i + W + 1])
                     ? 255
                     : 0;
      er_cnt += (s_tmp[i] != 0);
    }
  }

  // Phân loại nét:
  //  - IN TỪ WORD: nét mảnh (erode giữ < thin_pct%) -> mask thô, không morph
  //  - CHẾ ĐỘ DÒNG: mask thô (không erode/dilate)
  //  - VIẾT TAY 1 CHỮ: nét mỏng (erode giữ < HANDWRITTEN_THICK_PCT%) -> bỏ
  //    erode, chỉ dilate x2 để nối nét đứt; nét dày -> erode + dilate x2
  int thin = 0;
  bool dilate_only = false;
  if (s_vision_mode == VISION_MODE_PRINTED) {
    thin = (er_cnt * 100 < ink_cnt * s_thin_stroke_pct);
  } else if (s_ocr_mode == OCR_MODE_LINE) {
    // Chế độ đa dòng: giữ mask thô sắc nét (dilate 3x3 làm chữ sát nhau như
    // "h+o" trong "Pho" hay "G+a" trong "Ga" bị dính thành W/Q!).
    thin = 1;
  } else if (er_cnt * 100 < ink_cnt * HANDWRITTEN_THICK_PCT) {
    thin = 1;
    dilate_only = true;
  }

  if (!thin || dilate_only) {
    // ---- 3b) Dilate 3x3 x2: làm đậm lại nét chữ ----
    //  nét dày: s_tmp(erode) -> s_ink -> s_tmp -> copy về s_ink
    //  nét mỏng: s_ink(thô)  -> s_tmp -> s_ink (bỏ erode)
    const uint8_t *src0 = dilate_only ? s_ink : s_tmp;
    uint8_t *dst0 = dilate_only ? s_tmp : s_ink;
    uint8_t *dst1 = dilate_only ? s_ink : s_tmp;
    for (int pass = 0; pass < 2; pass++) {
      const uint8_t *srcc = (pass == 0) ? src0 : dst0;
      uint8_t *dst = (pass == 0) ? dst0 : dst1;
      for (int y = 0; y < H; y++) {
        int y0 = (y > 0) ? y - 1 : 0;
        int y1 = (y + 1 < H) ? y + 1 : H - 1;
        for (int x = 0; x < W; x++) {
          int x0 = (x > 0) ? x - 1 : 0;
          int x1 = (x + 1 < W) ? x + 1 : W - 1;
          uint8_t v = 0;
          for (int yy = y0; yy <= y1 && !v; yy++)
            for (int xx = x0; xx <= x1; xx++) {
              if (srcc[yy * W + xx]) {
                v = 255;
                break;
              }
            }
          dst[y * W + x] = v;
        }
      }
    }
    if (!dilate_only) {
      // mask đã làm sạch nằm trong s_tmp
      memcpy(s_ink, s_tmp, (size_t)W * H);
    }
  }
  // (nếu thin && !dilate_only: mask thô vẫn nằm trong s_ink, không đụng vào)

  s_vstats.ink_px = ink_cnt;
  s_vstats.thin = thin;
}

// Fit 1 bbox (toạ độ trong mask, stride s_pw) -> ảnh 28x28 uint8:
// ôm sát bbox -> co ~20x20 (trung bình khối) -> căn giữa 28x28 -> dịch
// trọng tâm về (14,14). (bước đánh hướng + chuyển int8 làm ở caller)
static void fit_mask_bbox(const uint8_t *mask, int cx0, int cy0, int bw, int bh,
                          uint8_t out28[28 * 28]) {
  const int W = s_pw;

  // 1) Co chữ về khoảng 20x20 (giữ tỉ lệ) bằng trung bình khối (INTER_AREA)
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
          acc += mask[(cy0 + sy) * W + cx0 + sx];
      uint32_t cnt = (uint32_t)(sy1 - sy0) * (sx1 - sx0);
      temp_char[ty][tx] = (uint8_t)(cnt ? acc / cnt : 0);
    }
  }

  // 2) Căn giữa vào 28x28
  memset(out28, 0, 28 * 28);
  int offset_y = (28 - target_h) / 2;
  int offset_x = (28 - target_w) / 2;
  for (int y = 0; y < target_h; y++)
    for (int x = 0; x < target_w; x++)
      out28[(offset_y + y) * 28 + (offset_x + x)] = temp_char[y][x];

  // 3) Căn trọng tâm (center of mass) về (14,14) — đúng như script mẫu
  uint32_t m00 = 0, m10 = 0, m01 = 0;
  for (int i = 0; i < 28 * 28; i++) {
    uint32_t v = out28[i];
    m00 += v;
    m10 += v * (uint32_t)(i % 28);
    m01 += v * (uint32_t)(i / 28);
  }
  if (m00 > 0) {
    float cx = (float)m10 / (float)m00;
    float cy = (float)m01 / (float)m00;
    int shift_x = (int)((14.0f - cx) + ((14.0f - cx) >= 0 ? 0.5f : -0.5f));
    int shift_y = (int)((14.0f - cy) + ((14.0f - cy) >= 0 ? 0.5f : -0.5f));
    if (shift_x != 0 || shift_y != 0) {
      uint8_t moved[28 * 28];
      memset(moved, 0, sizeof(moved));
      for (int y = 0; y < 28; y++) {
        int sy = y - shift_y;
        if (sy < 0 || sy >= 28)
          continue;
        for (int x = 0; x < 28; x++) {
          int sx = x - shift_x;
          if (sx >= 0 && sx < 28)
            moved[y * 28 + x] = out28[sy * 28 + sx];
        }
      }
      memcpy(out28, moved, 28 * 28);
    }
  }
}

// uint8 0..255 -> int8 (-128..127, nền = -128) + preview '0'/'1' cho web
static void to_int8(const uint8_t *u8, int8_t *out, char *preview) {
  for (int i = 0; i < 28 * 28; i++) {
    out[i] = (int8_t)((int16_t)u8[i] - 128);
    if (preview)
      preview[i] = u8[i] ? '1' : '0';
  }
}

// Độ lệch trung bình (0..255) giữa 2 ảnh 28x28. Dùng để biết crop có đổi
// đáng kể không; nếu nhỏ thì tái sử dụng nhãn đã infer (cache).
static int crop_mad(const uint8_t *a, const uint8_t *b) {
  uint32_t s = 0;
  for (int i = 0; i < 28 * 28; i++) {
    int d = (int)a[i] - (int)b[i];
    s += (uint32_t)(d < 0 ? -d : d);
  }
  return (int)(s / (28 * 28));
}

// ============ CHẾ ĐỘ 1 CHỮ: ô vuông 112x112 -> 1 ký tự ============
// (logic giữ nguyên như bản gốc đã kiểm chứng: CC lớn nhất -> fit -> orient)
static bool process_single_to_28x28(const uint8_t *fb, int8_t *out_int8,
                                    char *preview) {
  const uint8_t *src = extract_roi_src(fb); // đặt s_pw/s_ph/s_stride
  preprocess_mask(src);

  int n_cc = find_ccs(s_ink, s_pw, s_ph);
  if (n_cc == 0) {
    s_vstats.n_chars = 0;
    return false;
  }

  // Chỉ giữ connected component lớn nhất (chữ), bỏ vạch lưới rời rạc
  int best = 0;
  for (int i = 1; i < n_cc; i++)
    if (s_ccs[i].area > s_ccs[best].area)
      best = i;
  if (s_ccs[best].area < MIN_INK_PIXELS)
    return false;

  const uint16_t *lbl = (const uint16_t *)s_sat;
  const uint16_t win = s_ccs[best].lbl;
  for (int i = 0; i < s_pw * s_ph; i++)
    s_ink[i] = (lbl[i] == win) ? 255 : 0;

  int area = s_ccs[best].area;
  int cx0 = s_ccs[best].x0, cy0 = s_ccs[best].y0;
  int bw = s_ccs[best].x1 - cx0 + 1;
  int bh = s_ccs[best].y1 - cy0 + 1;

  s_vstats.cc_area = area;
  if (bw < MIN_CHAR_W || bh < MIN_CHAR_H)
    return false; // nhiễu nhỏ
  s_vstats.bbox_w = bw;
  s_vstats.bbox_h = bh;
  s_vstats.n_chars = 1;

  uint8_t u8[28 * 28];
  fit_mask_bbox(s_ink, cx0, cy0, bw, bh, u8);
  orient_t o = orient_get();
  apply_model_orient(u8, &o);
  to_int8(u8, out_int8, preview);
  return true;
}

// ============ CHẾ ĐỘ 1 DÒNG: dải ROI -> chuỗi nhiều ký tự ============
// Quy trình: CC tất cả -> gộp (chấm i, dấu mũ) -> lọc nhiễu theo diện tích
// + chiều cao median -> sort theo x -> khoảng trắng lớn = dấu cách.
typedef struct {
  int x0, y0, x1, y1, area;
  uint8_t dead; // 1 = bị loại (nhiễu / sai chiều cao / vượt số ký tự tối đa)
} grp_t;

static grp_t s_grps[MAX_LINE_COMPS];
static uint8_t s_grp_space[MAX_LINE_COMPS]; // 1 = chèn dấu cách TRƯỚC nhóm này
static uint8_t s_ord_idx[MAX_LINE_CHARS];   // thứ tự đọc đa dòng (trên->dưới, trái->phải)
static uint8_t s_ord_space[MAX_LINE_CHARS]; // 1 = space trước ký tự thứ oi
static uint8_t s_ord_nl[MAX_LINE_CHARS];    // 1 = xuống dòng '\n' trước ký tự thứ oi
static int s_ord_n = 0;
static uint8_t s_lbl_grp[MAX_ALL_CC + 1];   // nhãn CC -> nhóm (1-based), 0 = bỏ
static int s_n_grps = 0;

// Sắp xếp CC theo x0 (insertion sort, n nhỏ) -> đúng thứ tự đọc trái->phải
static void sort_ccs_by_x(int n) {
  for (int i = 1; i < n; i++) {
    cc_t key = s_ccs[i];
    int j = i - 1;
    while (j >= 0 && s_ccs[j].x0 > key.x0) {
      s_ccs[j + 1] = s_ccs[j];
      j--;
    }
    s_ccs[j + 1] = key;
  }
}

static void sort_ints(int *a, int n) {
  for (int i = 1; i < n; i++) {
    int k = a[i], j = i - 1;
    while (j >= 0 && a[j] > k) {
      a[j + 1] = a[j];
      j--;
    }
    a[j + 1] = k;
  }
}

// Trích danh sách ký tự từ mask s_ink (đã tiền xử lý).
// Trả về số nhóm "sống" (0 = không có chữ); chi tiết trong s_grps.
static int extract_line_groups(void) {
  const int W = s_pw, H = s_ph;
  s_n_grps = 0;
  memset(s_lbl_grp, 0, sizeof(s_lbl_grp));
  memset(s_grp_space, 0, sizeof(s_grp_space));

  int n_cc = find_ccs(s_ink, W, H);
  if (n_cc == 0)
    return 0;
  sort_ccs_by_x(n_cc);

  // ---- 1) Gộp CC chồng ngang theo x + sát nhau theo y ----
  // (chấm trên i, dấu ~, dấu mũ... là 2 CC của CÙNG 1 ký tự)
  for (int i = 0; i < n_cc; i++) {
    const cc_t *c = &s_ccs[i];
    int best = -1;
    for (int g = 0; g < s_n_grps; g++) {
      grp_t *G = &s_grps[g];
      int ov = std::min(G->x1, c->x1) - std::max(G->x0, c->x0) + 1;
      if (ov <= 0)
        continue; // đứng cạnh nhau -> 2 ký tự riêng
      int gw = G->x1 - G->x0 + 1;
      int cw = c->x1 - c->x0 + 1;
      int gap_y = std::max(G->y0, c->y0) - std::min(G->y1, c->y1) - 1;
      if (ov * 100 >= LINE_MERGE_OVLP_PCT * std::min(gw, cw) &&
          gap_y <= LINE_MERGE_VGAP) {
        best = g;
        break;
      }
    }
    uint8_t gid = 0;
    if (best >= 0) {
      grp_t *G = &s_grps[best];
      G->x0 = std::min(G->x0, c->x0);
      G->y0 = std::min(G->y0, c->y0);
      G->x1 = std::max(G->x1, c->x1);
      G->y1 = std::max(G->y1, c->y1);
      G->area += c->area;
      gid = (uint8_t)(best + 1);
    } else if (s_n_grps < MAX_LINE_COMPS) {
      grp_t *G = &s_grps[s_n_grps++];
      G->x0 = c->x0;
      G->y0 = c->y0;
      G->x1 = c->x1;
      G->y1 = c->y1;
      G->area = c->area;
      G->dead = 0;
      gid = (uint8_t)s_n_grps; // 1-based
    }
    // (vượt MAX_LINE_COMPS -> gid=0 -> pixel bị loại)
    s_lbl_grp[c->lbl] = gid;
  }

  if (s_n_grps == 0)
    return 0;

  // ---- 2) Lọc nhiễu: diện tích tối thiểu ----
  for (int g = 0; g < s_n_grps; g++)
    if (s_grps[g].area < LINE_MIN_COMP_AREA)
      s_grps[g].dead = 1;

  // ---- 3) Lọc theo chiều cao so với median ----
  // Median tính từ nhóm có chiều cao >= MIN_CHAR_H (chứa ký tự thật),
  // để vài hạt nhiễu nhỏ không làm lệch median.
  int hs[MAX_LINE_COMPS], nh = 0;
  for (int g = 0; g < s_n_grps; g++) {
    if (s_grps[g].dead)
      continue;
    int h = s_grps[g].y1 - s_grps[g].y0 + 1;
    if (h >= MIN_CHAR_H)
      hs[nh++] = h;
  }
  if (nh == 0) {
    s_n_grps = 0; // không có nhóm nào đủ cao = không có chữ thật
    return 0;
  }
  sort_ints(hs, nh);
  int med = hs[nh / 2];
  int lo = med * LINE_MIN_H_PCT / 100;
  int hi = med * LINE_MAX_H_PCT / 100;
  if (lo < 1)
    lo = 1;
  for (int g = 0; g < s_n_grps; g++) {
    if (s_grps[g].dead)
      continue;
    int h = s_grps[g].y1 - s_grps[g].y0 + 1;
    if (h < lo || h > hi)
      s_grps[g].dead = 1;
  }
  // Chốt chặn: lỡ lọc hết -> giữ nhóm to nhất (không bao giờ về tay không)
  int alive = 0;
  for (int g = 0; g < s_n_grps; g++)
    alive += !s_grps[g].dead;
  if (alive == 0) {
    int bi = 0;
    for (int g = 1; g < s_n_grps; g++)
      if (s_grps[g].area > s_grps[bi].area)
        bi = g;
    s_grps[bi].dead = 0;
  }

  // ---- 4) Map pixel -> nhóm còn sống (s_grp, dùng khi fit từng ký tự) ----
  memset(s_grp, 0, (size_t)W * H);
  const uint16_t *lbl = (const uint16_t *)s_sat;
  for (int i = 0; i < W * H; i++) {
    uint16_t l = lbl[i];
    if (l && l <= n_cc) {
      uint8_t gid = s_lbl_grp[l];
      if (gid && !s_grps[gid - 1].dead)
        s_grp[i] = gid;
    }
  }

  // ---- 4b) Tách chữ dính bằng cực tiểu projection dọc ----
  // Chỉ cắt khi nhóm RẤT rộng (>= 165% med) và có cổ thắt cực mỏng (<= 12% med)
  // để không bao giờ cắt nhầm chữ rộng đơn lẻ như M, W, H, Q thành NI/IN/UI/tI!
  const int split_w = (med * 165) / 100;
  const int valley_max = std::max(2, (med * 12) / 100);
  for (int g = 0; g < s_n_grps && s_n_grps < MAX_LINE_COMPS; g++) {
    if (s_grps[g].dead)
      continue;
    int gw = s_grps[g].x1 - s_grps[g].x0 + 1;
    if (gw < split_w)
      continue;
    int x_lo = s_grps[g].x0 + gw / 4;
    int x_hi = s_grps[g].x0 + (gw * 3) / 4;
    if (x_hi <= x_lo)
      continue;
    int best_x = -1;
    int best_cnt = 1000000;
    const uint8_t old_gid = (uint8_t)(g + 1);
    for (int x = x_lo; x <= x_hi; x++) {
      int cnt = 0;
      for (int y = s_grps[g].y0; y <= s_grps[g].y1; y++)
        cnt += (s_grp[y * W + x] == old_gid);
      if (cnt < best_cnt) {
        best_cnt = cnt;
        best_x = x;
      }
    }
    if (best_x < 0 || best_cnt > valley_max)
      continue;
    // Tạo nhóm mới cho nửa phải (chèn ở vị trí g+1 để giữ thứ tự trái -> phải!)
    const int new_idx = g + 1;
    const uint8_t new_gid = (uint8_t)(new_idx + 1);
    // Dịch các nhóm >= new_idx sang phải 1 ô và cập nhật s_grp
    for (int i = 0; i < W * H; i++) {
      if (s_grp[i] > old_gid)
        s_grp[i]++;
    }
    for (int k = s_n_grps; k > new_idx; k--)
      s_grps[k] = s_grps[k - 1];
    s_n_grps++;
    grp_t orig = s_grps[g];
    int l_area = 0, r_area = 0;
    for (int y = orig.y0; y <= orig.y1; y++) {
      for (int x = best_x + 1; x <= orig.x1; x++) {
        if (s_grp[y * W + x] == old_gid) {
          s_grp[y * W + x] = new_gid;
          r_area++;
        }
      }
      for (int x = orig.x0; x <= best_x; x++)
        if (s_grp[y * W + x] == old_gid)
          l_area++;
    }
    s_grps[g].x1 = best_x;
    s_grps[g].area = l_area;
    s_grps[new_idx].x0 = best_x + 1;
    s_grps[new_idx].y0 = orig.y0;
    s_grps[new_idx].x1 = orig.x1;
    s_grps[new_idx].y1 = orig.y1;
    s_grps[new_idx].area = r_area;
    s_grps[new_idx].dead = (r_area < LINE_MIN_COMP_AREA) ? 1 : 0;
    if (l_area < LINE_MIN_COMP_AREA)
      s_grps[g].dead = 1;
  }

  // ---- 5) Gom DÒNG (đa dòng trên -> dưới, trong mỗi dòng trái -> phải) ----
  memset(s_ord_space, 0, sizeof(s_ord_space));
  memset(s_ord_nl, 0, sizeof(s_ord_nl));
  s_ord_n = 0;

  int ws[MAX_LINE_COMPS], nw = 0;
  for (int g = 0; g < s_n_grps; g++)
    if (!s_grps[g].dead)
      ws[nw++] = s_grps[g].x1 - s_grps[g].x0 + 1;
  int space_gap = LINE_SPACE_GAP_MIN;
  if (nw > 0) {
    sort_ints(ws, nw);
    int med_w = ws[nw / 2];
    int g_thr = med_w * LINE_SPACE_GAP_PCT / 100;
    if (g_thr > space_gap)
      space_gap = g_thr;
  }

  // Gom nhóm thành các hàng theo tâm dọc (cy cách nhau <= 80% med -> cùng hàng)
  const int row_tol = std::max(10, (med * 80) / 100);
  int row_id[MAX_LINE_COMPS];
  int row_cy[MAX_LINE_COMPS];
  int row_cnt[MAX_LINE_COMPS];
  int row_x0[MAX_LINE_COMPS], row_x1[MAX_LINE_COMPS];
  int n_rows = 0;
  for (int g = 0; g < s_n_grps; g++) {
    row_id[g] = -1;
    if (s_grps[g].dead)
      continue;
    int cy = (s_grps[g].y0 + s_grps[g].y1) / 2;
    int best_r = -1, best_d = row_tol + 1;
    for (int r = 0; r < n_rows; r++) {
      int d = cy - row_cy[r];
      if (d < 0) d = -d;
      if (d < best_d) {
        best_d = d;
        best_r = r;
      }
    }
    if (best_r >= 0) {
      row_id[g] = best_r;
      row_cy[best_r] = (row_cy[best_r] * row_cnt[best_r] + cy) / (row_cnt[best_r] + 1);
      row_cnt[best_r]++;
      if (s_grps[g].x0 < row_x0[best_r]) row_x0[best_r] = s_grps[g].x0;
      if (s_grps[g].x1 > row_x1[best_r]) row_x1[best_r] = s_grps[g].x1;
    } else if (n_rows < MAX_LINE_COMPS) {
      row_id[g] = n_rows;
      row_cy[n_rows] = cy;
      row_cnt[n_rows] = 1;
      row_x0[n_rows] = s_grps[g].x0;
      row_x1[n_rows] = s_grps[g].x1;
      n_rows++;
    }
  }

  // Gộp 2 hàng nếu KHÔNG chồng ngang (vd cầm camera hơi nghiêng làm "Victor V"
  // và "On DOOM" lệch dọc nhẹ nhưng vẫn là cùng 1 dòng) và |cy1 - cy2| <= 115% med.
  const int slant_tol = std::max(14, (med * 115) / 100);
  bool merged_row = true;
  while (merged_row && n_rows > 1) {
    merged_row = false;
    for (int a = 0; a < n_rows && !merged_row; a++) {
      for (int b = a + 1; b < n_rows; b++) {
        int dy = row_cy[a] - row_cy[b];
        if (dy < 0) dy = -dy;
        if (dy > slant_tol) continue;
        // Hai hàng chồng ngang đáng kể -> giữ nguyên là đa dòng thật
        int ov = std::min(row_x1[a], row_x1[b]) - std::max(row_x0[a], row_x0[b]);
        if (ov > 0) continue;
        // Gộp hàng b vào hàng a
        for (int g = 0; g < s_n_grps; g++)
          if (row_id[g] == b) row_id[g] = a;
          else if (row_id[g] > b) row_id[g]--;
        row_cy[a] = (row_cy[a] * row_cnt[a] + row_cy[b] * row_cnt[b]) / (row_cnt[a] + row_cnt[b]);
        row_cnt[a] += row_cnt[b];
        if (row_x0[b] < row_x0[a]) row_x0[a] = row_x0[b];
        if (row_x1[b] > row_x1[a]) row_x1[a] = row_x1[b];
        for (int k = b; k < n_rows - 1; k++) {
          row_cy[k] = row_cy[k + 1];
          row_cnt[k] = row_cnt[k + 1];
          row_x0[k] = row_x0[k + 1];
          row_x1[k] = row_x1[k + 1];
        }
        n_rows--;
        merged_row = true;
        break;
      }
    }
  }

  // Sắp xếp thứ tự hàng từ TRÊN -> DƯỚI
  int row_ord[MAX_LINE_COMPS];
  for (int r = 0; r < n_rows; r++) row_ord[r] = r;
  for (int i = 1; i < n_rows; i++) {
    int key = row_ord[i], j = i - 1;
    while (j >= 0 && row_cy[row_ord[j]] > row_cy[key]) {
      row_ord[j + 1] = row_ord[j];
      j--;
    }
    row_ord[j + 1] = key;
  }

  // Trong mỗi hàng: sắp xếp ký tự từ TRÁI -> PHẢI, đánh dấu space / newline
  for (int ri = 0; ri < n_rows && s_ord_n < MAX_LINE_CHARS; ri++) {
    int r = row_ord[ri];
    int rg[MAX_LINE_COMPS], rn = 0;
    for (int g = 0; g < s_n_grps; g++)
      if (!s_grps[g].dead && row_id[g] == r)
        rg[rn++] = g;
    for (int i = 1; i < rn; i++) {
      int key = rg[i], j = i - 1;
      while (j >= 0 && s_grps[rg[j]].x0 > s_grps[key].x0) {
        rg[j + 1] = rg[j];
        j--;
      }
      rg[j + 1] = key;
    }
    int prev_x1 = -1;
    for (int i = 0; i < rn && s_ord_n < MAX_LINE_CHARS; i++) {
      int g = rg[i];
      if (i == 0 && ri > 0)
        s_ord_nl[s_ord_n] = 1; // xuống dòng giữa các hàng
      else if (prev_x1 >= 0 && (s_grps[g].x0 - prev_x1 - 1) > space_gap)
        s_ord_space[s_ord_n] = 1;
      s_ord_idx[s_ord_n++] = (uint8_t)g;
      prev_x1 = s_grps[g].x1;
    }
  }
  // Đánh dấu những nhóm dư > MAX_LINE_CHARS là dead
  memset(s_grp_space, 0, sizeof(s_grp_space));
  return s_ord_n;
}

// Chế độ 1 dòng: tiền xử lý dải ROI + tách nhóm ký tự.
// Trả về số ký tự tách được (0 = không có chữ). Fit + infer làm ở vision_task.
static int process_line_extract(const uint8_t *fb) {
  const uint8_t *src = extract_roi_src(fb); // đặt s_pw/s_ph/s_stride
  preprocess_mask(src);
  if (s_vstats.ink_px < MIN_INK_PIXELS) {
    s_n_grps = 0;
    s_vstats.n_chars = 0;
    return 0;
  }
  int n = extract_line_groups();

  // Thống kê cho /diag: nhóm sống to nhất
  int bi = -1;
  for (int g = 0; g < s_n_grps; g++)
    if (!s_grps[g].dead && (bi < 0 || s_grps[g].area > s_grps[bi].area))
      bi = g;
  s_vstats.n_chars = n;
  if (bi >= 0) {
    s_vstats.cc_area = s_grps[bi].area;
    s_vstats.bbox_w = s_grps[bi].x1 - s_grps[bi].x0 + 1;
    s_vstats.bbox_h = s_grps[bi].y1 - s_grps[bi].y0 + 1;
  }
  return n;
}

// ================= VÒNG LẶP NHẬN DIỆN =================
static void log_result(char c, float conf, int64_t infer_us) {
  printf("=== KQ: '%c'  tin cay %.1f%%  infer %lldms ===\n", c, conf,
         (long long)(infer_us / 1000));
}

#if DEBUG_ASCII_CAMERA
// In ảnh 28x28 đưa vào model (dạng #/.) — chỉ gọi lúc kết quả đổi
static void log_preview_ascii(const char *preview) {
  printf("--- ANH 28x28 DUA VAO MODEL ---\n");
  for (int y = 0; y < 28; y++) {
    for (int x = 0; x < 28; x++)
      printf("%c", preview[y * 28 + x] == '1' ? '#' : '.');
    printf("\n");
  }
}
#endif

static uint8_t *s_preview_buf = NULL; // bản sao gray cho Core 0 vẽ TFT song song
static SemaphoreHandle_t s_tft_sem = NULL;
static SemaphoreHandle_t s_tft_spi_mux = NULL;

static void tft_preview_task(void *arg) {
  (void)arg;
  for (;;) {
    if (xSemaphoreTake(s_tft_sem, portMAX_DELAY) == pdTRUE && tft_app_ready() && s_preview_buf) {
      if (s_tft_spi_mux) xSemaphoreTake(s_tft_spi_mux, portMAX_DELAY);
      if (s_ocr_mode == OCR_MODE_LINE)
        tft_app_draw_cam_preview(s_preview_buf, CAM_W, CAM_H, LINE_ROI_X, LINE_ROI_Y,
                                 LINE_ROI_W, LINE_ROI_H, TFT_PREVIEW_H);
      else
        tft_app_draw_cam_preview(s_preview_buf, CAM_W, CAM_H, (CAM_W - ROI_SIZE) / 2,
                                 (CAM_H - ROI_SIZE) / 2, ROI_SIZE, ROI_SIZE,
                                 TFT_PREVIEW_H);
      if (s_tft_spi_mux) xSemaphoreGive(s_tft_spi_mux);
    }
  }
}

void vision_task(void *arg) {
  (void)arg;
  // Khởi tạo dual-core TFT preview trên Core 0 (Core 1 chuyên chạy OCR không chờ SPI!)
  if (!s_tft_spi_mux) s_tft_spi_mux = xSemaphoreCreateMutex();
  if (!s_tft_sem) s_tft_sem = xSemaphoreCreateBinary();
  if (!s_preview_buf)
    s_preview_buf = (uint8_t *)heap_caps_malloc((size_t)CAM_W * CAM_H,
                                                MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (s_preview_buf && s_tft_sem && s_tft_spi_mux) {
    xTaskCreatePinnedToCore(tft_preview_task, "tft_prev", 4096, NULL, 3, NULL, 0);
    ESP_LOGI(TAG, "Dual-core TFT preview OK (Core 0 vẽ SPI, Core 1 chạy OCR)");
  }
  int64_t last_detect_us = 0;
  char preview[PREVIEW_BYTES];
  memset(preview, '0', PREVIEW_BYTES);

  char last_c = 0; // nhãn đã đổ ra web lần trước
  char hist[PRED_STABLE_WINDOW] = {0}; // lịch sử nhãn gần nhất (đếm không liên tiếp)
  int hpos = 0;

  // lịch sử chuỗi cho chế độ 1 dòng (ổn định N lần trong cửa sổ)
  char line_hist[LINE_STABLE_WINDOW][MAX_LINE_CHARS + 1];
  memset(line_hist, 0, sizeof(line_hist));
  // song song với line_hist: bit i = space / newline giữa ký tự i và i+1
  uint32_t line_spat[LINE_STABLE_WINDOW];
  uint32_t line_nl[LINE_STABLE_WINDOW];
  memset(line_spat, 0, sizeof(line_spat));
  memset(line_nl, 0, sizeof(line_nl));
  int lpos = 0;
  int unlocked_streak = 0;
  char last_line[MAX_LINE_TEXT + 1] = {0};

  // ---- Bộ đo độ trễ từng giai đoạn (báo mean / p50 / p95 mỗi 100 khung) ----
  constexpr int kBenchN = 100;
  static uint32_t b_cap[kBenchN], b_dec[kBenchN], b_pre[kBenchN], b_inf[kBenchN], b_tot[kBenchN];
  int b_idx = 0;
  int64_t last_tft_us = 0;
  char tft_last_text[MAX_LINE_TEXT + 1] = {0};
  bool tft_last_frozen = false;
  int tft_last_mode = -1;
  auto bench_log_100 = [&]() {
    auto stat = [](uint32_t *arr, int n, float &mean_ms, float &p50_ms, float &p95_ms) {
      uint32_t tmp[kBenchN];
      memcpy(tmp, arr, (size_t)n * sizeof(uint32_t));
      std::sort(tmp, tmp + n);
      uint64_t sum = 0;
      for (int i = 0; i < n; i++) sum += tmp[i];
      mean_ms = (float)sum / (float)n / 1000.0f;
      p50_ms = (float)tmp[n / 2] / 1000.0f;
      p95_ms = (float)tmp[(n * 95) / 100] / 1000.0f;
    };
    float mc, c50, c95, md, d50, d95, mp, p50, p95, mi, i50, i95, mt, t50, t95;
    stat(b_cap, kBenchN, mc, c50, c95);
    stat(b_dec, kBenchN, md, d50, d95);
    stat(b_pre, kBenchN, mp, p50, p95);
    stat(b_inf, kBenchN, mi, i50, i95);
    stat(b_tot, kBenchN, mt, t50, t95);
    printf("[BENCH n=%d mode=%s] cap=%.1f/%.1f/%.1fms dec=%.1f/%.1f/%.1fms "
           "pre=%.1f/%.1f/%.1fms inf=%.1f/%.1f/%.1fms tot=%.1f/%.1f/%.1fms (mean/p50/p95)\n",
           kBenchN, s_ocr_mode == OCR_MODE_LINE ? "LINE" : "1CH",
           mc, c50, c95, md, d50, d95, mp, p50, p95, mi, i50, i95, mt, t50, t95);
  };
  auto bench_push = [&](int64_t cap_u, int64_t dec_u, int64_t pre_u, int64_t inf_u, int64_t tot_u) {
    b_cap[b_idx] = (uint32_t)(cap_u < 0 ? 0 : cap_u);
    b_dec[b_idx] = (uint32_t)(dec_u < 0 ? 0 : dec_u);
    b_pre[b_idx] = (uint32_t)(pre_u < 0 ? 0 : pre_u);
    b_inf[b_idx] = (uint32_t)(inf_u < 0 ? 0 : inf_u);
    b_tot[b_idx] = (uint32_t)(tot_u < 0 ? 0 : tot_u);
    if (++b_idx >= kBenchN) {
      b_idx = 0;
      bench_log_100();
    }
  };
  auto tft_update_bar = [&](const char *txt, float conf, int inf_ms, int tot_ms, bool force) {
    if (!tft_app_ready()) return;
    bool frz = s_freeze;
    int md = s_ocr_mode;
    if (!force && frz == tft_last_frozen && md == tft_last_mode &&
        strcmp(tft_last_text, txt ? txt : "") == 0)
      return;
    if (txt != tft_last_text) {
      snprintf(tft_last_text, sizeof(tft_last_text), "%s", txt ? txt : "");
    }
    tft_last_frozen = frz;
    tft_last_mode = md;
    if (s_tft_spi_mux) xSemaphoreTake(s_tft_spi_mux, portMAX_DELAY);
    tft_app_show_result(TFT_PREVIEW_H, tft_last_text, conf, inf_ms, tot_ms,
                        md == OCR_MODE_LINE ? "LINE" : "1CH", frz);
    if (s_tft_spi_mux) xSemaphoreGive(s_tft_spi_mux);
  };

  for (;;) {
    // Đang giữ kết quả chụp -> dừng xử lý, chuỗi đứng yên trên web
    if (s_freeze) {
      tft_update_bar(tft_last_text, 0.0f, 0, 0, false);
      vTaskDelay(pdMS_TO_TICKS(200));
      continue;
    }

    int64_t t_frame0 = esp_timer_get_time();
    camera_fb_t *fb = esp_camera_fb_get();
    int64_t t_cap = esp_timer_get_time();
    camera_app_note_fb(fb != NULL);
    if (!fb) {
      ESP_LOGW(TAG, "Khong chup duoc khung (cam bussy)");
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }

    uint8_t *gray = camera_app_decode_to_gray(fb);
    int64_t t_dec = esp_timer_get_time();
    esp_camera_fb_return(fb);
    if (!gray) {
      vTaskDelay(pdMS_TO_TICKS(150));
      continue;
    }

    // Giao frame sang Core 0 vẽ preview SPI song song (Core 1 không chờ!)
    if (tft_app_ready() && s_preview_buf && s_tft_sem &&
        (t_dec - last_tft_us) >= (int64_t)TFT_PREVIEW_INTERVAL_MS * 1000) {
      last_tft_us = t_dec;
      memcpy(s_preview_buf, gray, (size_t)CAM_W * CAM_H);
      xSemaphoreGive(s_tft_sem);
    }

    int8_t *model_in = input_tensor->data.int8;

    // ===================== CHẾ ĐỘ 1 DÒNG NHIỀU CHỮ =====================
    if (s_ocr_mode == OCR_MODE_LINE) {
      int n_grps = process_line_extract(gray);
      int64_t t_pre = esp_timer_get_time();
      if (n_grps == 0) {
        printf("[LINE] ink=%d n=0\n", s_vstats.ink_px); // DEBUG
        // không có chữ: đẩy chuỗi rỗng vào cửa sổ, xoá kết quả sau
        // INK_SAFETY_MS (chống nhấp nháy khi camera giật 1 khung)
        line_hist[lpos][0] = '\0';
        line_spat[lpos] = 0;
        line_nl[lpos] = 0;
        lpos = (lpos + 1) % LINE_STABLE_WINDOW;
        hist[hpos] = 0;
        hpos = (hpos + 1) % PRED_STABLE_WINDOW;
        if (esp_timer_get_time() - last_detect_us > INK_SAFETY_MS * 1000) {
          result_store_write_none();
          tft_update_bar("", 0.0f, 0, (int)((t_pre - t_frame0) / 1000), false);
        }
        vTaskDelay(pdMS_TO_TICKS(LINE_LOOP_DELAY_MS));
        continue;
      }

      char text[MAX_LINE_CHARS + 1];
      memset(text, 0, sizeof(text));
      int n = 0;     // số ký tự đã infer (text giờ CHỈ gồm ký tự, không
                     // chèn trực tiếp space -> n == n_cls, space chốt sau
                     // bằng vote tần suất để khỏi nhấp nháy)
      int n_cls = 0; // số ký tự đã infer (mẫu đếm conf)
      uint32_t spat = 0; // bit i = có gap trắng giữa ký tự i và i+1 (khung này)
      uint32_t nlm = 0;  // bit i = có xuống dòng '\n' giữa ký tự i và i+1
      float conf_sum = 0;
      int64_t infer_total_us = 0;
      bool invoke_fail = false;
      orient_t o = orient_get();
      uint8_t u8[28 * 28];

      // Đếm số ký tự theo thứ tự đọc đa dòng (s_ord_n)
      int n_live = s_ord_n;
      if (n_live > MAX_LINE_CHARS)
        n_live = MAX_LINE_CHARS;
      if (s_line_cache_n != n_live)
        s_line_cache_n = 0;

      for (int oi = 0; oi < n_live; oi++) {
        int g = (int)s_ord_idx[oi];
        if (n >= MAX_LINE_CHARS)
          break;
        if (n_cls > 0) {
          if (s_ord_nl[oi])
            nlm |= (1u << (n_cls - 1));
          else if (s_ord_space[oi])
            spat |= (1u << (n_cls - 1));
        }

        // Lấy pixel của nhóm này (trong bbox) vào s_tmp -> fit 28x28
        const int W = s_pw;
        int x0 = s_grps[g].x0, y0 = s_grps[g].y0;
        int x1 = s_grps[g].x1, y1 = s_grps[g].y1;
        for (int y = y0; y <= y1; y++) {
          uint8_t *row = s_tmp + y * W + x0;
          for (int x = x0; x <= x1; x++)
            row[x - x0] = (s_grp[y * W + x] == (uint8_t)(g + 1)) ? 255 : 0;
        }

        fit_mask_bbox(s_tmp, x0, y0, x1 - x0 + 1, y1 - y0 + 1, u8);
        apply_model_orient(u8, &o);

        // ---- Cache: crop gần như không đổi -> dùng lại nhãn, khỏi Invoke ----
        const int slot = n_cls;
        if (slot < s_line_cache_n && s_line_cache &&
            crop_mad(u8, s_line_cache[slot].crop) <= LINE_INFER_CACHE_MAD) {
          if (slot == 0)
            to_int8(u8, model_in, preview); // vẫn cập nhật ảnh debug 28x28
          text[n++] = s_line_cache[slot].label;
          conf_sum += s_line_cache[slot].conf;
          n_cls++;
          continue;
        }

        to_int8(u8, model_in, (slot == 0) ? preview : NULL);

        int64_t t0 = esp_timer_get_time();
        TfLiteStatus st = s_interpreter->Invoke();
        int64_t infer_us = esp_timer_get_time() - t0;
        if (st != kTfLiteOk) {
          ESP_LOGW(TAG, "Invoke that bai (ky tu thu %d)!", n_cls + 1);
          invoke_fail = true;
          break;
        }
        infer_total_us += infer_us;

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
        text[n++] = LABELS[best_idx];
        conf_sum += conf;
        // Lưu crop + nhãn vào cache cho các khung sau
        if (s_line_cache && slot < MAX_LINE_CHARS) {
          memcpy(s_line_cache[slot].crop, u8, 28 * 28);
          s_line_cache[slot].label = LABELS[best_idx];
          s_line_cache[slot].conf = conf;
        }
        n_cls++;
      }
      // Chốt số slot cache hợp lệ cho khung sau (bỏ qua khung bị lỗi Invoke)
      if (!invoke_fail && s_line_cache)
        s_line_cache_n = n_cls;

      // ===== DEBUG chế độ dòng: trạng thái MỖI khung =====
      // Chỉ in khi có sự thay đổi nhãn hoặc mỗi ~6 giây
      static int dbg_tick = 0;
      static int last_n_cls = -1;
      static char last_txt[MAX_LINE_CHARS + 1] = {0};
      if (n_cls != last_n_cls || strcmp(last_txt, text) != 0 || (++dbg_tick % 40) == 0) {
        last_n_cls = n_cls;
        strncpy(last_txt, text, MAX_LINE_CHARS);
        last_txt[MAX_LINE_CHARS] = '\0';
        printf("[LINE] ink=%d grp=%d n=%d \"%s\" th=%d\n", s_vstats.ink_px,
               n_grps, n_cls, text, s_thresh_ink);
      }

      if (!invoke_fail && n_cls > 0) {
        // Ghi chuỗi khung này vào lịch sử (text CHỈ gồm ký tự)
        snprintf(line_hist[lpos], MAX_LINE_CHARS + 1, "%s", text);
        line_spat[lpos] = spat;
        line_nl[lpos] = nlm;
        lpos = (lpos + 1) % LINE_STABLE_WINDOW;

        // ===== CHỐT PHIẾU THEO TỪNG VỊ TRÍ (chống nhấp nháy) =====
        // Bản cũ đòi cả chuỗi giống hệt 3/5 khung -> chỉ cần 1 nhãn đổi
        // (A->n, 1->q...) là cả chuỗi lệch, không bao giờ đổ ra web.
        // Giờ: chỉ xét các khung CÙNG độ dài (vị trí mới tương ứng),
        // mỗi vị trí chốt nhãn có >= LINE_STABLE_FRAMES phiếu.
        int tlen = (int)strlen(text);
        int voters = 0;
        for (int i = 0; i < LINE_STABLE_WINDOW; i++)
          if (line_hist[i][0] && (int)strlen(line_hist[i]) == tlen)
            voters++;

        char voted[MAX_LINE_CHARS + 1] = {0};
        uint8_t votes[MAX_LINE_CHARS] = {0}; // phiếu của nhãn thắng mỗi vị trí
        bool locked = (voters >= LINE_STABLE_FRAMES);
        if (locked) {
          for (int c = 0; c < tlen && locked; c++) {
            char lab[LINE_STABLE_WINDOW];
            int cnt[LINE_STABLE_WINDOW];
            int nlab = 0;
            for (int i = 0; i < LINE_STABLE_WINDOW; i++) {
              const char *h = line_hist[i];
              if (!h[0] || (int)strlen(h) != tlen)
                continue;
              char ch = h[c];
              int k = 0;
              while (k < nlab && lab[k] != ch)
                k++;
              if (k < nlab)
                cnt[k]++;
              else {
                lab[nlab] = ch;
                cnt[nlab] = 1;
                nlab++;
              }
            }
            int bi = 0;
            for (int k = 1; k < nlab; k++)
              if (cnt[k] > cnt[bi])
                bi = k;
            if (nlab == 0 || cnt[bi] < LINE_STABLE_FRAMES)
              locked = false;
            else {
              voted[c] = lab[bi];
              votes[c] = (uint8_t)cnt[bi];
            }
          }
          voted[tlen] = '\0';
        }

        // ===== DẤU CÁCH: CHỐT THEO TẦN SUẤT =====
        // text giờ CHỈ gồm ký tự; mỗi khung ghi mask bit (line_spat). Khe
        // nào thấy space >= LINE_STABLE_FRAMES lần trong các khung cùng độ
        // dài mới chèn -> hết nhấp nháy "ABC123" <-> "ABC 12 3".
        uint32_t voted_spat = 0;
        uint32_t voted_nl = 0;
        char final_str[MAX_LINE_TEXT + 1] = {0};
        bool fallback_live = false;
        if (locked) {
          unlocked_streak = 0;
          for (int gp = 0; gp < tlen - 1; gp++) {
            int sc = 0, nc = 0;
            for (int i = 0; i < LINE_STABLE_WINDOW; i++) {
              const char *h = line_hist[i];
              if (!h[0] || (int)strlen(h) != tlen)
                continue;
              if ((line_nl[i] >> gp) & 1u)
                nc++;
              else if ((line_spat[i] >> gp) & 1u)
                sc++;
            }
            if (nc >= LINE_STABLE_FRAMES)
              voted_nl |= (1u << gp);
            else if (sc >= LINE_STABLE_FRAMES)
              voted_spat |= (1u << gp);
          }
          int fl = 0;
          for (int c = 0; c < tlen; c++) {
            if (c > 0 && fl + 1 < MAX_LINE_TEXT) {
              if ((voted_nl >> (c - 1)) & 1u)
                final_str[fl++] = '\n';
              else if ((voted_spat >> (c - 1)) & 1u)
                final_str[fl++] = ' ';
            }
            if (fl < MAX_LINE_TEXT)
              final_str[fl++] = voted[c];
          }
          final_str[fl] = '\0';
        } else {
          // Chống kẹt kết quả cũ khi lia sang test case mới có chữ chạm mép ROI
          // làm tlen dao động ±1 (vd cột dọc A/B/C/D): sau 2 khung liên tiếp
          // chưa chốt exact-length mà conf TB >= 65% -> đổ luôn khung hiện tại!
          unlocked_streak++;
          float live_conf = conf_sum / (float)n_cls;
          if (unlocked_streak >= 2 && live_conf >= 65.0f) {
            fallback_live = true;
            int fl = 0;
            for (int c = 0; c < tlen; c++) {
              if (c > 0 && fl + 1 < MAX_LINE_TEXT) {
                if ((nlm >> (c - 1)) & 1u)
                  final_str[fl++] = '\n';
                else if ((spat >> (c - 1)) & 1u)
                  final_str[fl++] = ' ';
              }
              if (fl < MAX_LINE_TEXT)
                final_str[fl++] = text[c];
            }
            final_str[fl] = '\0';
          }
        }

        // ===== GIỮ TRẠNG THÁI CŨ NẾU BẰNG CHỨNG MỚI YẾU =====
        // Vị trí đổi nhãn mà chỉ đạt 3/5 phiếu (ngang cơ) -> KHÔNG đổi,
        // chuỗi đứng yên. Muốn đổi phải >= LINE_CHANGE_FRAMES phiếu ở MỌI
        // vị trí khác last_line (hoặc chuỗi khác độ dài = nội dung mới hoàn toàn).
        bool accept = true;
        if (locked && last_line[0]) {
          char prev[MAX_LINE_CHARS + 1] = {0};
          int pl = 0;
          for (int i = 0; last_line[i] && pl < MAX_LINE_CHARS; i++)
            if (last_line[i] != ' ' && last_line[i] != '\n')
              prev[pl++] = last_line[i];
          if (pl == tlen) {
            for (int c = 0; c < tlen; c++)
              if (voted[c] != prev[c] && votes[c] < LINE_CHANGE_FRAMES)
                accept = false;
          }
        }

        if ((locked && accept) || fallback_live) {
          float avg_conf = conf_sum / (float)n_cls;
          int infer_ms = (int)(infer_total_us / 1000);
          int tot_ms = (int)((esp_timer_get_time() - t_frame0) / 1000);
          result_store_write_line(final_str, n_cls, avg_conf, infer_ms, preview);
          tft_update_bar(final_str, avg_conf, infer_ms, tot_ms, false);
          last_detect_us = esp_timer_get_time();
          if (strcmp(last_line, final_str) != 0) {
            printf("=== DAY: \"%s\"  (%d chu, conf TB %.1f%%, infer %dms) ===\n",
                   final_str, n_cls, avg_conf, infer_ms);
#if DEBUG_ASCII_CAMERA
            log_preview_ascii(preview); // in ký tự đầu 28x28 để soi hướng/nét
#endif
            snprintf(last_line, sizeof(last_line), "%s", final_str);
          }
          // Bấm chụp mà đã có 1 khung ổn định -> đóng băng kết quả
          if (s_capture_req) {
            s_capture_req = false;
            s_freeze = true;
            tft_update_bar(final_str, avg_conf, infer_ms, tot_ms, true);
            ESP_LOGI(TAG, "Da chup - dong bang ket qua: \"%s\"", final_str);
          }
        }
      }
      bench_push(t_cap - t_frame0, t_dec - t_cap, t_pre - t_dec,
                 infer_total_us, esp_timer_get_time() - t_frame0);

      vTaskDelay(pdMS_TO_TICKS(LINE_LOOP_DELAY_MS));
      continue;
    }

    // ===================== CHẾ ĐỘ 1 CHỮ (nguyên bản) =====================
    bool has_text = process_single_to_28x28(gray, model_in, preview);
    int64_t t_pre_s = esp_timer_get_time();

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
      int inf_ms_s = (int)(infer_us / 1000);
      int tot_ms_s = (int)((esp_timer_get_time() - t_frame0) / 1000);
      char single_str[2] = {c, '\0'};
      result_store_write(c, conf, inf_ms_s, preview);
      tft_update_bar(single_str, conf, inf_ms_s, tot_ms_s, false);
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
      // Bấm chụp mà đã có 1 kết quả ổn định -> đóng băng
      if (s_capture_req) {
        s_capture_req = false;
        s_freeze = true;
        tft_update_bar(single_str, conf, inf_ms_s, tot_ms_s, true);
        ESP_LOGI(TAG, "Da chup - dong bang ket qua: '%c'", c);
      }
    }
    bench_push(t_cap - t_frame0, t_dec - t_cap, t_pre_s - t_dec,
               infer_us, esp_timer_get_time() - t_frame0);

    vTaskDelay(pdMS_TO_TICKS(250)); // nhịp nhận diện khi có chữ (700 -> 250: nhanh hơn)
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

// ================= CHẾ ĐỘ NHẬN DIỆN + CHỤP (điều khiển từ web) =================
void vision_set_ocr_mode(int mode) {
  if (mode != OCR_MODE_SINGLE && mode != OCR_MODE_LINE)
    return;
  // Luôn cập nhật ngưỡng mực ngay cả khi mode không đổi (cho phép init lần đầu)
  // Tự chọn ngưỡng mực hợp lý cho từng chế độ (vẫn chỉnh tay được sau đó):
  //   1 dòng: 50 cho '1' thon không bị nhầm I/Z/q (test thực tế)
  //   1 chữ : đã kiểm chứng tốt với -> 50
  s_thresh_ink = (mode == OCR_MODE_LINE) ? 50 : 50;

  if (mode == s_ocr_mode)
    return;
  s_ocr_mode = mode;
  s_freeze = false; // đổi chế độ thì bỏ đóng băng luôn
  s_capture_req = false;
  s_line_cache_n = 0; // đổi chế độ -> bỏ cache infer theo ký tự
  result_store_write_none(); // kết quả chế độ cũ không dùng nữa
  ESP_LOGI(TAG, "che do nhan dien = %d (%s), nguong muc = %d", mode,
           mode == OCR_MODE_LINE ? "1 dong nhieu chu" : "1 chu", s_thresh_ink);
}

int vision_get_ocr_mode(void) {
  return s_ocr_mode;
}

void vision_capture_request(void) {
  if (s_freeze)
    return; // đang giữ kết quả cũ rồi, không nhận yêu cầu mới
  s_capture_req = true;
  ESP_LOGI(TAG, "Yeu cau chup: se dong bang sau khung co chu on dinh.");
}

void vision_unfreeze(void) {
  if (s_freeze || s_capture_req)
    ESP_LOGI(TAG, "Chay live tro lai.");
  s_freeze = false;
  s_capture_req = false;
}

bool vision_is_frozen(void) {
  return s_freeze;
}
