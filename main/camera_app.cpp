#include "camera_app.h"

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "img_converters.h" // fmt2rgb888: JPEG -> RGB888

#include "config.h"

static const char *TAG = "CAM";

// Bộ đệm giải mã đã cấp phát (PSRAM)
// Dùng RGB565 (2 byte/px thay vì RGB888 3 byte/px) -> giảm 33% băng thông PSRAM
// và tiết kiệm 76.8 KB PSRAM mỗi khung QVGA.
static uint16_t *s_rgb565 = NULL;
static uint8_t *s_gray = NULL;

// Thống kê chẩn đoán (đếm vội, đủ dùng)
static camera_stats_t s_stats;

// Tinh chinh sensor (mac dinh tu config.h)
static camera_tuning_t s_tuning = {CAM_BRIGHTNESS, CAM_CONTRAST, CAM_SHARPNESS,
                                   CAM_DENOISE, CAM_AE_LEVEL};

static int clamp_i(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

void camera_app_get_tuning(camera_tuning_t *out) {
  if (out)
    *out = s_tuning;
}

void camera_app_set_tuning(const camera_tuning_t *in) {
  if (!in)
    return;
  s_tuning.brightness = clamp_i(in->brightness, -3, 3);
  s_tuning.contrast = clamp_i(in->contrast, -3, 3);
  s_tuning.sharpness = clamp_i(in->sharpness, -3, 3);
  s_tuning.denoise = clamp_i(in->denoise, 0, 8);
  s_tuning.ae_level = clamp_i(in->ae_level, -5, 5);

  sensor_t *s = esp_camera_sensor_get();
  if (!s) {
    ESP_LOGW(TAG, "Chua co sensor de tinh chinh");
    return;
  }
  if (s->set_brightness)
    s->set_brightness(s, s_tuning.brightness);
  if (s->set_contrast)
    s->set_contrast(s, s_tuning.contrast);
  if (s->set_sharpness)
    s->set_sharpness(s, s_tuning.sharpness);
  if (s->set_denoise)
    s->set_denoise(s, s_tuning.denoise);
  if (s->set_ae_level)
    s->set_ae_level(s, s_tuning.ae_level);
  ESP_LOGI(TAG, "Tuning: bri=%d con=%d sharp=%d denoise=%d ae=%d",
           s_tuning.brightness, s_tuning.contrast, s_tuning.sharpness,
           s_tuning.denoise, s_tuning.ae_level);
}

bool camera_app_init(void) {
  camera_config_t config = {}; // <- RẤT QUAN TRỌNG: zero init
  // (chế độ JPEG đọc cả những trường không cần gán như jpeg_buffer_size,
  //  không zero init sẽ bị giá trị rác -> driver xin cấp phát ~500MB -> fail)
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = CAM_XCLK_HZ;

  // Camera xuất JPEG trực tiếp -> stream lên web nguyên bản, không nén lại.
  // Phía nhận diện tự giải mã về ảnh xám.
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_VGA; // 640x480 cho chế độ dòng sắc nét 2x
  config.jpeg_quality = CAM_JPEG_QUALITY;
  config.jpeg_buffer_size = 64 * 1024; // VGA JPEG tối đa 64KB
  config.fb_count = CAM_FB_COUNT;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_LATEST;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "Khoi tao camera that bai: 0x%x", err);
    return false;
  }
  ESP_LOGI(TAG, "Camera OK (JPEG %dx%d, %d frame buffer)", CAM_W, CAM_H, CAM_FB_COUNT);
  camera_app_set_tuning(&s_tuning);
  return true;
}

bool camera_app_alloc_decode_buffers(void) {
  s_rgb565 = (uint16_t *)heap_caps_malloc((size_t)CAM_W * CAM_H * sizeof(uint16_t),
                                          MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  s_gray = (uint8_t *)heap_caps_malloc((size_t)CAM_W * CAM_H,
                                       MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!s_rgb565 || !s_gray) {
    ESP_LOGE(TAG, "Khong cap phat duoc bo dem giai ma JPEG (PSRAM day?)");
    return false;
  }
  return true;
}

uint8_t *camera_app_decode_to_gray(camera_fb_t *fb) {
  if (!fb || !s_rgb565 || !s_gray) {
    return NULL;
  }
  if (fb->width != CAM_W || fb->height != CAM_H) {
    ESP_LOGW(TAG, "Khung %dx%d khac cau hinh %dx%d, bo qua", fb->width,
             fb->height, CAM_W, CAM_H);
    return NULL;
  }
  s_stats.ready = true;
  s_stats.last_len = (int)fb->len;

  if (!jpg2rgb565(fb->buf, fb->len, (uint8_t *)s_rgb565, JPEG_IMAGE_SCALE_0)) {
    ESP_LOGW(TAG, "Giai ma JPEG that bai");
    return NULL;
  }
  // jpg2rgb565 (swap_color_bytes=0) xuất little-endian RGB565 (R5 G6 B5)
  // -> tách kênh + luma nhanh (R + 2G + B) >> 2
  const int n = CAM_W * CAM_H;
  for (int i = 0; i < n; i++) {
    uint16_t px = s_rgb565[i];
    uint32_t r = (px >> 8) & 0xF8u;
    uint32_t g = (px >> 3) & 0xFCu;
    uint32_t b = (px << 3) & 0xF8u;
    s_gray[i] = (uint8_t)((r + (g << 1) + b) >> 2);
  }
  return s_gray;
}

void camera_app_stats(camera_stats_t *out) {
  if (out)
    *out = s_stats;
}

void camera_app_note_fb(bool ok) {
  if (ok)
    s_stats.ready = true;
  if (ok)
    s_stats.fb_ok++;
  else
    s_stats.fb_fail++;
}

void camera_app_apply_sensor_flip(int hmirror, int vflip) {
  sensor_t *s = esp_camera_sensor_get();
  if (!s) {
    ESP_LOGW(TAG, "Chua co sensor de lat anh");
    return;
  }
  s->set_hmirror(s, hmirror);
  s->set_vflip(s, vflip);
  ESP_LOGI(TAG, "Camera sensor flip: hmirror=%d vflip=%d", hmirror, vflip);
}
