#include "camera_app.h"

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "img_converters.h" // fmt2rgb888: JPEG -> RGB888

#include "config.h"

static const char *TAG = "CAM";

// Bộ đệm giải mã đã cấp phát (PSRAM)
static uint8_t *s_rgb888 = NULL;
static uint8_t *s_gray = NULL;

// Thống kê chẩn đoán (đếm vội, đủ dùng)
static camera_stats_t s_stats;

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
  config.frame_size = FRAMESIZE_QVGA; // 320x240
  config.jpeg_quality = CAM_JPEG_QUALITY;
  config.jpeg_buffer_size = 32 * 1024; // 1 khung JPEG tối đa (nền tối to hơn)
  config.fb_count = CAM_FB_COUNT;      // stream + nhận diện chạy song song
  config.fb_location = CAMERA_FB_IN_PSRAM; // Lưu trong 8MB PSRAM (4 x 32KB)
  config.grab_mode = CAMERA_GRAB_LATEST;   // Luôn lấy khung mới nhất

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "Khoi tao camera that bai: 0x%x", err);
    return false;
  }
  ESP_LOGI(TAG, "Camera OK (JPEG 320x240, %d frame buffer)", CAM_FB_COUNT);
  return true;
}

bool camera_app_alloc_decode_buffers(void) {
  s_rgb888 = (uint8_t *)heap_caps_malloc((size_t)CAM_W * CAM_H * 3,
                                         MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  s_gray = (uint8_t *)heap_caps_malloc((size_t)CAM_W * CAM_H,
                                       MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!s_rgb888 || !s_gray) {
    ESP_LOGE(TAG, "Khong cap phat duoc bo dem giai ma JPEG (PSRAM day?)");
    return false;
  }
  return true;
}

uint8_t *camera_app_decode_to_gray(camera_fb_t *fb) {
  if (!fb || !s_rgb888 || !s_gray) {
    return NULL;
  }
  if (fb->width != CAM_W || fb->height != CAM_H) {
    ESP_LOGW(TAG, "Khung %dx%d khac cau hinh %dx%d, bo qua", fb->width,
             fb->height, CAM_W, CAM_H);
    return NULL;
  }
  s_stats.ready = true;
  s_stats.last_len = (int)fb->len;

  if (!fmt2rgb888(fb->buf, fb->len, fb->format, s_rgb888)) {
    ESP_LOGW(TAG, "Giai ma JPEG that bai");
    return NULL;
  }
  for (int i = 0; i < CAM_W * CAM_H; i++) {
    s_gray[i] = (uint8_t)(((int)s_rgb888[i * 3] + s_rgb888[i * 3 + 1] +
                           s_rgb888[i * 3 + 2]) /
                          3);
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
