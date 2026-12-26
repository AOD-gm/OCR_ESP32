// ============ EMNIST OCR - ESP32-S3 ============
// File entry point: chỉ điều phối thứ tự khởi tạo, không chứa logic.
//
// Kiến trúc (mỗi file 1 module, dễ tìm lỗi):
//   config.h       - mọi thông số cấu hình (WiFi, chân camera, ngưỡng...)
//   wifi_app       - kết nối WiFi, fallback Hotspot
//   camera_app     - camera JPEG + bộ đệm giải mã ảnh xám
//   vision_app     - engine TFLite + preprocessing + task nhận diện
//   result_store   - kết quả nhận diện dùng chung (mutex)
//   web_server     - 2 HTTP server: trang web/JSON (80) + stream MJPEG (81)
//   web_page.h     - nội dung trang web

#include "esp_log.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "camera_app.h"
#include "orient_store.h"
#include "result_store.h"
#include "tft_app.h"
#include "vision_app.h"
#include "web_server.h"
#include "wifi_app.h"

static const char *TAG = "APP";

// In free heap nội bộ + PSRAM sau mỗi bước khởi tạo (chẩn đoán hết RAM)
static void log_heap(const char *step) {
  ESP_LOGI(TAG, "[%s] free internal=%u total=%u", step,
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)esp_get_free_heap_size());
}

extern "C" void app_main(void) {
  ESP_LOGI(TAG, "=== EMNIST OCR - ESP32-S3 (TinyML) ===");
  log_heap("boot");

  // 1. WiFi (khong ket noi duoc tu dong bat Hotspot)
  wifi_app_init();
  log_heap("wifi");

  // 2. Camera (JPEG 320x240)
  if (!camera_app_init()) {
    ESP_LOGE(TAG, "Dung chuong trinh do loi camera!");
    return;
  }
  if (!camera_app_alloc_decode_buffers()) {
    ESP_LOGE(TAG, "Het PSRAM cho bo giai ma JPEG!");
    return;
  }
  log_heap("camera");

  // 3. Engine TFLite Micro
  if (!vision_app_init()) {
    ESP_LOGE(TAG, "Khong khoi tao duoc model!");
    return;
  }
  log_heap("vision_init");

  // 4. Kho kết quả dùng chung giữa vision_task và web server
  if (!result_store_init()) {
    ESP_LOGE(TAG, "Het RAM cho result_store!");
    return;
  }

  // 4.5. Hướng ảnh mặc định trong config.h (đổi được bằng nút trên web)
  orient_store_init();

  // 4.6. Màn hình TFT ILI9341 (chạy offline qua SPI, lỗi vẫn tiếp tục chạy)
  tft_app_init();
  log_heap("tft_init");

  // 5. Web server: trang web + JSON (80), stream camera (81)
  web_server_start();
  log_heap("web_server");

  // 6. Task nhận diện trên core 1 (web + WiFi ở core 0)
  if (pdPASS != xTaskCreatePinnedToCore(vision_task, "vision", 10240, NULL, 5,
                                        NULL, 1)) {
    ESP_LOGE(TAG, "Khong tao duoc vision_task!");
    return;
  }
  log_heap("vision_task");

  ESP_LOGI(TAG, "Da chay! Viet chu vao khung net dut tren trang web.");
  vTaskDelete(NULL);
}
