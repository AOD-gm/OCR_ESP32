#include "wifi_app.h"

#include <algorithm>
#include <string.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "nvs_flash.h"

#include "config.h"

static const char *TAG = "WIFI";

static SemaphoreHandle_t s_got_ip;
static bool s_sta_done = false;

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id,
                               void *data) {
  (void)arg;
  (void)data;
  if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
    esp_wifi_connect();
  } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
    if (!s_sta_done)
      esp_wifi_connect(); // tự thử lại cho tới khi có IP hoặc timeout
  } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
    s_sta_done = true;

    esp_netif_t *netif = esp_netif_get_handle_from_ifkey("WIFI_STA_DEF");
    if (netif) {
      esp_netif_ip_info_t ip_info;
      if (esp_netif_get_ip_info(netif, &ip_info) == ESP_OK) {
        ESP_LOGI(TAG,
                 "\n=======================================================\n"
                 "   MO TRANG WEB TREN MAY TINH/PHONE CUNG WIFI:\n"
                 "   >>>  http://" IPSTR "  <<<\n"
                 "=======================================================\n",
                 IP2STR(&ip_info.ip));
      }
    }
    xSemaphoreGive(s_got_ip);
  }
}

static bool start_sta_mode(void) {
  esp_netif_create_default_wifi_sta();

  wifi_config_t sta_cfg = {};
  memcpy(sta_cfg.sta.ssid, WIFI_SSID,
         std::min((size_t)strlen(WIFI_SSID), sizeof(sta_cfg.sta.ssid) - 1));
  memcpy(sta_cfg.sta.password, WIFI_PASS,
         std::min((size_t)strlen(WIFI_PASS), sizeof(sta_cfg.sta.password) - 1));
  sta_cfg.sta.threshold.authmode = WIFI_AUTH_OPEN;

  esp_wifi_set_storage(WIFI_STORAGE_RAM);
  esp_wifi_set_mode(WIFI_MODE_STA);
  esp_wifi_set_config(WIFI_IF_STA, &sta_cfg);
  esp_wifi_set_ps(WIFI_PS_NONE); // không tiết kiệm điện -> WiFi thông suốt
  esp_wifi_start();
  return true;
}

static void start_ap_fallback(void) {
  ESP_LOGW(TAG, "Khong ket noi duoc WiFi '%s' trong %dms.",
           WIFI_SSID, WIFI_STA_TIMEOUT_MS);
  ESP_LOGW(TAG, "=> Chuyen sang Hotspot du phong!");

  esp_netif_create_default_wifi_ap();
  esp_wifi_stop();
  esp_wifi_set_mode(WIFI_MODE_AP);

  wifi_config_t ap_cfg = {};
  memcpy(ap_cfg.ap.ssid, AP_SSID, strlen(AP_SSID));
  ap_cfg.ap.ssid_len = (uint8_t)strlen(AP_SSID);
  memcpy(ap_cfg.ap.password, AP_PASS, strlen(AP_PASS));
  ap_cfg.ap.max_connection = 4;
  ap_cfg.ap.authmode = WIFI_AUTH_WPA2_PSK;
  esp_wifi_set_config(WIFI_IF_AP, &ap_cfg);
  esp_wifi_start();

  ESP_LOGW(TAG, ">> Ket noi Hotspot '%s' mat khau '%s'", AP_SSID, AP_PASS);
  ESP_LOGW(TAG, ">> Sau do mo trang:  http://192.168.4.1");
}

bool wifi_app_init(void) {
  esp_err_t err = nvs_flash_init();
  if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    nvs_flash_erase();
    err = nvs_flash_init();
  }
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "NVS that bai: 0x%x", err);
    return false;
  }

  esp_netif_init();
  esp_event_loop_create_default();
  s_got_ip = xSemaphoreCreateBinary();

  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  esp_wifi_init(&cfg);

  esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID,
                                      wifi_event_handler, NULL, NULL);
  esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP,
                                      wifi_event_handler, NULL, NULL);

  start_sta_mode();
  ESP_LOGI(TAG, "Dang ket noi WiFi '%s' ...", WIFI_SSID);

  if (xSemaphoreTake(s_got_ip, pdMS_TO_TICKS(WIFI_STA_TIMEOUT_MS)) == pdTRUE) {
    return true; // IP đã in trong event handler
  }
  start_ap_fallback();
  return true;
}
