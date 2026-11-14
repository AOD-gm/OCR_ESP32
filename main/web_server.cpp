#include "web_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_camera.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "camera_app.h"
#include "config.h"
#include "orient_store.h"
#include "result_store.h"
#include "vision_app.h"
#include "web_page.h"

static const char *TAG = "WEB";

// Thống kê stream để chẩn đoán
static volatile int s_stream_clients = 0;
static volatile uint32_t s_stream_frames = 0;

// ============ GET / : trang web ============
static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html; charset=utf-8");
  return httpd_resp_send(req, INDEX_HTML, HTTPD_RESP_USE_STRLEN);
}

// ============ GET /result : JSON kết quả nhận diện ============
static esp_err_t result_handler(httpd_req_t *req) {
  vision_result_t r = result_store_read();

  char *buf = (char *)malloc(1024);
  if (!buf) {
    httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "no memory");
    return ESP_OK;
  }

  int n;
  if (r.ok) {
    n = snprintf(buf, 1024,
                 "{\"ok\":true,\"pred\":\"%c\",\"conf\":%.1f,\"infer_ms\":%d,"
                 "\"seq\":%lu,\"img\":\"",
                 r.pred, r.conf, r.infer_ms, (unsigned long)r.seq);
  } else {
    n = snprintf(buf, 1024,
                 "{\"ok\":false,\"pred\":\"\",\"conf\":0,\"infer_ms\":0,"
                 "\"seq\":%lu,\"img\":\"",
                 (unsigned long)r.seq);
  }
  if (n < 0 || n + PREVIEW_BYTES + 2 >= 1024) {
    free(buf);
    httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "bad json");
    return ESP_OK;
  }
  memcpy(buf + n, r.img, PREVIEW_BYTES);
  n += PREVIEW_BYTES;
  buf[n++] = '"';
  buf[n++] = '}';

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  httpd_resp_send(req, buf, n);
  free(buf);
  return ESP_OK;
}

// ============ GET /diag : trạng thái hệ thống để soi lỗi ============
static esp_err_t diag_handler(httpd_req_t *req) {
  camera_stats_t c;
  camera_app_stats(&c);
  vision_stats_t v;
  vision_get_stats(&v);

  char buf[384];
  int n = snprintf(buf, sizeof(buf),
                   "{\"cam\":{\"ready\":%s,\"fb_ok\":%lu,\"fb_fail\":%lu,"
                   "\"jpeg_len\":%d},"
                   "\"stream\":{\"clients\":%d,\"frames\":%lu},"
                   "\"vision\":{\"ink_px\":%d,\"cc_area\":%d,\"bbox_w\":%d,"
                   "\"bbox_h\":%d,\"thin\":%d}}",
                   c.ready ? "true" : "false", (unsigned long)c.fb_ok,
                   (unsigned long)c.fb_fail, c.last_len, s_stream_clients,
                   (unsigned long)s_stream_frames, v.ink_px, v.cc_area,
                   v.bbox_w, v.bbox_h, v.thin);

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, buf, (n < 0) ? 0 : n);
}

// ============ GET /orient : xem/đổi hướng ảnh (nút lật trên web) ============
static esp_err_t orient_handler(httpd_req_t *req) {
  // Đọc tham số ?toggle=... nếu có (h / v / r / c)
  size_t qlen = httpd_req_get_url_query_len(req) + 1;
  if (qlen > 1) {
    char *qry = (char *)malloc(qlen);
    char val[8] = {0};
    if (qry && httpd_req_get_url_query_str(req, qry, qlen) == ESP_OK &&
        httpd_query_key_value(qry, "toggle", val, sizeof(val)) == ESP_OK) {
      if (strcmp(val, "h") == 0)
        orient_toggle(1, 0, 0, 0);
      else if (strcmp(val, "v") == 0)
        orient_toggle(0, 1, 0, 0);
      else if (strcmp(val, "r") == 0)
        orient_toggle(0, 0, 1, 0);
      else if (strcmp(val, "c") == 0)
        orient_toggle(0, 0, 0, 1);
    }
    free(qry);
  }

  orient_t o = orient_get();
  char buf[128];
  int n = snprintf(buf, sizeof(buf),
                   "{\"flip_h\":%u,\"flip_v\":%u,\"rot\":%u,"
                   "\"cam_hmirror\":%u,\"cam_vflip\":%u}",
                   o.flip_h, o.flip_v, o.rot, o.cam_hmirror, o.cam_vflip);
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, buf, (n < 0) ? 0 : n);
}

// ============ GET /config : xem/điều chỉnh chế độ + ngưỡng (runtime) ============
// ?mode=0|1   -> 0=viet tay, 1=in tu Word
// ?thin=35    -> ngheur net manh (10..90) (chi dung khi mode=1)
// ?ink=95     -> nguong muc (50..110)
static esp_err_t config_handler(httpd_req_t *req) {
  size_t qlen = httpd_req_get_url_query_len(req) + 1;
  if (qlen > 1) {
    char *qry = (char *)malloc(qlen);
    char val[8] = {0};
    if (qry && httpd_req_get_url_query_str(req, qry, qlen) == ESP_OK) {
      if (httpd_query_key_value(qry, "mode", val, sizeof(val)) == ESP_OK)
        vision_set_mode(atoi(val));
      if (httpd_query_key_value(qry, "thin", val, sizeof(val)) == ESP_OK)
        vision_set_thin_pct(atoi(val));
      if (httpd_query_key_value(qry, "ink", val, sizeof(val)) == ESP_OK)
        vision_set_thresh_ink(atoi(val));
      if (httpd_query_key_value(qry, "hflip", val, sizeof(val)) == ESP_OK)
        vision_set_input_flip_h(atoi(val));
    }
    free(qry);
  }

  char buf[128];
  int n = snprintf(buf, sizeof(buf),
                   "{\"mode\":%d,\"thin_pct\":%d,\"thresh_ink\":%d,\"hflip\":%d}",
                   vision_get_mode(), vision_get_thin_pct(), vision_get_thresh_ink(),
                   vision_get_input_flip_h());
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, buf, (n < 0) ? 0 : n);
}

// ============ GET /stream : camera live MJPEG ============
static esp_err_t stream_handler(httpd_req_t *req) {
  ESP_LOGI(TAG, "Client stream ket noi");
  httpd_resp_set_type(req, "multipart/x-mixed-replace; boundary=frame");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  static const char *TAIL = "\r\n";
  char head[80];
  int c = s_stream_clients;
  s_stream_clients = c + 1;

  esp_err_t res = ESP_OK;
  int sent = 0;
  int64_t t_last = esp_timer_get_time();

  while (res == ESP_OK) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      camera_app_note_fb(false);
      vTaskDelay(pdMS_TO_TICKS(50));
      continue;
    }
    camera_app_note_fb(true);
    uint32_t f = s_stream_frames;
    s_stream_frames = f + 1;

    int hlen =
        snprintf(head, sizeof(head),
                 "--frame\r\nContent-Type: image/jpeg\r\n"
                 "Content-Length: %u\r\n\r\n",
                 (unsigned)fb->len);
    res = httpd_resp_send_chunk(req, head, hlen);
    if (res == ESP_OK)
      res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    if (res == ESP_OK)
      res = httpd_resp_send_chunk(req, TAIL, 2);
    esp_camera_fb_return(fb);

    if (res != ESP_OK)
      break;

    // Báo serial mỗi 100 khung giúp biết stream có chê không
    uint32_t sent_v = sent;
    sent = (int)(sent_v + 1);
    if (sent % 100 == 0) {
      int64_t now = esp_timer_get_time();
      int64_t dt = now - t_last;
      ESP_LOGI(TAG, "Stream: da gui %d khung, trung binh %lld fps", sent,
               (long long)(100000LL * 100 / (dt ? dt : 1)));
      t_last = now;
    }

    vTaskDelay(pdMS_TO_TICKS(1000 / STREAM_FPS));
  }

  int c2 = s_stream_clients;
  s_stream_clients = c2 - 1;
  ESP_LOGI(TAG, "Client stream ngat ket noi (da gui %d khung)", sent);
  return res;
}

void web_server_start(void) {
  // ---- Server chính: trang web + JSON + diag ----
  httpd_config_t main_cfg = HTTPD_DEFAULT_CONFIG();
  main_cfg.server_port = WEB_PORT;
  main_cfg.max_uri_handlers = 8;
  httpd_handle_t main_server = NULL;
  if (httpd_start(&main_server, &main_cfg) == ESP_OK) {
    static const httpd_uri_t u_index = {.uri = "/",
                                        .method = HTTP_GET,
                                        .handler = index_handler,
                                        .user_ctx = NULL};
    static const httpd_uri_t u_result = {.uri = "/result",
                                         .method = HTTP_GET,
                                         .handler = result_handler,
                                         .user_ctx = NULL};
    static const httpd_uri_t u_diag = {.uri = "/diag",
                                       .method = HTTP_GET,
                                       .handler = diag_handler,
                                       .user_ctx = NULL};
    static const httpd_uri_t u_orient = {.uri = "/orient",
                                         .method = HTTP_GET,
                                         .handler = orient_handler,
                                         .user_ctx = NULL};
    static const httpd_uri_t u_config = {.uri = "/config",
                                         .method = HTTP_GET,
                                         .handler = config_handler,
                                         .user_ctx = NULL};
    httpd_register_uri_handler(main_server, &u_index);
    httpd_register_uri_handler(main_server, &u_result);
    httpd_register_uri_handler(main_server, &u_diag);
    httpd_register_uri_handler(main_server, &u_orient);
    httpd_register_uri_handler(main_server, &u_config);
    ESP_LOGI(TAG, "Web chinh: port %d", WEB_PORT);
  } else {
    ESP_LOGE(TAG, "KHOI DONG WEB CHINH THAT BAI!");
  }

  // ---- Server stream riêng ----
  // ctrl_port PHAI KHAC server chính (mặc định cả hai là 32768
  // thì server thứ 2 có thể khởi động fail ầm ầm!)
  httpd_config_t stream_cfg = HTTPD_DEFAULT_CONFIG();
  stream_cfg.server_port = STREAM_PORT;
  stream_cfg.ctrl_port = 32769; // khác ctrl_port mặc định 32768 của server chính
  stream_cfg.stack_size = 8192;
  httpd_handle_t stream_server = NULL;
  if (httpd_start(&stream_server, &stream_cfg) == ESP_OK) {
    static const httpd_uri_t u_stream = {.uri = "/stream",
                                         .method = HTTP_GET,
                                         .handler = stream_handler,
                                         .user_ctx = NULL};
    httpd_register_uri_handler(stream_server, &u_stream);
    ESP_LOGI(TAG, "Stream camera: port %d (~%d fps) - MO TRUC TIEP: "
                  "http://<IP>:%d/stream",
             STREAM_PORT, STREAM_FPS, STREAM_PORT);
  } else {
    ESP_LOGE(TAG, "KHOI DONG STREAM SERVER THAT BAI!");
  }
}
