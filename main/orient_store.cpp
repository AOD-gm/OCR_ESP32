#include "orient_store.h"

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#include "camera_app.h"
#include "config.h"

static orient_t s_orient;
static SemaphoreHandle_t s_mux;

static void apply_to_sensor(const orient_t *o) {
  camera_app_apply_sensor_flip(o->cam_hmirror, o->cam_vflip);
}

void orient_store_init(void) {
  s_orient.flip_h = MODEL_FLIP_H;
  s_orient.flip_v = MODEL_FLIP_V;
  s_orient.rot = MODEL_ROT;
  s_orient.cam_hmirror = CAM_HMIRROR;
  s_orient.cam_vflip = CAM_VFLIP;
  s_mux = xSemaphoreCreateMutex();
  apply_to_sensor(&s_orient);
}

orient_t orient_get(void) {
  orient_t o = {};
  if (s_mux) {
    xSemaphoreTake(s_mux, portMAX_DELAY);
    o = s_orient;
    xSemaphoreGive(s_mux);
  }
  return o;
}

void orient_set(const orient_t *o) {
  if (!o || !s_mux)
    return;
  xSemaphoreTake(s_mux, portMAX_DELAY);
  s_orient = *o;
  apply_to_sensor(&s_orient);
  xSemaphoreGive(s_mux);
}

void orient_toggle(uint8_t flip_h_delta, uint8_t flip_v_delta, uint8_t rot_plus,
                   uint8_t cam_flip_pair) {
  if (!s_mux)
    return;
  xSemaphoreTake(s_mux, portMAX_DELAY);
  if (flip_h_delta)
    s_orient.flip_h ^= 1;
  if (flip_v_delta)
    s_orient.flip_v ^= 1;
  if (rot_plus)
    s_orient.rot = (s_orient.rot + 1) & 3;
  if (cam_flip_pair) {
    s_orient.cam_hmirror ^= 1;
    s_orient.cam_vflip ^= 1;
  }
  apply_to_sensor(&s_orient);
  xSemaphoreGive(s_mux);
}
