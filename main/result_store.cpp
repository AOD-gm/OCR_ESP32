#include "result_store.h"

#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

static vision_result_t s_result;
static SemaphoreHandle_t s_mux;

bool result_store_init(void) {
  s_mux = xSemaphoreCreateMutex();
  return s_mux != NULL;
}

void result_store_write(char pred, float conf, int infer_ms, const char *img) {
  if (!s_mux)
    return;
  xSemaphoreTake(s_mux, portMAX_DELAY);
  s_result.ok = true;
  s_result.pred = pred;
  s_result.conf = conf;
  s_result.infer_ms = infer_ms;
  s_result.seq++;
  if (img)
    memcpy(s_result.img, img, PREVIEW_BYTES);
  xSemaphoreGive(s_mux);
}

void result_store_write_none(void) {
  if (!s_mux)
    return;
  xSemaphoreTake(s_mux, portMAX_DELAY);
  s_result.ok = false;
  xSemaphoreGive(s_mux);
}

vision_result_t result_store_read(void) {
  vision_result_t copy = {};
  if (s_mux) {
    xSemaphoreTake(s_mux, portMAX_DELAY);
    copy = s_result;
    xSemaphoreGive(s_mux);
  }
  return copy;
}
