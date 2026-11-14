#pragma once

#include <stdint.h>

/**
 * Web server gồm 2 cổng:
 *   80: "/" (trang web) và "/result" (kết quả nhận diện dạng JSON)
 *   81: "/stream" camera live dạng MJPEG
 */
void web_server_start(void);
