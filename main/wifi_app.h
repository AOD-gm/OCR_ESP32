#pragma once

#include <stdbool.h>

/**
 * Kết nối WiFi nhà (20s) -> thất bại thì tự phát Hotspot dự phòng.
 * Địa chỉ IP được in ra serial khi đã xong.
 * Luôn trả true (AP fallback đảm bảo vẫn dùng được), false chỉ khi lỗi nghiêm.
 */
bool wifi_app_init(void);
