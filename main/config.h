#pragma once

/**
 * Tập trung toàn bộ thông số cấu hình vào 1 file duy nhất.
 * Cần chỉnh gì sửa ở đây cho nhanh, khỏi mò trong code.
 */

// ===================== WIFI ====================
#define WIFI_SSID "Phung"
#define WIFI_PASS "08081975"
#define WIFI_STA_TIMEOUT_MS 20000
#define AP_SSID "EMNIST-CAM"
#define AP_PASS "12345678"

// ===================== WEB =====================
#define WEB_PORT 80    // trang web + /result
#define STREAM_PORT 81 // /stream camera live
#define STREAM_FPS 10  // tốc độ stream mong muốn

// ===================== CAMERA (XIAO ESP32-S3 Sense / OV3660)
// =====================
#define PWDN_GPIO_NUM -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 15
#define SIOD_GPIO_NUM 4
#define SIOC_GPIO_NUM 5

#define Y9_GPIO_NUM 16
#define Y8_GPIO_NUM 17
#define Y7_GPIO_NUM 18
#define Y6_GPIO_NUM 12
#define Y5_GPIO_NUM 10
#define Y4_GPIO_NUM 8
#define Y3_GPIO_NUM 9
#define Y2_GPIO_NUM 11
#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM 7
#define PCLK_GPIO_NUM 13

#define CAM_XCLK_HZ 20000000
#define CAM_JPEG_QUALITY 12
#define CAM_FB_COUNT 4

// ===================== NHẬN DIỆN =====================
#define CAM_W 320
#define CAM_H 240
#define ROI_SIZE 112   // ô ngắm ở giữa khung (112x112)
#define NUM_CLASSES 47 // số nhãn của model EMNIST Balanced

// Ngưỡng phát hiện có chữ trong ROI
#define MIN_INK_PIXELS 80 // số điểm mực tối thiểu
#define MIN_CHAR_W 8      // bbox chữ tối thiểu
#define MIN_CHAR_H 12
#define TARGET_CHAR_SIZE 20 // co chữ về 20x20 rồi căn giữa 28x28
#define INK_SAFETY_MS 1200  // mất mực bao lâu thì xoá kết quả (chống nhấp nháy)

// Thuật toán "ôm sát chữ" (port từ script Python đã kiểm chứng với chữ B):
//  1) bg = max-filter cỡ BG_DILATE + blur cỡ BG_BLUR  (khử bóng, nhạt lưới)
//  2) norm = 255 - raw/bg*255;  norm >= THRESH_INK -> mực
//  3) erode 2x2 rồi dilate 3x3 x2 (bẻ gãy chỗ chữ dính lưới, rồi lành lại nét)
//  4) chỉ giữ connected component lớn nhất (chữ), vạch lưới rời rạc bị bỏ
#define BG_DILATE 19  // cỡ max-filter nền (px) - giống kịch bản 19x19
#define BG_BLUR 21    // cỡ mượt nền (px, số lẻ) - thay medianBlur(21)
#define THRESH_INK 95 // mực bút bi > 95, đường kẻ mờ < ~70 sẽ bị cắt mất

#define DEBUG_ASCII_CAMERA 1 // 1 = lúc kết quả đổi, in ảnh 28x28 + thống kê ra serial

// Chống nhấp nháy + thích ứng nét mảnh (chữ in từ Word nét rất mảnh):
// Ngưỡng tự động phát hiện nét mảnh (chữ in từ Word): nếu sau erode còn
// < THIN_STROKE_PCT% mực thô -> coi là nét mảnh, bỏ qua erode/dilate.
#define THIN_STROKE_PCT_DEFAULT 35  // giá trị ban đầu (có thể đổi trên web)
#define THIN_STROKE_PCT_MIN 10
#define THIN_STROKE_PCT_MAX 90
#define PRED_STABLE_FRAMES 3        // nhãn phải xuất hiện n lần trong cửa sổ khung mới đổ ra web
#define PRED_STABLE_WINDOW 6        // kích thước cửa sổ đếm (không cần liên tiếp)

// Chế độ xử lý nét (chọn tại runtime qua web):
//   0 = VIẾT TAY (mặc định): bỏ qua erode/dilate, dùng mask thô sau ngưỡng
//   1 = IN TỪ WORD: tự động phát hiện nét mảnh -> có thể bỏ qua erode/dilate
#define VISION_MODE_DEFAULT 0
#define VISION_MODE_HANDWRITTEN 0
#define VISION_MODE_PRINTED 1

// Lật ngang ảnh đầu vào TRƯỚC tiền xử lý (đã kiểm chứng: chữ viết tay cần lật)
#define CAM_INPUT_FLIP_H_DEFAULT 1

// Ngưỡng mực nhận dạng (runtime, có thể điều chỉnh trên web)
// 95 = vừa vặn bút bi đậm; giảm xuống ~75-85 để bắt nét viết tay nhạt
#define THRESH_INK_DEFAULT 50  // nét viết tay nhạt (đã thử trên máy)
#define THRESH_INK_MIN 50
#define THRESH_INK_MAX 110

// ===================== HƯỚNG ẢNH (QUAN TRỌNG!) =====================
// Nếu chữ trong ô 28x28 trên web bị LẬT/XOAY so với chữ bạn viết,
// bấm nút "lật/xoay" trong panel 🔍 debug trên web cho tới khi đúng,
// rồi ghi các giá trị này cho khớp (giữ vĩnh viễn qua lần reset sau):
#define MODEL_FLIP_H 0   // lật ngang ảnh 28x28 đưa vào model
#define MODEL_FLIP_V 0   // lật dọc ảnh 28x28 đưa vào model
#define MODEL_ROT 0      // 0=không, 1=90° phải, 2=180°, 3=90° trái
#define CAM_HMIRROR 0    // lật ngang toàn khung camera (cả stream)
#define CAM_VFLIP 0      // lật dọc toàn khung camera (cả stream)
