#pragma once

/**
 * Tập trung toàn bộ thông số cấu hình vào 1 file duy nhất.
 * Cần chỉnh gì sửa ở đây cho nhanh, khỏi mò trong code.
 */

// ===================== WIFI ====================
#define WIFI_SSID "Shiori Coffee"
#define WIFI_PASS ""
#define WIFI_STA_TIMEOUT_MS 5000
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
#define CAM_FB_COUNT 3

// Tinh chinh sensor OV3660 (co the doi runtime qua GET /cam?...)
// brightness/contrast/sharpness: -3..3 ; denoise: 0..8 ; ae_level: -5..5
#define CAM_BRIGHTNESS 1
#define CAM_CONTRAST 1
#define CAM_SHARPNESS 2
#define CAM_DENOISE 0
#define CAM_AE_LEVEL 1

// ===================== NHẬN DIỆN =====================
// Nâng lên VGA 640x480 để chế độ dòng có độ phân giải gấp 2x (cụm dài 16-32 ký tự rõ nét).
// Màn TFT 320x240 tự co ảnh nguồn xuống khi vẽ preview.
#define CAM_W 640
#define CAM_H 480
#define ROI_SIZE 224   // ô ngắm giữa khung cho chế độ 1 chữ (224x224 = cùng góc nhìn QVGA 112)
#define NUM_CLASSES 47 // số nhãn của model EMNIST Balanced

// ===================== CHẾ ĐỘ NHẬN DIỆN =====================
// 0 = 1 chữ   : ô vuông ROI_SIZE ở giữa khung (chế độ gốc, giữ nguyên)
// 1 = 1 dòng  : dải ROI ngang -> tách từng ký tự (CC) -> lắp chuỗi
#define OCR_MODE_SINGLE 0
#define OCR_MODE_LINE 1
#define OCR_MODE_DEFAULT OCR_MODE_LINE // mặc định: nhận diện 1 dòng nhiều chữ

// Dải ROI ĐA DÒNG cho VGA 640x480 (608x240 = nửa màn hình, chứa 3-5 dòng hoặc cột dọc A/B/C/D)
#define LINE_ROI_X 16
#define LINE_ROI_Y 120
#define LINE_ROI_W 608
#define LINE_ROI_H 240

// Tách chữ trong dải (chế độ 1 dòng, đã scale theo VGA 640x480):
#define MAX_LINE_CHARS 32      // tối đa ký tự chuỗi 1 dòng
#define MAX_LINE_TEXT 64       // bộ đệm chuỗi hiển thị (gồm cả space & '\n', khỏi cắt mất chữ cuối)
#define MAX_LINE_COMPS 64      // tối đa nhóm ký tự xét mỗi khung
#define MAX_ALL_CC 256         // tối đa connected component thu thập được
#define LINE_MERGE_OVLP_PCT 40 // chồng ngang >= 40% bề rộng bé hơn...
#define LINE_MERGE_VGAP 18     // ...và khoảng cách dọc <= 18px -> gộp (chấm trên i)
#define LINE_MIN_COMP_AREA 45  // tăng nhẹ 30 -> 45 để lọc mảnh đứt của chữ nét mảnh
#define LINE_MIN_H_PCT 35      // giữ chữ thường, loại hạt/gạch nhỏ ở rìa
#define LINE_MAX_H_PCT 280     // nới lên 280% để chữ hoa cao (D trong Dat) & chữ f/g/h không bị loại khi nhiều chữ thường nhỏ kéo median xuống!
// Dấu cách: tách rõ cụm sát nhau như DEP TRAI
#define LINE_SPACE_GAP_PCT 78
#define LINE_SPACE_GAP_MIN 10
#define LINE_STABLE_FRAMES 2   // chốt nhanh (2/3) cho phản hồi mượt hơn
#define LINE_STABLE_WINDOW 3
// Chống nhấp nháy mức VỊ TRÍ: 2/3 phiếu là đổi ngay khi chuyển câu/test case mới
#define LINE_CHANGE_FRAMES 2
#define LINE_LOOP_DELAY_MS 10  // nhịp vòng nhận diện (gần như không chờ thêm)
// Cache kết quả infer theo từng vị trí ký tự: chữ đứng yên thì dùng lại nhãn,
// chỉ chạy lại model khi crop 28x28 thay đổi. Ngưỡng lệch trung bình (0..255)
// giữa crop mới và crop cũ để coi là "không đổi" (chống rung 1-2 pixel).
#define LINE_INFER_CACHE_MAD 6

// Ngưỡng phát hiện có chữ trong ROI (scale theo VGA 640x480)
#define MIN_INK_PIXELS 160 // số điểm mực tối thiểu ở VGA
#define MIN_CHAR_W 10      // chấp nhận I, 1, l, t trong chuỗi dài
#define MIN_CHAR_H 16      // chấp nhận chữ nhỏ & chữ thường (a,e,n,r)
#define TARGET_CHAR_SIZE 22 // co chữ về 22x22 rồi căn giữa 28x28 (khớp lúc train)
#define INK_SAFETY_MS 1200  // mất mực bao lâu thì xoá kết quả (chống nhấp nháy)

// Thuật toán "ôm sát chữ" (port từ script Python đã kiểm chứng với chữ B):
//  1) bg = max-filter cỡ BG_DILATE + blur cỡ BG_BLUR  (khử bóng, nhạt lưới)
//  2) norm = 255 - raw/bg*255;  norm >= THRESH_INK -> mực
//  3) erode 2x2 rồi dilate 3x3 x2 (bẻ gãy chỗ chữ dính lưới, rồi lành lại nét)
//  4) chỉ giữ connected component lớn nhất (chữ), vạch lưới rời rạc bị bỏ
#define BG_DILATE 19  // cỡ max-filter nền (px) - giống kịch bản 19x19
#define BG_BLUR 21    // cỡ mượt nền (px, số lẻ) - thay medianBlur(21)
#define THRESH_INK 95 // mực bút bi > 95, đường kẻ mờ < ~70 sẽ bị cắt mất

#define DEBUG_ASCII_CAMERA 0 // 0 = tắt in ASCII 28x28 để khỏi nghẽn UART/giảm tốc

// Chống nhấp nháy + thích ứng nét mảnh (chữ in từ Word nét rất mảnh):
// Ngưỡng tự động phát hiện nét mảnh (chữ in từ Word): nếu sau erode còn
// < THIN_STROKE_PCT% mực thô -> coi là nét mảnh, bỏ qua erode/dilate.
#define THIN_STROKE_PCT_DEFAULT 35  // giá trị ban đầu (có thể đổi trên web)
#define THIN_STROKE_PCT_MIN 10
#define THIN_STROKE_PCT_MAX 90
#define PRED_STABLE_FRAMES 3        // nhãn phải xuất hiện n lần trong cửa sổ khung mới đổ ra web
#define PRED_STABLE_WINDOW 6        // kích thước cửa sổ đếm (không cần liên tiếp)

// Chế độ xử lý nét (chọn tại runtime qua web):
//   0 = VIẾT TAY (mặc định): 1 chữ -> nét dày: erode 2x2 + dilate x2;
//       nét mỏng (erode giữ < 55% mực): bỏ erode, chỉ dilate x2 cho liền nét
//   1 = IN TỪ WORD: tự động phát hiện nét mảnh -> có thể bỏ qua erode/dilate
#define VISION_MODE_DEFAULT 0
#define VISION_MODE_HANDWRITTEN 0
#define VISION_MODE_PRINTED 1
#define HANDWRITTEN_THICK_PCT 55 // sau erode >= 55% muc -> coi la net day

// Lật ngang ảnh đầu vào TRƯỚC tiền xử lý.
// Camera XIAO Sense cho ảnh KHÔNG bị lật ngược (stream đúng chiều), nên để 0.
// (Nếu stream trên web bị lật ngược, bật nút "lật đầu vào" trên web.)
#define CAM_INPUT_FLIP_H_DEFAULT 0

// Ngưỡng mực nhận dạng (runtime, có thể điều chỉnh trên web)
// 75 = nét đậm vừa (mặc định); hạ ~50-60 nếu nét nhạt, lên ~85 nếu nền tối
// (chế độ dòng tự đặt 75, chế độ 1 chữ tự đặt 50 khi chuyển - xem vision_set_ocr_mode)
#define THRESH_INK_DEFAULT 75
#define THRESH_INK_MIN 50
#define THRESH_INK_MAX 110

// ===================== HƯỚNG ẢNH (QUAN TRỌNG!) =====================
// Nếu chữ trong ô 28x28 trên web bị LẬT/XOAY so với chữ bạn viết,
// bấm nút "lật/xoay" trong panel 🔍 debug trên web cho tới khi đúng,
// rồi ghi các giá trị này cho khớp (giữ vĩnh viễn qua lần reset sau):
// Model mới (char_S/M/L & TanDat) được train trên ảnh EMNIST CHỮ ĐỨNG (upright = raw^T).
// Do đó không xoay/lật thêm khi đưa vào model (rot=0, flip_h=0, flip_v=0).
#define MODEL_FLIP_H 0   // lật ngang ảnh 28x28 đưa vào model
#define MODEL_FLIP_V 0   // lật dọc ảnh 28x28 đưa vào model
#define MODEL_ROT 0      // 0=không, 1=90° phải, 2=180°, 3=90° trái
#define CAM_HMIRROR 1    // giữ nguyên (đã đúng thứ tự A B C trái->phải)
#define CAM_VFLIP 0      // tắt lật dọc (sửa ngược trên-dưới A thành V)

// ===================== MÀN HÌNH TFT ILI9341 3.2" (SPI2, OFFLINE) =====================
// Board: ESP32-S3-N16R8-CAM (không cắm thẻ nhớ SD khi dùng 39/40/41/42)
// Cắm đúng theo màu dây thực tế trên board (không cần đổi lại dây):
//   TFT SDI (xám) -> 40 | TFT SCL (tím) -> 41 | TFT CS (nâu) -> 39 | TFT D/C (xanh) -> 42
#define TFT_ENABLE 1
#define TFT_PIN_SCLK 41  // TFT SCL (tím)
#define TFT_PIN_MOSI 40  // TFT SDI (xám)
#define TFT_PIN_CS 39    // TFT CS  (nâu)
#define TFT_PIN_DC 42    // TFT D/C (xanh dương)
#define TFT_PIN_BLK 21   // TFT BLK (đang nối breadboard chung để luôn sáng)
#define TFT_PIN_RST -1   // cổng SPI DevEBox không có RST -> dùng SWRESET
#define TFT_SPI_HZ (40 * 1000 * 1000) // 40MHz mượt (~24ms/khung preview 320x168)
#define TFT_MADCTL 0xE8  // Landscape 320x240, BGR, MX=1+MY=1 (sửa ngược dọc UI & chữ)
#define TFT_PREVIEW_H 156 // chiều cao preview (84px dưới cho kết quả đa dòng 3-4 hàng)
#define TFT_PREVIEW_INTERVAL_MS 0 // vẽ preview ngay sau mỗi khung (không chờ thêm)
