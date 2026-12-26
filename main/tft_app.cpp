#include "tft_app.h"

#include <stdio.h>
#include <string.h>

#include "driver/gpio.h"
#include "driver/spi_master.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "config.h"

#ifndef TFT_ENABLE
#define TFT_ENABLE 1
#endif

// Mặc định khớp board ESP32-S3-N16R8-CAM (header phải: 40,41,42,39,21)
#ifndef TFT_PIN_SCLK
#define TFT_PIN_SCLK 40
#endif
#ifndef TFT_PIN_MOSI
#define TFT_PIN_MOSI 41
#endif
#ifndef TFT_PIN_CS
#define TFT_PIN_CS 42
#endif
#ifndef TFT_PIN_DC
#define TFT_PIN_DC 39
#endif
#ifndef TFT_PIN_BLK
#define TFT_PIN_BLK 21
#endif
#ifndef TFT_PIN_RST
#define TFT_PIN_RST -1
#endif
#ifndef TFT_SPI_HZ
#define TFT_SPI_HZ (40 * 1000 * 1000)
#endif
#ifndef TFT_MADCTL
#define TFT_MADCTL 0x28 // Landscape 320x240, BGR
#endif

static const char *TAG = "TFT";

static spi_device_handle_t s_spi = NULL;
static uint16_t *s_linebuf = NULL; // DMA buffer trong SRAM nội (320 x 8 px)
static bool s_ready = false;
static constexpr int kChunkRows = 8;

// RGB565 helper (byte-swapped big-endian cho ILI9341)
static inline uint16_t rgb565_be(uint8_t r, uint8_t g, uint8_t b) {
  uint16_t c = (uint16_t)(((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3));
  return (uint16_t)((c >> 8) | (c << 8));
}

static inline uint16_t gray565_be(uint8_t v) {
  return rgb565_be(v, v, v);
}

// Bảng màu
static const uint16_t COL_BG      = 0x0808; // xám xanh rất tối
static const uint16_t COL_PANEL   = 0x8410; // viền xám
static const uint16_t COL_WHITE   = 0xFFFF;
static const uint16_t COL_GREEN   = 0xE007; // #00FF00 (BE)
static const uint16_t COL_YELLOW  = 0xE0FF; // #FFFF00 (BE)
static const uint16_t COL_CYAN    = 0xFF07; // #00FFFF (BE)
static const uint16_t COL_ORANGE  = 0x20FD; // cam (BE)

// ===================== Font 5x7 ASCII (0x20..0x7E) =====================
static const uint8_t FONT5X7[][5] = {
    {0x00,0x00,0x00,0x00,0x00}, // ' '
    {0x00,0x00,0x5F,0x00,0x00}, // '!'
    {0x00,0x07,0x00,0x07,0x00}, // '"'
    {0x14,0x7F,0x14,0x7F,0x14}, // '#'
    {0x24,0x2A,0x7F,0x2A,0x12}, // '$'
    {0x23,0x13,0x08,0x64,0x62}, // '%'
    {0x36,0x49,0x55,0x22,0x50}, // '&'
    {0x00,0x05,0x03,0x00,0x00}, // '''
    {0x00,0x1C,0x22,0x41,0x00}, // '('
    {0x00,0x41,0x22,0x1C,0x00}, // ')'
    {0x14,0x08,0x3E,0x08,0x14}, // '*'
    {0x08,0x08,0x3E,0x08,0x08}, // '+'
    {0x00,0x50,0x30,0x00,0x00}, // ','
    {0x08,0x08,0x08,0x08,0x08}, // '-'
    {0x00,0x60,0x60,0x00,0x00}, // '.'
    {0x20,0x10,0x08,0x04,0x02}, // '/'
    {0x3E,0x51,0x49,0x45,0x3E}, // '0'
    {0x00,0x42,0x7F,0x40,0x00}, // '1'
    {0x42,0x61,0x51,0x49,0x46}, // '2'
    {0x21,0x41,0x45,0x4B,0x31}, // '3'
    {0x18,0x14,0x12,0x7F,0x10}, // '4'
    {0x27,0x45,0x45,0x45,0x39}, // '5'
    {0x3C,0x4A,0x49,0x49,0x30}, // '6'
    {0x01,0x71,0x09,0x05,0x03}, // '7'
    {0x36,0x49,0x49,0x49,0x36}, // '8'
    {0x06,0x49,0x49,0x29,0x1E}, // '9'
    {0x00,0x36,0x36,0x00,0x00}, // ':'
    {0x00,0x56,0x36,0x00,0x00}, // ';'
    {0x08,0x14,0x22,0x41,0x00}, // '<'
    {0x14,0x14,0x14,0x14,0x14}, // '='
    {0x00,0x41,0x22,0x14,0x08}, // '>'
    {0x02,0x01,0x51,0x09,0x06}, // '?'
    {0x32,0x49,0x79,0x41,0x3E}, // '@'
    {0x7E,0x11,0x11,0x11,0x7E}, // 'A'
    {0x7F,0x49,0x49,0x49,0x36}, // 'B'
    {0x3E,0x41,0x41,0x41,0x22}, // 'C'
    {0x7F,0x41,0x41,0x22,0x1C}, // 'D'
    {0x7F,0x49,0x49,0x49,0x41}, // 'E'
    {0x7F,0x09,0x09,0x09,0x01}, // 'F'
    {0x3E,0x41,0x49,0x49,0x7A}, // 'G'
    {0x7F,0x08,0x08,0x08,0x7F}, // 'H'
    {0x00,0x41,0x7F,0x41,0x00}, // 'I'
    {0x20,0x40,0x41,0x3F,0x01}, // 'J'
    {0x7F,0x08,0x14,0x22,0x41}, // 'K'
    {0x7F,0x40,0x40,0x40,0x40}, // 'L'
    {0x7F,0x02,0x0C,0x02,0x7F}, // 'M'
    {0x7F,0x04,0x08,0x10,0x7F}, // 'N'
    {0x3E,0x41,0x41,0x41,0x3E}, // 'O'
    {0x7F,0x09,0x09,0x09,0x06}, // 'P'
    {0x3E,0x41,0x51,0x21,0x5E}, // 'Q'
    {0x7F,0x09,0x19,0x29,0x46}, // 'R'
    {0x46,0x49,0x49,0x49,0x31}, // 'S'
    {0x01,0x01,0x7F,0x01,0x01}, // 'T'
    {0x3F,0x40,0x40,0x40,0x3F}, // 'U'
    {0x1F,0x20,0x40,0x20,0x1F}, // 'V'
    {0x3F,0x40,0x38,0x40,0x3F}, // 'W'
    {0x63,0x14,0x08,0x14,0x63}, // 'X'
    {0x07,0x08,0x70,0x08,0x07}, // 'Y'
    {0x61,0x51,0x49,0x45,0x43}, // 'Z'
    {0x00,0x7F,0x41,0x41,0x00}, // '['
    {0x02,0x04,0x08,0x10,0x20}, // '\'
    {0x00,0x41,0x41,0x7F,0x00}, // ']'
    {0x04,0x02,0x01,0x02,0x04}, // '^'
    {0x40,0x40,0x40,0x40,0x40}, // '_'
    {0x00,0x01,0x02,0x04,0x00}, // '`'
    {0x20,0x54,0x54,0x54,0x78}, // 'a'
    {0x7F,0x48,0x44,0x44,0x38}, // 'b'
    {0x38,0x44,0x44,0x44,0x20}, // 'c'
    {0x38,0x44,0x44,0x48,0x7F}, // 'd'
    {0x38,0x54,0x54,0x54,0x18}, // 'e'
    {0x08,0x7E,0x09,0x01,0x02}, // 'f'
    {0x0C,0x52,0x52,0x52,0x3E}, // 'g'
    {0x7F,0x08,0x04,0x04,0x78}, // 'h'
    {0x00,0x44,0x7D,0x40,0x00}, // 'i'
    {0x20,0x40,0x44,0x3D,0x00}, // 'j'
    {0x7F,0x10,0x28,0x44,0x00}, // 'k'
    {0x00,0x41,0x7F,0x40,0x00}, // 'l'
    {0x7C,0x04,0x18,0x04,0x78}, // 'm'
    {0x7C,0x08,0x04,0x04,0x78}, // 'n'
    {0x38,0x44,0x44,0x44,0x38}, // 'o'
    {0x7C,0x14,0x14,0x14,0x08}, // 'p'
    {0x08,0x14,0x14,0x18,0x7C}, // 'q'
    {0x7C,0x08,0x04,0x04,0x08}, // 'r'
    {0x48,0x54,0x54,0x54,0x20}, // 's'
    {0x04,0x3F,0x44,0x40,0x20}, // 't'
    {0x3C,0x40,0x40,0x20,0x7C}, // 'u'
    {0x1C,0x20,0x40,0x20,0x1C}, // 'v'
    {0x3C,0x40,0x30,0x40,0x3C}, // 'w'
    {0x44,0x28,0x10,0x28,0x44}, // 'x'
    {0x0C,0x50,0x50,0x50,0x3C}, // 'y'
    {0x44,0x64,0x54,0x4C,0x44}, // 'z'
    {0x00,0x08,0x36,0x41,0x00}, // '{'
    {0x00,0x00,0x7F,0x00,0x00}, // '|'
    {0x00,0x41,0x36,0x08,0x00}, // '}'
    {0x08,0x04,0x08,0x10,0x08}, // '~'
};

// ===================== Low-level SPI =====================
static inline void cs_set(int level) {
  gpio_set_level((gpio_num_t)TFT_PIN_CS, level);
}

static void dc_set(int level) {
  gpio_set_level((gpio_num_t)TFT_PIN_DC, level);
}

static void spi_write_bytes(const uint8_t *data, size_t len) {
  if (!len || !s_spi)
    return;
  spi_transaction_t t = {};
  t.length = len * 8;
  t.tx_buffer = data;
  spi_device_polling_transmit(s_spi, &t);
}

static void lcd_cmd(uint8_t cmd) {
  cs_set(0);
  dc_set(0);
  spi_write_bytes(&cmd, 1);
  cs_set(1);
}

static void lcd_data(const uint8_t *data, size_t len) {
  if (!len)
    return;
  cs_set(0);
  dc_set(1);
  spi_write_bytes(data, len);
  cs_set(1);
}

static void lcd_data_u8(uint8_t v) {
  lcd_data(&v, 1);
}

static void lcd_set_window(int x0, int y0, int x1, int y1) {
  uint8_t col[4] = {(uint8_t)(x0 >> 8), (uint8_t)(x0 & 0xFF),
                    (uint8_t)(x1 >> 8), (uint8_t)(x1 & 0xFF)};
  uint8_t row[4] = {(uint8_t)(y0 >> 8), (uint8_t)(y0 & 0xFF),
                    (uint8_t)(y1 >> 8), (uint8_t)(y1 & 0xFF)};
  lcd_cmd(0x2A);
  lcd_data(col, 4);
  lcd_cmd(0x2B);
  lcd_data(row, 4);
  lcd_cmd(0x2C);
}

static void spi_write_pixels(const uint8_t *data, size_t len) {
  if (!len)
    return;
  cs_set(0);
  dc_set(1);
  spi_write_bytes(data, len);
  cs_set(1);
}

// ===================== Init ILI9341 =====================
bool tft_app_init(void) {
#if !TFT_ENABLE
  return false;
#else
  gpio_reset_pin((gpio_num_t)TFT_PIN_SCLK);
  gpio_reset_pin((gpio_num_t)TFT_PIN_MOSI);
  gpio_reset_pin((gpio_num_t)TFT_PIN_CS);
  gpio_reset_pin((gpio_num_t)TFT_PIN_DC);

  gpio_config_t io = {};
  io.pin_bit_mask = (1ULL << TFT_PIN_DC) | (1ULL << TFT_PIN_CS);
  if (TFT_PIN_BLK >= 0)
    io.pin_bit_mask |= (1ULL << TFT_PIN_BLK);
#if TFT_PIN_RST >= 0
  io.pin_bit_mask |= (1ULL << TFT_PIN_RST);
#endif
  io.mode = GPIO_MODE_OUTPUT;
  gpio_config(&io);
  cs_set(1);

  if (TFT_PIN_BLK >= 0)
    gpio_set_level((gpio_num_t)TFT_PIN_BLK, 0);

#if TFT_PIN_RST >= 0
  gpio_set_level((gpio_num_t)TFT_PIN_RST, 0);
  vTaskDelay(pdMS_TO_TICKS(20));
  gpio_set_level((gpio_num_t)TFT_PIN_RST, 1);
  vTaskDelay(pdMS_TO_TICKS(120));
#endif

  spi_bus_config_t bus = {};
  bus.sclk_io_num = TFT_PIN_SCLK;
  bus.mosi_io_num = TFT_PIN_MOSI;
  bus.miso_io_num = 38; // nếu nối TFT SDO -> GPIO 38 sẽ đọc được Chip ID
  bus.quadwp_io_num = -1;
  bus.quadhd_io_num = -1;
  bus.max_transfer_sz = TFT_W * kChunkRows * 2;
  esp_err_t err = spi_bus_initialize(SPI2_HOST, &bus, SPI_DMA_CH_AUTO);
  if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
    ESP_LOGE(TAG, "spi_bus_initialize fail: 0x%x", err);
    return false;
  }

  spi_device_interface_config_t dev = {};
  dev.clock_speed_hz = TFT_SPI_HZ;
  dev.mode = 0;
  dev.spics_io_num = -1; // tự điều khiển CS để giữ CS=LOW khi đọc ID
  dev.queue_size = 4;
  err = spi_bus_add_device(SPI2_HOST, &dev, &s_spi);
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "spi_bus_add_device fail: 0x%x", err);
    return false;
  }

  // DMA buffer nằm trong SRAM nội (không phụ thuộc PSRAM)
  s_linebuf = (uint16_t *)heap_caps_malloc(
      TFT_W * kChunkRows * sizeof(uint16_t), MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL);
  if (!s_linebuf) {
    ESP_LOGE(TAG, "Het SRAM noi cho TFT linebuf");
    return false;
  }

  // Chuỗi khởi tạo chuẩn ILI9341
  lcd_cmd(0x01); // SWRESET
  vTaskDelay(pdMS_TO_TICKS(150));

  // Chẩn đoán: đọc Chip ID (cần nối thêm 1 dây SDO -> GPIO 38)
  {
    auto read_id = [&](uint8_t cmd, uint8_t *rx, int n) {
      cs_set(0);
      dc_set(0);
      spi_write_bytes(&cmd, 1);
      dc_set(1);
      spi_transaction_t t = {};
      t.length = (size_t)n * 8;
      t.rxlength = (size_t)n * 8;
      t.rx_buffer = rx;
      spi_device_polling_transmit(s_spi, &t);
      cs_set(1);
    };
    uint8_t id4[4] = {0}, d3[4] = {0};
    read_id(0x04, id4, 4);
    read_id(0xD3, d3, 4);
    ESP_LOGI(TAG, "ID04=%02X %02X %02X %02X | IDD3=%02X %02X %02X %02X",
             id4[0], id4[1], id4[2], id4[3], d3[0], d3[1], d3[2], d3[3]);
  }

  lcd_cmd(0x11); // SLPOUT
  vTaskDelay(pdMS_TO_TICKS(120));

  lcd_cmd(0xCF); { const uint8_t d[] = {0x00, 0xC1, 0x30}; lcd_data(d, sizeof(d)); }
  lcd_cmd(0xED); { const uint8_t d[] = {0x64, 0x03, 0x12, 0x81}; lcd_data(d, sizeof(d)); }
  lcd_cmd(0xE8); { const uint8_t d[] = {0x85, 0x00, 0x78}; lcd_data(d, sizeof(d)); }
  lcd_cmd(0xCB); { const uint8_t d[] = {0x39, 0x2C, 0x00, 0x34, 0x02}; lcd_data(d, sizeof(d)); }
  lcd_cmd(0xF7); lcd_data_u8(0x20);
  lcd_cmd(0xEA); { const uint8_t d[] = {0x00, 0x00}; lcd_data(d, sizeof(d)); }
  lcd_cmd(0xC0); lcd_data_u8(0x23); // Power ctrl 1
  lcd_cmd(0xC1); lcd_data_u8(0x10); // Power ctrl 2
  lcd_cmd(0xC5); { const uint8_t d[] = {0x3E, 0x28}; lcd_data(d, sizeof(d)); } // VCOM 1
  lcd_cmd(0xC7); lcd_data_u8(0x86); // VCOM 2
  lcd_cmd(0x36); lcd_data_u8(TFT_MADCTL); // Landscape 320x240 BGR
  lcd_cmd(0x3A); lcd_data_u8(0x55); // RGB565 16-bit
  lcd_cmd(0xB1); { const uint8_t d[] = {0x00, 0x18}; lcd_data(d, sizeof(d)); } // Frame rate
  lcd_cmd(0xB6); { const uint8_t d[] = {0x08, 0x82, 0x27}; lcd_data(d, sizeof(d)); }
  lcd_cmd(0xF2); lcd_data_u8(0x00); // Gamma 3G off
  lcd_cmd(0x26); lcd_data_u8(0x01); // Gamma curve 1
  lcd_cmd(0xE0); { const uint8_t d[] = {0x0F,0x31,0x2B,0x0C,0x0E,0x08,0x4E,0xF1,0x37,0x07,0x10,0x03,0x0E,0x09,0x00}; lcd_data(d, sizeof(d)); }
  lcd_cmd(0xE1); { const uint8_t d[] = {0x00,0x0E,0x14,0x03,0x11,0x07,0x31,0xC1,0x48,0x08,0x0F,0x0C,0x31,0x36,0x0F}; lcd_data(d, sizeof(d)); }

  lcd_cmd(0x29); // DISPON
  vTaskDelay(pdMS_TO_TICKS(20));

  s_ready = true;
  tft_app_fill(COL_BG);
  tft_app_set_backlight(true);
  ESP_LOGI(TAG, "ILI9341 OK (320x240, SPI2 %dMHz, SCK=%d MOSI=%d CS=%d DC=%d BLK=%d)",
           TFT_SPI_HZ / 1000000, TFT_PIN_SCLK, TFT_PIN_MOSI, TFT_PIN_CS,
           TFT_PIN_DC, TFT_PIN_BLK);
  return true;
#endif
}

bool tft_app_ready(void) {
  return s_ready;
}

void tft_app_set_backlight(bool on) {
  if (TFT_PIN_BLK >= 0)
    gpio_set_level((gpio_num_t)TFT_PIN_BLK, on ? 1 : 0);
}

static void fill_rect(int x, int y, int w, int h, uint16_t color565) {
  if (!s_ready || w <= 0 || h <= 0)
    return;
  if (x < 0) { w += x; x = 0; }
  if (y < 0) { h += y; y = 0; }
  if (x + w > TFT_W) w = TFT_W - x;
  if (y + h > TFT_H) h = TFT_H - y;
  if (w <= 0 || h <= 0)
    return;

  lcd_set_window(x, y, x + w - 1, y + h - 1);
  int max_px = TFT_W * kChunkRows;
  int total = w * h;
  int n = (total < max_px) ? total : max_px;
  for (int i = 0; i < n; i++)
    s_linebuf[i] = color565;
  while (total > 0) {
    int send = (total < n) ? total : n;
    spi_write_pixels((const uint8_t *)s_linebuf, (size_t)send * 2);
    total -= send;
  }
}

void tft_app_fill(uint16_t color565) {
  fill_rect(0, 0, TFT_W, TFT_H, color565);
}

// Vẽ ký tự 5x7 scale s vào s_linebuf của dải dòng [band_y .. band_y+bh-1]
static void draw_char_in_band(int x, int y, char c, int scale,
                              uint16_t fg, int band_y, int bh) {
  if (c < 0x20 || c > '~')
    c = '?';
  const uint8_t *col = FONT5X7[c - 0x20];
  for (int cx = 0; cx < 5; cx++) {
    uint8_t bits = col[cx];
    for (int cy = 0; cy < 7; cy++) {
      if (!(bits & (1u << cy)))
        continue;
      int px0 = x + cx * scale;
      int py0 = y + cy * scale;
      for (int sy = 0; sy < scale; sy++) {
        int py = py0 + sy;
        if (py < band_y || py >= band_y + bh)
          continue;
        int row_off = (py - band_y) * TFT_W;
        for (int sx = 0; sx < scale; sx++) {
          int px = px0 + sx;
          if (px >= 0 && px < TFT_W)
            s_linebuf[row_off + px] = fg;
        }
      }
    }
  }
}

static void draw_str_in_band(int x, int y, const char *s, int scale,
                             uint16_t fg, int band_y, int bh) {
  if (!s)
    return;
  int adv = 6 * scale;
  for (int i = 0; s[i] && x + 5 * scale <= TFT_W; i++, x += adv)
    draw_char_in_band(x, y, s[i], scale, fg, band_y, bh);
}

// Vẽ preview camera xám vào (0, 0, TFT_W, view_h) kèm khung ROI xanh lá
void tft_app_draw_cam_preview(const uint8_t *gray, int src_w, int src_h,
                              int roi_x, int roi_y, int roi_w, int roi_h,
                              int view_h) {
  if (!s_ready || !gray || src_w <= 0 || src_h <= 0)
    return;
  if (view_h > TFT_H)
    view_h = TFT_H;

  // Map toạ độ ROI từ ảnh nguồn sang màn hình preview
  int dx0 = (roi_x * TFT_W) / src_w;
  int dx1 = ((roi_x + roi_w) * TFT_W) / src_w - 1;
  int dy0 = (roi_y * view_h) / src_h;
  int dy1 = ((roi_y + roi_h) * view_h) / src_h - 1;

  // Bảng tra X precomputed (tránh chia nguyên 53,760 lần mỗi khung)
  static int sx_lut[TFT_W];
  static int lut_src_w = -1;
  if (lut_src_w != src_w) {
    for (int dx = 0; dx < TFT_W; dx++)
      sx_lut[dx] = (dx * src_w) / TFT_W;
    lut_src_w = src_w;
  }

  lcd_set_window(0, 0, TFT_W - 1, view_h - 1);
  for (int y0 = 0; y0 < view_h; y0 += kChunkRows) {
    int bh = (y0 + kChunkRows <= view_h) ? kChunkRows : (view_h - y0);
    for (int r = 0; r < bh; r++) {
      int dy = y0 + r;
      int sy = (dy * src_h) / view_h;
      const uint8_t *srow = gray + sy * src_w;
      uint16_t *drow = s_linebuf + r * TFT_W;
      bool h_edge = (dy == dy0 || dy == dy0 + 1 || dy == dy1 || dy == dy1 - 1);
      for (int dx = 0; dx < TFT_W; dx++) {
        if ((h_edge && dx >= dx0 && dx <= dx1) ||
            ((dx == dx0 || dx == dx0 + 1 || dx == dx1 || dx == dx1 - 1) &&
             dy >= dy0 && dy <= dy1)) {
          drow[dx] = COL_GREEN;
        } else {
          drow[dx] = gray565_be(srow[sx_lut[dx]]);
        }
      }
    }
    spi_write_pixels((const uint8_t *)s_linebuf, (size_t)TFT_W * bh * 2);
  }
}

// Vẽ thanh kết quả phía dưới: y = top_y .. TFT_H-1
void tft_app_show_result(int top_y, const char *text, float conf_pct,
                         int infer_ms, int total_ms, const char *mode_label,
                         bool frozen) {
  if (!s_ready)
    return;
  if (top_y < 0)
    top_y = 0;
  if (top_y >= TFT_H)
    return;

  char hdr[48];
  snprintf(hdr, sizeof(hdr), "%s | %s | %.0f%% | %dms/%dms",
           mode_label ? mode_label : "LINE",
           frozen ? "FREEZE" : "LIVE",
           conf_pct, infer_ms, total_ms);

  // Tách chuỗi theo '\n' để hiển thị ĐA DÒNG (vd: "a a a a\nBbbbb\nCccc" hoặc "A\nB\nC\nD")
  const char *disp = (text && text[0]) ? text : "(khong co chu)";
  char rows[4][34];
  int nrows = 0;
  {
    const char *p = disp;
    while (*p && nrows < 4) {
      int k = 0;
      while (*p && *p != '\n' && k < 33)
        rows[nrows][k++] = *p++;
      rows[nrows][k] = '\0';
      nrows++;
      if (*p == '\n')
        p++;
    }
    if (nrows == 0) {
      strcpy(rows[0], "(khong co chu)");
      nrows = 1;
    }
  }
  int max_rlen = 0;
  for (int i = 0; i < nrows; i++) {
    int l = (int)strlen(rows[i]);
    if (l > max_rlen)
      max_rlen = l;
  }

  int panel_h = TFT_H - top_y;
  int scale = 2;
  int line_h = 18;
  if (nrows == 1) {
    scale = (max_rlen <= 10) ? 3 : (max_rlen <= 26 ? 2 : 1);
    line_h = scale * 8 + 2;
  } else if (nrows == 2) {
    scale = (max_rlen <= 25) ? 2 : 1;
    line_h = (scale == 2) ? 22 : 14;
  } else if (nrows == 3) {
    scale = (max_rlen <= 25 && panel_h >= 78) ? 2 : 1;
    line_h = (scale == 2) ? 18 : 13;
  } else {
    scale = 1;
    line_h = 12;
  }

  lcd_set_window(0, top_y, TFT_W - 1, TFT_H - 1);
  for (int y0 = top_y; y0 < TFT_H; y0 += kChunkRows) {
    int bh = (y0 + kChunkRows <= TFT_H) ? kChunkRows : (TFT_H - y0);
    for (int i = 0; i < TFT_W * bh; i++)
      s_linebuf[i] = COL_BG;
    if (y0 == top_y) {
      for (int x = 0; x < TFT_W; x++)
        s_linebuf[x] = COL_PANEL;
    }
    draw_str_in_band(6, top_y + 5, hdr, 1,
                     frozen ? COL_ORANGE : COL_CYAN, y0, bh);
    int ty0 = top_y + 18;
    if (nrows == 1 && max_rlen > 26) {
      char l1[27], l2[27];
      strncpy(l1, rows[0], 26); l1[26] = '\0';
      strncpy(l2, rows[0] + 26, 26); l2[26] = '\0';
      draw_str_in_band(4, ty0, l1, 2, COL_YELLOW, y0, bh);
      draw_str_in_band(4, ty0 + 20, l2, 2, COL_YELLOW, y0, bh);
    } else {
      for (int r = 0; r < nrows; r++) {
        draw_str_in_band(6, ty0 + r * line_h, rows[r], scale,
                         (text && text[0]) ? COL_YELLOW : COL_PANEL, y0, bh);
      }
    }
    spi_write_pixels((const uint8_t *)s_linebuf, (size_t)TFT_W * bh * 2);
  }
}
