#pragma once

#include <stdint.h>

// ===================== BỘ GIẢI MÃ CTC GREEDY (C/C++) =====================
// Khớp với ce340_train.py / ce340_ctc_fast.py:
//   0..46 : 47 lớp EMNIST Balanced ("0-9 A-Z a b d e f g h n q r t")
//   47    : dấu cách (' ')
//   48    : blank CTC (bỏ qua)
//
// logits_tc: tensor output int8 dạng [T_STEPS][N_CTC]
// trả về số ký tự đã giải mã vào out_str (null-terminated).
static inline int ctc_greedy_decode_i8(const int8_t *logits_tc, int t_steps,
                                       int n_classes, int space_idx,
                                       int blank_idx, const char *char_map,
                                       char *out_str, int max_out) {
  int prev = -1;
  int n = 0;
  for (int t = 0; t < t_steps; t++) {
    const int8_t *row = logits_tc + t * n_classes;
    int best = 0;
    int8_t best_v = row[0];
    for (int c = 1; c < n_classes; c++) {
      if (row[c] > best_v) {
        best_v = row[c];
        best = c;
      }
    }
    if (best != prev && best != blank_idx) {
      if (best == space_idx) {
        // Bỏ dấu cách đầu dòng & không nhân đôi dấu cách
        if (n > 0 && out_str[n - 1] != ' ' && n < max_out)
          out_str[n++] = ' ';
      } else if (best >= 0 && best < space_idx && n < max_out) {
        out_str[n++] = char_map[best];
      }
    }
    prev = best;
  }
  while (n > 0 && out_str[n - 1] == ' ')
    n--;
  out_str[n] = '\0';
  return n;
}
