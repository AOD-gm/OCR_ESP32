# Báo cáo thực nghiệm EMNIST Balanced & triển khai ESP32-S3

## 1. Bảng tổng hợp ablation

| exp_name    | c1_c2_fc   | flatten_type   | bn    |   dropout | aug_mode   |   label_smooth |    lr |   best_epoch |   params |    macs |   fp32_kb |   int8_kb |   acc_fp32_% |   acc_int8_% |   quant_drop_% |   top3_int8_% |   macro_f1_% |   acc_grid_test_% |   conf_ok_% |   conf_err_% |   train_time_s | ops                                                                                   |
|:------------|:-----------|:---------------|:------|----------:|:-----------|---------------:|------:|-------------:|---------:|--------:|----------:|----------:|-------------:|-------------:|---------------:|--------------:|-------------:|------------------:|------------:|-------------:|---------------:|:--------------------------------------------------------------------------------------|
| B0_baseline | 16-32-64   | flatten        | False |      0    | none       |           0    | 0.001 |           15 |   108271 | 1119424 |    427.21 |    114.68 |        87.1  |        87.18 |          -0.07 |         98.21 |        87.06 |             81.46 |        93   |         66.9 |           60.8 | CONV_2D|DELEGATE|FULLY_CONNECTED|MAX_POOL_2D|PACK|RESHAPE|SHAPE|SOFTMAX|STRIDED_SLICE |
| A1_reshape  | 16-32-64   | reshape        | False |      0    | none       |           0    | 0.001 |           14 |   108271 | 1119424 |    427.21 |    114.7  |        87.13 |        87.22 |          -0.09 |         98.32 |        87.05 |             81.27 |        93   |         67.1 |           52   | CONV_2D|DELEGATE|FULLY_CONNECTED|MAX_POOL_2D|PACK|RESHAPE|SHAPE|SOFTMAX|STRIDED_SLICE |
| A2_bn_drop  | 16-32-64   | reshape        | True  |      0.25 | none       |           0.05 | 0.001 |           23 |   108607 | 1119424 |    427.31 |    114.8  |        88.59 |        88.6  |          -0.01 |         98.83 |        88.5  |             83.22 |        87.1 |         56.1 |           97.7 | CONV_2D|DELEGATE|FULLY_CONNECTED|MAX_POOL_2D|PACK|RESHAPE|SHAPE|SOFTMAX|STRIDED_SLICE |
| A3_gap_tiny | 16-32-64   | gap            | True  |      0.1  | none       |           0.05 | 0.001 |           25 |    10303 | 1021120 |     42.65 |     18.11 |        83.6  |        83.64 |          -0.04 |         97.12 |        83.37 |             75.04 |        80.1 |         50.3 |           92.6 | CONV_2D|DELEGATE|FULLY_CONNECTED|MAX_POOL_2D|MEAN|SOFTMAX                             |
| A5_aug_grid | 16-32-64   | reshape        | True  |      0.25 | paper_grid |           0.05 | 0.001 |           29 |   108607 | 1119424 |    427.36 |    114.83 |        87.04 |        86.97 |           0.07 |         98.51 |        86.64 |             87.04 |        85   |         54.1 |          206.4 | CONV_2D|DELEGATE|FULLY_CONNECTED|MAX_POOL_2D|PACK|RESHAPE|SHAPE|SOFTMAX|STRIDED_SLICE |


## 2. Chi tiết từng lần chạy

### B0_baseline

```json
{
  "exp_name": "B0_baseline",
  "c1_c2_fc": "16-32-64",
  "flatten_type": "flatten",
  "bn": false,
  "dropout": 0.0,
  "aug_mode": "none",
  "label_smooth": 0.0,
  "lr": 0.001,
  "best_epoch": 15,
  "params": 108271,
  "macs": 1119424,
  "fp32_kb": 427.21,
  "int8_kb": 114.68,
  "acc_fp32_%": 87.1,
  "acc_int8_%": 87.18,
  "quant_drop_%": -0.07,
  "top3_int8_%": 98.21,
  "macro_f1_%": 87.06,
  "acc_grid_test_%": 81.46,
  "conf_ok_%": 93.0,
  "conf_err_%": 66.9,
  "train_time_s": 60.8,
  "ops": "CONV_2D|DELEGATE|FULLY_CONNECTED|MAX_POOL_2D|PACK|RESHAPE|SHAPE|SOFTMAX|STRIDED_SLICE"
}
```

- `B0_baseline/learning_curves.png` (169,272 bytes)

- `B0_baseline/confusion_matrix_47x47.png` (211,406 bytes)

- `B0_baseline/misclassified_samples.png` (74,174 bytes)

- `B0_baseline/model_data.h` (734,180 bytes)

### A1_reshape

```json
{
  "exp_name": "A1_reshape",
  "c1_c2_fc": "16-32-64",
  "flatten_type": "reshape",
  "bn": false,
  "dropout": 0.0,
  "aug_mode": "none",
  "label_smooth": 0.0,
  "lr": 0.001,
  "best_epoch": 14,
  "params": 108271,
  "macs": 1119424,
  "fp32_kb": 427.21,
  "int8_kb": 114.7,
  "acc_fp32_%": 87.13,
  "acc_int8_%": 87.22,
  "quant_drop_%": -0.09,
  "top3_int8_%": 98.32,
  "macro_f1_%": 87.05,
  "acc_grid_test_%": 81.27,
  "conf_ok_%": 93.0,
  "conf_err_%": 67.1,
  "train_time_s": 52.0,
  "ops": "CONV_2D|DELEGATE|FULLY_CONNECTED|MAX_POOL_2D|PACK|RESHAPE|SHAPE|SOFTMAX|STRIDED_SLICE"
}
```

- `A1_reshape/learning_curves.png` (168,574 bytes)

- `A1_reshape/confusion_matrix_47x47.png` (211,151 bytes)

- `A1_reshape/misclassified_samples.png` (73,154 bytes)

- `A1_reshape/model_data.h` (734,280 bytes)

### A2_bn_drop

```json
{
  "exp_name": "A2_bn_drop",
  "c1_c2_fc": "16-32-64",
  "flatten_type": "reshape",
  "bn": true,
  "dropout": 0.25,
  "aug_mode": "none",
  "label_smooth": 0.05,
  "lr": 0.001,
  "best_epoch": 23,
  "params": 108607,
  "macs": 1119424,
  "fp32_kb": 427.31,
  "int8_kb": 114.8,
  "acc_fp32_%": 88.59,
  "acc_int8_%": 88.6,
  "quant_drop_%": -0.01,
  "top3_int8_%": 98.83,
  "macro_f1_%": 88.5,
  "acc_grid_test_%": 83.22,
  "conf_ok_%": 87.1,
  "conf_err_%": 56.1,
  "train_time_s": 97.7,
  "ops": "CONV_2D|DELEGATE|FULLY_CONNECTED|MAX_POOL_2D|PACK|RESHAPE|SHAPE|SOFTMAX|STRIDED_SLICE"
}
```

- `A2_bn_drop/learning_curves.png` (187,314 bytes)

- `A2_bn_drop/confusion_matrix_47x47.png` (210,621 bytes)

- `A2_bn_drop/misclassified_samples.png` (67,906 bytes)

- `A2_bn_drop/model_data.h` (734,928 bytes)

### A3_gap_tiny

```json
{
  "exp_name": "A3_gap_tiny",
  "c1_c2_fc": "16-32-64",
  "flatten_type": "gap",
  "bn": true,
  "dropout": 0.1,
  "aug_mode": "none",
  "label_smooth": 0.05,
  "lr": 0.001,
  "best_epoch": 25,
  "params": 10303,
  "macs": 1021120,
  "fp32_kb": 42.65,
  "int8_kb": 18.11,
  "acc_fp32_%": 83.6,
  "acc_int8_%": 83.64,
  "quant_drop_%": -0.04,
  "top3_int8_%": 97.12,
  "macro_f1_%": 83.37,
  "acc_grid_test_%": 75.04,
  "conf_ok_%": 80.1,
  "conf_err_%": 50.3,
  "train_time_s": 92.6,
  "ops": "CONV_2D|DELEGATE|FULLY_CONNECTED|MAX_POOL_2D|MEAN|SOFTMAX"
}
```

- `A3_gap_tiny/learning_curves.png` (165,371 bytes)

- `A3_gap_tiny/confusion_matrix_47x47.png` (213,518 bytes)

- `A3_gap_tiny/misclassified_samples.png` (71,359 bytes)

- `A3_gap_tiny/model_data.h` (116,127 bytes)

### A5_aug_grid

```json
{
  "exp_name": "A5_aug_grid",
  "c1_c2_fc": "16-32-64",
  "flatten_type": "reshape",
  "bn": true,
  "dropout": 0.25,
  "aug_mode": "paper_grid",
  "label_smooth": 0.05,
  "lr": 0.001,
  "best_epoch": 29,
  "params": 108607,
  "macs": 1119424,
  "fp32_kb": 427.36,
  "int8_kb": 114.83,
  "acc_fp32_%": 87.04,
  "acc_int8_%": 86.97,
  "quant_drop_%": 0.07,
  "top3_int8_%": 98.51,
  "macro_f1_%": 86.64,
  "acc_grid_test_%": 87.04,
  "conf_ok_%": 85.0,
  "conf_err_%": 54.1,
  "train_time_s": 206.4,
  "ops": "CONV_2D|DELEGATE|FULLY_CONNECTED|MAX_POOL_2D|PACK|RESHAPE|SHAPE|SOFTMAX|STRIDED_SLICE"
}
```

- `A5_aug_grid/learning_curves.png` (170,190 bytes)

- `A5_aug_grid/confusion_matrix_47x47.png` (211,709 bytes)

- `A5_aug_grid/misclassified_samples.png` (71,183 bytes)

- `A5_aug_grid/model_data.h` (735,128 bytes)
