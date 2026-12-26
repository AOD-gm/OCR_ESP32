# -*- coding: utf-8 -*-
"""Chup 1 khung tu board va do chat luong anh (do net / do tuong phan).

Dung de tinh chinh camera (/cam) va tim khoang cach lay net:
  .venv_tf\\Scripts\\python.exe scripts\\cam_probe.py
  .venv_tf\\Scripts\\python.exe scripts\\cam_probe.py --set "brightness=2&contrast=1&sharpness=2&ae=2"
  .venv_tf\\Scripts\\python.exe scripts\\cam_probe.py --out _tmp\\probe.jpg --zoom _tmp\\probe_zoom.png

Chi so tren ROI 112x112 o giua khung (vung model nhin):
  mean/p5/p50/p95 : do sang (0..255)
  contrast        : p50 - p5  (cang lon cang ro net muc)
  lapvar          : phuong sai Laplace (cang lon cang net / nhieu chi tiet)
  grad            : trung binh |gradient| (do sac net)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_dataset import Board  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ROI = 112


def stats_roi(jpg_bytes, save_jpg=None, save_zoom=None):
    import io
    im = Image.open(io.BytesIO(jpg_bytes)).convert("L")
    if save_jpg:
        Path(save_jpg).parent.mkdir(parents=True, exist_ok=True)
        Path(save_jpg).write_bytes(jpg_bytes)
    a = np.asarray(im).astype(np.float32)
    H, W = a.shape
    y0, x0 = (H - ROI) // 2, (W - ROI) // 2
    r = a[y0:y0 + ROI, x0:x0 + ROI]
    lap = (-4 * r[1:-1, 1:-1] + r[:-2, 1:-1] + r[2:, 1:-1]
           + r[1:-1, :-2] + r[1:-1, 2:])
    gx = np.abs(np.diff(r, axis=1)).mean()
    gy = np.abs(np.diff(r, axis=0)).mean()
    p5, p50, p95 = [float(np.percentile(r, q)) for q in (5, 50, 95)]
    if save_zoom:
        Path(save_zoom).parent.mkdir(parents=True, exist_ok=True)
        im.crop((x0, y0, x0 + ROI, y0 + ROI)).resize(
            (ROI * 4, ROI * 4), Image.LANCZOS).save(save_zoom)
    return {
        "size": [W, H], "jpeg_bytes": len(jpg_bytes),
        "mean": round(float(r.mean()), 1), "p5": round(p5, 1),
        "p50": round(p50, 1), "p95": round(p95, 1),
        "contrast": round(p50 - p5, 1),
        "lapvar": round(float(lap.var()), 1),
        "grad": round(float(gx + gy), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.1.56")
    ap.add_argument("--set", default="", help='vd "brightness=2&contrast=1&ae=2"')
    ap.add_argument("--out", default=str(ROOT / "_tmp" / "probe.jpg"))
    ap.add_argument("--zoom", default=str(ROOT / "_tmp" / "probe_zoom.png"))
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    b = Board(args.ip, timeout=8.0)
    try:
        if args.set:
            q = args.set.lstrip("?&")
            print("cam set ->", b.get(q and f"/cam?{q}" or "/cam").decode())
        print("cam now ->", b.get_json("/cam"))
        jpg = b.get("/capture")
        if len(jpg) < 4 or jpg[:2] != b"\xff\xd8":
            raise SystemExit("Khong nhan duoc JPEG hop le tu /capture")
        st = stats_roi(jpg, None if args.no_save else args.out,
                       None if args.no_save else args.zoom)
        print(json.dumps(st, ensure_ascii=False))
    finally:
        b.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
