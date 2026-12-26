# -*- coding: utf-8 -*-
"""Mo phong tien xu ly + orientation cua firmware tren anh camera (offline).

Dung de:
  1) Kiem chung mo phong khop voi preview 28x28 ma board da luu.
  2) Thu nhanh cac phuong an orientation / morphology / nguong tren bo anh
     raw da thu, truoc khi build + flash lai firmware.

Dung:
  .venv_tf\\Scripts\\python.exe scripts\\sim_preprocess.py --validate
  .venv_tf\\Scripts\\python.exe scripts\\sim_preprocess.py --grid
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "dataset_camera"
MODEL = ROOT / "emnist_balanced" / "output" / "emnist_balanced_int8.tflite"
LABELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
ROI = 112
BG_DILATE = 19
BG_BLUR = 21
THRESH = 50
TARGET = 20
MIN_AREA = 80
MIN_W, MIN_H = 8, 12


# ---------------- tien xu ly (giong vision_app.cpp) ----------------
def max_filter_clip(a, k):
    r = k // 2
    H, W = a.shape
    tmp = np.zeros_like(a)
    for d in range(-r, r + 1):
        if d >= 0:
            np.maximum(tmp[:, :W - d], a[:, d:], out=tmp[:, :W - d])
        else:
            np.maximum(tmp[:, -d:], a[:, :W + d], out=tmp[:, -d:])
    out = np.zeros_like(a)
    for d in range(-r, r + 1):
        if d >= 0:
            np.maximum(out[:H - d, :], tmp[d:, :], out=out[:H - d, :])
        else:
            np.maximum(out[-d:, :], tmp[:H + d, :], out=out[-d:, :])
    return out


def box_blur_clip(a, k):
    H, W = a.shape
    half = k // 2
    ii = np.zeros((H + 1, W + 1), dtype=np.int64)
    ii[1:, 1:] = a.astype(np.int64).cumsum(0).cumsum(1)
    ys = np.arange(H)
    xs = np.arange(W)
    y0 = np.clip(ys - half, 0, H - 1)
    y1 = np.clip(ys + half, 0, H - 1)
    x0 = np.clip(xs - half, 0, W - 1)
    x1 = np.clip(xs + half, 0, W - 1)
    area = (ii[y1[:, None] + 1, x1[None, :] + 1]
            - ii[y0[:, None], x1[None, :] + 1]
            - ii[y1[:, None] + 1, x0[None, :]]
            + ii[y0[:, None], x0[None, :]])
    cnt = (y1 - y0 + 1)[:, None] * (x1 - x0 + 1)[None, :]
    return (area // cnt).astype(np.uint8)


def erode2x2(m):
    H, W = m.shape
    out = np.zeros_like(m)
    out[:H - 1, :W - 1] = (m[:H - 1, :W - 1] & m[:H - 1, 1:] &
                           m[1:, :W - 1] & m[1:, 1:])
    return out


def dilate3x3(m):
    H, W = m.shape
    p = np.pad(m, 1, mode="edge")
    out = np.zeros_like(m)
    for dy in range(3):
        for dx in range(3):
            out |= p[dy:dy + H, dx:dx + W]
    return out


def largest_cc(mask):
    H, W = mask.shape
    lbl = np.zeros((H, W), dtype=np.int32)
    best = None
    cur = 0
    for y0 in range(H):
        for x0 in range(W):
            if not mask[y0, x0] or lbl[y0, x0]:
                continue
            cur += 1
            st = [(y0, x0)]
            lbl[y0, x0] = cur
            area = 0
            minx = maxx = x0
            miny = maxy = y0
            while st:
                y, x = st.pop()
                area += 1
                if x < minx: minx = x
                if x > maxx: maxx = x
                if y < miny: miny = y
                if y > maxy: maxy = y
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not lbl[ny, nx]:
                            lbl[ny, nx] = cur
                            st.append((ny, nx))
            if best is None or area > best[0]:
                best = (area, cur, minx, miny, maxx, maxy)
    if best is None:
        return None
    area, lab, x0, y0, x1, y1 = best
    return (lbl == lab), x0, y0, x1 - x0 + 1, y1 - y0 + 1, area


def fit_mask_bbox(mask_bool, x0, y0, bw, bh):
    m = np.where(mask_bool, 255, 0).astype(np.int32)
    if bh > bw:
        th = TARGET
        tw = max(1, (bw * TARGET) // bh)
    else:
        tw = TARGET
        th = max(1, (bh * TARGET) // bw)
    temp = np.zeros((th, tw), dtype=np.uint8)
    for ty in range(th):
        sy0 = (ty * bh) // th
        sy1 = ((ty + 1) * bh) // th
        if sy1 <= sy0: sy1 = sy0 + 1
        if sy1 > bh: sy1 = bh
        for tx in range(tw):
            sx0 = (tx * bw) // tw
            sx1 = ((tx + 1) * bw) // tw
            if sx1 <= sx0: sx1 = sx0 + 1
            if sx1 > bw: sx1 = bw
            acc = int(m[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1].sum())
            cnt = (sy1 - sy0) * (sx1 - sx0)
            temp[ty, tx] = acc // cnt
    out = np.zeros((28, 28), dtype=np.uint8)
    oy = (28 - th) // 2
    ox = (28 - tw) // 2
    out[oy:oy + th, ox:ox + tw] = temp
    return out


def apply_orient(img, rot=0, flip_h=False, flip_v=False):
    if rot == 0 and not flip_h and not flip_v:
        return img.copy()
    out = np.zeros_like(img)
    for dy in range(28):
        for dx in range(28):
            if rot == 0:
                sx, sy = dx, dy
            elif rot == 1:      # 90 do theo chieu kim dong ho
                sx, sy = dy, 27 - dx
            elif rot == 2:
                sx, sy = 27 - dx, 27 - dy
            else:               # 90 do nguoc chieu kim dong ho
                sx, sy = 27 - dy, dx
            if flip_h:
                sx = 27 - sx
            if flip_v:
                sy = 27 - sy
            out[dy, dx] = img[sy, sx]
    return out


def preprocess(gray, pipeline="orig", thresh=THRESH, hflip=True):
    H, W = gray.shape
    y0 = (H - ROI) // 2
    x0 = (W - ROI) // 2
    src = gray[y0:y0 + ROI, x0:x0 + ROI]
    if hflip:
        src = np.ascontiguousarray(src[:, ::-1])
    bg = box_blur_clip(max_filter_clip(src, BG_DILATE), BG_BLUR)
    bg = np.maximum(bg, 1).astype(np.uint32)
    ink = src.astype(np.uint32) * 255 <= bg * (255 - thresh)
    ink = ink.astype(np.uint8) * 255
    if pipeline == "orig":            # erode 2x2 + dilate x2
        m = erode2x2(ink)
        m = dilate3x3(dilate3x3(m))
    elif pipeline == "raw":
        m = ink
    elif pipeline == "dilate1":
        m = dilate3x3(ink)
    elif pipeline == "dilate2":
        m = dilate3x3(dilate3x3(ink))
    elif pipeline == "erode1_dilate1":
        m = dilate3x3(erode2x2(ink))
    elif pipeline == "erode1_dilate2":
        m = dilate3x3(dilate3x3(erode2x2(ink)))
    else:
        raise ValueError(pipeline)
    cc = largest_cc(m != 0)
    if cc is None:
        return None, None
    cmask, cx0, cy0, bw, bh, area = cc
    if area < MIN_AREA or bw < MIN_W or bh < MIN_H:
        return None, None
    out = fit_mask_bbox(cmask, cx0, cy0, bw, bh)
    return out, {"area": area, "bw": bw, "bh": bh}


def load_gray(path):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.uint32)
    return ((a[..., 0] + a[..., 1] + a[..., 2]) // 3).astype(np.uint8)


def load_preview_png(path):
    im = np.asarray(Image.open(path).convert("L"))
    # border 1px + 8x scale; sample center of each 8x8 block
    bits = np.zeros((28, 28), dtype=np.uint8)
    for y in range(28):
        for x in range(28):
            v = im[1 + y * 8 + 4, 1 + x * 8 + 4]
            bits[y, x] = 1 if v < 128 else 0
    return bits


def get_interp():
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=str(MODEL), num_threads=2)
    interp.allocate_tensors()
    return interp


def predict(interp, u8):
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    x = (u8.astype(np.int16) - 128).astype(np.int8)[None, ..., None]
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    o = interp.get_tensor(out["index"])[0]
    idx = int(np.argmax(o))
    conf = (int(o[idx]) + 128) / 256.0 * 100.0
    return LABELS[idx], conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--pipeline", default="orig")
    ap.add_argument("--hflip", type=int, default=1)
    args = ap.parse_args()

    recs = [json.loads(l) for l in (DS / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.validate:
        print("== Kiem chung mo phong voi preview da luu (pipeline=orig, hflip=1) ==")
        tot = 0
        for r in recs:
            g = load_gray(DS / r["file"])
            u8, info = preprocess(g, "orig", THRESH, True)
            bits = (u8 != 0).astype(np.uint8) if u8 is not None else None
            ref = load_preview_png(DS / r["preview_file"])
            diff = int(np.abs(bits.astype(int) - ref.astype(int)).sum()) if bits is not None else -1
            tot += max(diff, 0)
            print(f"  {r['label']} {r['sample']:02d}: area={info['area'] if info else None} bbox={info['bw'] if info else None}x{info['bh'] if info else None} diff_bits={diff}")
        print("tong lech bit:", tot)

    if args.grid:
        interp = get_interp()
        orients = []
        for rot in (0, 1, 2, 3):
            for fh in (False, True):
                for fv in (False, True):
                    orients.append((rot, fh, fv))
        pipelines = ["orig", "raw", "dilate1", "dilate2", "erode1_dilate1"]
        print("\n== Accuracy tren 16 mau camera theo (pipeline, hflip, rot, flip_h, flip_v) ==")
        results = []
        for hflip in (0, 1):
            for pipe in pipelines:
                for rot, fh, fv in orients:
                    ok = 0
                    preds = []
                    for r in recs:
                        g = load_gray(DS / r["file"])
                        u8, _ = preprocess(g, pipe, THRESH, bool(hflip))
                        if u8 is None:
                            preds.append("-")
                            continue
                        u8o = apply_orient(u8, rot, fh, fv)
                        p, c = predict(interp, u8o)
                        preds.append(p)
                        ok += int(p == r["label"])
                    results.append((ok, hflip, pipe, rot, fh, fv, "".join(preds)))
        results.sort(key=lambda t: -t[0])
        for ok, hflip, pipe, rot, fh, fv, preds in results[:25]:
            print(f"  {ok:2d}/16 hflip={hflip} pipe={pipe:15s} rot={rot} fh={int(fh)} fv={int(fv)} -> {preds}")
        print("  ...")
        for ok, hflip, pipe, rot, fh, fv, preds in results[-3:]:
            print(f"  {ok:2d}/16 hflip={hflip} pipe={pipe:15s} rot={rot} fh={int(fh)} fv={int(fv)} -> {preds}")


if __name__ == "__main__":
    main()
