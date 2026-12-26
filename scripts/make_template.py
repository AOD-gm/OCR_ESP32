# -*- coding: utf-8 -*-
"""Sinh file PDF mau giay viet de thu dataset camera (47 lop EMNIST Balanced).

Moi trang A4 = 1 lop, gom 12 o (3 cot x 4 hang), o ~48x50mm, cach nhau ~11-12mm.
Moi o co nhan lop + so thu tu, dau cross o giua de can chinh.
Khi chup: dat to giay duoi camera, dua tung o vao giua khung ROI tren web.

Dung:  .venv_tf\\Scripts\\python.exe scripts\\make_template.py
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")

CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")
SAMPLES = 12
COLS, ROWS = 3, 4

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "dataset_camera" / "template"

DPI = 150
MM = DPI / 25.4
PAGE_W, PAGE_H = int(210 * MM), int(297 * MM)


def px(mm_val):
    return int(round(mm_val * MM))


def load_font(name, size_pt):
    for base in [Path(r"C:\Windows\Fonts"), Path(r"C:\Users\trand\AppData\Local\Microsoft\Windows\Fonts")]:
        p = base / name
        if p.exists():
            return ImageFont.truetype(str(p), int(round(size_pt * DPI / 72)))
    return ImageFont.load_default()


FONT_TITLE = load_font("arialbd.ttf", 22)
FONT_SUB = load_font("arial.ttf", 10)
FONT_BOXLAB = load_font("arialbd.ttf", 9)
FONT_SMALL = load_font("arial.ttf", 8)
FONT_CHAR = load_font("arialbd.ttf", 30)


def draw_centered(dr, xy, text, font, fill="black"):
    bbox = dr.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    dr.text((xy[0] - w / 2 - bbox[0], xy[1] - h / 2 - bbox[1]), text, font=font, fill=fill)


def make_page(cls: str, page_no: int, total_pages: int) -> Image.Image:
    img = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    dr = ImageDraw.Draw(img)

    margin_x = px(22)
    top = px(18)

    # Toan bo phan in tren giay (chu, vien o, nhan, cross) dung xam rat nhat
    # GUIDE=225: du de nguoi doc/can chinh, nhung KHONG bi nguong muc bat
    # (THRESH_INK=50 => chi pixel <= ~205 tren nen 255 moi tinh la muc;
    #  nho vay camera co the o xa 17-22cm, thay ca trang ma khong bi nhieu).
    GUIDE = (225, 225, 225)

    # Header
    dr.text((margin_x, top), f"Lớp: {cls}", font=FONT_TITLE, fill=GUIDE)
    dr.text((PAGE_W - margin_x, top + px(2)),
            f"Trang {page_no}/{total_pages}", font=FONT_SUB, fill=GUIDE, anchor="ra")
    dr.text((margin_x, top + px(11)),
            f"Viết {SAMPLES} mẫu chữ '{cls}' vào {SAMPLES} ô bên dưới (mỗi ô 1 chữ, viết cỡ ~1.5–2 cm, "
            f"đậm vừa, nét liền).",
            font=FONT_SUB, fill=GUIDE)
    dr.text((margin_x, top + px(16.5)),
            "Khi chụp: camera nhìn thẳng xuống, tờ A4 chiếm gần hết chiều ngang khung hình; đưa từng ô vào giữa khung ROI",
            font=FONT_SMALL, fill=GUIDE)
    dr.text((margin_x, top + px(20.3)),
            "vuông trên trang web (http://<ip>) rồi nhấn Enter trong script. Không viết/vẽ gì ngoài các ô.",
            font=FONT_SMALL, fill=GUIDE)

    grid_top = top + px(28)
    gap_x, gap_y = px(11), px(12)
    box_w = (PAGE_W - 2 * margin_x - (COLS - 1) * gap_x) // COLS
    avail_h = PAGE_H - grid_top - px(14) - (ROWS - 1) * gap_y
    box_h = avail_h // ROWS

    for r in range(ROWS):
        for c in range(COLS):
            idx = r * COLS + c + 1
            x0 = margin_x + c * (box_w + gap_x)
            y0 = grid_top + r * (box_h + gap_y)
            x1, y1 = x0 + box_w, y0 + box_h
            dr.rectangle([x0, y0, x1, y1], outline=GUIDE, width=max(1, px(0.5)))
            # Nhan o dat NGOAI o (phia tren)
            dr.text((x0 + px(0.5), y0 - px(4.6)), f"{idx:02d}", font=FONT_BOXLAB,
                    fill=GUIDE)
            dr.text((x1 - px(0.5), y0 - px(4.6)), f"Lớp {cls}", font=FONT_BOXLAB,
                    fill=GUIDE, anchor="ra")
            # Cross o giua
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            arm = px(4)
            col = (242, 242, 242)
            dr.line([cx - arm, cy, cx + arm, cy], fill=col, width=1)
            dr.line([cx, cy - arm, cx, cy + arm], fill=col, width=1)

    # Footer
    dr.text((margin_x, PAGE_H - px(10)),
            "EMNIST Balanced – 47 lớp – mẫu giấy thu dataset camera (TinyML Handwriting / ESP32-S3)",
            font=FONT_SMALL, fill=GUIDE)
    return img


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pages = []
    for i, cls in enumerate(CLASSES):
        p = make_page(cls, i + 1, len(CLASSES))
        pages.append(p)
        if i == 0:
            p.save(OUT_DIR / "page_01_preview.png")
        print(f"  trang {i+1:02d}/{len(CLASSES)}: lớp '{cls}'")
    pdf_path = OUT_DIR / "EMNIST_Balanced_47pages.pdf"
    pages[0].save(pdf_path, save_all=True, append_images=pages[1:], resolution=DPI)
    print("Da ghi:", pdf_path, f"({pdf_path.stat().st_size/1024/1024:.2f} MB, {len(pages)} trang)")
    print("Preview:", OUT_DIR / "page_01_preview.png")


if __name__ == "__main__":
    main()
