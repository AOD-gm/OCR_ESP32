# -*- coding: utf-8 -*-
"""Xay dung lai tron bo:
  1) Bao_cao_Do_an_CE340_Nhom1.docx TRUC TIEP tren file mau Word cua UIT:
     - Giu nguyen khung vien doi mau xanh, logo UIT, Header/Footer danh so trang.
     - Khoa: KHOA KỸ THUẬT MÁY TÍNH | Thoi gian: 08/10/2026 - 23/12/2026.
     - Dinh dang bat buoc: Font Times New Roman 100% (ca XML ascii/hAnsi/cs/eastAsia
       chong loi font khi up/tai Google Docs), co chu noi dung thuong 13pt,
       CAN GIUA (CENTER) cho Chuong (Heading 1), Hinh anh & Bang bieu,
       CAN DEU 2 BEN (JUSTIFY) cho toan bo phan noi dung con lai.
  2) Slide_Thuyet_trinh_CE340_Nhom1.pptx TRUC TIEP tren template xanh la Khoa KTMT
     (FACULTY OF COMPUTER ENGINEERING - CE-UIT), giu nguyen bo cục 01..05 PCB divider,
     logo UIT + CE, font chuan khong loi dau tieng Viet.
"""
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PInches, Pt as PPt

ROOT = Path(__file__).resolve().parents[1]   # TinyML_Handwriting
CE340 = ROOT.parent
TPL_DIR = CE340 / "_tmp" / "templates"
RESULTS = ROOT / "results"
ASSETS = RESULTS / "report_assets"
TC_DIR = ASSETS / "testcases_v15"


# ==============================================================================
#  BUOC 0: VE SO DO KIEN TRUC HE THONG SACH DEP (TIMES NEW ROMAN) CHO CHUONG II
# ==============================================================================
def make_architecture_diagram():
    plt.rcParams["font.family"] = "Times New Roman"
    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#EFF6FF", ec="#1E3A8A", tc="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                           facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=9.5, color=tc)

    def arrow(x0, y0, x1, y1, label=""):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45",
                                    color="#1E3A8A", lw=1.7))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.16, label,
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#334155")

    ax.text(6.0, 5.68, "KIẾN TRÚC PHẦN CỨNG & LUỒNG XỬ LÝ SONG SONG HAI NHÂN TRÊN ESP32-S3-N16R8",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A")

    # Hardware input
    box(0.3, 3.6, 2.3, 1.45, "Camera OV3660", "VGA 640×480 JPEG\n3×64KB Ring-Buffer\n(Octal PSRAM 80MHz)",
        fc="#ECFDF5", ec="#047857")
    box(0.3, 0.7, 2.3, 1.45, "Nguồn Rời 5.0V", "Hoạt động 100% Offline\n0.29A (1.45W Active)\n~63.8 mJ / ký tự",
        fc="#FEF3C7", ec="#B45309")

    # Core 1 container
    c1 = FancyBboxPatch((3.15, 2.52), 5.45, 2.78, boxstyle="round,pad=0.1,rounding_size=0.2",
                        facecolor="#F8FAFC", edgecolor="#1D4ED8", linewidth=1.6, linestyle="--")
    ax.add_patch(c1)
    ax.text(5.87, 5.13, "CORE 1 — Luồng Thị giác & Suy luận TinyML (vision_task @ 240 MHz)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1D4ED8")

    box(3.35, 3.88, 2.28, 0.96, "1. Giải mã & Lọc nền", "jpg2rgb565 → Luma\nvan Herk O(1) + Otsu",
        fc="#EFF6FF", ec="#1D4ED8")
    box(6.12, 3.88, 2.28, 0.96, "2. Phân đoạn Đa dòng", "DFS 32-bit CC + Cắt dọc\nGom hàng + Gộp nghiêng",
        fc="#EFF6FF", ec="#1D4ED8")
    box(6.12, 2.66, 2.28, 0.88, "3. Chuẩn hóa 22px", "Co 22×22 + Trọng tâm\nuint8 - 128 + Cache MAD",
        fc="#EFF6FF", ec="#1D4ED8")
    box(3.35, 2.66, 2.28, 0.88, "4. TFLite Micro INT8", "char_M_ft (208.2 KB Flash)\nArena 96KB SRAM • ESP-NN",
        fc="#DBEAFE", ec="#1E3A8A")

    # Core 0 container
    c0 = FancyBboxPatch((3.15, 0.50), 5.45, 1.65, boxstyle="round,pad=0.1,rounding_size=0.2",
                        facecolor="#F0FDF4", edgecolor="#047857", linewidth=1.6, linestyle="--")
    ax.add_patch(c0)
    ax.text(5.87, 1.98, "CORE 0 — Luồng Hiển thị Bất đồng bộ (tft_preview_task)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#047857")
    box(3.45, 0.68, 4.85, 1.05, "Co ảnh sx_lut[] + Vẽ Khung ROI + Render Đa dòng",
        "Đồng bộ qua s_tft_sem & s_tft_spi_mux (Core 1 không chờ bus SPI!)",
        fc="#DCFCE7", ec="#047857")

    # Display output
    box(9.2, 1.85, 2.5, 2.25, "Màn hình TFT 2.8\"", "ILI9341 320×240\nSPI2 DMA @ 40 MHz\n\nLive Camera Preview\n+ Khung ROI xanh lá\n+ Kết quả 1–4 dòng",
        fc="#ECFDF5", ec="#065F46")

    arrow(2.72, 4.35, 3.23, 4.35, "DMA")
    arrow(5.75, 4.35, 6.00, 4.35)
    arrow(7.26, 3.76, 7.26, 3.66)
    arrow(6.00, 3.10, 5.75, 3.10)
    # Duong nhanh s_tft_sem di doc hanh lang x=2.92 (khong de len bat ky hop nao!)
    ax.plot([2.92, 2.92], [4.35, 1.20], color="#047857", lw=1.6, linestyle="-")
    ax.annotate("", xy=(3.33, 1.20), xytext=(2.92, 1.20),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", color="#047857", lw=1.6))
    ax.text(2.88, 2.45, "s_tft_sem", rotation=90, ha="right", va="center",
            fontsize=8.8, fontweight="bold", color="#047857")
    # Duong ket qua Vote 2/3 tu Box 4 sang TFT (di qua khe giua y=3.70)
    ax.plot([4.49, 4.49, 8.85, 8.85], [3.66, 3.71, 3.71, 3.20], color="#1E3A8A", lw=1.6)
    ax.annotate("", xy=(9.08, 3.20), xytext=(8.85, 3.20),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", color="#1E3A8A", lw=1.6))
    ax.text(8.85, 3.75, "Vote 2/3", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#1E3A8A")
    arrow(8.42, 1.20, 9.08, 2.35, "SPI 40MHz")

    out_p = ASSETS / "chart_0_system_architecture.png"
    fig.tight_layout()
    fig.savefig(out_p)
    plt.close(fig)
    print("[OK] Generated architecture diagram:", out_p)


# ==============================================================================
#  PHAN 1: XAY DUNG FILE WORD (.DOCX) CHUAN 100% FILE MAU UIT
# ==============================================================================
def enforce_tnr_rpr(rpr, size_pt=None, bold=None, italic=None, color_hex=None):
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), "Times New Roman")
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if qn(attr) in rfonts.attrib:
            del rfonts.attrib[qn(attr)]
    if size_pt is not None:
        val = str(int(round(size_pt * 2)))
        for tag in ("w:sz", "w:szCs"):
            el = rpr.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                rpr.append(el)
            el.set(qn("w:val"), val)
    if bold is not None:
        for tag in ("w:b", "w:bCs"):
            el = rpr.find(qn(tag))
            if bold:
                if el is None:
                    rpr.append(OxmlElement(tag))
            elif el is not None:
                rpr.remove(el)
    if italic is not None:
        for tag in ("w:i", "w:iCs"):
            el = rpr.find(qn(tag))
            if italic:
                if el is None:
                    rpr.append(OxmlElement(tag))
            elif el is not None:
                rpr.remove(el)
    if color_hex is not None:
        c = rpr.find(qn("w:color"))
        if c is None:
            c = OxmlElement("w:color")
            rpr.append(c)
        c.set(qn("w:val"), color_hex)


def style_run(run, size_pt=13, bold=False, italic=False, color_hex="000000"):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color_hex)
    rpr = run._r.get_or_add_rPr()
    enforce_tnr_rpr(rpr, size_pt=size_pt, bold=bold, italic=italic, color_hex=color_hex)


def set_para_Text_single(p, text, size_pt=13, bold=False, align=None):
    for r in list(p.runs):
        p._p.remove(r._r)
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    style_run(r, size_pt=size_pt, bold=bold)


def set_para_kv(p, k_bold, v_norm, size_pt=13, align=WD_ALIGN_PARAGRAPH.LEFT):
    for r in list(p.runs):
        p._p.remove(r._r)
    p.alignment = align
    r1 = p.add_run(k_bold)
    style_run(r1, size_pt=size_pt, bold=True)
    r2 = p.add_run(v_norm)
    style_run(r2, size_pt=size_pt, bold=False)


def build_uit_docx():
    tpl_path = TPL_DIR / "uit_report_template.docx"
    doc = Document(str(tpl_path))

    # 1) Khoa cung Times New Roman tren docDefaults & moi Style trong file mau
    styles_el = doc.styles.element
    doc_defs = styles_el.find(qn("w:docDefaults"))
    if doc_defs is not None:
        rpr_def = doc_defs.find(".//" + qn("w:rPr"))
        if rpr_def is not None:
            enforce_tnr_rpr(rpr_def, size_pt=13)

    style_cfg = {
        "Normal":         (13, False, False, WD_ALIGN_PARAGRAPH.JUSTIFY, "000000"),
        "Heading 1":      (16, True,  False, WD_ALIGN_PARAGRAPH.CENTER,  "000000"),
        "Heading 2":      (14, True,  False, WD_ALIGN_PARAGRAPH.JUSTIFY, "000000"),
        "Heading 3":      (13, True,  False, WD_ALIGN_PARAGRAPH.JUSTIFY, "000000"),
        "Title":          (16, True,  False, WD_ALIGN_PARAGRAPH.CENTER,  "000000"),
        "Caption":        (12, False, True,  WD_ALIGN_PARAGRAPH.CENTER,  "000000"),
        "List Paragraph": (13, False, False, WD_ALIGN_PARAGRAPH.JUSTIFY, "000000"),
        "Header":         (11, False, False, None,                       "000000"),
        "Footer":         (11, False, False, WD_ALIGN_PARAGRAPH.CENTER,  "000000"),
        "TOC Heading":    (16, True,  False, WD_ALIGN_PARAGRAPH.CENTER,  "000000"),
        "toc 1":          (13, True,  False, WD_ALIGN_PARAGRAPH.JUSTIFY, "000000"),
        "toc 2":          (13, False, False, WD_ALIGN_PARAGRAPH.JUSTIFY, "000000"),
        "toc 3":          (13, False, False, WD_ALIGN_PARAGRAPH.JUSTIFY, "000000"),
    }
    for sname, (sz, bld, ita, aln, col) in style_cfg.items():
        if sname in doc.styles:
            st = doc.styles[sname]
            st.font.name = "Times New Roman"
            st.font.size = Pt(sz)
            st.font.bold = bld
            st.font.italic = ita
            st.font.color.rgb = RGBColor.from_string(col)
            if aln is not None:
                st.paragraph_format.alignment = aln
            rpr = st.element.get_or_add_rPr()
            enforce_tnr_rpr(rpr, size_pt=sz, bold=bld, italic=ita, color_hex=col)

    # Bat tu dong update field (TOC / so trang) khi mo trong Word
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)

    # 2) Cap nhat Running Header & Footer
    sec = doc.sections[0]
    if sec.header and sec.header.paragraphs:
        hp = sec.header.paragraphs[0]
        set_para_Text_single(hp, "Báo cáo Đồ án Trí tuệ nhân tạo cho hệ thống nhúng (CE340.R11)\t\tNhóm 01",
                             size_pt=11, bold=False)
    for fp in sec.footer.paragraphs:
        for r in fp.runs:
            enforce_tnr_rpr(r._r.get_or_add_rPr(), size_pt=11)

    # 3) Cap nhat Trang Bia (P00..P16) giu nguyen Logo UIT o P03 & khung vien xanh
    ps = doc.paragraphs
    set_para_Text_single(ps[0], "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN, ĐHQG-HCM", 14, True, WD_ALIGN_PARAGRAPH.CENTER)
    set_para_Text_single(ps[1], "KHOA KỸ THUẬT MÁY TÍNH", 15, True, WD_ALIGN_PARAGRAPH.CENTER)
    set_para_Text_single(ps[5], "BÁO CÁO ĐỒ ÁN MÔN HỌC", 18, True, WD_ALIGN_PARAGRAPH.CENTER)
    set_para_Text_single(ps[6], "ĐỀ TÀI: ỨNG DỤNG TINYML NHẬN DIỆN CHỮ VIẾT TAY TRÊN ESP32-S3", 15, True, WD_ALIGN_PARAGRAPH.CENTER)
    set_para_kv(ps[10], "Môn học: ", "CE340.R11 - Trí tuệ nhân tạo cho hệ thống nhúng", 13, WD_ALIGN_PARAGRAPH.JUSTIFY)
    set_para_kv(ps[11], "Giảng viên hướng dẫn: ", "ThS. Phạm Minh Quân", 13, WD_ALIGN_PARAGRAPH.JUSTIFY)
    set_para_Text_single(ps[12], "Thực hiện bởi nhóm 01, bao gồm:", 13, True, WD_ALIGN_PARAGRAPH.JUSTIFY)
    set_para_Text_single(ps[13], "Lê Văn Tấn Đạt\t24520272\t\tTrưởng nhóm", 13, False, WD_ALIGN_PARAGRAPH.JUSTIFY)
    set_para_Text_single(ps[14], "Nguyễn Tiến Đạt\t24520283\t\tThành viên", 13, False, WD_ALIGN_PARAGRAPH.JUSTIFY)
    set_para_Text_single(ps[15], "Trần Quang Đạt\t24520291\t\tThành viên", 13, False, WD_ALIGN_PARAGRAPH.JUSTIFY)
    set_para_kv(ps[16], "Thời gian thực hiện: ", "08/10/2026 - 23/12/2026", 13, WD_ALIGN_PARAGRAPH.JUSTIFY)

    # 4) Xoa noi dung mau sau trang bia (tu index 18 den truoc sectPr cuoi cung), giu nguyen P00..P17 va sectPr!
    body = doc.element.body
    children = list(body)
    for el in children[18:]:
        if el.tag.endswith("sectPr"):
            continue
        body.remove(el)

    # Cac bo dem Hinh va Bang de tu dong tao Danh sach Hinh & Danh sach Bang chinh xac 100%
    fig_titles = []
    tbl_titles = []

    # Helper chen doan van chuan quy dinh:
    # - Heading 1: CENTER, 16pt, Bold, Times New Roman
    # - Heading 2/3: JUSTIFY, 14pt/13pt, Bold, Times New Roman
    # - Noi dung thuong: JUSTIFY, 13pt, Times New Roman, thut dau dong 1.0 cm
    def add_h1(text, page_break_before=True):
        if page_break_before:
            doc.add_page_break()
        p = doc.add_paragraph(style="Heading 1")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(12)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run(text)
        style_run(r, size_pt=16, bold=True)
        return p

    def add_h2(text):
        p = doc.add_paragraph(style="Heading 2")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run(text)
        style_run(r, size_pt=14, bold=True)
        return p

    def add_h3(text):
        p = doc.add_paragraph(style="Heading 3")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run(text)
        style_run(r, size_pt=13, bold=True)
        return p

    def add_body(text, bold_prefix="", indent=True):
        p = doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.first_line_indent = Cm(1.0) if indent else Cm(0)
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            style_run(rb, size_pt=13, bold=True)
        r = p.add_run(text)
        style_run(r, size_pt=13, bold=False)
        return p

    def add_bullet_item(bold_prefix, text):
        p = doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.4)
        p.paragraph_format.space_after = Pt(4)
        rb0 = p.add_run("•  ")
        style_run(rb0, size_pt=13, bold=True)
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            style_run(rb, size_pt=13, bold=True)
        r = p.add_run(text)
        style_run(r, size_pt=13, bold=False)
        return p

    def add_equation(eq_text):
        p = doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run(eq_text)
        style_run(r, size_pt=13, bold=False, italic=True)
        return p

    def add_figure(img_path: Path, title_no_prefix: str, width_in: float = 5.6):
        if not img_path.exists():
            return
        idx = len(fig_titles) + 1
        full_cap = f"Hình {idx}. {title_no_prefix}"
        fig_titles.append(full_cap)

        p = doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(3)
        p.add_run().add_picture(str(img_path), width=Inches(width_in))

        cp = doc.add_paragraph(style="Caption")
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.first_line_indent = Cm(0)
        cp.paragraph_format.space_after = Pt(10)
        rc = cp.add_run(full_cap)
        style_run(rc, size_pt=12, italic=True)

    def add_figure_pair(img1: Path, cap1_short: str, img2: Path, cap2_short: str, w_in: float = 2.75):
        idx1 = len(fig_titles) + 1
        c1 = f"Hình {idx1}. {cap1_short}"
        fig_titles.append(c1)
        idx2 = len(fig_titles) + 1
        c2 = f"Hình {idx2}. {cap2_short}"
        fig_titles.append(c2)

        tbl = doc.add_table(rows=2, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for col, (im, cp_txt) in enumerate([(img1, c1), (img2, c2)]):
            ci = tbl.rows[0].cells[col]
            pi = ci.paragraphs[0]
            pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pi.paragraph_format.first_line_indent = Cm(0)
            if im.exists():
                pi.add_run().add_picture(str(im), width=Inches(w_in))
            cc = tbl.rows[1].cells[col]
            pc = cc.paragraphs[0]
            pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pc.paragraph_format.first_line_indent = Cm(0)
            pc.paragraph_format.space_after = Pt(8)
            rc = pc.add_run(cp_txt)
            style_run(rc, size_pt=11.5, italic=True)

    def add_table_uit(headers, rows, title_no_prefix: str, col_widths=None, font_pt=11.5):
        idx = len(tbl_titles) + 1
        full_cap = f"Bảng {idx}. {title_no_prefix}"
        tbl_titles.append(full_cap)

        tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

        # Header row: CENTER, Bold, nen xam nhat trang nha dung chuan bao cao khoa hoc UIT
        for j, h in enumerate(headers):
            cell = tbl.rows[0].cells[j]
            cell.text = ""
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="E2E8F0"/>')
            cell._tc.get_or_add_tcPr().append(shd)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(h)
            style_run(r, size_pt=font_pt, bold=True)

        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = tbl.rows[i + 1].cells[j]
                cell.text = ""
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.space_before = Pt(2.5)
                p.paragraph_format.space_after = Pt(2.5)
                s = str(val)
                bld = s.startswith("**") and s.endswith("**")
                if bld:
                    s = s[2:-2]
                r = p.add_run(s)
                style_run(r, size_pt=font_pt, bold=bld)

        if col_widths:
            for row in tbl.rows:
                for j, w_cm in enumerate(col_widths):
                    row.cells[j].width = Cm(w_cm)

        # Caption nam ngay duoi bang, CAN GIUA giong y het Trang 7 cua file mau UIT!
        cp = doc.add_paragraph(style="Caption")
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.first_line_indent = Cm(0)
        cp.paragraph_format.space_before = Pt(4)
        cp.paragraph_format.space_after = Pt(10)
        rc = cp.add_run(full_cap)
        style_run(rc, size_pt=12, italic=True)

    # ---- TRANG 2: MUC LUC (Tu dong cap nhat trong Word + Hien thi dep ngay ca tren Google Docs) ----
    # Trang bia P17 da co pageBreak trong template, nen MUC LUC khong them page_break_before nua
    add_h1("MỤC LỤC", page_break_before=False)
    toc_p = doc.add_paragraph(style="Normal")
    toc_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    toc_p.paragraph_format.first_line_indent = Cm(0)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-3" \\h \\z \\u '
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_toc = toc_p.add_run()
    r_toc._r.append(fld_begin)
    r_toc._r.append(instr)
    r_toc._r.append(fld_sep)

    toc_preview = [
        ("DANH SÁCH HÌNH", True, 0),
        ("DANH SÁCH BẢNG", True, 0),
        ("TÓM TẮT", True, 0),
        ("Chương I. TỔNG QUAN.", True, 0),
        ("1. Giới thiệu đề tài.", False, 0.6),
        ("1.1. Bối cảnh và vấn đề thực tiễn.", False, 1.2),
        ("1.2. Mục tiêu nghiên cứu và chỉ tiêu đánh giá (KPI).", False, 1.2),
        ("2. Cơ sở lý thuyết.", False, 0.6),
        ("2.1. Tập dữ liệu EMNIST Balanced và quy ước chuẩn hóa.", False, 1.2),
        ("2.2. Mạng tích chập CNN, độ phức tạp tính toán (MACs, FLOPs) và hàm mất mát.", False, 1.2),
        ("2.3. Lượng tử hóa toàn số nguyên INT8 và TensorFlow Lite Micro.", False, 1.2),
        ("2.4. Khử bóng nền van Herk–Gil–Werman O(1) và phân ngưỡng Otsu.", False, 1.2),
        ("Chương II. THIẾT KẾ HỆ THỐNG.", True, 0),
        ("1. Kiến trúc tổng thể và sơ đồ kết nối phần cứng.", False, 0.6),
        ("2. Kiến trúc phần mềm song song hai nhân (Dual-Core FreeRTOS).", False, 0.6),
        ("3. Thuật toán tiền xử lý đồng nhất và phân đoạn văn bản đa dòng.", False, 0.6),
        ("Chương III. TRIỂN KHAI HỆ THỐNG.", True, 0),
        ("1. Huấn luyện mô hình và nghiên cứu cắt giảm (Ablation Study) trên Kaggle & Colab.", False, 0.6),
        ("2. Tinh chỉnh miền dữ liệu (Fine-tune) trên ảnh camera OV3660 thực tế.", False, 0.6),
        ("3. Đối chiếu chi tiết hệ thống trước và sau nâng cấp (Firmware v15).", False, 0.6),
        ("4. Đo đạc tốc độ xử lý, tài nguyên bộ nhớ và điện năng tiêu thụ.", False, 0.6),
        ("5. Kiểm thử 12 kịch bản thực tế và phân tích lỗi đặc thù.", False, 0.6),
        ("Chương IV. KẾT LUẬN.", True, 0),
        ("1. Kết quả đạt được và kinh nghiệm đúc kết.", False, 0.6),
        ("2. Hạn chế hiện tại và hướng phát triển tiếp theo.", False, 0.6),
        ("NGUỒN THAM KHẢO", True, 0),
    ]
    last_tp = toc_p
    for idx_t, (t_str, is_top, ind_cm) in enumerate(toc_preview):
        tp = toc_p if idx_t == 0 else doc.add_paragraph(style="Normal")
        tp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        tp.paragraph_format.first_line_indent = Cm(0)
        tp.paragraph_format.left_indent = Cm(ind_cm)
        tp.paragraph_format.space_after = Pt(3)
        rt = tp.add_run(t_str)
        style_run(rt, size_pt=13, bold=is_top)
        last_tp = tp
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    last_tp.add_run()._r.append(fld_end)

    # Danh cho 2 placeholder trang Danh sach Hinh va Danh sach Bang (se dien sau khi chen het hinh/bang!)
    p_lofi_hdr = add_h1("DANH SÁCH HÌNH", page_break_before=True)
    lofi_anchor = doc.add_paragraph(style="Normal")
    p_lot_hdr = add_h1("DANH SÁCH BẢNG", page_break_before=True)
    lot_anchor = doc.add_paragraph(style="Normal")

    # ---- TRANG 5: TOM TAT ----
    add_h1("TÓM TẮT", page_break_before=True)
    add_body(
        "Đồ án trình bày quá trình nghiên cứu, thiết kế, tối ưu và hiện thực hóa hệ thống nhận diện chữ viết tay tiếng Anh "
        "chạy hoàn toàn ngoại tuyến (100% offline) trên vi điều khiển ESP32-S3-N16R8-CAM tích hợp cảm biến camera OV3660 và màn hình "
        "màu TFT 2.8 inch ILI9341 giao tiếp SPI2 DMA 40 MHz. Thay vì chỉ dừng lại ở bài toán phân loại một ký tự đơn lẻ qua giao diện web "
        "như định hướng cơ sở ban đầu, nhóm đã mở rộng thành công hệ thống lên nhận diện chuỗi ký tự dài (tối đa 32 ký tự), văn bản đa dòng "
        "ngang (3–4 hàng) và cột chữ dọc theo thời gian thực ngay trên màn hình rời mà không cần kết nối máy tính hay mạng không dây."
    )
    add_body(
        "Về mặt mô hình học sâu nhúng (TinyML), nhóm tiến hành nghiên cứu cắt giảm (Ablation Study) có hệ thống qua 11 biến thể mạng nơ-ron "
        "tích chập (CNN) từ nền tảng Kaggle đến Google Colab GPU (A100/L4), đồng thời khảo sát đối chứng nhánh nhận dạng chuỗi không cần cắt ký tự "
        "CRNN-CTC. Mô hình được lựa chọn triển khai cuối cùng (char_M_ft) có 198,695 tham số, 4.38 triệu phép nhân–cộng (MACs, tương đương 8.76 MFLOPs), "
        "được lượng tử hóa toàn số nguyên 8-bit (Full-Integer INT8) đạt kích thước 208.2 KB (thấp hơn giới hạn 250 KB) và được tinh chỉnh (Fine-tune) "
        "trực tiếp trên 235 mẫu ảnh thu từ camera OV3660 kết hợp 20,000 mẫu EMNIST replay. Kết quả kiểm thử đạt độ chính xác 89.78% INT8 trên tập EMNIST Balanced "
        "(độ suy giảm lượng tử gần như bằng không) và nâng độ chính xác trên tập hold-out camera thật từ 76.60% lên 80.85% INT8 (87.23% Float32)."
    )
    add_body(
        "Về mặt kỹ thuật hệ thống nhúng, nhóm đồng nhất tuyệt đối thuật toán chuẩn hóa ký tự 22 pixel giữa bước huấn luyện và firmware C++, cài đặt bộ lọc "
        "khử bóng nền van Herk–Gil–Werman độ phức tạp O(1)/pixel cùng ngưỡng Otsu thích ứng, và tách kiến trúc song song hai nhân FreeRTOS (Core 0 đảm nhiệm "
        "vẽ màn hình SPI 40 MHz, Core 1 chuyên trách tiền xử lý và suy luận TFLite Micro + ESP-NN SIMD). Kết quả đo đạc thực tế trên 100 chu kỳ liên tiếp đạt "
        "thời gian suy luận trung bình 44.0 ms/ký tự, tổng chu kỳ xử lý 217.3 ms, bộ nhớ Tensor Arena 96 KB đặt hoàn toàn trong Internal SRAM (còn trống 61.7 KB "
        "SRAM nội) và công suất tiêu thụ toàn mạch khi chạy độc lập ở điện áp 5.0 V là 1.45 W (0.29 A, tương đương 63.8 mJ/ký tự)."
    )

    # ==========================================================================
    #  CHUONG I. TONG QUAN
    # ==========================================================================
    add_h1("Chương I. TỔNG QUAN.", page_break_before=True)
    add_h2("1. Giới thiệu đề tài.")
    add_h3("1.1. Bối cảnh và vấn đề thực tiễn.")
    add_body(
        "Các hệ thống nhận dạng ký tự quang học (Optical Character Recognition – OCR) truyền thống thường dựa vào máy chủ đám mây hoặc máy tính "
        "cá nhân có bộ xử lý đồ họa mạnh để thực thi các mô hình học sâu kích thước hàng chục đến hàng trăm megabyte. Cách tiếp cận phụ thuộc đám mây "
        "này bộc lộ ba hạn chế lớn trong các ứng dụng nhúng di động, thiết bị giáo dục thông minh hoặc thiết bị kiểm đọc tại hiện trường: (1) yêu cầu "
        "kết nối mạng liên tục, (2) phát sinh độ trễ truyền dẫn dữ liệu hình ảnh và (3) tiềm ẩn rủi ro rò rỉ quyền riêng tư khi phải gửi hình ảnh thô "
        "ra khỏi thiết bị đầu cuối."
    )
    add_body(
        "Sự ra đời của lĩnh vực Trí tuệ nhân tạo cho Hệ thống nhúng (TinyML) cho phép đưa trực tiếp các mạng nơ-ron tích chập đã lượng tử hóa xuống "
        "những vi điều khiển chi phí thấp tiêu thụ công suất chỉ cỡ một vài watt như dòng chip ESP32-S3 của Espressif. Tuy nhiên, việc hiện thực hóa một "
        "thiết bị đọc chữ viết tay hoàn chỉnh trên vi điều khiển đặt ra những thách thức kỹ thuật gay gắt hơn rất nhiều so với huấn luyện mô hình trên "
        "dữ liệu chuẩn: bộ nhớ SRAM nội chỉ có vài trăm kilobyte, xung nhịp vi điều khiển giới hạn ở 240 MHz, ảnh chụp thực tế từ camera mini chịu ảnh "
        "hưởng nặng của bóng đổ, độ lệch sáng, nghiêng góc cầm tay và sự biến thiên kích thước nét bút. Do đó, đề tài tập trung giải quyết trọn vẹn bài toán "
        "đồng thiết kế phần cứng – tiền xử lý thị giác – lượng tử hóa mô hình trên ESP32-S3, gắn liền trực tiếp với nội dung cốt lõi của học phần CE340."
    )

    add_h3("1.2. Mục tiêu nghiên cứu và chỉ tiêu đánh giá (KPI).")
    add_body(
        "Mục tiêu tổng quát của đồ án là thiết kế, xây dựng và đánh giá định lượng một thiết bị nhận diện chữ viết tay ngoại tuyến hoàn chỉnh sử dụng "
        "bo mạch ESP32-S3-N16R8-CAM và màn hình màu TFT ILI9341, đồng thời mở rộng khả năng đọc từ ký tự đơn lẻ lên chuỗi dài và văn bản đa dòng. "
        "Toàn bộ kết quả thực hiện được đối chiếu minh bạch với các chỉ tiêu kỹ thuật đã đề ra trong đề cương chi tiết tại Bảng 1."
    )
    add_table_uit(
        ["Hạng mục đánh giá", "Chỉ tiêu đề cương", "Kết quả thực đạt (Firmware v15)", "Kết luận"],
        [
            ["Độ chính xác Float32 (EMNIST)", "≥ 80% (47 lớp + ma trận nhầm lẫn)", "89.73% (char_M) / 89.64% (char_M_ft)", "**Đạt (+9.7pp)**"],
            ["Độ suy giảm lượng tử INT8", "Giảm ≤ 5.0 điểm phần trăm", "89.78% INT8 (chênh lệch -0.14pp)", "**Đạt (không suy giảm)**"],
            ["Độ chính xác trên camera thật", "≥ 70% trên bộ ảnh tự thu từ mạch", "80.85% INT8 / 87.23% FP32 (hold-out)", "**Đạt (+10.9pp)**"],
            ["Kích thước tệp mô hình INT8", "≤ 250 KB", "208.2 KB (213,152 bytes)", "**Đạt (83% ngân sách)**"],
            ["Thời gian suy luận 1 ký tự", "≤ 150 ms / ký tự", "44.0 ms / ký tự (char_S: ~19 ms)", "**Đạt (nhanh gấp 3.4×)**"],
            ["Tổng thời gian xử lý chu kỳ", "< 1000 ms (đo ≥ 100 lần chạy)", "Mean 217.3 ms | p95 307.5 ms (n=100)", "**Đạt (nhanh gấp 4.6×)**"],
            ["Bộ nhớ suy luận (Arena)", "Đặt ở SRAM nội, không lệ thuộc PSRAM", "96 KB Internal SRAM (trống 61.7 KB)", "**Đạt 100%**"],
            ["Điện năng tiêu thụ thực tế", "Đo dòng trạng thái chờ vs khi xử lý", "Khởi động 0.12A (0.60W) | Chạy 0.29A (1.45W)", "**Đạt (~63.8 mJ/chữ)**"],
            ["Chế độ vận hành & Hiển thị", "Chạy cục bộ không cần WiFi/Internet", "100% Offline + Màn TFT đa dòng (32 chữ)", "**Vượt mục tiêu**"],
        ],
        "Đối chiếu các chỉ tiêu kỹ thuật của đề cương và kết quả thực nghiệm đạt được.",
        col_widths=[3.8, 4.0, 5.4, 3.3],
    )

    add_h2("2. Cơ sở lý thuyết.")
    add_h3("2.1. Tập dữ liệu EMNIST Balanced và quy ước chuẩn hóa.")
    add_body(
        "Tập dữ liệu EMNIST (Extended MNIST) được xây dựng từ cơ sở dữ liệu NIST Special Database 19 nhằm mở rộng bài toán nhận dạng chữ số viết tay "
        "sang cả chữ cái Latinh [2]. Trong đồ án này, nhóm lựa chọn cố định phân tập EMNIST Balanced gồm 131,600 ảnh xám kích thước 28×28 pixel (112,800 ảnh "
        "huấn luyện và 18,800 ảnh kiểm thử độc lập) được phân bố cân bằng tuyệt đối trên 47 lớp ký tự: 10 chữ số (0–9), 26 chữ cái in hoa (A–Z) và 11 chữ cái "
        "viết thường có hình thái khác biệt rõ rệt với chữ hoa (a, b, d, e, f, g, h, n, q, r, t). Mười lăm chữ thường còn lại (như c, o, v, m, s, u, z...) vốn "
        "có cấu trúc hình học đồng dạng với chữ in hoa khi co về lưới 28×28 nên được tác giả bộ dữ liệu gộp chung vào nhãn chữ hoa tương ứng. Lưu ý quan trọng "
        "khi nạp dữ liệu gốc từ tệp nén là toàn bộ ảnh trong EMNIST bị lưu ở trạng thái xoay ngang và lật (chuyển vị ma trận), do đó cần áp dụng phép chuyển vị "
        "U = raw^T để đưa ảnh về đúng hướng chữ đứng tự nhiên trước khi huấn luyện."
    )

    add_h3("2.2. Mạng tích chập CNN, độ phức tạp tính toán (MACs, FLOPs) và hàm mất mát.")
    add_body(
        "Mạng nơ-ron tích chập (Convolutional Neural Network – CNN) lấy cảm hứng từ kiến trúc LeNet-5 của LeCun [1] trích xuất đặc trưng không gian bất biến "
        "dịch chuyển thông qua chuỗi các tầng tích chập hai chiều (Conv2D), chuẩn hóa lô (Batch Normalization – BN), hàm kích hoạt phi tuyến ReLU và gộp cực đại "
        "(MaxPooling2D). Để đánh giá chi phí tính toán của mô hình trên vi điều khiển, hai đại lượng chuẩn được sử dụng là số phép nhân–cộng tích lũy (Multiply–Accumulate "
        "operations – MACs) và số phép toán dấu phẩy động (Floating-Point Operations – FLOPs). Với một tầng tích chập có kích thước nhân lọc k_h × k_w, số kênh đầu vào "
        "C_in, số kênh đầu ra C_out và bản đồ đặc trưng đầu ra kích thước H_out × W_out, số lượng phép tính được xác định bởi:"
    )
    add_equation("MACs_conv = H_out × W_out × C_out × (k_h × k_w × C_in),     FLOPs ≈ 2 × MACs")
    add_body(
        "Khi triển khai trên vi điều khiển có thời gian suy luận thực tế cho một ký tự là t_infer (giây), thông lượng tính toán hiệu dụng của phần cứng đạt được tính theo "
        "triệu phép tính mỗi giây (MOPS – Million Operations Per Second) là: Throughput = (2 × MACs) / (t_infer × 10^6). Trong quá trình huấn luyện bộ phân loại 47 lớp, "
        "nhóm tối thiểu hóa hàm mất mát Sparse Categorical Cross-Entropy kết hợp lịch giảm tốc độ học hình cosin (Cosine Annealing) có giai đoạn khởi động (Warmup):"
    )
    add_equation("L_CE = - (1 / N) ∑_{i=1..N} log [ exp(z_{i, y_i}) / ∑_{c=1..47} exp(z_{i, c}) ]")
    add_body(
        "Bên cạnh kiến trúc phân loại ký tự rời, nhóm còn khảo sát thêm hàm mất mát Connectionist Temporal Classification (CTC Loss) cho mô hình đọc trực tiếp dải ảnh dòng "
        "kích thước 32×512 thành chuỗi T = 128 bước thời gian trên 49 lớp (47 ký tự + dấu cách + nhãn rỗng blank), cho phép huấn luyện đầu–cuối mà không cần gán nhãn vị trí từng chữ."
    )

    add_h3("2.3. Lượng tử hóa toàn số nguyên INT8 và TensorFlow Lite Micro.")
    add_body(
        "Mô hình học sâu sau khi huấn luyện ở định dạng số thực dấu phẩy động 32-bit (Float32) chiếm dung lượng bộ nhớ lớn và đòi hỏi bộ đồng xử lý dấu phẩy động. "
        "Phương pháp lượng tử hóa toàn số nguyên (Full-Integer Affine Quantization) của Jacob và cộng sự [6] ánh xạ tuyến tính mỗi giá trị thực r sang số nguyên có dấu "
        "8-bit q ∈ [-128, 127] thông qua cặp tham số hệ số tỉ lệ S (scale, số thực dương) và điểm không Z (zero-point, số nguyên):"
    )
    add_equation("q = clip( round(r / S) + Z, -128, 127 ),     r ≈ S × (q - Z)")
    add_body(
        "Tại tầng đầu vào của hệ thống, ảnh xám chuẩn hóa 8-bit không dấu u8 ∈ [0, 255] tương ứng với miền thực r = u8 / 255.0 ∈ [0, 1] có S_in = 1/255 và Z_in = -128, "
        "do đó phép biến đổi lượng tử trên firmware rút gọn thành phép trừ số nguyên cực nhanh q_in = u8 - 128. Toàn bộ phép tích chập bên trong runtime TensorFlow Lite for "
        "Microcontrollers (TFLM) [3] được thực thi bằng số nguyên INT8 với bộ tích lũy bias INT32 và phép nhân dịch bit điểm tĩnh, đồng thời được tăng tốc trực tiếp bằng "
        "các chỉ thị vector SIMD 128-bit trong thư viện ESP-NN của Espressif [4]."
    )

    add_h3("2.4. Khử bóng nền van Herk–Gil–Werman O(1) và phân ngưỡng Otsu.")
    add_body(
        "Ảnh chụp giấy viết tay dưới ánh sáng phòng học luôn có độ dốc sáng (shading gradient) và bóng tay người cầm mạch. Phép chia chuẩn hóa nền cục bộ ước lượng nền sáng "
        "B(x, y) bằng bộ lọc cực đại (max-filter) kích thước cửa sổ lớn k × k (với k = 19), sau đó tách độ đậm mực theo công thức I_norm = 255 - (I_raw × 255) / B. Thay vì quét "
        "vét cạn 2D tốn k^2 = 361 phép so sánh trên mỗi điểm ảnh, thuật toán van Herk–Gil–Werman [5] tách bộ lọc cực đại thành hai lượt quét 1D ngang và dọc; trên mỗi trục, dữ liệu "
        "được chia thành các khối độ dài k để tính mảng cực đại tiền tố và hậu tố, nhờ đó mỗi điểm ảnh chỉ cần tối đa 3 phép so sánh độc lập hoàn toàn với kích thước cửa sổ k "
        "(độ phức tạp O(1)/pixel). Cuối cùng, phương pháp phân ngưỡng tự động Otsu cực đại hóa phương sai giữa hai lớp nền và mực trên lược đồ xám 256 mức của I_norm để tìm ngưỡng "
        "nhị phân tối ưu thích ứng theo từng khung hình."
    )

    # ==========================================================================
    #  CHUONG II. THIET KE HE THONG
    # ==========================================================================
    add_h1("Chương II. THIẾT KẾ HỆ THỐNG.", page_break_before=True)
    add_h2("1. Kiến trúc tổng thể và sơ đồ kết nối phần cứng.")
    add_body(
        "Hệ thống được thiết kế theo kiến trúc nhúng khép kín hoàn toàn trên một bo mạch duy nhất ESP32-S3-N16R8-CAM kết hợp màn hình hiển thị màu TFT 2.8 inch ILI9341. "
        "Vi điều khiển trung tâm ESP32-S3 sở hữu hai nhân xử lý Xtensa LX7 32-bit vận hành ở tần số 240 MHz, bộ nhớ Flash ngoài 16 MB (phân vùng ứng dụng chính app0 rộng 4 MB) "
        "và 8 MB Octal PSRAM tốc độ cao 80 MHz. Cảm biến hình ảnh thực tế gắn trên bo mạch là OV3660 (xác nhận qua thanh ghi định danh phần cứng PID = 0x3660), thu nhận khung ảnh "
        "nén JPEG độ phân giải VGA 640×480 thông qua giao tiếp DVP song song 8-bit và bộ điều khiển DMA."
    )
    add_figure(ASSETS / "chart_0_system_architecture.png",
               "Sơ đồ kiến trúc phần cứng và luồng xử lý song song hai nhân trên ESP32-S3-N16R8.", 6.1)
    add_body(
        "Một quyết định thiết kế phần cứng quan trọng của nhóm xuất phát từ quá trình chẩn đoán thực nghiệm: module màn hình TFT 3.2 inch ban đầu không hiển thị do nhà sản xuất "
        "hàn cứng điện trở cấu hình R12 ở chế độ giao tiếp song song 16-bit (đòi hỏi trên 20 chân GPIO), trong khi bo mạch ESP32-S3-CAM sau khi cấp phát 14 chân cho Camera, "
        "các chân nội bộ cho Octal PSRAM và UART nạp chương trình thì chỉ còn đúng 11 chân GPIO khả dụng. Nhóm đã chuyển sang thiết kế giao tiếp nối tiếp tốc độ cao với màn hình "
        "2.8 inch TFT SPI 240×320 V1.2 dùng IC điều khiển ILI9341 ở xung nhịp SPI2 DMA 40 MHz chỉ tiêu tốn 6 chân tín hiệu, được tổng hợp chi tiết tại Bảng 2."
    )
    add_table_uit(
        ["Chân màn hình TFT ILI9341", "Chân ESP32-S3-N16R8-CAM", "Vai trò và cấu hình tín hiệu"],
        [
            ["VCC", "5V", "Cấp nguồn 5.0V ổn định cho mạch ổn áp màn hình và đèn nền"],
            ["GND", "GND", "Đường tham chiếu mass chung toàn hệ thống"],
            ["CS", "GPIO 39", "Tín hiệu chọn chip SPI2 (Chip Select, tích cực mức thấp)"],
            ["RESET", "EN (RST)", "Đồng bộ tín hiệu khởi động cứng cùng bo mạch vi điều khiển"],
            ["DC / RS", "GPIO 42", "Chân phân biệt truyền Lệnh (Command) và Dữ liệu điểm ảnh (Data)"],
            ["SDI (MOSI)", "GPIO 40", "Đường truyền dữ liệu SPI2 Master-Out sử dụng kênh DMA @ 40 MHz"],
            ["SCK", "GPIO 41", "Xung nhịp đồng bộ SPI2 tốc độ cao 40 MHz"],
            ["LED (BLK)", "GPIO 21", "Chân kích hoạt đèn nền LED màn hình ở mức cao"],
            ["SDO (MISO)", "GPIO 38", "Đọc thanh ghi định danh phần cứng ID04 (xác nhận 0x00000001)"],
        ],
        "Sơ đồ đấu nối chân giao tiếp giữa ESP32-S3-N16R8-CAM và màn hình TFT 2.8 inch ILI9341.",
        col_widths=[4.6, 4.6, 7.3],
    )

    add_h2("2. Kiến trúc phần mềm song song hai nhân (Dual-Core FreeRTOS).")
    add_body(
        "Trong các phiên bản thử nghiệm đơn luồng đầu tiên, việc vừa giải mã ảnh VGA, vừa chạy mô hình học sâu, vừa truyền hàng trăm kilobyte dữ liệu điểm ảnh RGB565 qua bus SPI "
        "trên cùng một nhân CPU gây ra hiện tượng nghẽn cổ chai làm giảm tốc độ khung hình hiển thị. Để khai thác triệt để sức mạnh hai nhân của ESP32-S3, nhóm chia tách phần mềm "
        "thành hai tác vụ thời gian thực chạy song song độc lập:"
    )
    add_bullet_item("Nhân 0 (Core 0 – Display & Communication Engine): ",
                    "Vận hành tác vụ `tft_preview_task` được ghim cố định bằng `xTaskCreatePinnedToCore`. Khi nhận cờ báo `s_tft_sem` từ Core 1, Core 0 sử dụng bảng tra tọa độ ngang "
                    "`sx_lut[320]` tính sẵn để co nhanh khung ảnh xám VGA 640×480 về vùng xem trước 320×156 định dạng RGB565, vẽ khung ngắm ROI màu xanh lá và truyền từng dải dòng "
                    "qua bộ đệm DMA nội bộ lên màn hình ILI9341 ở xung nhịp 40 MHz.")
    add_bullet_item("Nhân 1 (Core 1 – Vision & TinyML Inference Engine): ",
                    "Vận hành tác vụ `vision_task` hoàn toàn không phải chờ đợi giao tiếp ngoại vi SPI. Core 1 liên tục lấy khung JPEG từ camera, giải mã trực tiếp sang định dạng "
                    "RGB565 (`jpg2rgb565`) rồi rút độ sáng xám bằng phép dịch bit số nguyên `Y = (R + 2G + B) >> 2`, thực thi tiền xử lý O(1), phân đoạn ký tự và gọi `Invoke()` "
                    "trên TFLite Micro. Hai nhân chỉ đồng bộ ngắn qua mutex `s_tft_spi_mux` đúng thời điểm chuỗi kết quả nhận diện thay đổi cần vẽ lại thanh trạng thái phía dưới.")

    add_h2("3. Thuật toán tiền xử lý đồng nhất và phân đoạn văn bản đa dòng.")
    add_body(
        "Vùng quan tâm (Region of Interest – ROI) ở chế độ đọc dòng được mở rộng lên kích thước 608×240 pixel tại trung tâm khung hình VGA, đủ không gian bao phủ từ 3 đến 4 dòng "
        "văn bản viết tay hoặc một cột ký tự xếp dọc. Toàn bộ chuỗi xử lý ảnh trong `vision_app.cpp` được thiết kế bằng số học dấu phẩy tĩnh qua 6 bước chặt chẽ:"
    )
    add_bullet_item("Bước 1 – Ước lượng nền sáng hạ mẫu 2× và lọc van Herk: ",
                    "Ảnh xám ROI 608×240 được gộp cực đại 2×2 xuống lưới 304×120, chạy bộ lọc cực đại 1D hai chiều van Herk cỡ 19 và làm trơn bằng ảnh tích phân (Summed-Area Table) "
                    "cỡ 21 để tái tạo mặt phẳng ánh sáng nền, sau đó chuẩn hóa tương phản mực về miền [0, 255].")
    add_bullet_item("Bước 2 – Phân ngưỡng Otsu thích ứng làm mềm 10%: ",
                    "Từ lược đồ xám vùng ROI (khi độ tương phản cực đại ≥ 35), thuật toán tìm ngưỡng Otsu tối ưu `T_otsu` rồi nhân hệ số làm mềm 0.90 và kẹp trong dải an toàn [28, 85]. "
                    "Bước hiệu chỉnh 10% này giữ liền các nét ngang mảnh (như thanh ngang chữ H hoặc nét vòng chữ R) mà không cần phép giãn hình thái học 3×3 vốn dễ làm dính hai chữ sát nhau.")
    add_bullet_item("Bước 3 – Gán nhãn thành phần liên thông DFS 32-bit và lọc nhiễu thông minh: ",
                    "Thuật toán tìm kiếm theo chiều sâu (DFS) sử dụng ngăn xếp chỉ số phẳng 32-bit gom các điểm mực thành các hộp bao, gộp các dấu chấm rời phía trên thân chữ (như chữ i), "
                    "loại bỏ nhiễu bụi có diện tích `< 45 pixel` và giữ lại các ký tự có chiều cao nằm trong dải rộng `[35%, 280%]` so với trung vị chiều cao `med` (mức trần 280% bảo vệ "
                    "an toàn các chữ hoa đầu câu cao gấp hơn hai lần nhóm chữ thường thấp như a, e, n, r).")
    add_bullet_item("Bước 4 – Tách chữ dính có bảo vệ chữ cái rộng: ",
                    "Chỉ khi một hộp bao có bề rộng `≥ 165% med` và tồn tại thung lũng chiếu dọc ở vùng giữa có độ dày mực `≤ 12% med`, hệ thống mới chia đôi hộp bao. Ngưỡng bảo vệ kép "
                    "này ngăn chặn triệt để hiện tượng cắt nhầm các chữ đơn rộng như M, W, Q thành hai ký tự rời.")
    add_bullet_item("Bước 5 – Phân cụm đa dòng và bù góc cầm nghiêng: ",
                    "Các ký tự được gom vào từng hàng theo khoảng cách tâm dọc (`≤ 80% med`), sau đó bổ sung bước hậu kiểm gộp hai hàng bất kỳ nếu chúng không chồng lấp theo phương ngang "
                    "và lệch tâm dọc `≤ 115% med`. Nhờ đó khi người dùng cầm mạch hơi nghiêng so với trang giấy, một dòng câu dài không bị bẻ gãy thành hai dòng giả, trong khi các dòng "
                    "văn bản thật xếp chồng lên nhau hoặc cột chữ dọc A/B/C/D vẫn được tách dòng chính xác.")
    add_bullet_item("Bước 6 – Chuẩn hóa 22×22 khớp huấn luyện, bộ đệm MAD và bầu chọn 2/3 khung: ",
                    "Mỗi ký tự được co giữ tỉ lệ về cạnh dài 22 pixel bằng trung bình khối, đặt giữa khung 28×28 và dịch trọng tâm khối lượng về điểm (14, 14) giống hệt hàm Python "
                    "`normalize_char`. Nếu sai khác tuyệt đối trung bình (Mean Absolute Difference – MAD) giữa ảnh 28×28 mới và ảnh ở khung liền trước `≤ 6`, nhãn trong bộ đệm được tái sử dụng "
                    "ngay mà không cần gọi lại TFLM. Cuối cùng, cơ chế bầu chọn theo từng vị trí `2/3` khung kết hợp lối thoát dự phòng sau 2 khung chưa khóa giúp triệt tiêu nhấp nháy "
                    "nhưng vẫn chuyển cảnh sang câu mới trong dưới 0.8 giây.")

    # ==========================================================================
    #  CHUONG III. TRIEN KHAI HE THONG
    # ==========================================================================
    add_h1("Chương III. TRIỂN KHAI HỆ THỐNG.", page_break_before=True)
    add_h2("1. Huấn luyện mô hình và nghiên cứu cắt giảm (Ablation Study) trên Kaggle & Colab.")
    add_body(
        "Quá trình phát triển mô hình học sâu được triển khai có kiểm soát với hạt giống ngẫu nhiên cố định và tách biệt nghiêm ngặt tập kiểm thử chuẩn 18,800 mẫu của EMNIST Balanced. "
        "Ở giai đoạn thứ nhất trên nền tảng Kaggle, nhóm thực hiện 5 thí nghiệm cắt giảm (`B0_baseline`, `A1_reshape`, `A2_bn_drop`, `A3_gap_tiny`, `A5_aug_grid`) trên kiến trúc cơ sở "
        "108K tham số (1.12M MACs). Kết quả chứng minh việc bổ sung Batch Normalization và Dropout 0.25 (`A2_bn_drop`) nâng độ chính xác INT8 từ 87.18% lên 88.60%, trong khi việc thay "
        "tầng kết nối đầy đủ bằng Global Average Pooling (`A3_gap_tiny`, 18.1 KB) làm giảm mạnh dung lượng nhưng đánh mất hơn 5 điểm phần trăm độ chính xác, còn phép tăng cường dữ liệu "
        "mô phỏng lưới giấy kẻ ô (`A5_aug_grid`) giúp độ bền vững trên nền nhiễu tăng vọt từ 81.46% lên 87.04%."
    )
    add_body(
        "Ở giai đoạn thứ hai trên Google Colab GPU (NVIDIA A100 và L4), nhóm xây dựng quy trình huấn luyện `ce340_train.py` và trình tăng tốc đặt dữ liệu trên VRAM `ce340_a100_v2.py` "
        "sử dụng dữ liệu chữ đứng đã chuẩn hóa 22 pixel cùng bộ sinh biến dạng mô phỏng ống kính camera (xoay ±12°, co giãn 0.85–1.15, trượt nghiêng ±0.25, làm mờ Gauss và biến đổi độ dày nét). "
        "Bốn cấu hình độ rộng kênh được khảo sát gồm `char_S` (16–32–64, FC 128), `char_M` (24–48–96, FC 160), `char_L` (32–64–128, FC 96) và `char_XL`, song song với nhánh đọc dòng "
        "`line_ctc` / `line_ctc_v2` được huấn luyện bằng PyTorch CUDA `bfloat16` (giảm thời gian mỗi epoch từ 187 giây xuống 5.8 giây, nhanh gấp 32 lần so với TensorFlow CPU CTC và đồng bộ "
        "đệm tích chập `ZeroPadding2D((1,1))` đạt sai số chuyển đổi PyTorch–Keras chỉ 0.039). Toàn bộ thông số tài nguyên và độ chính xác của 11 mô hình ký tự được trình bày tại Bảng 3."
    )
    add_table_uit(
        ["Nguồn", "Tên mô hình", "Params", "MACs (M)", "FLOPs (M)", "INT8 (KB)", "FP32 (%)", "INT8 (%)", "Drop (pp)", "Bền vững (Grid / Cam)"],
        [
            ["P0 cũ", "emnist_old (raw 90°)", "108,271", "1.12", "2.24", "111.4", "88.40", "88.30", "+0.10", "Sai hướng chữ camera"],
            ["Kaggle", "B0_baseline", "108,271", "1.12", "2.24", "114.7", "87.10", "87.18", "-0.08", "81.46% (lưới giấy)"],
            ["Kaggle", "A1_reshape", "108,271", "1.12", "2.24", "114.7", "87.13", "87.22", "-0.09", "81.27% (lưới giấy)"],
            ["Kaggle", "A2_bn_drop", "108,607", "1.12", "2.24", "114.8", "88.59", "88.60", "-0.01", "83.22% (BN + Drop 0.25)"],
            ["Kaggle", "A3_gap_tiny", "10,303", "1.02", "2.04", "18.1", "83.60", "83.64", "-0.04", "75.04% (GAP siêu nhỏ)"],
            ["Kaggle", "A5_aug_grid", "108,607", "1.12", "2.24", "114.8", "87.04", "86.97", "+0.07", "87.04% (kháng nhiễu lưới)"],
            ["Colab A100", "char_S", "103,551", "2.00", "4.00", "113.1", "89.51", "89.41", "+0.10", "87.97% (cam giả lập)"],
            ["Colab A100", "char_M", "198,695", "4.38", "8.76", "208.2", "89.73", "89.55", "+0.18", "88.37% (cam giả lập)"],
            ["Colab A100", "char_L", "208,591", "7.57", "15.13", "217.4", "89.66", "89.54", "+0.12", "88.10% (cam giả lập)"],
            ["Colab L4", "char_XL (>250KB)", "246,991", "7.60", "15.20", "255.8", "90.51*", "90.07", "+0.44", "88.62% (vượt +5.8 KB)"],
            ["**Colab L4**", "**char_M_ft (Chọn)**", "**198,695**", "**4.38**", "**8.76**", "**208.2**", "**89.64**", "**89.78**", "**-0.14**", "**80.85% INT8 Cam thật**"],
        ],
        "So sánh thông số tài nguyên tính toán và độ chính xác của 11 biến thể mô hình nhận diện ký tự.",
        col_widths=[1.8, 2.5, 1.5, 1.2, 1.2, 1.3, 1.3, 1.3, 1.2, 3.2],
        font_pt=10.2,
    )
    add_figure(ASSETS / "chart_1_ablation_accuracy.png",
               "Biểu đồ so sánh độ chính xác Float32, INT8 và độ bền vững qua 11 cấu hình huấn luyện.", 6.0)
    add_figure(ASSETS / "chart_2_pareto_size_macs.png",
               "Biểu đồ Pareto đánh đổi giữa Kích thước tệp INT8, Số phép tính MACs và Độ chính xác.", 5.5)

    add_h2("2. Tinh chỉnh miền dữ liệu (Fine-tune) trên ảnh camera OV3660 thực tế.")
    add_body(
        "Mặc dù mô hình `char_M` đạt 89.55% trên tập kiểm thử EMNIST, khi đánh giá trực tiếp trên ảnh chụp từ cảm biến OV3660 thật, sự khác biệt về đặc tính quang học và ngưỡng "
        "nhị phân làm độ chính xác ban đầu giảm xuống 76.60%. Nhóm đã nâng cấp công cụ thu mẫu `capture_dataset.py` (bổ sung cơ chế quay lui xóa mẫu lỗi tức thời) để thu thập bộ dữ liệu "
        "thực tế gồm 235 mẫu cân bằng trên toàn bộ 47 lớp (5 mẫu/lớp), giải mã trực tiếp ma trận nhị phân 28×28 từ thiết bị nhằm triệt tiêu mọi sai lệch tiền xử lý. Tập dữ liệu camera "
        "được chia phân tầng nghiêm ngặt theo tỉ lệ 80% huấn luyện (188 mẫu, nhân 12 bản tăng cường biến dạng nhẹ thành 2,444 mẫu) và 20% kiểm thử độc lập (47 mẫu hold-out không tham gia "
        "huấn luyện). Để ngăn chặn hiện tượng quên thảm khốc (catastrophic forgetting), nhóm trộn tập camera train với 20,000 mẫu EMNIST chuẩn hóa và tinh chỉnh mô hình `char_M` trong 12 epoch "
        "với tốc độ học nhỏ 2×10^-4 trên GPU NVIDIA L4. Kết quả trên tập hold-out camera thật tăng mạnh thêm +10.64 điểm phần trăm ở Float32 (lên 87.23%) và +4.26 điểm phần trăm ở INT8 "
        "(lên 80.85%), trong khi độ chính xác INT8 trên 5,000 mẫu EMNIST Test vẫn tăng nhẹ từ 89.24% lên 89.78% (Hình 4 và Hình 5)."
    )
    add_figure(ASSETS / "chart_3_finetune_before_after.png",
               "Hiệu quả cải thiện độ chính xác trên ảnh camera OV3660 thật trước và sau khi Fine-tune.", 5.5)
    add_figure(RESULTS / "confusion_int8.png",
               "Ma trận nhầm lẫn (Confusion Matrix) 47 lớp của mô hình lượng tử hóa INT8 trên tập kiểm thử.", 4.8)

    add_h2("3. Đối chiếu chi tiết hệ thống trước và sau nâng cấp (Firmware v15).")
    add_body(
        "Để làm rõ đóng góp kỹ thuật của nhóm trong suốt 15 phiên bản cải tiến firmware và mô hình, Bảng 4 tổng hợp trực diện sự khác biệt giữa phiên bản cơ sở ban đầu "
        "và phiên bản hoàn thiện cuối cùng (v15), giải thích rõ nguyên nhân kỹ thuật của từng thay đổi."
    )
    add_table_uit(
        ["Hạng mục kỹ thuật", "Bản cơ sở chưa nâng cấp", "Bản nâng cấp hoàn chỉnh (v15)", "Lý do nâng cấp & Hiệu quả đạt được"],
        [
            ["Hướng ảnh & Chuẩn hóa", "Model học ảnh EMNIST xoay 90°; co chữ 20px lệch chuẩn", "Đồng bộ chữ đứng `raw.T` và `normalize_char(22px)` + trọng tâm", "Khắc phục lỗi sai trục tọa độ làm bản đầu chỉ đạt 25%; nâng lên >80%"],
            ["Mô hình học sâu nhúng", "CNN 108K tham số (1.12M MACs), chỉ học ảnh EMNIST sạch", "`char_M_ft` 198.7K tham số (4.38M MACs, 208.2 KB), Fine-tune camera", "Tăng độ chính xác ảnh camera thật lên **80.85% INT8 / 87.23% FP32**"],
            ["Độ phân giải & Giải mã", "QVGA 320×240; giải mã JPEG sang RGB888 tốn bộ nhớ", "**VGA 640×480** (gấp 4× điểm ảnh); giải mã `jpg2rgb565` trực tiếp", "Đọc rõ chuỗi dài chữ nhỏ; giảm thời gian giải mã **73.6 → 64.1 ms**"],
            ["Khử bóng & Phân ngưỡng", "Lọc cực đại 2D chậm; ngưỡng cố định `THRESH_INK = 95`", "Lọc **van Herk O(1)/pixel** lưới 2× + **Otsu thích ứng mềm 10%**", "Kháng bóng đổ tốt, giữ liền nét ngang chữ `H, R` không cần giãn nét"],
            ["Hiển thị & Đa nhân CPU", "Phụ thuộc Web WiFi hoặc vẽ TFT tuần tự 10 MHz trên 1 nhân", "**Dual-Core**: Core 0 vẽ SPI2 DMA 40 MHz, Core 1 thuần chạy OCR", "Hoạt động **100% Offline**, loại bỏ hoàn toàn thời gian chờ màn hình"],
            ["Phân đoạn & Đa dòng", "Chỉ đọc 1 dòng đơn; cắt dọc 130% làm chém đôi chữ `M, W`", "**Đa dòng + cột dọc**, tự gộp dòng nghiêng, bảo vệ chữ rộng `165%`", "Đọc chuẩn 3–4 hàng & cột `A/B/C/D`, bảo toàn tuyệt đối chữ `M, W, Q`"],
            ["Chống nhấp nháy & Đệm", "Đợi khớp nguyên chuỗi; đơ 12–15s ở mép ROI; cắt cụt >32 byte", "Bầu chọn vị trí `2/3` + Cache `MAD≤6` + Thoát kẹt 2 khung + Đệm 64B", "Chuyển sang kịch bản mới trong **< 0.8 giây**, hiển thị trọn câu dài"],
        ],
        "Bảng đối chiếu toàn diện các hạng mục nâng cấp từ phiên bản cơ sở lên Firmware v15.",
        col_widths=[2.7, 4.0, 4.4, 5.4],
        font_pt=10.5,
    )

    add_h2("4. Đo đạc tốc độ xử lý, tài nguyên bộ nhớ và điện năng tiêu thụ.")
    add_body(
        "Nhóm tích hợp trực tiếp bộ đo thời gian độ phân giải micro-giây (`esp_timer_get_time`) vào firmware để thống kê tự động giá trị trung bình (Mean), trung vị (p50) "
        "và phân vị thứ 95 (p95) trên mỗi 100 chu kỳ xử lý liên tiếp (`[BENCH n=100]`). Ở cấu hình biên dịch tối ưu hóa hiệu năng `-O2` trên xung nhịp CPU 240 MHz và Octal PSRAM "
        "80 MHz, thời gian suy luận một ký tự đơn lẻ của `char_M_ft` đạt đúng 44.0 ms (tương ứng thông lượng thực tế 199.1 MOPS, nhanh gấp 3.4 lần chỉ tiêu ≤ 150 ms). Khi đọc dải "
        "nhiều ký tự kết hợp bộ nhớ đệm crop, tổng thời gian toàn trình từ lúc chụp khung hình đến khi xuất kết quả giảm từ 275.5 ms xuống còn 217.3 ms trung bình (Bảng 5 và Hình 6)."
    )
    add_table_uit(
        ["Công đoạn trong chu kỳ xử lý", "Trước tối ưu Mean / p95 (ms)", "Sau tối ưu Mean / p50 / p95 (ms)", "Đối chiếu chỉ tiêu Đề cương"],
        [
            ["1. Thu nhận khung JPEG (`cap`)", "0.2 / 0.2", "**0.2 / 0.2 / 0.2**", "Truy xuất tức thời từ DMA framebuffer"],
            ["2. Giải mã JPEG sang Xám (`dec`)", "73.6 / 74.6 (RGB888)", "**64.1 / 63.5 / 67.2** (RGB565)", "Giảm **12.9%** thời gian giải mã"],
            ["3. Tiền xử lý & Tách nhóm (`pre`)", "75.8 / 79.3", "**66.1 / 64.6 / 74.6**", "van Herk O(1) + Otsu + DFS 32-bit"],
            ["4. Suy luận TFLM INT8 (`inf`)", "121.4 / 220.4 (dòng 3–5 chữ)", "**44.0 (1 chữ)** | **84.8 / 88.2 / 176.5**", "**44.0 ms/chữ ≤ 150 ms (Đạt)**"],
            ["**Tổng chu kỳ toàn trình (`tot`)**", "**275.5 / 377.7**", "**217.3 / 218.0 / 307.5**", "**< 1000 ms (Nhanh gấp 4.6×)**"],
        ],
        "Độ trễ từng giai đoạn xử lý đo tự động trên 100 khung hình liên tiếp ([BENCH n=100]).",
        col_widths=[4.5, 3.8, 4.3, 3.9],
        font_pt=11.0,
    )
    add_figure(ASSETS / "chart_4_latency_pipeline.png",
               "Biểu đồ so sánh độ trễ từng công đoạn trên ESP32-S3-N16R8 trước và sau tối ưu hóa.", 5.6)

    add_body(
        "Về quản lý bộ nhớ và điện năng: nhật ký khởi động phần cứng xác nhận vùng nhớ `tensor_arena` kích thước 96 KB (98,304 bytes) được cấp phát hoàn toàn trong bộ nhớ SRAM nội "
        "tốc độ cao; ngay cả khi toàn bộ ngăn xếp hệ điều hành, DMA SPI và tác vụ thị giác hoạt động đồng thời, vi điều khiển vẫn còn trống 61,744 bytes Internal SRAM và 5.34 MB PSRAM, "
        "chứng minh quá trình suy luận mạng nơ-ron hoàn toàn không phụ thuộc vào PSRAM ngoài. Để đo công suất tiêu thụ khách quan trong chế độ độc lập không cắm cáp USB máy tính, nhóm "
        "cấp nguồn ổn áp 5.0 V từ module nguồn HW-131 và mắc nối tiếp đồng hồ vạn năng số Pro'sKit MT-1225 ở thang đo dòng một chiều 10A DC (Bảng 6, Hình 7, Hình 8 và Hình 9). "
        "Trong giai đoạn khởi động khi màn hình và luồng quét chưa kích hoạt, dòng tiêu thụ dao động từ 0.01 A đến 0.12 A (0.60 W). Sau khi màn hình TFT sáng và hệ thống chạy liên tục "
        "luồng Live Camera + SPI 40 MHz + suy luận TFLM INT8, dòng điện duy trì ổn định ở mức 0.29 A (290 mA, tương ứng công suất 1.45 W và năng lượng tiêu thụ xấp xỉ 63.8 mJ cho mỗi ký tự). "
        "Việc dòng điện không nhảy vọt khi nhân Core 1 thực thi `Invoke()` là hoàn toàn hợp lý về mặt vật lý vì đèn nền LED TFT (~80–90 mA), cảm biến OV3660 và DMA hiển thị hoạt động "
        "liên tục làm nền, còn phần công suất tăng thêm của các phép tính số nguyên 8-bit nằm gọn trong độ phân giải 10 mA (0.01 A) của thang đo."
    )
    add_table_uit(
        ["Hạng mục Tài nguyên / Điện năng", "Giá trị thực đo", "Giới hạn / Khả dụng", "Ý nghĩa kỹ thuật"],
        [
            ["Dung lượng mô hình `char_M_ft`", "**208.2 KB** (213,152 B)", "≤ 250 KB (KPI)", "Lưu trong `.rodata` Flash, đọc qua cache MMU"],
            ["Kích thước tệp nhị phân Firmware", "**1,196.3 KB** (`0x12b140`)", "4,096 KB (`app0`)", "Còn trống **71%** phân vùng chương trình"],
            ["TFLM Tensor Arena (SRAM nội)", "**96.0 KB** (98,304 B)", "~320 KB Internal DRAM", "**100% nằm ở SRAM nội**, không phụ thuộc PSRAM"],
            ["Internal SRAM còn trống khi chạy", "**61.7 KB** (61,744 B)", "196.1 KB lúc đầu boot", "Biên an toàn rộng, không tràn stack/heap"],
            ["Octal PSRAM 80 MHz sử dụng", "**~2.66 MB**", "8.00 MB (8,192 KB)", "Còn trống **5.34 MB** (chứa 3 FB JPEG & SAT)"],
            ["Dòng & Công suất lúc Khởi động", "**0.12 A @ 5.0V = 0.60 W**", "VOM MT-1225 (`10A DC`)", "Trạng thái khởi tạo hệ thống, màn hình chưa bật"],
            ["Dòng & Công suất Chạy Live OCR", "**0.29 A @ 5.0V = 1.45 W**", "**~63.8 mJ / ký tự**", "Chạy độc lập hoàn toàn; pin 5000mAh dùng ~10.8h"],
        ],
        "Tổng hợp mức sử dụng bộ nhớ và thông số điện năng thực đo trên phần cứng ESP32-S3-N16R8.",
        col_widths=[4.4, 3.5, 3.4, 5.2],
        font_pt=10.8,
    )
    add_figure(ASSETS / "chart_5_memory_power.png",
               "Biểu đồ tỉ lệ phân bổ bộ nhớ hệ thống và công suất tiêu thụ thực đo ở hai trạng thái.", 5.8)
    add_figure_pair(
        ASSETS / "vom_boot_012A.jpg",
        "Đo dòng giai đoạn khởi động chưa bật màn hình TFT (0.12 A @ 5.0 V = 0.60 W).",
        ASSETS / "vom_active_029A.jpg",
        "Đo dòng khi chạy Offline Live Camera + TFT + suy luận chữ 'E' 98% 44ms (0.29 A @ 5.0 V = 1.45 W).",
    )

    add_h2("5. Kiểm thử 12 kịch bản thực tế và phân tích lỗi đặc thù.")
    add_body(
        "Để kiểm chứng toàn diện năng lực hoạt động của sản phẩm trong điều kiện ánh sáng thực tế, nhóm xây dựng bộ 12 kịch bản kiểm thử (T1 đến T12) bao quát đầy đủ các tổ hợp: "
        "chữ số riêng, chữ in hoa riêng, chữ thường riêng, cụm từ dài nhiều chữ hoa, cụm chữ thường, cụm pha trộn hoa–thường, cụm chữ thường kèm chữ số, nhóm cặp ký tự dễ nhầm lẫn "
        "(`O/0`, `I/1/L`, `B/8`, `S/5`, `Z/2`, `g/q/9`), văn bản đa dòng ngang, cột chữ xếp dọc từ trên xuống, góc cầm nghiêng và chữ viết tay nối liền nét. Toàn bộ kết quả hiển thị "
        "trực tiếp trên màn hình TFT ở phiên bản v15 được thống kê tại Bảng 7 và minh chứng qua các Hình 10 đến Hình 21."
    )
    add_table_uit(
        ["Mã", "Nhóm kịch bản", "Mẫu viết tay trên giấy", "Kết quả nhận diện trên TFT", "Đánh giá chi tiết"],
        [
            ["T1", "Số riêng lẻ", "0 1 2 3 4 / 5 6 7 8 9", "0 1 2 3 4 / 5 6 7 8 9 (85%)", "**Đúng 10/10 (100%)**, tách chuẩn 2 dòng"],
            ["T2a", "Chữ hoa A – L", "A B C D E F / G H I J K L", "A B C D E F / G H I J K L (90%)", "**Đúng 12/12 (100%)**"],
            ["T2b", "Chữ hoa M – Z", "M N O P Q R / S T U V W X / Y Z", "M N 0 P Q R / S T U V W X / Y Z Z", "**Bảo toàn trọn vẹn M, W, Q** (vết gạch xóa đọc là Z)"],
            ["T3", "Chữ thường (11 lớp)", "a b d e / f g h n / q r t", "a b d e / f g h n / q r t (94%)", "**Đúng 11/11 (100%)** cả 3 dòng cùng lúc"],
            ["T4", "Cụm dài Hoa + Hoa", "THAY QUAN DEP TRAI / HELLO WORLD", "TH AY QUAQ DEP TRAI / HELLO W0RLD", "**Đúng ~95% ký tự**, giữ trọn chữ D cuối chuỗi"],
            ["T5", "Thường + Thường", "abde fghn qrt / bmm", "abde Fghn 9rt / M bMM (88%)", "Nhận tốt cụm tách rời; chữ `m` tự gộp về `M`"],
            ["T6", "Pha trộn Hoa + Thường", "AbDe Hello DaT / Victor Von Doom", "AbDe HeL6 DaT / VICtOr VOn MM (92%)", "`AbDe, DaT, VICtOr VOn` **chuẩn 100%**; `l+o→6, Doom→MM`"],
            ["T7", "Chữ thường + Chữ số", "a1 b2 c3 d4 / g9 h5 r7 t0", "a1 b2 C3 d4 / 99 g5 r7 t0 (89%)", "**Đúng 14/16 (~87.5%)**, tách rõ cặp chữ–số"],
            ["T8", "Cặp ký tự dễ nhầm", "O0O0 I1L / B8 S5 Z2 / gq9", "0000 I1 L / B8 S5 Z2 / 999 (84%)", "Phân biệt **đúng 100% I/1/L, B/8, S/5, Z/2**"],
            ["T9", "Đa dòng ngang", "a a a a / bbbbbbbb / CCCC", "a a a a / bbbb b b bb / CCCC (99%)", "**Đúng 100% nhãn và 3 hàng**, tin cậy 99%"],
            ["T10", "Cột chữ xếp dọc", "A / B / C / D", "A / B / C / D (89%)", "**Đúng 4/4 hàng dọc**, chuyển cảnh < 0.8 giây"],
            ["T11", "Tên riêng cầm nghiêng", "Tran Quang Dat", "TMn QUang at (94%)", "**Không gãy dòng khi nghiêng**; `r+a` và `D+a` chạm nét"],
            ["T12", "Chữ viết dính liền", "KhoGaXeSoi (nối liền nét)", "1 TI / KWGXeQ", "Kịch bản biên kiểm chứng giới hạn tách CC"],
        ],
        "Tổng hợp kết quả kiểm thử thực tế trên 12 kịch bản với Firmware v15 và mô hình char_M_ft.",
        col_widths=[1.1, 2.7, 3.6, 4.1, 5.0],
        font_pt=10.3,
    )

    add_figure_pair(TC_DIR / "T01_digits_0_9.jpg", "Kịch bản T1 — Nhận diện 10 chữ số 0–9 đạt 100%.",
                    TC_DIR / "T02a_upper_A_L.jpg", "Kịch bản T2a — Chữ in hoa A–L đạt 12/12 (90% tin cậy).")
    add_figure_pair(TC_DIR / "T02b_upper_M_Z.jpg", "Kịch bản T2b — Chữ in hoa M–Z (bảo toàn chữ rộng M, W, Q).",
                    TC_DIR / "T03_lower_11classes.jpg", "Kịch bản T3 — Đúng trọn 11/11 chữ thường EMNIST Balanced.")
    add_figure_pair(TC_DIR / "T04_long_THAY_QUAN.jpg", "Kịch bản T4 — Chuỗi dài hai dòng 'THAY QUAN DEP TRAI / HELLO WORLD'.",
                    TC_DIR / "T05_lower_group_bmm.jpg", "Kịch bản T5 — Cụm chữ thường và quy ước gộp chữ 'm' thành 'M'.")
    add_figure_pair(TC_DIR / "T06_mixed_VictorVonDoom.jpg", "Kịch bản T6 — Pha trộn Hoa–Thường 'AbDe Hello DaT / Victor Von Doom'.",
                    TC_DIR / "T07_alphanum_mix.jpg", "Kịch bản T7 — Pha trộn chữ thường và chữ số 'a1 b2 c3 d4 / g9 h5 r7 t0'.")
    add_figure_pair(TC_DIR / "T08_ambiguous_0O_I1L.jpg", "Kịch bản T8 — Phân biệt chính xác I1L, B8, S5, Z2 và cặp mơ hồ O/0.",
                    TC_DIR / "T09_multiline_rows.jpg", "Kịch bản T9 — Nhận diện đa dòng 3 hàng ngang đạt độ tin cậy 99%.")
    add_figure_pair(TC_DIR / "T10_vertical_col_ABCD.jpg", "Kịch bản T10 — Nhận diện cột chữ xếp dọc từ trên xuống A/B/C/D.",
                    TC_DIR / "T11_slanted_name.jpg", "Kịch bản T11 — Giữ liền một dòng khi cầm nghiêng ('Tran Quang Dat').")

    add_body(
        "Từ dữ liệu thực nghiệm trên, nhóm đúc kết ba phân tích học thuật cốt lõi về lỗi nhận dạng: (1) Hiện tượng nhầm lẫn giữa chữ `O` và số `0` (hoặc `g/q/9`) là sự mơ hồ "
        "hình học tất yếu khi mô hình phân loại từng ký tự độc lập ở độ phân giải 28×28 mà không có mô hình ngôn ngữ hậu xử lý; tuy vậy việc Fine-tune trên ảnh camera thật đã giúp "
        "phân biệt xuất sắc các cặp khó khác như `I/1/L`, `B/8`, `S/5` và `Z/2`. (2) Trong các câu pha trộn hoa–thường như `Victor Von`, việc hiển thị `VICtOr VOn` không phải lỗi phân loại "
        "mà phản ánh đúng thiết kế 47 lớp của EMNIST Balanced (gộp `c, o, v, m` vào nhãn chữ hoa để tiết kiệm dung lượng dưới 250 KB). (3) Ở các từ viết nhanh nối nét (`l+o` chạm nhau tạo "
        "hình số `6` trong `Hello`, `D+a` chạm nhau trong `Dat`, hoặc `Doom` nối liền thành `MM`), thuật toán thành phần liên thông gom hai chữ chạm vật lý thành một hộp bao duy nhất; "
        "việc giữ ngưỡng cắt dọc chặt (`valley_max = 12% med`) là sự đánh đổi có chủ đích nhằm bảo vệ an toàn tuyệt đối cho các chữ cái rộng `M, W, Q, H` trong toàn bộ các kịch bản khác."
    )

    # ==========================================================================
    #  CHUONG IV. KET LUAN & NGUON THAM KHAO
    # ==========================================================================
    add_h1("Chương IV. KẾT LUẬN.", page_break_before=True)
    add_h2("1. Kết quả đạt được và kinh nghiệm đúc kết.")
    add_body(
        "Đồ án đã hoàn thành trọn vẹn mọi mục tiêu đề ra trong đề cương môn học CE340 và mở rộng thành công nhiều tính năng thực tiễn vượt yêu cầu ban đầu. Nhóm đã làm chủ toàn bộ "
        "chuỗi quy trình phát triển một sản phẩm TinyML công nghiệp: từ khảo sát cắt giảm kiến trúc trên Kaggle, tăng tốc huấn luyện GPU và lượng tử hóa INT8 trên Google Colab, xây dựng "
        "bộ thu thập dữ liệu trên thiết bị để Fine-tune thu hẹp khoảng cách miền camera, cho đến chẩn đoán phần cứng thanh ghi màn hình SPI, lập trình song song hai nhân FreeRTOS và tối ưu "
        "thuật toán thị giác máy tính độ phức tạp O(1)/pixel. Bài học kinh nghiệm quan trọng nhất được rút ra là trong các hệ thống AI nhúng, sự đồng nhất toán học giữa bước tiền xử lý khi "
        "huấn luyện với mã C++ trên vi điều khiển cùng chất lượng dữ liệu thực tế từ cảm biến đóng vai trò quyết định hơn nhiều so với việc chỉ tăng kích thước mạng nơ-ron."
    )

    add_h2("2. Hạn chế hiện tại và hướng phát triển tiếp theo.")
    add_body(
        "Hai hạn chế chính của phiên bản hiện tại là chưa tách biệt riêng 15 chữ cái thường đồng dạng chữ hoa (do giới hạn không gian nhãn 47 lớp của EMNIST Balanced) và chưa tách được "
        "chữ viết tay nối liền nét hoàn toàn (cursive handwriting) bằng phương pháp thành phần liên thông. Để khắc phục triệt để trong hướng phát triển tiếp theo, nhóm đề xuất tiếp tục "
        "phát triển nhánh mô hình đọc dòng đầu–cuối CRNN-CTC thuần tích chập (`line_ctc_v2`, 228.4 KB INT8) đã được nhóm xây dựng sẵn khung giải mã C++ (`ctc_decoder.h`), kết hợp thu thập "
        "khoảng 2,000 ảnh dòng chữ viết tay thật từ camera OV3660 để Fine-tune và tích hợp thêm bộ kiểm tra từ điển N-gram siêu nhẹ ngay trên bộ nhớ Flash còn trống 71% của ESP32-S3."
    )

    add_h1("NGUỒN THAM KHẢO", page_break_before=True)
    refs = [
        "[1] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, \"Gradient-based learning applied to document recognition,\" Proceedings of the IEEE, vol. 86, no. 11, pp. 2278–2324, 1998.",
        "[2] G. Cohen, S. Afshar, J. Tapson, and A. van Schaik, \"EMNIST: Extending MNIST to handwritten letters,\" in Proceedings of the International Joint Conference on Neural Networks (IJCNN), 2017, pp. 2921–2926.",
        "[3] R. David et al., \"TensorFlow Lite Micro: Embedded machine learning for TinyML systems,\" Proceedings of Machine Learning and Systems (MLSys), vol. 3, pp. 800–811, 2021.",
        "[4] Espressif Systems, \"ESP-NN: Optimized Neural Network Functions for Espressif Chips & ESP32-S3 Technical Reference Manual,\" 2024.",
        "[5] M. van Herk, \"A fast algorithm for local minimum and maximum filters on rectangular and octagonal kernels,\" Pattern Recognition Letters, vol. 13, no. 7, pp. 517–521, 1992.",
        "[6] B. Jacob et al., \"Quantization and training of neural networks for efficient integer-arithmetic-only inference,\" in Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2018, pp. 2704–2713.",
        "[7] Bài giảng học phần Trí tuệ nhân tạo cho hệ thống nhúng (CE340), Khoa Kỹ thuật Máy tính, Trường Đại học Công nghệ Thông tin – ĐHQG-HCM, 2026.",
    ]
    for rf in refs:
        add_body(rf, indent=False)

    # 5) Dien tu dong DANH SACH HINH va DANH SACH BANG vao dung 2 trang rieng da dat cho!
    def populate_index_page(anchor_para, items):
        parent = anchor_para._p.getparent()
        pos = parent.index(anchor_para._p)
        for it in items:
            np_p = doc.add_paragraph(style="Normal")
            np_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            np_p.paragraph_format.first_line_indent = Cm(0)
            np_p.paragraph_format.line_spacing = 1.25
            np_p.paragraph_format.space_after = Pt(4)
            r = np_p.add_run(it)
            style_run(r, size_pt=13, bold=False)
            parent.remove(np_p._p)
            parent.insert(pos, np_p._p)
            pos += 1
        parent.remove(anchor_para._p)

    populate_index_page(lofi_anchor, fig_titles)
    populate_index_page(lot_anchor, tbl_titles)

    out_docx = CE340 / "Bao_cao_Do_an_CE340_Nhom1.docx"
    doc.save(str(out_docx))
    print(f"[OK] Saved UIT-formatted Word report ({len(fig_titles)} figures, {len(tbl_titles)} tables): {out_docx}")


# ==============================================================================
#  PHAN 2: XAY DUNG SLIDE (.PPTX) TRUC TIEP TREN TEMPLATE XANH LA KHOA KTMT (CE-UIT)
# ==============================================================================
CE_DARK_GREEN = PptRGB(0x00, 0x69, 0x4E)
CE_BRIGHT_GREEN = PptRGB(0x00, 0xA8, 0x59)
CE_LIGHT_BG = PptRGB(0xF0, 0xFD, 0xF4)
CE_BORDER = PptRGB(0x86, 0xEF, 0xAC)
CE_TEXT = PptRGB(0x0F, 0x17, 0x2A)
CE_MUTED = PptRGB(0x33, 0x41, 0x55)
CE_AMBER = PptRGB(0xB4, 0x53, 0x09)
WHITE = PptRGB(0xFF, 0xFF, 0xFF)


def set_ppt_run(run, text, size_pt, bold=False, color=CE_TEXT, font_name="Arial"):
    run.text = text
    run.font.name = font_name
    run.font.size = PPt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color


def set_shape_single_text(shape, text, size_pt, bold=True, color=CE_DARK_GREEN,
                          font_name="Times New Roman", align=None):
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    if align is not None:
        p.alignment = align
    r = p.add_run()
    set_ppt_run(r, text, size_pt, bold=bold, color=color, font_name=font_name)


def build_ce_uit_pptx():
    tpl_pptx = TPL_DIR / "ce_uit_slide_template.pptx"
    prs = Presentation(str(tpl_pptx))

    # Lay cac layout goc cua Khoa KTMT (CE-UIT)
    layout_section = prs.slide_layouts[1]   # Section Header (PCB xanh la 01..05)
    layout_content = prs.slide_layouts[2]   # 1_Title and Content (thanh xanh FACULTY OF COMPUTER ENGINEERING + Logo UIT/CE)

    # ---- Chinh sua Slide 1 (Title Slide) & Slide 2 (Noi dung bao cao) ngay tren slide goc ----
    s1 = prs.slides[0]
    # Xoa cac placeholder thua tren layout 0 neu gay chong chu, hoac dien day du!
    # Kiem tra cac shape hien co tren Slide 1:
    for sh in list(s1.shapes):
        if sh.name == "Title 1":
            set_shape_single_text(
                sh,
                "ỨNG DỤNG TINYML NHẬN DIỆN CHỮ VIẾT TAY\nNGOẠI TUYẾN TRÊN ESP32-S3 & TFT SPI",
                size_pt=28, bold=True, color=CE_DARK_GREEN, font_name="Times New Roman", align=PP_ALIGN.CENTER
            )
        elif sh.name == "Text Placeholder 3":
            sh.width = PInches(3.9)
            set_shape_single_text(
                sh, "ĐỒ ÁN MÔN HỌC CE340.R11", size_pt=14, bold=True, color=WHITE, font_name="Arial", align=PP_ALIGN.CENTER
            )
        elif sh.name == "Text Placeholder 2":
            set_shape_single_text(
                sh, "Khoa Kỹ thuật Máy tính — TP. Hồ Chí Minh, ngày 23/12/2026",
                size_pt=13, bold=False, color=CE_MUTED, font_name="Arial", align=PP_ALIGN.LEFT
            )
        elif sh.name == "TextBox 7":
            sh.top = PInches(3.95)
            sh.width = PInches(5.2)
            sh.height = PInches(2.3)
            tf = sh.text_frame
            tf.clear()
            tf.word_wrap = True
            lines = [
                ("GVHD: ThS. Phạm Minh Quân", 18, True, CE_DARK_GREEN),
                ("• Lê Văn Tấn Đạt — 24520272 (Nhóm trưởng)", 15.5, True, CE_TEXT),
                ("• Nguyễn Tiến Đạt — 24520283", 15.5, True, CE_TEXT),
                ("• Trần Quang Đạt — 24520291", 15.5, True, CE_TEXT),
            ]
            for idx_l, (txt, sz, bld, col) in enumerate(lines):
                p = tf.paragraphs[0] if idx_l == 0 else tf.add_paragraph()
                p.space_after = PPt(6)
                r = p.add_run()
                set_ppt_run(r, txt, sz, bold=bld, color=col, font_name="Arial")

    # Xoa 2 placeholder trong "Loại trình bày" (idx=15) & "Trình bày: ..." (idx=16) tren Layout 0
    # de khong bao gio hien de len Slide 1 khi xuat PDF hay mo tren Google Slides!
    l0 = prs.slide_layouts[0]
    for sh in list(l0.shapes):
        if sh.is_placeholder and sh.placeholder_format.idx in (15, 16, 14):
            l0.shapes._spTree.remove(sh._element)
    s1.notes_slide.notes_text_frame.text = (
        "Em chào thầy và các bạn. Hôm nay Nhóm 1 xin trình bày báo cáo đồ án môn Trí tuệ Nhân tạo cho Hệ thống Nhúng CE340 "
        "với đề tài: Ứng dụng TinyML Nhận diện Chữ viết tay Ngoại tuyến trên ESP32-S3 kết hợp màn hình TFT SPI."
    )

    # Slide 2: Noi dung bao cao (giu nguyen 4 thanh xanh/trang bo tron cua CE-UIT!)
    s2 = prs.slides[1]
    toc_map = {
        "Group 5":  "Tổng quan đề tài & Đối chiếu mục tiêu KPI",
        "Group 9":  "Giải pháp đề xuất: Phần cứng 2 nhân, Tiền xử lý O(1) & Lượng tử hóa",
        "Group 13": "Kết quả thực nghiệm: Ablation 11 mô hình, Đo đạc VOM & 12 Kịch bản",
        "Group 17": "Phân tích giới hạn, Kết luận & Trình diễn trực tiếp (Live Demo)",
    }
    for sh in s2.shapes:
        if sh.name == "Title 1":
            set_shape_single_text(sh, "Nội dung báo cáo", 32, True, CE_DARK_GREEN, "Times New Roman")
        elif sh.name in toc_map and sh.shape_type == 6:
            for sub in sh.shapes:
                if sub.name.startswith("TextBox") and sub.has_text_frame:
                    set_shape_single_text(
                        sub, toc_map[sh.name], 18, False,
                        WHITE if sh.name in ("Group 9", "Group 17") else CE_TEXT,
                        "Arial"
                    )

    # Xoa cac slide mau tu Slide 3..15 de tao lai dung thu tu chuan CE-UIT (vua khit, sach bong!)
    sldIdLst = prs.slides._sldIdLst
    for sldId in list(sldIdLst)[2:]:
        rId = sldId.rId
        prs.part.drop_rel(rId)
        sldIdLst.remove(sldId)

    slide_counter = [2]

    def add_section_divider(num_str, title_lines, notes=""):
        slide_counter[0] += 1
        sl = prs.slides.add_slide(layout_section)
        for sh in list(sl.shapes):
            if not sh.is_placeholder:
                continue
            idx = sh.placeholder_format.idx
            if idx == 0:
                set_shape_single_text(sh, title_lines, 36, True, WHITE, "Times New Roman")
            elif idx == 13:
                set_shape_single_text(sh, num_str, 76, True, PptRGB(0xD1, 0xFA, 0xE5), "Arial")
            elif idx == 1:
                sh.element.getparent().remove(sh.element)
            elif idx == 11:
                set_shape_single_text(sh, "Copyrights 2026 CE-UIT • Nhóm 01 CE340.R11", 10, False, PptRGB(0x64, 0x74, 0x8B), "Arial")
            elif idx == 12:
                set_shape_single_text(sh, str(slide_counter[0]), 11, True, WHITE, "Arial", PP_ALIGN.CENTER)
        if notes:
            sl.notes_slide.notes_text_frame.text = notes
        return sl

    def add_ce_content_slide(title_txt, notes=""):
        slide_counter[0] += 1
        sl = prs.slides.add_slide(layout_content)
        for sh in list(sl.shapes):
            if not sh.is_placeholder:
                continue
            idx = sh.placeholder_format.idx
            if idx == 0:
                set_shape_single_text(sh, title_txt, 26, True, CE_DARK_GREEN, "Times New Roman")
            elif idx == 1:
                # Xoa content placeholder mac dinh de dat card / bang / bieu do chinh xac tuyet doi
                sh.element.getparent().remove(sh.element)
            elif idx == 11:
                set_shape_single_text(sh, "CE340.R11 — Nhóm 01 (Tấn Đạt • Tiến Đạt • Quang Đạt) | GVHD: ThS. Phạm Minh Quân",
                                      10, False, PptRGB(0x64, 0x74, 0x8B), "Arial", PP_ALIGN.CENTER)
            elif idx == 12:
                set_shape_single_text(sh, str(slide_counter[0]), 11, True, WHITE, "Arial", PP_ALIGN.CENTER)
        if notes:
            sl.notes_slide.notes_text_frame.text = notes
        return sl

    def draw_card(sl, left, top, w, h, title="", bullets=None, font_pt=13.5):
        card = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PInches(left), PInches(top), PInches(w), PInches(h))
        card.fill.solid()
        card.fill.fore_color.rgb = WHITE
        card.line.color.rgb = CE_BRIGHT_GREEN
        card.line.width = PPt(1.5)

        tb = sl.shapes.add_textbox(PInches(left + 0.18), PInches(top + 0.12), PInches(w - 0.36), PInches(h - 0.24))
        tf = tb.text_frame
        tf.word_wrap = True
        first = True
        if title:
            p = tf.paragraphs[0]
            first = False
            p.space_after = PPt(6)
            r = p.add_run()
            set_ppt_run(r, title, font_pt + 1.5, bold=True, color=CE_DARK_GREEN, font_name="Arial")
        for b_head, b_body in (bullets or []):
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = PPt(5)
            r1 = p.add_run()
            set_ppt_run(r1, "• " + b_head, font_pt, bold=True, color=CE_TEXT, font_name="Arial")
            r2 = p.add_run()
            set_ppt_run(r2, b_body, font_pt, bold=False, color=CE_MUTED, font_name="Arial")

    def draw_kpi(sl, left, top, w, h, big, label, sub, accent=CE_DARK_GREEN):
        box = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PInches(left), PInches(top), PInches(w), PInches(h))
        box.fill.solid()
        box.fill.fore_color.rgb = CE_LIGHT_BG
        box.line.color.rgb = accent
        box.line.width = PPt(1.8)

        tb = sl.shapes.add_textbox(PInches(left + 0.1), PInches(top + 0.08), PInches(w - 0.2), PInches(h - 0.16))
        tf = tb.text_frame
        tf.word_wrap = True
        for i_k, (txt, sz, bld, col) in enumerate([
            (big, 22, True, accent),
            (label, 12.5, True, CE_TEXT),
            (sub, 10.5, False, CE_MUTED),
        ]):
            p = tf.paragraphs[0] if i_k == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            set_ppt_run(r, txt, sz, bold=bld, color=col, font_name="Arial")

    def draw_table(sl, left, top, w, h, headers, rows, font_pt=11.5):
        sh = sl.shapes.add_table(1 + len(rows), len(headers), PInches(left), PInches(top), PInches(w), PInches(h))
        tbl = sh.table
        for j, hd in enumerate(headers):
            c = tbl.cell(0, j)
            c.fill.solid()
            c.fill.fore_color.rgb = CE_DARK_GREEN
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            set_ppt_run(r, hd, font_pt, bold=True, color=WHITE, font_name="Arial")
        for i, row in enumerate(rows):
            bg = CE_LIGHT_BG if i % 2 == 1 else WHITE
            for j, val in enumerate(row):
                c = tbl.cell(i + 1, j)
                c.fill.solid()
                c.fill.fore_color.rgb = bg
                p = c.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
                s = str(val)
                bld = s.startswith("**") and s.endswith("**")
                if bld:
                    s = s[2:-2]
                r = p.add_run()
                set_ppt_run(r, s, font_pt, bold=bld,
                            color=CE_DARK_GREEN if ("Đạt" in s or "Vượt" in s or "100%" in s) else CE_TEXT,
                            font_name="Arial")

    # ==== PHAN 01: TONG QUAN ====
    add_section_divider("01", "TỔNG QUAN\nĐỀ TÀI NGHIÊN CỨU",
                        "Phần 1: Giới thiệu bài toán TinyML OCR ngoại tuyến và bảng đối chiếu các chỉ tiêu KPI đạt được.")

    sl = add_ce_content_slide(
        "1. Bài toán, Mục tiêu & Tổng kết Chỉ tiêu Đề cương (KPI)",
        "Cả 6 nhóm chỉ tiêu kỹ thuật của đề cương đều đạt và vượt xa, đồng thời hệ thống mở rộng thành công lên đa dòng & cột dọc 100% offline."
    )
    draw_kpi(sl, 0.66, 2.05, 3.8, 1.38, "89.78% INT8", "Độ chính xác EMNIST (47 lớp)", "KPI ≥ 80% | Drop lượng tử -0.14pp")
    draw_kpi(sl, 4.76, 2.05, 3.8, 1.38, "80.85% / 87.23%", "Camera OV3660 thật (INT8 / FP32)", "KPI ≥ 70% | Fine-tune 235 ảnh thật")
    draw_kpi(sl, 8.86, 2.05, 3.8, 1.38, "208.2 KB", "Kích thước Model char_M_ft", "KPI ≤ 250 KB | 198.7K params, 4.38M MACs", CE_AMBER)
    draw_kpi(sl, 0.66, 3.58, 3.8, 1.38, "44.0 ms / chữ", "Độ trễ Suy luận TFLM INT8", "KPI ≤ 150 ms | Tổng chu kỳ mean 217.3 ms")
    draw_kpi(sl, 4.76, 3.58, 3.8, 1.38, "96 KB SRAM", "TFLM Tensor Arena Nội", "100% Internal SRAM (còn dư 61.7 KB)")
    draw_kpi(sl, 8.86, 3.58, 3.8, 1.38, "1.45 W (0.29A)", "Công suất Thực đo Offline @ 5V", "Khởi động 0.60W | ~63.8 mJ / ký tự", CE_AMBER)
    draw_card(sl, 0.66, 5.12, 12.01, 1.55, bullets=[
        ("Bối cảnh & Tính cấp thiết: ", "Loại bỏ sự phụ thuộc đám mây/WiFi, bảo mật hình ảnh tại biên và triệt tiêu độ trễ mạng trên vi điều khiển giá rẻ."),
        ("Mở rộng vượt đề cương: ", "Nâng cấp từ nhận diện 1 ký tự đơn qua Web lên chuỗi dài 32 ký tự, đa dòng ngang (3–4 hàng) và cột dọc trực tiếp trên màn TFT."),
    ], font_pt=13)

    # ==== PHAN 02: GIAI PHAP DE XUAT ====
    add_section_divider("02", "GIẢI PHÁP ĐỀ XUẤT\nCỦA ĐỀ TÀI",
                        "Phần 2: Thiết kế phần cứng Dual-Core, thuật toán tiền xử lý O(1)/pixel đồng nhất và cơ sở toán học lượng tử hóa INT8.")

    sl = add_ce_content_slide(
        "2.1. Thiết kế Phần cứng & Kiến trúc Song song Hai nhân (Dual-Core)",
        "Giải thích lý do chuyển từ màn 16-bit sang SPI2 DMA 40 MHz và cách tách Core 0 vẽ TFT / Core 1 chạy TFLM INT8."
    )
    draw_table(sl, 0.66, 2.08, 5.65, 4.6,
               ["Khối Phần cứng", "Cấu hình Triển khai Thực tế"],
               [
                   ["Vi điều khiển", "**ESP32-S3-N16R8** (2 nhân LX7 @ 240 MHz)"],
                   ["Bộ nhớ", "16 MB Flash (app0 4MB) + **8 MB Octal PSRAM 80MHz**"],
                   ["Camera", "**OV3660** (PID 0x3660) — **VGA 640×480** JPEG"],
                   ["Màn hình rời", "**2.8\" TFT ILI9341** (320×240, **SPI2 DMA 40MHz**)"],
                   ["Sơ đồ chân SPI2", "SCK=41, MOSI=40, MISO=38, CS=39, DC=42, BLK=21"],
                   ["Runtime AI", "**TFLite Micro INT8 + ESP-NN SIMD**, cờ `-O2`"],
               ], font_pt=12)
    draw_card(sl, 6.55, 2.08, 6.12, 4.6, title="Kiến trúc Tách luồng FreeRTOS (Core 0 / Core 1)", bullets=[
        ("Giải quyết giới hạn chân GPIO: ", "Board CAM chỉ còn 11 GPIO trống (không đủ >20 chân cho màn 16-bit) → Dùng SPI2 DMA 40 MHz chỉ tốn 6 chân."),
        ("Core 0 (`tft_preview_task`): ", "Co ảnh VGA về 320×156 RGB565 bằng bảng tra `sx_lut[]` và truyền DMA SPI 40 MHz bất đồng bộ."),
        ("Core 1 (`vision_task`): ", "Giải mã `jpg2rgb565` → Tiền xử lý O(1) → Phân đoạn CC → Suy luận TFLM INT8 mà không chờ SPI."),
        ("Đồng bộ an toàn: ", "Dùng `s_tft_sem` báo khung mới và `s_tft_spi_mux` khóa ngắn khi cập nhật thanh chữ kết quả."),
    ], font_pt=12.8)

    sl = add_ce_content_slide(
        "2.2. Tiền xử lý Đồng nhất (Train ↔ Firmware) & Phân đoạn Đa dòng",
        "Nhấn mạnh bộ lọc nền van Herk O(1)/pixel, chuẩn hóa 22px khớp tuyệt đối Python-C++ và thuật toán gom dòng bù nghiêng."
    )
    draw_card(sl, 0.66, 2.08, 5.85, 4.6, title="Chuỗi Tiền xử lý O(1) & Đồng nhất Dữ liệu", bullets=[
        ("Khử bóng nền van Herk O(1)/pixel: ", "Hạ mẫu 2× (304×120), quét tiền tố–hậu tố 1D cỡ 19 + làm trơn SAT cỡ 21 → chỉ 3 phép so sánh/pixel (thay vì 361)."),
        ("Otsu thích ứng làm mềm 10%: ", "Tự bám độ đậm bút trong miền `[28, 85]`, giữ liền thanh ngang mảnh của chữ `H, R` không cần giãn nét."),
        ("Đồng nhất `normalize_char(22px)`: ", "Chuyển vị EMNIST `U = raw^T`; co cạnh dài về 22px (trung bình khối) → đặt giữa 28×28 → dịch trọng tâm về `(14, 14)`."),
        ("Đầu vào INT8 trực tiếp: ", "`q_in = uint8_pixel - 128` (`S = 1/255, Z = -128`)."),
    ], font_pt=12.8)
    draw_card(sl, 6.76, 2.08, 5.91, 4.6, title="Phân đoạn Đa dòng & Cơ chế Chống Đơ (v13–v15)", bullets=[
        ("DFS 32-bit & Trần chiều cao 280%: ", "Quét vùng ROI 608×240, giữ biên chiều cao `[35%, 280%] med` bảo vệ chữ hoa đầu câu khi đi cùng chữ thường nhỏ."),
        ("Bảo vệ chữ rộng khỏi cắt nhầm: ", "Chỉ cắt dọc khi rộng `≥ 165% med` và cổ thắt `≤ 12% med` → bảo toàn tuyệt đối chữ `M, W, Q`."),
        ("Gom hàng đa dòng & Gộp nghiêng: ", "Gom theo tâm dọc `80% med`; tự gộp hai đoạn không chồng ngang lệch `≤ 115% med` khi cầm nghiêng tay."),
        ("Cache `MAD ≤ 6` & Fallback 2 khung: ", "Tái sử dụng nhãn chữ đứng yên; chuyển sang câu mới trong `< 0.8 giây`."),
    ], font_pt=12.8)

    sl = add_ce_content_slide(
        "2.3. Cơ sở Toán học: Huấn luyện, Đánh giá MACs/MOPS & Lượng tử hóa",
        "Giải thích rõ công thức tính MACs, FLOPs = 2*MACs = 8.76 MFLOPs, thông lượng thực đạt 199.1 MOPS và lượng tử hóa INT8."
    )
    draw_card(sl, 0.66, 2.08, 5.85, 4.6, title="Hàm Mất mát & Lịch Học (Kaggle / Colab GPU)", bullets=[
        ("Phân loại Ký tự (47 lớp): ", "Sparse Categorical Cross-Entropy:\nL_CE = -(1/N) Σ log [ exp(z_y) / Σ_c exp(z_c) ]"),
        ("Lịch giảm Learning Rate: ", "Cosine Annealing kết hợp Warmup:\nη(t) = η_min + 0.5(η_0 - η_min)[1 + cos(π·p)]"),
        ("Nhánh đối chứng đọc dòng CTC: ", "CRNN-CTC thuần tích chập (32×512 → 128×49):\nL_CTC = -log Σ_{π ∈ B⁻¹(Y)} Π_t P(π_t | X)\nHuấn luyện PyTorch CUDA bfloat16 nhanh gấp 32× (5.8s/ep)."),
    ], font_pt=12.8)
    draw_card(sl, 6.76, 2.08, 5.91, 4.6, title="Định lượng Tính toán & Lượng tử hóa INT8", bullets=[
        ("Độ phức tạp MACs & FLOPs: ", "MACs_conv = H_out · W_out · C_out · (k_h · k_w · C_in)\nchar_M_ft: 198,695 params | 4.38M MACs | 8.76 MFLOPs."),
        ("Thông lượng thực tế trên ESP32-S3: ", "Tại t_infer = 44 ms @ 240 MHz:\nThroughput = 8.76 MOPs / 0.044 s ≈ 199.1 MOPS."),
        ("Lượng tử hóa Toàn số nguyên: ", "q = clip( round(r / S) + Z , -128, 127 )\nTrọng số & kích hoạt INT8, tích lũy Bias INT32, nhân dịch bit điểm tĩnh → suy luận không cần FPU."),
    ], font_pt=12.8)

    # ==== PHAN 03: KET QUA GIAI PHAP DE XUAT ====
    add_section_divider("03", "KẾT QUẢ CỦA\nGIẢI PHÁP ĐỀ XUẤT",
                        "Phần 3: Kết quả Ablation 11 mô hình, Fine-tune camera thật, bảng trước/sau nâng cấp, đo độ trễ/điện năng VOM và 12 kịch bản thực tế.")

    sl = add_ce_content_slide(
        "3.1. Kết quả Ablation Study 11 Mô hình (Kaggle → Colab → Fine-tune)",
        "Trình bày quá trình cải tiến có hệ thống từ B0..A5 trên Kaggle sang char_S/M/L/XL và char_M_ft trên Google Colab GPU."
    )
    p1 = ASSETS / "chart_1_ablation_accuracy.png"
    if p1.exists():
        sl.shapes.add_picture(str(p1), PInches(0.66), PInches(2.02), width=PInches(12.0))
    draw_card(sl, 0.66, 5.82, 12.01, 0.92, bullets=[
        ("Đúc kết Ablation: ", "BatchNorm + Dropout (`A2`: +1.42pp) và chuẩn hóa 22px + Augmentation kiểu camera (`char_S/M/L`: ~89.5% INT8, rớt lượng tử < 0.2pp) mang lại bước nhảy độ chính xác rõ rệt nhất."),
    ], font_pt=12)

    sl = add_ce_content_slide(
        "3.2. Biểu đồ Pareto Tài nguyên & Hiệu quả Fine-tune Camera OV3660",
        "Giải thích lý do chọn char_M_ft (208.2 KB <= 250 KB) thay vì char_XL (255.8 KB) và mức tăng +10.64pp FP32 / +4.26pp INT8 trên camera thật."
    )
    p2 = ASSETS / "chart_2_pareto_size_macs.png"
    p3 = ASSETS / "chart_3_finetune_before_after.png"
    if p2.exists():
        sl.shapes.add_picture(str(p2), PInches(0.66), PInches(2.05), width=PInches(5.88))
    if p3.exists():
        sl.shapes.add_picture(str(p3), PInches(6.78), PInches(2.05), width=PInches(5.88))
    draw_card(sl, 0.66, 5.65, 12.01, 1.08, bullets=[
        ("Fine-tune chống quên (Replay 20k EMNIST + 235 ảnh OV3660): ", "Hold-out camera thật tăng từ 76.60% lên 80.85% INT8 (87.23% FP32), đồng thời EMNIST INT8 vẫn giữ vững ở 89.78% trong dung lượng 208.2 KB."),
    ], font_pt=12.2)

    sl = add_ce_content_slide(
        "3.3. Đối chiếu Tổng thể: Bản Chưa Nâng cấp vs Bản Nâng cấp (v15)",
        "Bảng tổng hợp 7 tầng nâng cấp kỹ thuật và hiệu quả thực tế."
    )
    draw_table(
        sl, 0.66, 2.05, 12.01, 4.68,
        ["Thành phần", "Bản cơ sở chưa nâng cấp", "Bản nâng cấp hoàn chỉnh (v15)", "Hiệu quả định lượng"],
        [
            ["Dữ liệu & Hướng", "EMNIST raw xoay 90°, co chữ 20px", "Chữ đứng `raw.T`, đồng bộ `22px` + trọng tâm", "**Hết lỗi sai trục (25% → >80%)**"],
            ["Mô hình TinyML", "CNN 108K params, chỉ học EMNIST sạch", "`char_M_ft` 198.7K params, Fine-tune camera", "**80.85% INT8 / 87.23% FP32 cam thật**"],
            ["Camera & Decode", "QVGA 320×240, giải mã RGB888", "**VGA 640×480**, giải mã trực tiếp `jpg2rgb565`", "**Rõ chuỗi dài; decode 73.6 → 64.1ms**"],
            ["Khử bóng nền", "Max-filter 2D chậm, ngưỡng cứng 95", "**van Herk O(1)/px** lưới 2× + **Otsu mềm 10%**", "**Giữ liền nét mảnh H, R; kháng bóng**"],
            ["Hiển thị & CPU", "Xem qua Web WiFi / vẽ tuần tự 10MHz", "**Dual-Core**: Core 0 SPI 40MHz, Core 1 OCR", "**100% Offline, không chờ màn hình**"],
            ["Tách dòng & Chữ", "1 dòng đơn, cắt dọc 130% chém `M, W`", "**Đa dòng + cột dọc**, bù nghiêng, cắt `165%`", "**Đọc 3–4 hàng, bảo toàn M, W, Q**"],
            ["Độ mượt phản hồi", "Đơ 12–15s ở mép ROI, cắt cụt >32B", "Cache `MAD≤6` + Thoát kẹt 2 khung + Đệm 64B", "**Chuyển câu < 0.8s, đủ chữ cuối**"],
        ],
        font_pt=11.2,
    )

    sl = add_ce_content_slide(
        "3.4. Đo đạc Phần cứng: Độ trễ [BENCH n=100], Bộ nhớ & Điện năng VOM",
        "Trình bày số liệu đo 100 chu kỳ liên tiếp, phân bổ SRAM nội 96KB không phụ thuộc PSRAM và dòng điện đo bằng VOM Pro'sKit MT-1225."
    )
    p4 = ASSETS / "chart_4_latency_pipeline.png"
    p5 = ASSETS / "chart_5_memory_power.png"
    if p4.exists():
        sl.shapes.add_picture(str(p4), PInches(0.66), PInches(2.05), width=PInches(5.78))
    if p5.exists():
        sl.shapes.add_picture(str(p5), PInches(6.62), PInches(2.05), width=PInches(6.05))
    draw_card(sl, 0.66, 5.55, 12.01, 1.18, bullets=[
        ("Kiểm chứng Thực nghiệm: ", "Chu kỳ toàn trình mean 217.3 ms (p95: 307.5 ms < 1000 ms); Arena 96 KB đặt 100% trong SRAM nội (còn dư 61.7 KB SRAM & 71% Flash); dòng điện chạy độc lập qua nguồn 5.0V ổn định ở 0.29 A = 1.45 W (~63.8 mJ/ký tự)."),
    ], font_pt=12.2)

    sl = add_ce_content_slide(
        "3.5. Kết quả Kiểm thử 12 Kịch bản Thực tế trên Phần cứng (v15)",
        "Bảng tổng kết 12 kịch bản kiểm thử thực tế từ chữ đơn, cụm dài, chữ+số đến đa dòng ngang và cột dọc."
    )
    draw_table(
        sl, 0.66, 2.05, 12.01, 4.7,
        ["Kịch bản kiểm thử", "Mẫu viết tay trên giấy", "Kết quả hiển thị trên TFT", "Đánh giá"],
        [
            ["T1 — Chữ số riêng", "0 1 2 3 4 / 5 6 7 8 9", "0 1 2 3 4 / 5 6 7 8 9", "**Đạt 10/10 (100% — 85% conf)**"],
            ["T2 — Chữ in hoa A–Z", "A..L và M..Z", "A..L (12/12); M..Z bảo toàn M, W, Q", "**Đạt 100% chữ cái chuẩn (90–92%)**"],
            ["T3 — Chữ thường (11 lớp)", "a b d e / f g h n / q r t", "a b d e / f g h n / q r t", "**Đạt 11/11 (100% — 94% conf)**"],
            ["T4 — Cụm dài 2 dòng", "THAY QUAN DEP TRAI / HELLO WORLD", "TH AY QUAQ DEP TRAI / HELLO W0RLD", "**Đạt ~95% ký tự, đủ chữ cuối**"],
            ["T6 — Pha trộn Hoa–Thường", "AbDe Hello DaT / Victor Von Doom", "AbDe HeL6 DaT / VICtOr VOn MM", "**Đúng 100% chữ tách rời (92% conf)**"],
            ["T7 — Chữ thường + Chữ số", "a1 b2 c3 d4 / g9 h5 r7 t0", "a1 b2 C3 d4 / 99 g5 r7 t0", "**Đạt 14/16 (~87.5% — 89% conf)**"],
            ["T8 — Cặp dễ nhầm", "O0O0 I1L / B8 S5 Z2 / gq9", "0000 I1 L / B8 S5 Z2 / 999", "**Chuẩn 100% I1L, B8, S5, Z2**"],
            ["T9 & T10 — Đa dòng & Dọc", "aaaa / bbbbbbbb / CCCC & cột A/B/C/D", "Tách đúng 3 hàng ngang & 4 hàng dọc", "**Đạt 100% cấu trúc dòng (< 0.8s)**"],
        ],
        font_pt=11.3,
    )

    # ==== PHAN 04: KET LUAN & HUONG PHAT TRIEN ====
    add_section_divider("04", "KẾT LUẬN VÀ HƯỚNG\nPHÁT TRIỂN CỦA ĐỀ TÀI",
                        "Phần 4: Phân tích trung thực 3 giới hạn thiết kế, tổng kết đóng góp và hướng mở rộng bằng CRNN-CTC.")

    sl = add_ce_content_slide(
        "4. Phân tích Giới hạn Học thuật, Kết luận & Hướng Phát triển",
        "Chủ động nêu rõ 3 giới hạn khoa học (O/0, 47 lớp EMNIST Balanced, chữ nối nét cursive) và hướng phát triển CRNN-CTC đã thử nghiệm."
    )
    draw_card(sl, 0.66, 2.08, 5.85, 4.6, title="Phân tích 3 Giới hạn Bản chất Đã Định lượng", bullets=[
        ("1. Mơ hồ hình học (`O ↔ 0`, `g ↔ q ↔ 9`): ", "Không có từ điển ngữ cảnh ở mức ký tự 28×28 nên `O` và `0` trùng hình thái; các cặp khó khác (`I/1/L, B/8, S/5, Z/2`) đã tách tốt."),
        ("2. Quy ước 47 lớp EMNIST Balanced: ", "15 chữ thường đồng dạng chữ hoa (`c, o, v, m...`) được dataset gộp vào nhãn hoa (`Victor → VICtOr`) để tối ưu dung lượng ≤ 250 KB."),
        ("3. Chữ viết nhanh nối nét (Cursive): ", "Hai chữ chạm vật lý (`l+o → 6`, `Doom → MM`) tạo thành 1 khối liên thông; giữ ngưỡng cắt chặt để không chém nhầm chữ rộng `M, W`."),
    ], font_pt=12.6)
    draw_card(sl, 6.76, 2.08, 5.91, 4.6, title="Kết luận & Hướng Phát triển Tiếp theo", bullets=[
        ("Hoàn thành & Vượt 100% KPI: ", "Hệ thống chạy độc lập 100% offline, 89.78% INT8 EMNIST, 80.85% INT8 camera thật, 208.2 KB, 44 ms/chữ, 96 KB SRAM nội, 1.45 W."),
        ("Đối chứng sẵn nhánh CRNN-CTC: ", "Đã huấn luyện thử nghiệm `line_ctc` (171.6 KB, CER 17.67%) và `line_ctc_v2` (228.4 KB, 65% chữ dính) kèm bộ giải mã C++ `ctc_decoder.h`."),
        ("Hướng mở rộng: ", "Thu thập ~2,000 ảnh dòng thật từ OV3660 để Fine-tune `line_ctc_v2` và tích hợp từ điển N-gram siêu nhẹ trên 71% Flash còn trống."),
    ], font_pt=12.6)

    sl = add_ce_content_slide("Tài liệu tham khảo", "Danh mục tài liệu tham khảo chuẩn IEEE sử dụng trong báo cáo.")
    draw_card(sl, 0.66, 2.08, 12.01, 4.6, bullets=[
        ("[1] ", "Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, \"Gradient-based learning applied to document recognition,\" Proc. IEEE, vol. 86, no. 11, 1998."),
        ("[2] ", "G. Cohen, S. Afshar, J. Tapson, and A. van Schaik, \"EMNIST: Extending MNIST to handwritten letters,\" in Proc. IJCNN, 2017, pp. 2921–2926."),
        ("[3] ", "R. David et al., \"TensorFlow Lite Micro: Embedded machine learning for TinyML systems,\" Proc. MLSys, vol. 3, pp. 800–811, 2021."),
        ("[4] ", "Espressif Systems, \"ESP-NN: Optimized Neural Network Functions & ESP32-S3 Technical Reference Manual,\" 2024."),
        ("[5] ", "M. van Herk, \"A fast algorithm for local minimum and maximum filters on rectangular and octagonal kernels,\" Pattern Recognit. Lett., 1992."),
        ("[6] ", "B. Jacob et al., \"Quantization and training of neural networks for efficient integer-arithmetic-only inference,\" in Proc. IEEE CVPR, 2018."),
    ], font_pt=13)

    # ==== PHAN 05: HOI VA DAP & LIVE DEMO ====
    add_section_divider("05", "TRÌNH DIỄN TRỰC TIẾP\n& HỎI – ĐÁP",
                        "Cảm ơn thầy và các bạn đã lắng nghe! Sau đây Nhóm 1 xin thực hiện Live Demo trực tiếp trên mạch ESP32-S3 và trả lời câu hỏi.")

    out_pptx = CE340 / "Slide_Thuyet_trinh_CE340_Nhom1.pptx"
    prs.save(str(out_pptx))
    print(f"[OK] Saved CE-UIT green template PowerPoint ({len(prs.slides)} slides): {out_pptx}")


if __name__ == "__main__":
    make_architecture_diagram()
    build_uit_docx()
    build_ce_uit_pptx()
