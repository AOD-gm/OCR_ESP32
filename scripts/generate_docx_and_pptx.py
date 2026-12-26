# -*- coding: utf-8 -*-
"""Sinh tu dong:
  1) Bao_cao_Do_an_CE340_Nhom1.docx  (Bao cao chi tiet + cong thuc + bang + bieu do + anh test case v15 + anh VOM)
  2) Slide_Thuyet_trinh_CE340_Nhom1.pptx (12 slides 16:9 chuyen nghiep, kem Speaker Notes, tuan thu quy tac khong anh chup that/flowchart trong slide)
"""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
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
RESULTS = ROOT / "results"
ASSETS = RESULTS / "report_assets"
TC_DIR = ASSETS / "testcases_v15"


# ==============================================================================
#  PHAN 1: TAO FILE WORD BAO CAO (.DOCX)
# ==============================================================================
def set_cell_bg(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_styled_table(doc, headers, rows, col_widths=None):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = tbl.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].text = ""
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(10.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_bg(hdr_cells[j], "1E3A8A")
        hdr_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    for i, r in enumerate(rows):
        rcells = tbl.rows[i + 1].cells
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(r):
            rcells[j].text = ""
            p = rcells[j].paragraphs[0]
            s = str(val)
            is_bold = s.startswith("**") and s.endswith("**")
            if is_bold:
                s = s[2:-2]
            run = p.add_run(s)
            run.bold = is_bold
            run.font.name = "Times New Roman"
            run.font.size = Pt(10.5)
            set_cell_bg(rcells[j], bg)
            rcells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    if col_widths:
        for row in tbl.rows:
            for j, w_cm in enumerate(col_widths):
                row.cells[j].width = Cm(w_cm)
    doc.add_paragraph()
    return tbl


def add_fig(doc, img_path: Path, caption: str, width_in: float = 5.8):
    if not img_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cp.add_run(caption)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)


def add_two_figs(doc, img1: Path, cap1: str, img2: Path, cap2: str, w_in: float = 2.85):
    tbl = doc.add_table(rows=2, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for col, (im, cp) in enumerate([(img1, cap1), (img2, cap2)]):
        c_img = tbl.rows[0].cells[col]
        p1 = c_img.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if im.exists():
            p1.add_run().add_picture(str(im), width=Inches(w_in))
        c_cap = tbl.rows[1].cells[col]
        p2 = c_cap.paragraphs[0]
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p2.add_run(cp)
        r.italic = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.8)
    doc.add_paragraph()


def add_formula_box(doc, lines):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    set_cell_bg(cell, "EFF6FF")
    p = cell.paragraphs[0]
    for idx, ln in enumerate(lines):
        if idx > 0:
            p = cell.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(ln)
        r.font.name = "Cambria Math"
        r.font.size = Pt(10.8)
        if idx == 0:
            r.bold = True
            r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
    doc.add_paragraph()


def build_docx():
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.3)
        sec.right_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    def h1(txt):
        h = doc.add_heading(txt, level=1)
        for r in h.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(15)
            r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        return h

    def h2(txt):
        h = doc.add_heading(txt, level=2)
        for r in h.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(13)
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        return h

    def para(txt, bold_prefix=""):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.25
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.bold = True
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(12)
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        return p

    def bullet(bold_prefix, txt):
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.2
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.bold = True
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(11.5)
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        return p

    # ---- TRANG BIA ----
    for line, sz, bld in [
        ("ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH", 13, True),
        ("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN", 14, True),
        ("KHOA KỸ THUẬT MÁY TÍNH", 13, True),
        ("───────────────────────────", 12, False),
        ("", 12, False),
        ("BÁO CÁO ĐỒ ÁN MÔN HỌC", 18, True),
        ("TRÍ TUỆ NHÂN TẠO CHO HỆ THỐNG NHÚNG (CE340.R11)", 13.5, True),
        ("", 12, False),
        ("ĐỀ TÀI:", 13, True),
        ("ỨNG DỤNG TINYML NHẬN DIỆN CHỮ VIẾT TAY NGOẠI TUYẾN\nTRÊN VI ĐIỀU KHIỂN ESP32-S3 KẾT HỢP MÀN HÌNH TFT SPI", 16, True),
        ("", 12, False),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(line)
        r.bold = bld
        r.font.name = "Times New Roman"
        r.font.size = Pt(sz)
        if sz >= 16:
            r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)

    add_styled_table(
        doc,
        ["Thông tin", "Chi tiết"],
        [
            ["Giảng viên hướng dẫn", "**ThS. Phạm Minh Quân**"],
            ["Nhóm thực hiện", "**Nhóm 1 — Lớp CE340.R11**"],
            ["Thành viên 1 (Nhóm trưởng)", "Lê Văn Tấn Đạt – MSSV: 24520272"],
            ["Thành viên 2", "Nguyễn Tiến Đạt – MSSV: 24520283"],
            ["Thành viên 3", "Trần Quang Đạt – MSSV: 24520291"],
            ["Phần cứng triển khai", "ESP32-S3-N16R8-CAM (OV3660 VGA, 16MB Flash, 8MB Octal PSRAM) + TFT 2.8\" ILI9341 SPI 40MHz"],
            ["Mô hình triển khai cuối", "char_M_ft (TFLite Full-INT8, 208.2 KB, 198,695 tham số, 4.38M MACs) — Firmware v15"],
            ["Thời gian hoàn thành", "24/12/2026"],
        ],
        col_widths=[5.5, 11.0],
    )
    doc.add_page_break()

    # ---- CHUONG 1 ----
    h1("1. TỔNG QUAN ĐỀ TÀI VÀ ĐỐI CHIẾU CHỈ TIÊU ĐỀ CƯƠNG (KPI)")
    para(
        "Đề tài xây dựng hệ thống nhận diện chữ viết tay tiếng Anh (chữ số, chữ in hoa, chữ thường, chuỗi dài và văn bản đa dòng) "
        "hoạt động hoàn toàn ngoại tuyến (100% offline) trên vi điều khiển ESP32-S3-N16R8-CAM. Hệ thống thu ảnh trực tiếp từ cảm biến "
        "camera OV3660 ở độ phân giải VGA (640×480), thực hiện tiền xử lý khử bóng nền O(1)/pixel, phân đoạn đa dòng và suy luận bằng "
        "TensorFlow Lite for Microcontrollers (TFLM) kết hợp thư viện tăng tốc vector SIMD ESP-NN, đồng thời hiển thị hình ảnh trực tiếp "
        "và kết quả nhận diện lên màn hình màu TFT 2.8 inch ILI9341 qua giao tiếp SPI2 DMA 40 MHz."
    )
    add_styled_table(
        doc,
        ["Hạng mục KPI", "Mục tiêu Đề cương", "Kết quả Thực đạt (Bản chốt v15)", "Đánh giá"],
        [
            ["Độ chính xác Float32 (EMNIST)", "≥ 80% trên tập test 47 lớp", "**89.73%** (char_M) / **89.64%** (char_M_ft)", "**ĐẠT (+9.7pp)**"],
            ["Độ suy giảm lượng tử INT8", "Giảm ≤ 5.0 điểm phần trăm", "**89.78%** INT8 (chênh lệch **-0.14pp** tới **+0.18pp**)", "**ĐẠT (gần như 0)**"],
            ["Độ chính xác trên ảnh Camera thật", "≥ 70% trên tập ảnh camera thiết bị", "**80.85%** INT8 / **87.23%** Float32 (hold-out camera OV3660)", "**ĐẠT (+10.9pp)**"],
            ["Kích thước mô hình INT8", "≤ 250 KB", "**208.2 KB** (213,152 bytes; char_S = 113.1 KB)", "**ĐẠT (83% hạn mức)**"],
            ["Thời gian suy luận 1 ký tự", "≤ 150 ms / ký tự", "**~44.0 ms / ký tự** (char_M_ft); ~19 ms (char_S)", "**ĐẠT (nhanh 3.4×)**"],
            ["Tổng thời gian xử lý chu kỳ", "< 1000 ms (đo ≥ 100 chu kỳ)", "**Mean 217.3 ms | p50 218.0 ms | p95 307.5 ms** (n=100)", "**ĐẠT (nhanh 4.6×)**"],
            ["Bộ nhớ suy luận (TFLM Arena)", "Ghi rõ SRAM nội; không phụ thuộc PSRAM", "**96 KB Internal SRAM** (còn trống 61.7 KB SRAM nội)", "**ĐẠT 100%**"],
            ["Điện năng tiêu thụ thực đo", "Đo dòng Idle/Boot vs Active thực tế", "Boot: **0.12 A (0.60 W)** | Active OCR: **0.29 A (1.45 W)** @ 5V", "**ĐẠT (~63.8 mJ/chữ)**"],
            ["Chế độ vận hành & mở rộng", "Chạy cục bộ không cần WiFi/Internet", "**100% Offline** trên mạch nguồn 5V + TFT đa dòng (tối đa 32 chữ)", "**VƯỢT MỤC TIÊU**"],
        ],
        col_widths=[3.8, 4.0, 5.5, 3.2],
    )

    # ---- CHUONG 2 ----
    h1("2. KIẾN TRÚC PHẦN CỨNG VÀ TỐI ƯU HỆ THỐNG NHÚNG ESP32-S3")
    h2("2.1. Cấu hình phần cứng và sơ đồ kết nối GPIO")
    para(
        "Trong quá trình triển khai thực tế, nhóm xác định bo mạch phần cứng là ESP32-S3-N16R8-CAM tích hợp camera OV3660 (PID 0x3660, "
        "ống kính tiêu cự cố định), 16 MB SPI Flash và 8 MB Octal PSRAM chạy ở xung nhịp 80 MHz. Đặc biệt, ở giai đoạn tích hợp màn hình, "
        "nhóm đã chẩn đoán bằng mã đọc thanh ghi phần cứng ID04/IDD3 phát hiện màn hình DevEBox 3.2\" ban đầu bị nhà sản xuất hàn cứng điện trở "
        "R12 ở chế độ song song 16-bit (R13 cho SPI để trống), trong khi ESP32-S3-CAM sau khi cấp chân cho Camera (14 chân) và Octal PSRAM chỉ "
        "còn 11 GPIO tự do nên không thể chạy 16-bit song song. Nhóm đã chuyển sang màn hình 2.8\" TFT SPI 240×320 V1.2 (ILI9341) và tự viết "
        "driver ESP-IDF SPI2 DMA chạy ở 40 MHz."
    )
    add_styled_table(
        doc,
        ["Chân màn hình TFT 2.8\" ILI9341", "Chân nối ESP32-S3-N16R8-CAM", "Chức năng kỹ thuật"],
        [
            ["VCC", "5V", "Nguồn nuôi module màn hình & đèn nền ổn định"],
            ["GND", "GND", "Mass chung toàn mạch"],
            ["CS", "GPIO 39", "Chip Select SPI2 (điều khiển khung truyền lệnh/dữ liệu)"],
            ["RESET", "EN (RST)", "Đồng bộ khởi động phần cứng cùng vi điều khiển"],
            ["DC / RS", "GPIO 42", "Data / Command Select cho ILI9341"],
            ["SDI (MOSI)", "GPIO 40", "Đường dữ liệu SPI2 Master-Out @ 40 MHz DMA"],
            ["SCK", "GPIO 41", "Xung nhịp SPI2 @ 40 MHz"],
            ["LED (BLK)", "GPIO 21", "Điều khiển bật sáng đèn nền TFT"],
            ["SDO (MISO)", "GPIO 38", "Đọc mã định danh phần cứng ID04 (00 00 00 01)"],
        ],
        col_widths=[4.8, 4.8, 6.9],
    )

    h2("2.2. Kiến trúc song song hai nhân (Dual-Core FreeRTOS) và Tiền xử lý O(1)/pixel")
    bullet("Tách luồng Dual-Core triệt tiêu nghẽn SPI: ",
           "Task `tft_preview_task` được ghim cố định lên Core 0 chuyên trách dựng khung preview RGB565 (có bảng tra `sx_lut[]` tính sẵn) "
           "và đẩy DMA SPI2 40 MHz ra màn hình ILI9341. Toàn bộ Core 1 dành riêng cho `vision_task` (giải mã JPEG `jpg2rgb565` + tiền xử lý + TFLM Invoke), "
           "giao tiếp bất đồng bộ qua semaphore `s_tft_sem` và mutex `s_tft_spi_mux`.")
    bullet("Khử bóng nền van Herk–Gil–Werman O(1)/pixel + Otsu thích ứng: ",
           "Trên vùng ROI lớn 608×240 (145,920 pixel ở chế độ VGA), thuật toán max-filter 19×19 cổ điển cần 361 phép so sánh/pixel (~52 triệu phép tính). "
           "Nhóm hạ mẫu nền 2× (304×120) và cài đặt thuật toán quét tiền tố–hậu tố 1D van Herk–Gil–Werman giúp giảm xuống đúng ≤ 3 phép so sánh/pixel, "
           "kết hợp ngưỡng Otsu tự động làm mềm 10% (kẹp trong miền an toàn [28, 85]) giúp giữ liền các nét bút mảnh như thanh ngang chữ H, R.")
    bullet("Phân đoạn đa dòng, chống nghiêng và chống kẹt trạng thái (v12 → v15): ",
           "Ngăn xếp DFS 32-bit thu thập các thành phần liên thông (CC); tách chữ dính có kiểm soát (`split_w = 165% med`, `valley_max = 12% med` để bảo toàn tuyệt đối "
           "các chữ cái rộng `M, W, Q`); gom cụm theo hàng dọc (`row_tol = 80% med`) kèm thuật toán gộp hai đoạn không chồng ngang khi cầm nghiêng (`slant_tol = 115% med`); "
           "lưu đệm `LINE_INFER_CACHE_MAD = 6` bỏ qua suy luận các ký tự đứng yên và cơ chế fallback 2 khung giúp chuyển test case trong < 0.8 giây.")

    # ---- CHUONG 3 ----
    h1("3. QUÁ TRÌNH HUẤN LUYỆN TRÊN KAGGLE & GOOGLE COLAB, CÔNG THỨC VÀ ĐÁNH GIÁ MÔ HÌNH")
    h2("3.1. Cơ sở toán học, hàm mất mát và công thức lượng tử hóa INT8")
    para(
        "Để đảm bảo tính đồng nhất tuyệt đối giữa môi trường huấn luyện (Python/Colab) và thiết bị nhúng (C++/ESP32-S3), toàn bộ ảnh EMNIST Balanced "
        "(112,800 mẫu train / 18,800 mẫu test, 47 lớp: `0-9, A-Z, a, b, d, e, f, g, h, n, q, r, t`) được chuyển vị về hướng chữ đứng `U = raw^T`, "
        "sau đó đi qua cùng hàm chuẩn hóa `normalize_char(S = 22)`: cắt hộp bao (bounding box) → co cạnh dài về 22 pixel bằng phép lấy trung bình khối "
        "(tương đương `INTER_AREA`) → đặt giữa khung 28×28 → dịch trọng tâm khối lượng (Center of Mass) về tâm (14, 14)."
    )
    add_formula_box(doc, [
        "1) Độ phức tạp tính toán (MACs, FLOPs và Thông lượng hiệu dụng MOPS):",
        "   • Lớp Conv2D (k_h × k_w, C_in → C_out, kích thước đầu ra H_out × W_out):  MACs_conv = H_out · W_out · C_out · (k_h · k_w · C_in)",
        "   • Lớp Dense (N_in → N_out):  MACs_fc = N_in · N_out   |   Tổng số phép tính dấu phẩy động:  FLOPs ≈ 2 × MACs",
        "   • Với char_M / char_M_ft:  Params = 198,695  |  MACs = 4,379,360 (4.38M)  |  FLOPs = 8.76 MFLOPs / ký tự",
        "   • Tốc độ tính toán thực đạt trên 1 nhân ESP32-S3 @ 240 MHz (t_infer = 44 ms):  Throughput = 8.76 MOPs / 0.044 s ≈ 199.1 MOPS (0.20 GOPS)",
        "",
        "2) Hàm mất mát Huấn luyện (Cross-Entropy + Lịch học Cosine Annealing):",
        "   • L_CE = - (1 / N) · Σ_{i=1..N} log( exp(z_{i, y_i}) / Σ_{c=1..47} exp(z_{i, c}) )",
        "   • η(t) = η_min + 0.5 · (η_0 - η_min) · (1 + cos(π · (t - T_warm) / (T_max - T_warm)))",
        "   • Nhánh đọc dòng đối chứng CRNN-CTC (32×512 → T=128 bước × 49 lớp, blank=48):  L_CTC = - log Σ_{π ∈ B^{-1}(Y)} Π_{t=1..T} P(π_t | X)",
        "",
        "3) Lượng tử hóa Toàn số nguyên (Full-Integer Affine Quantization INT8):",
        "   • Ánh xạ thực → nguyên 8-bit có dấu:  q = clip( round(r / S) + Z , -128, 127 )   với r ≈ S · (q - Z)",
        "   • Chuẩn hóa đầu vào khớp Firmware:  r ∈ [0, 1], S_in = 1/255 ≈ 0.00392157, Z_in = -128  ⇒  q_in = uint8_pixel - 128 ∈ [-128, 127]",
        "   • Tích chập số nguyên dùng tích lũy Bias INT32 và hệ số nhân điểm tĩnh M = (S_in · S_w) / S_out = M_0 · 2^{-n} (không dùng FPU khi suy luận)."
    ])

    h2("3.2. Nghiên cứu cắt giảm (Ablation Study) từ Kaggle đến Google Colab GPU và Fine-tune Camera")
    para(
        "Quá trình phát triển mô hình được tiến hành bài bản qua 3 giai đoạn: (1) Khảo sát 5 cấu hình Ablation trên Kaggle (`B0` → `A5`) để xác lập vai trò "
        "của Batch Normalization, Dropout và Augmentation nhiễu giấy kẻ ô; (2) Huấn luyện loạt 4 kiến trúc mở rộng `char_S, char_M, char_L, char_XL` cùng nhánh "
        "CRNN-CTC (`line_ctc`, `line_ctc_v2` bằng PyTorch CUDA `bfloat16` tăng tốc 32× so với TF CPU CTC) trên Google Colab A100/L4 GPU với tiền xử lý 22px khớp "
        "100% firmware; và (3) Thu thập trực tiếp 235 mẫu ảnh thật từ camera OV3660 của mạch (5 mẫu × 47 lớp, giải mã trực tiếp ma trận 28×28 từ thiết bị), "
        "chia tách hold-out 80/20 có phân tầng và Fine-tune mô hình `char_M` trộn cùng 20,000 mẫu EMNIST replay để triệt tiêu hiện tượng quên kiến thức (catastrophic forgetting)."
    )

    add_styled_table(
        doc,
        ["Nguồn train", "Mô hình", "Params", "MACs (M)", "FLOPs (M)", "INT8 (KB)", "FP32 (%)", "INT8 (%)", "Drop (pp)", "Độ bền vững (Grid / Cam)"],
        [
            ["Baseline P0", "emnist_old (raw 90°)", "108,271", "1.12", "2.24", "111.4", "88.40", "88.30", "+0.10", "Sai hướng chữ đứng camera"],
            ["Kaggle (Tấn Đạt)", "B0_baseline", "108,271", "1.12", "2.24", "114.7", "87.10", "87.18", "-0.08", "81.46% (grid)"],
            ["Kaggle (Tấn Đạt)", "A1_reshape", "108,271", "1.12", "2.24", "114.7", "87.13", "87.22", "-0.09", "81.27% (grid)"],
            ["Kaggle (Tấn Đạt)", "A2_bn_drop", "108,607", "1.12", "2.24", "114.8", "88.59", "88.60", "-0.01", "83.22% (grid) — BN+Drop tốt"],
            ["Kaggle (Tấn Đạt)", "A3_gap_tiny", "10,303", "1.02", "2.04", "18.1", "83.60", "83.64", "-0.04", "75.04% (grid) — quá nhỏ"],
            ["Kaggle (Tấn Đạt)", "A5_aug_grid", "108,607", "1.12", "2.24", "114.8", "87.04", "86.97", "+0.07", "87.04% (grid) — kháng lưới"],
            ["Colab A100", "char_S (16-32-64-128)", "103,551", "2.00", "4.00", "113.1", "89.51", "89.41", "+0.10", "87.97% (cam-synth), ~19ms"],
            ["Colab A100", "char_M (24-48-96-160)", "198,695", "4.38", "8.76", "208.2", "89.73", "89.55", "+0.18", "88.37% (cam-synth), ~44ms"],
            ["Colab A100", "char_L (32-64-128-96)", "208,591", "7.57", "15.13", "217.4", "89.66", "89.54", "+0.12", "88.10% (cam-synth)"],
            ["Colab L4", "char_XL (vượt +5.8KB)", "246,991", "7.60", "15.20", "255.8", "90.51*", "90.07", "+0.44", "88.62% (cam-synth) — >250KB"],
            ["**Colab L4 (CHỌN)**", "**char_M_ft (Fine-tune)**", "**198,695**", "**4.38**", "**8.76**", "**208.2**", "**89.64**", "**89.78**", "**-0.14**", "**80.85% INT8 / 87.23% FP32 (Cam thật)**"],
        ],
        col_widths=[2.2, 2.5, 1.4, 1.2, 1.2, 1.3, 1.3, 1.3, 1.2, 2.9],
    )

    add_fig(doc, ASSETS / "chart_1_ablation_accuracy.png",
            "Hình 3.1: Biểu đồ so sánh độ chính xác Float32, INT8 và độ bền vững trên 11 biến thể mô hình từ Kaggle đến Colab Fine-tune.", 6.1)
    add_fig(doc, ASSETS / "chart_2_pareto_size_macs.png",
            "Hình 3.2: Biểu đồ Pareto đánh đổi giữa Kích thước INT8 (KB), Số phép tính MACs và Độ chính xác (char_M_ft đạt điểm tối ưu dưới ngưỡng 250 KB).", 5.5)
    add_fig(doc, ASSETS / "chart_3_finetune_before_after.png",
            "Hình 3.3: So sánh trực tiếp trước và sau Fine-tune trên tập Hold-out Camera OV3660 thật (+10.64pp Float32, +4.26pp INT8) mà không gây quên EMNIST.", 5.5)
    add_fig(doc, RESULTS / "confusion_int8.png",
            "Hình 3.4: Ma trận nhầm lẫn (Confusion Matrix) 47 lớp trên tập kiểm thử EMNIST Balanced của mô hình lượng tử hóa INT8.", 5.0)

    para(
        "Bên cạnh mô hình phân loại từng ký tự, nhóm đã huấn luyện thành công nhánh đối chứng đọc cả dòng không cần cắt ký tự CRNN-CTC thuần tích chập "
        "(`line_ctc`: 158,561 tham số, 31.9M MACs, kích thước 171.6 KB INT8, CER = 17.67%; và `line_ctc_v2`: 228.4 KB INT8 huấn luyện trên 180,000 dòng tổng hợp "
        "có 65% chữ dính liền với sai số chuyển đổi PyTorch→Keras `max_abs_diff = 0.039`). Tuy nhiên với 31.9M MACs (gấp 7.3× `char_M_ft`) và chỉ xử lý 1 dòng đơn, "
        "nhóm quyết định chọn `char_M_ft` kết hợp phân đoạn đa dòng O(1) làm firmware chính thức để đọc được nhiều dòng/cột dọc với tốc độ phản hồi thời gian thực."
    )

    # ---- CHUONG 4: SO SANH BAN CHUA NANG CAP VS NANG CAP ----
    h1("4. PHÂN TÍCH ĐỐI CHIẾU BẢN CHƯA NÂNG CẤP VÀ BẢN NÂNG CẤP (v15)")
    para(
        "Bảng dưới đây tổng hợp chi tiết từng hạng mục kỹ thuật đã được nâng cấp từ bản cơ sở ban đầu lên bản hoàn chỉnh v15, nêu rõ nội dung sửa đổi, "
        "nguyên nhân gốc rễ và hiệu quả định lượng đạt được:"
    )
    add_styled_table(
        doc,
        ["Thành phần", "Bản chưa nâng cấp (Baseline)", "Bản nâng cấp chốt (v15 + char_M_ft)", "Tại sao phải nâng cấp & Hiệu quả đạt được"],
        [
            ["Hướng dữ liệu & Chuẩn hóa", "Model train trên EMNIST raw bị xoay 90°; co chữ 20px lệch với lúc train", "Train trực tiếp chữ đứng `raw.T`, đồng bộ `normalize_char(S=22)` + trọng tâm (14,14)", "Xóa bỏ lỗi sai hướng làm accuracy camera ban đầu chỉ đạt 25% (4/16); tăng lên >80%"],
            ["Mô hình AI nhúng", "CNN cơ sở 108K params (1.12M MACs), chỉ học ảnh sạch EMNIST", "`char_M_ft` 198.7K params (4.38M MACs, 208.2 KB), Fine-tune 235 ảnh camera thật + 20k EMNIST", "Tăng accuracy hold-out camera thật từ **76.60% → 80.85% INT8 (87.23% FP32)**, giữ ≤ 250 KB"],
            ["Độ phân giải & Giải mã ảnh", "QVGA 320×240, giải mã JPEG sang RGB888 tốn băng thông", "VGA **640×480** (gấp 4× điểm ảnh), giải mã trực tiếp `jpg2rgb565` + luma nhanh `(R+2G+B)>>2`", "Đọc rõ chuỗi dài 16–30 chữ cỡ tự nhiên; thời gian decode giảm **73.6 ms → 64.1 ms**"],
            ["Khử bóng nền & Phân ngưỡng", "Max-filter 2D vét cạn + ngưỡng cố định `THRESH_INK=95`", "Max-filter 1D **van Herk O(1)/pixel** trên lưới 2× + **Otsu thích ứng** làm mềm 10% `[28,85]`", "Tự thích nghi ánh sáng/bút mờ, giữ liền nét ngang chữ `H, R` mà không dính chữ cạnh bên"],
            ["Hiển thị & Đa nhiệm", "Chỉ xem qua Web WiFi hoặc vẽ TFT tuần tự 10 MHz trên cùng 1 nhân", "Màn TFT ILI9341 **SPI2 DMA 40 MHz** chạy độc lập trên **Core 0**; **Core 1** thuần chạy OCR", "Chạy **100% Offline** không cần máy tính; Core 1 không tốn 1 ms nào chờ vẽ màn hình"],
            ["Tách ký tự & Đa dòng", "Chỉ đọc 1 dòng ngang, cắt dọc quá nhạy (`130% med`) chém đôi chữ `M, W`", "Gom cụm **đa dòng + cột dọc**, tự gộp dòng nghiêng (`115% med`), bảo vệ chữ rộng (`165% med`)", "Đọc chuẩn 3–4 dòng, cột dọc `A/B/C/D`, hết sạch lỗi chém `M→NI, W→UI` và đứt dòng khi nghiêng"],
            ["Ổn định kết quả & Phản hồi", "Đợi cả chuỗi khớp 3/5 khung; đơ 12–15s khi chữ chạm mép ROI; buffer 32B cắt mất chữ cuối", "Vote từng vị trí `2/3` + Cache crop `MAD≤6` + Fallback 2 khung (<0.8s) + `MAX_LINE_TEXT=64`", "Chuyển test case mượt tức thì (<0.8s), hiển thị trọn vẹn câu dài `THAY QUAN DEP TRAI / HELLO WORLD`"],
        ],
        col_widths=[2.6, 4.1, 4.5, 5.3],
    )

    # ---- CHUONG 5: TAI NGUYEN PHAN CUNG, TOC DO & DIEN NANG ----
    h1("5. ĐÁNH GIÁ HIỆU NĂNG TỐC ĐỘ, BỘ NHỚ VÀ ĐIỆN NĂNG TRÊN PHẦN CỨNG")
    h2("5.1. Độ trễ từng giai đoạn ([BENCH n=100] chu kỳ thực tế)")
    add_styled_table(
        doc,
        ["Công đoạn xử lý", "Trước tối ưu Mean / p95 (ms)", "Sau tối ưu Mean / p50 / p95 (ms)", "So với KPI Đề cương"],
        [
            ["1. Thu nhận khung hình (`cap`)", "0.2 / 0.2", "**0.2 / 0.2 / 0.2**", "Lấy ngay từ ring-buffer DMA"],
            ["2. Giải mã JPEG → Gray (`dec`)", "73.6 / 74.6 (RGB888)", "**64.1 / 63.5 / 67.2** (RGB565)", "Nhanh hơn **12.9%**"],
            ["3. Tiền xử lý & Phân đoạn (`pre`)", "75.8 / 79.3", "**66.1 / 64.6 / 74.6**", "van Herk O(1) + Otsu + CC"],
            ["4. Suy luận TFLM INT8 (`inf`)", "121.4 / 220.4 (~3–5 chữ)", "**44.0 ms (1 chữ)** | **84.8 / 88.2 / 176.5** (dòng)", "**44 ms/chữ ≤ 150 ms (vượt 3.4×)**"],
            ["**Tổng chu kỳ toàn trình (`tot`)**", "**275.5 / 377.7**", "**217.3 / 218.0 / 307.5**", "**< 1000 ms (nhanh gấp 4.6×)**"],
        ],
        col_widths=[4.4, 3.8, 4.3, 4.0],
    )
    add_fig(doc, ASSETS / "chart_4_latency_pipeline.png",
            "Hình 5.1: So sánh độ trễ từng giai đoạn trên ESP32-S3-N16R8 trước và sau tối ưu (đo tự động trên n = 100 khung hình).", 5.7)

    h2("5.2. Phân bổ Bộ nhớ (SRAM nội, PSRAM, Flash) và Điện năng tiêu thụ thực đo")
    add_styled_table(
        doc,
        ["Tài nguyên Phần cứng", "Dung lượng sử dụng", "Tổng khả dụng / Giới hạn", "Ghi chú kiểm chứng kỹ thuật"],
        [
            ["Mô hình `char_M_ft` (Flash `.rodata`)", "**208.2 KB** (213,152 B)", "≤ 250 KB (KPI)", "Lưu trực tiếp trên Flash, ánh xạ qua MMU cache"],
            ["Toàn bộ Firmware `emnist_esp32s3.bin`", "**1,196.3 KB** (`0x12b140`)", "4,096 KB (`app0` partition)", "Còn trống **71%** phân vùng ứng dụng"],
            ["TFLM Tensor Arena (Internal SRAM)", "**96.0 KB** (98,304 B)", "~320 KB Internal DRAM", "**Đặt 100% trong SRAM nội** — suy luận không phụ thuộc PSRAM"],
            ["Internal SRAM còn trống khi chạy full tải", "**61.7 KB** (61,744 B)", "196.1 KB khả dụng lúc boot", "Đủ biên an toàn lớn cho ngăn xếp FreeRTOS & DMA SPI/WiFi"],
            ["Octal PSRAM 80 MHz (framebuffer + buffer ảnh)", "**~2.66 MB**", "8.00 MB (8,192 KB)", "Còn trống **5.34 MB**; chỉ chứa 3 JPEG FB, SAT & preview buffer"],
            ["Điện năng trạng thái Khởi động (`boot`)", "**0.12 A @ 5.0 V = 0.60 W**", "Đo bằng VOM MT-1225 (`10A`)", "Khi vi điều khiển vừa nạp, chưa bật quét camera & đèn nền TFT"],
            ["Điện năng chạy Offline Live + OCR (`active`)", "**0.29 A @ 5.0 V = 1.45 W**", "Năng lượng: **63.8 mJ / ký tự**", "Cấp nguồn độc lập qua mạch HW-131 (không cắm USB); pin 5000mAh chạy ~10.8 giờ"],
        ],
        col_widths=[4.4, 3.3, 3.5, 5.3],
    )
    add_fig(doc, ASSETS / "chart_5_memory_power.png",
            "Hình 5.2: Tỉ lệ sử dụng bộ nhớ trên ESP32-S3-N16R8 và Công suất tiêu thụ thực đo ở hai trạng thái hoạt động.", 5.9)
    add_two_figs(
        doc,
        ASSETS / "vom_boot_012A.jpg",
        "Hình 5.3a: Đo dòng giai đoạn khởi động chưa sáng màn hình (0.12 A @ 5.0 V = 0.60 W).",
        ASSETS / "vom_active_029A.jpg",
        "Hình 5.3b: Đo dòng khi hệ thống chạy Offline Live Camera + TFT + suy luận chữ 'E' 98% 44ms (0.29 A @ 5.0 V = 1.45 W).",
    )
    para(
        "Nhận xét vật lý về dòng điện: Khi màn hình TFT sáng và camera OV3660 bắt đầu truyền khung VGA liên tục kèm DMA SPI2 40 MHz trên Core 0, dòng điện toàn mạch "
        "ổn định quanh mức 0.29 A (290 mA). Do đèn nền LED của màn TFT (~80–90 mA), cảm biến OV3660 và bộ giải mã JPEG hoạt động liên tục trong cả chế độ chờ khung trắng "
        "lẫn khi có chữ, phần công suất tăng thêm riêng của nhân suy luận INT8 SIMD trên Core 1 là rất nhỏ (nằm trong độ phân giải 0.01 A = 10 mA của thang đo 10A), khẳng định "
        "bản chất siêu tiết kiệm năng lượng của mô hình lượng tử hóa INT8 trên vi điều khiển."
    )

    # ---- CHUONG 6: KET QUA TEST CASE THUC TE & PHAN TICH LOI ----
    h1("6. KẾT QUẢ KIỂM THỬ 12 KỊCH BẢN THỰC TẾ (FIRMWARE v15) VÀ PHÂN TÍCH LỖI")
    h2("6.1. Tổng hợp kết quả 12 kịch bản kiểm thử toàn diện")
    add_styled_table(
        doc,
        ["Mã", "Kịch bản kiểm thử", "Nội dung viết trên giấy", "Kết quả hiển thị TFT (v15)", "Đánh giá & Ghi chú"],
        [
            ["T1", "Chữ số riêng lẻ", "`0 1 2 3 4` / `5 6 7 8 9`", "`0 1 2 3 4` / `5 6 7 8 9` (85%)", "**Đúng 10/10 (100%)**, tách chuẩn 2 hàng"],
            ["T2a", "Chữ in hoa A – L", "`A B C D E F` / `G H I J K L`", "`A B C D E F` / `G H I J K L` (90%)", "**Đúng 12/12 (100%)**"],
            ["T2b", "Chữ in hoa M – Z", "`M N O P Q R` / `S T U V W X` / `Y * Z`", "`M N 0 P Q R` / `S T U V W X` / `Y Z Z`", "**Đúng toàn bộ chữ rộng M, W, Q** (O↔0; dấu gạch xóa `*` đoán là Z)"],
            ["T3", "Chữ thường riêng (11 lớp)", "`a b d e` / `f g h n` / `q r t`", "`a b d e` / `f g h n` / `q r t` (94%)", "**Đúng 11/11 (100%)** cả 3 hàng trong 1 khung"],
            ["T4", "Cụm dài Hoa + Hoa", "`THAY QUAN DEP TRAI` / `HELLO WORLD`", "`THAY QUAN DEP TRAI` / `HELLO W0RLD`", "**Đúng 27/28 chữ (~96.4%)**, tách đúng mọi dấu cách & 2 dòng"],
            ["T5", "Gộp Thường + Thường", "`abde fghn qrt` / `bmm`", "`abde Fghn 9rt` / `M bMM` (88%)", "`abde, ghn, rt` đúng; `m` không có lớp thường nên gộp về `M`"],
            ["T6", "Gộp Hoa + Thường", "`AbDe Hello DaT` / `Victor Von Doom`", "`AbDe HeL6 DaT` / `VICtOr VOn MM` (92%)", "`AbDe, DaT, VICtOr VOn` **chuẩn 100%**; `l+o` dính thành `6`, `Doom` dính thành `MM`"],
            ["T7", "Gộp Thường + Số", "`a1 b2 c3 d4` / `g9 h5 r7 t0`", "`a1 b2 C3 d4` / `99 g5 r7 t0` (89%)", "**Đúng 14/16 (~87.5%)**, phân biệt tốt chữ và số cạnh nhau"],
            ["T8", "Cặp ký tự dễ nhầm", "`O0O0 I1L` / `B8 S5 Z2` / `gq9`", "`0000 I1 L` / `B8 S5 Z2` / `999` (84%)", "Phân biệt **chuẩn 100% `I/1/L, B/8, S/5, Z/2`**; thể hiện rõ cặp mơ hồ `O/0, g/q/9`"],
            ["T9", "Đa dòng ngang (3 hàng)", "`a a a a` / `bbbbbbbb` / `CCCC`", "`a a a a` / `bbbb b b bb` / `CCCC` (99%)", "**Đúng 100% nhãn và tách 3 dòng** với độ tin cậy 99%"],
            ["T10", "Cột dọc trên xuống", "`A` / `B` / `C` / `D`", "`A` / `B` / `C` / `D` (89%)", "**Đúng 4/4 hàng dọc**, phản hồi < 0.8 giây không kẹt khung cũ"],
            ["T11", "Tên riêng cầm nghiêng", "`Tran Quang Dat`", "`TMn QUang at` (94%)", "**Giữ liền 1 dòng khi nghiêng**, `QUang` đúng 100%; `r+a→M` và `D+a→a` do nét chạm nhau"],
            ["T12", "Chữ viết dính liền (biên)", "`KhoGaXeSoi` (viết sát nối nét)", "`1 TI` / `KWGXeQ`", "Kịch bản kiểm tra giới hạn biên của thuật toán tách Connected Components"],
        ],
        col_widths=[1.1, 2.8, 3.6, 4.1, 4.9],
    )

    h2("6.2. Hình ảnh minh chứng thực tế trích xuất từ Video kiểm thử v15")
    add_two_figs(doc,
                 TC_DIR / "T01_digits_0_9.jpg", "Hình 6.1 (T1): Nhận diện 10 chữ số 0–9 đạt 100%.",
                 TC_DIR / "T02a_upper_A_L.jpg", "Hình 6.2 (T2a): Chữ in hoa A–L đạt 12/12 (90% conf).")
    add_two_figs(doc,
                 TC_DIR / "T02b_upper_M_Z.jpg", "Hình 6.3 (T2b): Chữ in hoa M–Z (bảo toàn trọn vẹn M, W, Q).",
                 TC_DIR / "T03_lower_11classes.jpg", "Hình 6.4 (T3): Đúng trọn 11/11 lớp chữ thường EMNIST Balanced (94% conf).")
    add_two_figs(doc,
                 TC_DIR / "T04_long_THAY_QUAN.jpg", "Hình 6.5 (T4): Chuỗi dài 2 dòng 'THAY QUAN DEP TRAI / HELLO WORLD'.",
                 TC_DIR / "T05_lower_group_bmm.jpg", "Hình 6.6 (T5): Ghép cụm chữ thường 'abde fghn qrt' và giới hạn chữ 'm'.")
    add_two_figs(doc,
                 TC_DIR / "T06_mixed_VictorVonDoom.jpg", "Hình 6.7 (T6): Mix Hoa + Thường 'AbDe Hello DaT / Victor Von Doom' (92% conf).",
                 TC_DIR / "T07_alphanum_mix.jpg", "Hình 6.8 (T7): Kết hợp chữ thường và chữ số 'a1 b2 c3 d4 / g9 h5 r7 t0'.")
    add_two_figs(doc,
                 TC_DIR / "T08_ambiguous_0O_I1L.jpg", "Hình 6.9 (T8): Phân biệt xuất sắc I1L, B8, S5, Z2 và minh họa cặp mơ hồ O/0, g/q/9.",
                 TC_DIR / "T09_multiline_rows.jpg", "Hình 6.10 (T9): Nhận diện đa dòng 3 hàng ngang đạt độ tin cậy 99%.")
    add_two_figs(doc,
                 TC_DIR / "T10_vertical_col_ABCD.jpg", "Hình 6.11 (T10): Nhận diện cột dọc từ trên xuống A / B / C / D.",
                 TC_DIR / "T11_slanted_name.jpg", "Hình 6.12 (T11 & T12): Chống xuống dòng giả khi nghiêng ('Tran Quang Dat') và nét dính.")

    h2("6.3. Phân tích nguyên nhân lỗi đặc thù và Giới hạn học thuật")
    bullet("1. Sự mơ hồ hình học nội tại (O vs 0, g vs q vs 9, I vs 1 vs L): ",
           "Khi chuẩn hóa từng ký tự độc lập về khung 28×28 không có ngữ cảnh từ vựng (language model), chữ `O` và số `0` viết tay có hình dáng topology đồng nhất. "
           "Dù vậy, nhờ Fine-tune trên ảnh camera thật, hệ thống đã phân biệt rất tốt các cặp khó như `I - 1 - L`, `B - 8`, `S - 5`, `Z - 2` (Hình 6.9).")
    bullet("2. Quy ước gộp 47 lớp của bộ dữ liệu EMNIST Balanced: ",
           "Tập EMNIST Balanced chỉ tách riêng 11 lớp chữ thường có hình thái khác biệt chữ hoa (`a, b, d, e, f, g, h, n, q, r, t`), trong khi 15 chữ thường còn lại "
           "(`c, i, j, k, l, m, o, p, s, u, v, w, x, y, z`) được gộp chung vào nhãn chữ hoa tương ứng. Vì vậy kết quả `Victor Von` → `VICtOr VOn` hay `c3` → `C3` là hoàn toàn "
           "chính xác theo nhãn chuẩn (ground-truth) của tập dữ liệu, giúp mô hình giữ dung lượng gọn 208.2 KB ≤ 250 KB và đạt độ chính xác cao hơn nhiều so với 62 lớp ByClass.")
    bullet("3. Giới hạn phân đoạn Connected Components đối với chữ viết tay nối liền (Cursive): ",
           "Khi người viết nối liền hai chữ cái (`l+o` chạm nhau tạo hình số `6` trong `Hello`, `D+a` chạm nhau trong `Dat`, hoặc `Doom` và `KhoGaXeSoi`), các nét bút tạo thành "
           "một khối liên thông duy nhất. Nếu hạ ngưỡng cắt dọc `valley_max` quá thấp để ép chẻ các chữ này, thuật toán sẽ cắt nhầm các chữ hoa rộng đơn lẻ (`M, W, U, H`) trong câu "
           "pha trộn hoa–thường. Hướng giải quyết triệt để đã được nhóm chứng minh bước đầu qua mô hình đọc dòng không cần cắt ký tự `line_ctc_v2` (228.4 KB INT8).")

    # ---- CHUONG 7: KET LUAN & TAI LIEU THAM KHAO ----
    h1("7. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN")
    para(
        "Đồ án đã hoàn thành toàn diện và vượt toàn bộ các chỉ tiêu kỹ thuật trong đề cương môn học CE340: xây dựng thành công hệ thống TinyML OCR chữ viết tay "
        "chạy độc lập 100% offline trên ESP32-S3-N16R8-CAM kèm màn hình TFT SPI 40 MHz song song hai nhân, đạt độ chính xác 89.78% INT8 trên EMNIST (80.85% INT8 / "
        "87.23% Float32 trên ảnh camera thật), kích thước gọn 208.2 KB, tốc độ suy luận 44 ms/ký tự (tổng chu kỳ mean 217.3 ms), bộ nhớ Arena 96 KB nằm hoàn toàn trong "
        "SRAM nội và công suất tiêu thụ chỉ 1.45 W (~63.8 mJ/ký tự). Trong tương lai, nhóm đề xuất thu thập thêm bộ dữ liệu dòng chữ viết tay thực tế từ camera OV3660 "
        "để fine-tune nhánh mô hình CRNN-CTC (`line_ctc_v2`), kết hợp từ điển hậu xử lý nhẹ (N-gram / Lexicon) nhằm giải quyết trọn vẹn bài toán chữ viết tay nối liền."
    )
    h2("Tài liệu tham khảo")
    for ref in [
        "[1] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, \"Gradient-based learning applied to document recognition,\" Proceedings of the IEEE, vol. 86, no. 11, pp. 2278–2324, 1998.",
        "[2] G. Cohen, S. Afshar, J. Tapson, and A. van Schaik, \"EMNIST: Extending MNIST to handwritten letters,\" in Proc. IJCNN, 2017, pp. 2921–2926.",
        "[3] R. David et al., \"TensorFlow Lite Micro: Embedded machine learning for TinyML systems,\" Proceedings of Machine Learning and Systems (MLSys), vol. 3, pp. 800–811, 2021.",
        "[4] Espressif Systems, \"ESP-NN: Optimized Neural Network Functions for Espressif Chips & ESP32-S3 Technical Reference Manual,\" 2024.",
        "[5] M. van Herk, \"A fast algorithm for local minimum and maximum filters on rectangular and octagonal kernels,\" Pattern Recognition Letters, vol. 13, no. 7, pp. 517–521, 1992.",
        "[6] B. Jacob et al., \"Quantization and training of neural networks for efficient integer-arithmetic-only inference,\" in Proc. IEEE CVPR, 2018, pp. 2704–2713.",
    ]:
        para(ref)

    out_docx = CE340 / "Bao_cao_Do_an_CE340_Nhom1.docx"
    doc.save(str(out_docx))
    print(f"[OK] Saved Word report: {out_docx}")


# ==============================================================================
#  PHAN 2: TAO FILE SLIDE POWERPOINT (.PPTX) — TUAN THU KHONG DUNG ANH CHUP THAT/FLOWCHART
# ==============================================================================
NAVY = PptRGB(0x1E, 0x3A, 0x8A)
DARK = PptRGB(0x0F, 0x17, 0x2A)
SLATE = PptRGB(0x47, 0x55, 0x69)
LIGHT_BG = PptRGB(0xF8, 0xFA, 0xFC)
CARD_BG = PptRGB(0xEF, 0xF6, 0xFF)
GREEN = PptRGB(0x05, 0x96, 0x69)
AMBER = PptRGB(0xD9, 0x77, 0x06)
WHITE = PptRGB(0xFF, 0xFF, 0xFF)


def new_slide(prs, title_text, subtitle_text="", notes_text=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    # Background
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = LIGHT_BG

    # Top header bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PInches(0), PInches(0), PInches(13.333), PInches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(PInches(0.5), PInches(0.14), PInches(12.3), PInches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_text
    r.font.name = "Segoe UI"
    r.font.size = PPt(24)
    r.font.bold = True
    r.font.color.rgb = WHITE

    if subtitle_text:
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = subtitle_text
        r2.font.name = "Segoe UI"
        r2.font.size = PPt(12)
        r2.font.color.rgb = PptRGB(0xBF, 0xDB, 0xFE)

    # Footer
    ft = slide.shapes.add_textbox(PInches(0.5), PInches(7.08), PInches(12.3), PInches(0.32))
    fp = ft.text_frame.paragraphs[0]
    fr = fp.add_run()
    fr.text = "CE340.R11 — Nhóm 1 (Tấn Đạt • Tiến Đạt • Quang Đạt) | GVHD: ThS. Phạm Minh Quân"
    fr.font.name = "Segoe UI"
    fr.font.size = PPt(10)
    fr.font.color.rgb = SLATE

    if notes_text:
        slide.notes_slide.notes_text_frame.text = notes_text
    return slide


def add_bullets_box(slide, left, top, width, height, items, title="", font_pt=15):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PInches(left), PInches(top), PInches(width), PInches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = PptRGB(0xCB, 0xD5, 0xE1)

    tb = slide.shapes.add_textbox(PInches(left + 0.2), PInches(top + 0.14), PInches(width - 0.4), PInches(height - 0.28))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    if title:
        p = tf.paragraphs[0]
        first = False
        r = p.add_run()
        r.text = title
        r.font.name = "Segoe UI"
        r.font.size = PPt(font_pt + 2)
        r.font.bold = True
        r.font.color.rgb = NAVY
        p.space_after = PPt(6)

    for b_bold, b_rest in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = PPt(6)
        r1 = p.add_run()
        r1.text = "• " + b_bold
        r1.font.name = "Segoe UI"
        r1.font.size = PPt(font_pt)
        r1.font.bold = True
        r1.font.color.rgb = DARK
        r2 = p.add_run()
        r2.text = b_rest
        r2.font.name = "Segoe UI"
        r2.font.size = PPt(font_pt)
        r2.font.color.rgb = SLATE


def add_ppt_table(slide, left, top, width, height, headers, rows, font_pt=12):
    shape = slide.shapes.add_table(1 + len(rows), len(headers), PInches(left), PInches(top), PInches(width), PInches(height))
    tbl = shape.table
    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = "Segoe UI"
        r.font.size = PPt(font_pt)
        r.font.bold = True
        r.font.color.rgb = WHITE
    for i, row in enumerate(rows):
        bg = PptRGB(0xF1, 0xF5, 0xF9) if i % 2 == 1 else WHITE
        for j, val in enumerate(row):
            c = tbl.cell(i + 1, j)
            c.fill.solid()
            c.fill.fore_color.rgb = bg
            p = c.text_frame.paragraphs[0]
            s = str(val)
            bld = s.startswith("**") and s.endswith("**")
            if bld:
                s = s[2:-2]
            r = p.add_run()
            r.text = s
            r.font.name = "Segoe UI"
            r.font.size = PPt(font_pt)
            r.font.bold = bld
            r.font.color.rgb = GREEN if "ĐẠT" in s or "VƯỢT" in s else DARK


def add_kpi_card(slide, left, top, w, h, big_val, label, sub, accent=NAVY):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PInches(left), PInches(top), PInches(w), PInches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = accent
    box.line.width = PPt(2)

    tb = slide.shapes.add_textbox(PInches(left + 0.15), PInches(top + 0.12), PInches(w - 0.3), PInches(h - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = big_val
    r1.font.name = "Segoe UI"
    r1.font.size = PPt(26)
    r1.font.bold = True
    r1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = "Segoe UI"
    r2.font.size = PPt(13)
    r2.font.bold = True
    r2.font.color.rgb = DARK

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run()
    r3.text = sub
    r3.font.name = "Segoe UI"
    r3.font.size = PPt(10.5)
    r3.font.color.rgb = SLATE


def build_pptx():
    prs = Presentation()
    prs.slide_width = PInches(13.333)
    prs.slide_height = PInches(7.5)

    # ---- SLIDE 1: TITLE ----
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s1.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY
    tb = s1.shapes.add_textbox(PInches(0.8), PInches(0.8), PInches(11.7), PInches(5.8))
    tf = tb.text_frame
    tf.word_wrap = True
    for txt, sz, bld, col, sp in [
        ("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN – ĐHQG TP.HCM | KHOA KỸ THUẬT MÁY TÍNH", 14, True, PptRGB(0x93, 0xC5, 0xFD), 12),
        ("ĐỒ ÁN MÔN HỌC: TRÍ TUỆ NHÂN TẠO CHO HỆ THỐNG NHÚNG (CE340.R11)", 16, True, WHITE, 24),
        ("ỨNG DỤNG TINYML NHẬN DIỆN CHỮ VIẾT TAY\nNGOẠI TUYẾN TRÊN ESP32-S3 & MÀN HÌNH TFT SPI", 32, True, PptRGB(0xFD, 0xE0, 0x47), 26),
        ("Giảng viên hướng dẫn: ThS. Phạm Minh Quân", 18, True, WHITE, 14),
        ("Nhóm 1:  Lê Văn Tấn Đạt (24520272)  •  Nguyễn Tiến Đạt (24520283)  •  Trần Quang Đạt (24520291)", 16, False, PptRGB(0xE2, 0xE8, 0xF0), 10),
        ("TP. Hồ Chí Minh — Tháng 12/2026", 14, False, PptRGB(0x94, 0xA3, 0xB8), 0),
    ]:
        p = tf.paragraphs[0] if txt.startswith("TRƯỜNG") else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_after = PPt(sp)
        r = p.add_run()
        r.text = txt
        r.font.name = "Segoe UI"
        r.font.size = PPt(sz)
        r.font.bold = bld
        r.font.color.rgb = col
    s1.notes_slide.notes_text_frame.text = (
        "Chào thầy và các bạn. Hôm nay Nhóm 1 xin trình bày đồ án môn CE340: Ứng dụng TinyML nhận diện chữ viết tay ngoại tuyến "
        "trên vi điều khiển ESP32-S3 kết hợp màn hình TFT SPI thời gian thực."
    )

    # ---- SLIDE 2: BAI TOAN & KPI ----
    s2 = new_slide(prs, "1. Bài toán, Mục tiêu & Tổng kết Chỉ tiêu Đề cương (KPI)",
                   "Đánh đổi Độ chính xác – Độ trễ – Bộ nhớ – Điện năng trên Vi điều khiển",
                   "Nhấn mạnh: cả 6 nhóm KPI cốt lõi đều đạt và vượt xa đề cương, đặc biệt chạy hoàn toàn độc lập không cần WiFi hay máy tính.")
    add_kpi_card(s2, 0.5, 1.35, 3.9, 1.65, "89.78% INT8", "Độ chính xác EMNIST (47 lớp)", "KPI ≥ 80% | Drop lượng tử -0.14pp (≤ 5pp)", GREEN)
    add_kpi_card(s2, 4.7, 1.35, 3.9, 1.65, "80.85% / 87.23%", "Camera OV3660 thật (INT8 / FP32)", "KPI ≥ 70% | Fine-tune 235 ảnh thực tế", NAVY)
    add_kpi_card(s2, 8.9, 1.35, 3.9, 1.65, "208.2 KB", "Kích thước Model char_M_ft", "KPI ≤ 250 KB | 198.7K params, 4.38M MACs", AMBER)
    add_kpi_card(s2, 0.5, 3.25, 3.9, 1.65, "44 ms / chữ", "Độ trễ Suy luận TFLM INT8", "KPI ≤ 150 ms/chữ | Chu kỳ mean 217.3 ms", GREEN)
    add_kpi_card(s2, 4.7, 3.25, 3.9, 1.65, "96 KB SRAM", "TFLM Tensor Arena Nội", "100% Internal SRAM (trống 61.7 KB)", NAVY)
    add_kpi_card(s2, 8.9, 3.25, 3.9, 1.65, "1.45 W (0.29A)", "Công suất Offline Toàn mạch", "Boot 0.60W (0.12A) | ~63.8 mJ / ký tự", AMBER)
    add_bullets_box(s2, 0.5, 5.15, 12.3, 1.75, [
        ("Vượt mục tiêu ban đầu: ", "Mở rộng từ nhận diện 1 ký tự đơn lẻ lên nhận diện chuỗi dài 32 ký tự, đa dòng ngang (3–4 hàng) và cột dọc (A/B/C/D)."),
        ("Hoạt động 100% Offline: ", "Cấp nguồn độc lập 5V, hiển thị trực tiếp Live Camera + khung ngắm ROI + chuỗi kết quả lên màn hình TFT 2.8\" ILI9341."),
    ], font_pt=14)

    # ---- SLIDE 3: PHAN CUNG & DUAL-CORE ----
    s3 = new_slide(prs, "2. Kiến trúc Phần cứng & Thiết kế Song song Dual-Core",
                   "ESP32-S3-N16R8-CAM (240 MHz, 16MB Flash, 8MB Octal PSRAM 80MHz) + TFT ILI9341 SPI2 40MHz",
                   "Giải thích lý do thay màn 16-bit bằng SPI2 DMA 40MHz và cách chia tải Core 0 / Core 1 để không tốn 1ms chờ vẽ màn hình.")
    add_ppt_table(s3, 0.5, 1.35, 5.8, 5.3,
                  ["Thành phần / Bus", "Thông số cấu hình thực tế"],
                  [
                      ["Vi điều khiển", "**ESP32-S3-N16R8** (2 nhân LX7 @ 240 MHz)"],
                      ["Bộ nhớ", "16 MB Flash (app0 4MB) + **8 MB Octal PSRAM 80MHz**"],
                      ["Cảm biến ảnh", "**OV3660** — VGA **640×480** JPEG (3 FB DMA)"],
                      ["Màn hình hiển thị", "**2.8\" ILI9341 320×240** — **SPI2 DMA 40 MHz**"],
                      ["Sơ đồ chân SPI2", "SCK=41, MOSI=40, MISO=38, CS=39, DC=42, BLK=21"],
                      ["Tăng tốc suy luận", "**TFLite Micro INT8 + ESP-NN SIMD**, `-O2`"],
                      ["Chế độ vận hành", "**100% Offline** (WiFi SoftAP chỉ là dự phòng)"],
                  ], font_pt=12.5)
    add_bullets_box(s3, 6.55, 1.35, 6.25, 5.3, [
        ("Xử lý bài toán thiếu chân GPIO: ", "Màn song song 16-bit cần >20 chân trong khi board CAM chỉ còn 11 GPIO trống → Chuyển sang SPI2 DMA 40 MHz chỉ tốn 6 chân điều khiển."),
        ("Core 0 (Display Engine): ", "Chạy riêng `tft_preview_task`, dùng bảng tra `sx_lut[]` co ảnh VGA về 320×156 RGB565 và bắn DMA SPI 40 MHz bất đồng bộ."),
        ("Core 1 (Vision & TinyML Engine): ", "Giải mã `jpg2rgb565` → Tiền xử lý van Herk O(1) → Tách CC đa dòng → TFLM Invoke INT8 mà không phải chờ bus SPI."),
        ("Đồng bộ an toàn luồng: ", "Sử dụng `s_tft_sem` báo khung mới và `s_tft_spi_mux` bảo vệ thanh kết quả đa dòng."),
    ], title="Kiến trúc Tách luồng 2 Nhân (FreeRTOS)", font_pt=13.5)

    # ---- SLIDE 4: TIEN XU LY DONG NHAT & DA DONG ----
    s4 = new_slide(prs, "3. Tiền xử lý Đồng nhất (Train ↔ Firmware) & Phân đoạn Đa dòng",
                   "Khử bóng nền van Herk O(1)/pixel + Otsu thích ứng + Gom dòng chống nghiêng",
                   "Nhấn mạnh 2 điểm: (1) normalize_char(S=22) giống hệt nhau giữa Python và C++; (2) van Herk giảm từ 361 phép so sánh xuống 3 phép/pixel.")
    add_bullets_box(s4, 0.5, 1.35, 6.0, 5.4, [
        ("1. Khử bóng nền van Herk O(1)/pixel: ", "Hạ mẫu nền 2× (304×120), quét tiền tố–hậu tố 1D cỡ 19×19 + box-blur 21×21 → khử hoàn toàn bóng tay và ánh sáng lệch."),
        ("2. Phân ngưỡng Otsu thích ứng [28, 85]: ", "Tự động bám độ đậm mực bút; làm mềm 10% (`0.9 × T_otsu`) để giữ liền thanh ngang mảnh của chữ `H, R`."),
        ("3. Đồng nhất `normalize_char(S=22)`: ", "Chuyển vị EMNIST `U = raw^T`; ôm sát bbox → co cạnh dài về 22px (trung bình khối) → đặt giữa 28×28 → dịch trọng tâm về (14, 14)."),
        ("4. Ánh xạ lượng tử đầu vào: ", "`int8_in = uint8_pixel - 128` (`scale = 1/255, zp = -128`), khớp tuyệt đối tensor đầu vào TFLite."),
    ], title="Chuỗi Tiền xử lý Ảnh trên Vi điều khiển", font_pt=13.5)
    add_bullets_box(s4, 6.75, 1.35, 6.05, 5.4, [
        ("Thu gom Liên thông DFS 32-bit: ", "Quét an toàn toàn vùng ROI 608×240 (145,920 px), lọc nhiễu diện tích `< 45 px` và giữ biên chiều cao `[35%, 280%] med`."),
        ("Bảo vệ chữ rộng khỏi cắt nhầm (v14): ", "Chỉ cắt projection dọc khi rộng `≥ 165% med` và cổ thắt `≤ 12% med` → không bao giờ chém đôi `M, W, Q`."),
        ("Gom cụm Đa dòng & Cột dọc (v13): ", "Phân hàng theo tâm dọc (`80% med`), tự gộp hai đoạn không chồng ngang khi cầm nghiêng (`≤ 115% med`)."),
        ("Cache MAD & Chống đơ khung (v15): ", "Tái sử dụng nhãn khi `MAD ≤ 6`; vote vị trí `2/3` kèm fallback 2 khung giúp chuyển câu trong `< 0.8 giây`."),
    ], title="Thuật toán Phân đoạn Đa dòng & Ổn định", font_pt=13.5)

    # ---- SLIDE 5: CONG THUC TOAN HOC & LUONG TU HOA ----
    s5 = new_slide(prs, "4. Cơ sở Toán học: Huấn luyện, Đánh giá MACs/MOPS & Lượng tử hóa INT8",
                   "Công thức hàm mất mát, độ phức tạp tính toán và suy luận số nguyên trên TFLM",
                   "Giải thích ngắn gọn cách tính 4.38M MACs = 8.76 MFLOPs và tốc độ thực đạt ~199 MOPS trên ESP32-S3 nhờ lượng tử hóa INT8.")
    add_bullets_box(s5, 0.5, 1.35, 6.1, 5.4, [
        ("Hàm mất mát Ký tự (47 lớp): ", "Sparse Categorical Cross-Entropy:\nL_CE = -(1/N) Σ log [ exp(z_{y}) / Σ_c exp(z_c) ]"),
        ("Lịch giảm tốc độ học: ", "Cosine Annealing có Warmup giúp hội tụ mượt:\nη(t) = η_min + 0.5(η_0 - η_min)[1 + cos(π·p)]"),
        ("Nhánh đối chứng đọc dòng (CTC): ", "CRNN-CTC thuần tích chập (32×512 → 128×49):\nL_CTC = -log Σ_{π ∈ B⁻¹(Y)} Π_t P(π_t | X)\nTrain bằng PyTorch CUDA bfloat16 nhanh gấp 32× (5.8s/epoch)."),
    ], title="Công thức Huấn luyện (Kaggle & Colab GPU)", font_pt=13.5)
    add_bullets_box(s5, 6.8, 1.35, 6.0, 5.4, [
        ("Độ phức tạp MACs & FLOPs: ", "MACs_conv = H_out · W_out · C_out · (k_h · k_w · C_in)\nFLOPs ≈ 2 × MACs = 8.76 MFLOPs / ký tự (char_M_ft)."),
        ("Thông lượng thực tế trên ESP32-S3: ", "Với t_infer = 44 ms @ 240 MHz:\nThroughput = 8.76 MOPs / 0.044 s ≈ 199.1 MOPS."),
        ("Lượng tử hóa Toàn số nguyên INT8: ", "q = clip( round(r / S) + Z , -128, 127 )\nTrọng số & kích hoạt INT8, tích lũy Bias INT32, nhân điểm tĩnh M = M_0 · 2⁻ⁿ → không phụ thuộc FPU."),
    ], title="Định lượng Tài nguyên & Lượng tử hóa", font_pt=13.5)

    # ---- SLIDE 6: ABLATION 11 MODELS (CHART 1) ----
    s6 = new_slide(prs, "5. Kết quả Huấn luyện & Ablation Study (Kaggle → Colab → Fine-tune)",
                   "So sánh 11 biến thể mô hình ký tự trên tập kiểm thử EMNIST Balanced (18,800 mẫu)",
                   "Chỉ vào cột cuối char_M_ft: giữ nguyên 89.78% INT8 trên EMNIST nhưng kéo độ chính xác trên camera thật vượt ngưỡng 80%.")
    p1 = ASSETS / "chart_1_ablation_accuracy.png"
    if p1.exists():
        s6.shapes.add_picture(str(p1), PInches(0.5), PInches(1.25), width=PInches(12.3))
    add_bullets_box(s6, 0.5, 5.75, 12.3, 1.18, [
        ("Kết luận Ablation: ", "BatchNorm + Dropout (`A2`: +1.42pp) và Augmentation mô phỏng camera + chuẩn hóa 22px (`char_S/M/L`: ~89.5% INT8, rớt lượng tử < 0.2pp) là hai yếu tố quyết định."),
    ], font_pt=13.5)

    # ---- SLIDE 7: PARETO & FINE-TUNE (CHART 2 & CHART 3) ----
    s7 = new_slide(prs, "6. Đánh đổi Dung lượng – MACs & Hiệu quả Fine-tune Ảnh Camera Thật",
                   "Tại sao chọn char_M_ft (208.2 KB) và kết quả thu hẹp khoảng cách miền (Domain Adaptation)",
                   "Bên trái: char_XL đạt 90.07% nhưng vượt 250KB (+5.8KB), nên char_M_ft (208.2KB) là điểm tối ưu. Bên phải: Fine-tune 235 ảnh camera tăng +10.64pp FP32 / +4.26pp INT8.")
    p2 = ASSETS / "chart_2_pareto_size_macs.png"
    p3 = ASSETS / "chart_3_finetune_before_after.png"
    if p2.exists():
        s7.shapes.add_picture(str(p2), PInches(0.45), PInches(1.35), width=PInches(6.1))
    if p3.exists():
        s7.shapes.add_picture(str(p3), PInches(6.75), PInches(1.35), width=PInches(6.1))
    add_bullets_box(s7, 0.5, 5.45, 12.3, 1.45, [
        ("Chiến lược Replay chống quên: ", "Trộn 188 ảnh camera train (nhân 12 bản augment nhẹ) với 20,000 mẫu EMNIST chuẩn hóa → Hold-out camera tăng từ 76.60% lên 80.85% INT8 (87.23% FP32), trong khi EMNIST INT8 tăng nhẹ từ 89.24% lên 89.78%."),
    ], font_pt=13)

    # ---- SLIDE 8: SO SANH BAN CU VS NANG CAP ----
    s8 = new_slide(prs, "7. Đối chiếu Tổng thể: Bản Chưa Nâng cấp vs Bản Nâng cấp (v15)",
                   "Nêu rõ từng hạng mục cải tiến kỹ thuật, lý do sửa đổi và mức cải thiện định lượng",
                   "Slide này trả lời trực tiếp câu hỏi: nhóm đã nâng cấp những gì so với baseline và tại sao các nâng cấp đó mang lại đột phá.")
    add_ppt_table(
        s8, 0.45, 1.3, 12.4, 5.55,
        ["Hạng mục", "Bản chưa nâng cấp (Baseline)", "Bản nâng cấp chốt (v15 + char_M_ft)", "Hiệu quả thực tế"],
        [
            ["Dữ liệu & Hướng", "EMNIST raw xoay 90°, co chữ 20px lệch", "Chữ đứng `raw.T`, đồng bộ `normalize_char(22px)`", "Hết lỗi ngược hướng (25% → >80%)"],
            ["Mô hình TinyML", "CNN 108K params, chỉ học EMNIST sạch", "`char_M_ft` 198.7K params, Fine-tune 235 ảnh cam", "**80.85% INT8 / 87.23% FP32** cam thật"],
            ["Camera & Decode", "QVGA 320×240, giải mã RGB888 chậm", "**VGA 640×480**, giải mã trực tiếp `jpg2rgb565`", "Rõ chữ nhỏ; decode **73.6 → 64.1 ms**"],
            ["Tiền xử lý nền", "Max-filter 2D chậm, ngưỡng cứng 95", "**van Herk O(1)/px** lưới 2× + **Otsu mềm 10%**", "Bắt tốt nét mảnh `H, R`, kháng bóng tối"],
            ["Hiển thị & Nhân", "Phụ thuộc Web WiFi / vẽ tuần tự 10MHz", "**Dual-Core**: Core 0 SPI 40MHz, Core 1 OCR", "**100% Offline**, không nghẽn suy luận"],
            ["Phân đoạn dòng", "1 dòng đơn, cắt dọc 130% chém đôi `M, W`", "**Đa dòng + cột dọc**, gộp nghiêng, cắt `165% med`", "Đọc 3–4 hàng, bảo toàn `M, W, Q`"],
            ["Độ mượt UI", "Đơ 12–15s khi chữ sát mép, cắt cụt >32B", "Cache `MAD≤6` + Fallback 2 khung + Buffer 64B", "Chuyển câu **< 0.8s**, đủ chữ cuối"],
        ],
        font_pt=11.5,
    )

    # ---- SLIDE 9: LATENCY, MEMORY & POWER (CHART 4 & CHART 5) ----
    s9 = new_slide(prs, "8. Đánh giá Tài nguyên Phần cứng: Độ trễ, Bộ nhớ & Điện năng",
                   "Đo kiểm thực tế [BENCH n=100] chu kỳ và đồng hồ VOM Pro'sKit MT-1225 @ 5.0V",
                   "Chỉ rõ: tổng chu kỳ mean 217.3ms (nhanh gấp 4.6 lần ngưỡng 1s), Arena 96KB nằm gọn trong SRAM nội, công suất toàn mạch 1.45W (~63.8 mJ/chữ).")
    p4 = ASSETS / "chart_4_latency_pipeline.png"
    p5 = ASSETS / "chart_5_memory_power.png"
    if p4.exists():
        s9.shapes.add_picture(str(p4), PInches(0.45), PInches(1.35), width=PInches(6.05))
    if p5.exists():
        s9.shapes.add_picture(str(p5), PInches(6.65), PInches(1.35), width=PInches(6.2))
    add_bullets_box(s9, 0.5, 5.35, 12.3, 1.55, [
        ("Kiểm chứng Bộ nhớ & Năng lượng: ", "TFLM Arena chiếm 96 KB Internal SRAM (còn dư 61.7 KB SRAM nội & 5.34 MB PSRAM; Flash app0 còn trống 71%). Khi cấp nguồn rời 5.0V qua HW-131, mạch tiêu thụ 0.12 A (0.60 W) lúc khởi động và ổn định ở 0.29 A (1.45 W) khi chạy Live OCR (~63.8 mJ/ký tự)."),
    ], font_pt=13)

    # ---- SLIDE 10: KET QUA 12 KICH BAN TEST CASE ----
    s10 = new_slide(prs, "9. Kết quả Kiểm thử 12 Kịch bản Thực tế trên Phần cứng (v15)",
                    "Bao phủ chữ số, hoa, thường, cụm dài, chữ+số, đa dòng ngang, cột dọc và nghiêng camera",
                    "Tóm tắt bảng 12 test case đã quay video thực tế; mời thầy xem trực tiếp ở phần Demo ngay sau slide phân tích lỗi.")
    add_ppt_table(
        s10, 0.45, 1.28, 12.4, 5.6,
        ["Nhóm kịch bản", "Mẫu viết tay kiểm thử", "Kết quả nhận diện trên TFT", "Độ tin cậy / Đánh giá"],
        [
            ["T1 — Chữ số riêng", "`0 1 2 3 4` / `5 6 7 8 9`", "`0 1 2 3 4` / `5 6 7 8 9`", "**85% — Đúng 10/10 (100%)**"],
            ["T2 — Chữ in hoa A–Z", "`A..L` và `M..Z`", "`A..L` (12/12), `M..Z` bảo toàn `M, W, Q`", "**90–92% — Đúng chuẩn**"],
            ["T3 — Chữ thường (11 lớp)", "`a b d e` / `f g h n` / `q r t`", "`a b d e` / `f g h n` / `q r t`", "**94% — Đúng 11/11 (100%)**"],
            ["T4 — Cụm dài 2 dòng", "`THAY QUAN DEP TRAI` / `HELLO WORLD`", "`THAY QUAN DEP TRAI` / `HELLO W0RLD`", "**91% — Đúng 27/28 chữ (~96.4%)**"],
            ["T6 — Mix Hoa + Thường", "`AbDe Hello DaT` / `Victor Von Doom`", "`AbDe HeL6 DaT` / `VICtOr VOn MM`", "**92% — Chuẩn các chữ tách rời**"],
            ["T7 — Chữ thường + Số", "`a1 b2 c3 d4` / `g9 h5 r7 t0`", "`a1 b2 C3 d4` / `99 g5 r7 t0`", "**89% — Đúng 14/16 (~87.5%)**"],
            ["T8 — Cặp dễ nhầm", "`O0O0 I1L` / `B8 S5 Z2` / `gq9`", "`0000 I1 L` / `B8 S5 Z2` / `999`", "**Chuẩn 100% I1L, B8, S5, Z2**"],
            ["T9 & T10 — Đa dòng & Dọc", "`aaaa / bbbbbbbb / CCCC` & cột `A/B/C/D`", "Tách đúng 3 hàng ngang (99%) & 4 hàng dọc", "**89–99% — Phản hồi < 0.8s**"],
        ],
        font_pt=12,
    )

    # ---- SLIDE 11: PHAN TICH LOI & GIOI HAN HOC THUAT ----
    s11 = new_slide(prs, "10. Phân tích Kịch bản Lỗi Đặc thù & Giới hạn Thiết kế",
                    "Đánh giá trung thực nguyên nhân gốc rễ và hướng giải quyết bằng CRNN-CTC",
                    "Chủ động phân tích 3 giới hạn khoa học trước khi thầy hỏi: O/0 hình học, quy ước 47 lớp EMNIST Balanced, và chữ viết tay nối nét cursive.")
    add_bullets_box(s11, 0.5, 1.35, 6.05, 5.4, [
        ("1. Mơ hồ hình học không ngữ cảnh (`O ↔ 0`, `g ↔ q ↔ 9`): ", "Khi chuẩn hóa độc lập từng ký tự về 28×28 mà không dùng từ điển ngôn ngữ, `O` và `0` viết tay trùng khớp hình thái. Các cặp khó khác (`I/1/L, B/8, S/5, Z/2`) đã phân biệt chính xác."),
        ("2. Không gian nhãn EMNIST Balanced (47 lớp): ", "15 chữ thường có hình dáng giống chữ hoa (`c, i, j, k, l, m, o, p, s, u, v, w, x, y, z`) được dataset gộp vào nhãn hoa (`Victor` → `VICtOr`, `bmm` → `bMM`) để tối ưu dung lượng ≤ 250 KB."),
        ("3. Chữ viết nhanh nối nét (Connected Components): ", "Khi hai chữ chạm vật lý (`l+o → 6`, `Doom → MM`, `D+a → a`), chúng tạo thành 1 miền liên thông; nếu ép cắt mạnh hơn sẽ chém nhầm chữ đơn rộng (`M, W`)."),
    ], title="Ba Giới hạn Bản chất Đã Định lượng", font_pt=13.5)
    add_bullets_box(s11, 6.75, 1.35, 6.05, 5.4, [
        ("Nhánh đối chứng CRNN-CTC đã thử nghiệm: ", "Nhóm đã huấn luyện thêm mô hình đọc dòng không cần cắt ký tự `line_ctc` (171.6 KB INT8, CER 17.67%) và `line_ctc_v2` (228.4 KB INT8, 65% chữ dính)."),
        ("Lý do giữ `char_M_ft` cho bản nhúng chính: ", "`line_ctc` tốn 31.9M MACs (nặng gấp 7.3×) và chỉ đọc 1 dòng ngang, trong khi `char_M_ft` (4.38M MACs) xử lý mượt đa dòng & cột dọc thời gian thực."),
        ("Hướng phát triển tiếp theo: ", "Thu thập tập dòng chữ viết tay thật từ OV3660 để Fine-tune `line_ctc_v2` kết hợp hậu xử lý từ điển nhẹ (Lexicon / N-gram) ngay trên ESP32-S3."),
    ], title="Đối chứng CRNN-CTC & Hướng Mở rộng", font_pt=13.5)

    # ---- SLIDE 12: DEMO & Q&A ----
    s12 = new_slide(prs, "11. Kết luận & Trình diễn Hệ thống Trực tiếp (Live Demo)",
                    "Hệ thống TinyML OCR Offline trên ESP32-S3-N16R8-CAM + ILI9341 TFT",
                    "Mời thầy quan sát mạch chạy thực tế độc lập trên bàn (cấp nguồn 5V offline) cùng video kiểm thử đầy đủ 12 kịch bản.")
    add_bullets_box(s12, 0.5, 1.4, 12.3, 3.6, [
        ("Đạt & Vượt 100% KPI Đề cương: ", "Accuracy 89.78% INT8 EMNIST (80.85% INT8 / 87.23% FP32 Camera thật), kích thước 208.2 KB ≤ 250 KB, tốc độ 44 ms/chữ (tổng chu kỳ mean 217.3 ms), Arena 96 KB SRAM nội, công suất 1.45 W."),
        ("Đóng góp Kỹ thuật Nổi bật: ", "Đồng bộ tiền xử lý 22px Train–Firmware, khử bóng nền van Herk O(1)/pixel, kiến trúc Dual-Core tách biệt SPI TFT 40 MHz và TFLM INT8, phân đoạn đa dòng & cột dọc thời gian thực."),
        ("Kịch bản Live Demo tại lớp: ", "(1) Khởi động Offline độc lập → (2) Chữ số & Chữ cái đơn → (3) Cụm dài `THAY QUAN DEP TRAI` → (4) Mix Hoa–Thường & Đa dòng `a a a a / Bbbbb / CCCC`."),
    ], title="Tổng kết Đóng góp của Đồ án", font_pt=15)

    thank = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PInches(2.5), PInches(5.3), PInches(8.333), PInches(1.3))
    thank.fill.solid()
    thank.fill.fore_color.rgb = NAVY
    thank.line.fill.background()
    tt = thank.text_frame
    tp = tt.paragraphs[0]
    tp.alignment = PP_ALIGN.CENTER
    tr = tp.add_run()
    tr.text = "CẢM ƠN THẦY VÀ CÁC BẠN ĐÃ LẮNG NGHE!\nNhóm 1 sẵn sàng thực hiện Live Demo & trả lời câu hỏi phản biện."
    tr.font.name = "Segoe UI"
    tr.font.size = PPt(18)
    tr.font.bold = True
    tr.font.color.rgb = PptRGB(0xFD, 0xE0, 0x47)

    out_pptx = CE340 / "Slide_Thuyet_trinh_CE340_Nhom1.pptx"
    prs.save(str(out_pptx))
    print(f"[OK] Saved PowerPoint deck: {out_pptx}")


if __name__ == "__main__":
    build_docx()
    build_pptx()
