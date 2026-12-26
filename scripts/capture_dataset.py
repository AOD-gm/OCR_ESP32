# -*- coding: utf-8 -*-
"""Thu dataset camera tren board ESP32-S3 (che do 1 chu, dong bang ket qua).

Board chay cung WiFi voi laptop (STA). Script goi HTTP toi board:
  /config?ocr=0&mode=0&ink=50&hflip=1   -> cau hinh che do 1 chu
  /config?clear=1                       -> bo dong bang, xoa ket qua cu
  /config?capture=1                     -> yeu cau chup (dong bang khi on dinh)
  /config                               -> kiem tra frozen
  /result                               -> pred/conf/infer_ms/preview 28x28
  /capture                              -> JPEG QVGA goc

Moi mau luu:
  <out>/raw/<label>/<label>_<idx>.jpg        anh JPEG goc tu camera
  <out>/preview/<label>/<label>_<idx>.png    preview 28x28 (phong to 8x) ma model thuc su nhan
  <out>/metadata.jsonl                       nhan dung, pred, conf, infer_ms, preview...
  <out>/summary.json                         do chinh xac tren thiet bi (tinh lai tu metadata)

Dung:
  .venv_tf\\Scripts\\python.exe scripts\\capture_dataset.py --ip 192.168.1.56 --samples 12
"""
import argparse
import http.client
import json
import struct
import sys
import time
import zlib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "dataset_camera"


class Board:
    """Client HTTP keep-alive toi board (tai su dung 1 ket noi TCP).

    Board chi co gioi han socket/TCP PCB; mo hang tram ket noi ngan moi mau
    de gay treo HTTP. Keep-alive + reconnect khi loi giup on dinh.
    """

    def __init__(self, ip, timeout=6.0):
        self.ip = ip
        self.timeout = timeout
        self.conn = None

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def get(self, path, retries=3):
        last_err = None
        for attempt in range(retries):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(
                        self.ip, 80, timeout=self.timeout)
                self.conn.request("GET", path,
                                  headers={"Connection": "keep-alive"})
                r = self.conn.getresponse()
                data = r.read()
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status} cho {path}")
                return data
            except (http.client.HTTPException, OSError, TimeoutError,
                    RuntimeError) as e:
                last_err = e
                self.close()
                time.sleep(0.4)
        raise RuntimeError(f"GET http://{self.ip}{path} that bai: {last_err}")

    def get_json(self, path):
        return json.loads(self.get(path).decode("utf-8"))


def write_png_gray(path: Path, bits: str, scale: int = 8):
    """Ghi PNG xam 28x28 (bits = 784 ky tu '0'/'1') phong to scale lan."""
    n = 28
    if len(bits) != n * n:
        bits = (bits + "0" * (n * n))[: n * n]
    rows = []
    border = 1
    for y in range(n * scale + 2 * border):
        row = bytearray()
        for x in range(n * scale + 2 * border):
            if (x < border or x >= border + n * scale or y < border
                    or y >= border + n * scale):
                row.append(120)
            else:
                sy = (y - border) // scale
                sx = (x - border) // scale
                row.append(0 if bits[sy * n + sx] == "1" else 255)
        rows.append(bytes(row))
    w = n * scale + 2 * border
    h = len(rows)

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + r for r in rows)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def load_metadata(path: Path):
    recs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return recs


def summarize(records, out: Path):
    per = defaultdict(lambda: {"n": 0, "correct": 0})
    conf = Counter()
    for r in records:
        lab = r["label"]
        per[lab]["n"] += 1
        ok = r.get("pred") == lab
        per[lab]["correct"] += int(ok)
        if not ok:
            conf[(lab, r.get("pred", "?"))] += 1
    total = sum(v["n"] for v in per.values())
    correct = sum(v["correct"] for v in per.values())
    per_out = {}
    for c in CLASSES:
        if c in per:
            v = per[c]
            per_out[c] = {"n": v["n"], "correct": v["correct"],
                          "acc": v["correct"] / v["n"] if v["n"] else 0.0}
    summary = {
        "updated": datetime.now().isoformat(timespec="seconds"),
        "n_total": total,
        "n_correct": correct,
        "accuracy": correct / total if total else 0.0,
        "per_class": per_out,
        "top_confusions": [
            {"true": t, "pred": p, "count": n}
            for (t, p), n in conf.most_common(25)
        ],
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.1.56")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--classes", default="")
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--retry-ok", action="store_true",
                    help="neu ket qua khong on dinh thi cho dat lai (mac dinh co)")
    args = ap.parse_args()

    out = args.out
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "preview").mkdir(parents=True, exist_ok=True)
    meta_path = out / "metadata.jsonl"
    records = load_metadata(meta_path)
    done = {(r["label"], int(r["sample"])) for r in records}

    labels = [c for c in args.classes if c in CLASSES] if args.classes else CLASSES
    if args.classes and not labels:
        raise SystemExit("--classes khong hop le")

    # Kiem tra board + cau hinh che do 1 chu
    # hflip=0: camera XIAO Sense khong bi lat nguoc; huong model = transpose
    # (MODEL_ROT=1, MODEL_FLIP_V=1 trong config.h firmware)
    board = Board(args.ip, timeout=args.timeout)
    try:
        cfg = board.get_json("/config?ocr=0&mode=0&ink=50&hflip=0")
        diag = board.get_json("/diag")
        cam = board.get_json("/cam")
    except Exception as e:
        raise SystemExit(f"Khong ket noi duoc board {args.ip}: {e}")
    print(f"Board OK: ocr={cfg.get('ocr')} ink={cfg.get('thresh_ink')} "
          f"hflip={cfg.get('hflip')} cam_ready={diag.get('cam', {}).get('ready')}")
    print(f"Camera tuning: {cam}")
    heap = diag.get("heap") or {}
    if heap:
        print(f"Heap trong: {heap.get('int_free')} B (min {heap.get('int_min')} B) | "
              f"PSRAM trong: {heap.get('psram_free')} B")
    print(f"Thu vao: {out}")
    print("Huong dan: dat 1 chu vao o vuong ROI (xem stream tren trinh duyet), "
          "nhan Enter de chup. 'b'=quay lai xoa mau vua chup, 's'=bo qua mau, 'q'=dung.")
    print("Script se tu cho ket qua on dinh (3 khung trung nhau) roi moi chup.\n")

    correct = sum(1 for r in records if r.get("pred") == r["label"])
    total = len(records)
    stop = False
    # Danh sach cac slot (label, idx) can chup, dung con tro pos de ho tro 'b' (back/undo)
    slots = [
        (label, idx)
        for label in labels
        for idx in range(args.start_index, args.samples)
        if (label, idx) not in done
    ]
    slot_pos = {slot: i for i, slot in enumerate(slots)}
    pos = 0
    try:
        while pos < len(slots):
            label, idx = slots[pos]
            if (label, idx) in done:
                pos += 1
                continue
            advance = False
            while True:
                prompt = (f"[{label}] mau {idx + 1}/{args.samples} "
                          f"(da co {total} mau, dung {correct}/{total}) "
                          f"- dat chu roi Enter (b=xoa mau truoc, s=bo qua, q=dung): ")
                try:
                    ans = input(prompt).strip().lower()
                except EOFError:
                    ans = "q"
                if ans == "q":
                    stop = True
                    break
                if ans == "s":
                    advance = True
                    break
                if ans == "b":
                    if not records:
                        print("  ! Chua co mau nao de quay lai.")
                        continue
                    last = records.pop()
                    last_key = (last["label"], int(last["sample"]))
                    done.discard(last_key)
                    for p in (out / last.get("file", ""), out / last.get("preview_file", "")):
                        if p.is_file():
                            try:
                                p.unlink()
                            except OSError:
                                pass
                    # Ghi lai metadata.jsonl sau khi bo dong cuoi
                    with open(meta_path, "w", encoding="utf-8") as f:
                        for r in records:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    total = len(records)
                    correct = sum(1 for r in records if r.get("pred") == r["label"])
                    print(f"  <- Da xoa mau '{last['label']}' #{int(last['sample']) + 1} "
                          f"(con {total} mau, dung {correct}/{total}). Chup lai mau nay:")
                    if last_key in slot_pos:
                        pos = slot_pos[last_key]
                    else:
                        slots.insert(pos, last_key)
                        slot_pos = {slot: i for i, slot in enumerate(slots)}
                    break
                try:
                    board.get_json("/config?clear=1")
                    time.sleep(0.15)
                    board.get_json("/config?capture=1")
                    deadline = time.time() + args.timeout
                    frozen = False
                    while time.time() < deadline:
                        c = board.get_json("/config")
                        if c.get("frozen"):
                            frozen = True
                            break
                        time.sleep(0.12)
                    if not frozen:
                        board.get_json("/config?clear=1")
                        print("  ! Chua co ket qua on dinh (thieu muc / chua du 3 khung "
                              "trung). Giu nguyen chu, thu lai.")
                        continue
                    res = board.get_json("/result")
                    jpg = board.get("/capture")
                    if len(jpg) < 4 or jpg[:2] != b"\xff\xd8":
                        print("  ! Anh JPEG khong hop le, thu lai.")
                        board.get_json("/config?clear=1")
                        continue
                except Exception as e:
                    print(f"  ! Loi HTTP: {e}; thu lai sau 1s...")
                    board.close()
                    time.sleep(1.0)
                    continue

                pred = res.get("pred", "")
                rec = {
                    "file": f"raw/{label}/{label}_{idx:02d}.jpg",
                    "preview_file": f"preview/{label}/{label}_{idx:02d}.png",
                    "label": label,
                    "sample": idx,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "ok": bool(res.get("ok")),
                    "pred": pred,
                    "conf": res.get("conf"),
                    "infer_ms": res.get("infer_ms"),
                    "seq": res.get("seq"),
                    "preview": res.get("img", ""),
                }
                raw_path = out / rec["file"]
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_bytes(jpg)
                write_png_gray(out / rec["preview_file"], rec["preview"])
                with open(meta_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                records.append(rec)
                done.add((label, idx))
                total += 1
                is_ok = pred == label
                correct += int(is_ok)
                print(f"  -> nhan dung '{label}', model doan '{pred}' "
                      f"(conf {rec['conf']}%, infer {rec['infer_ms']}ms) "
                      f"{'DUNG' if is_ok else 'SAI'} | {correct}/{total}")
                try:
                    board.get_json("/config?clear=1")
                except Exception as e:
                    print(f"  ! Loi HTTP sau khi luu mau (da luu an toan): {e}")
                advance = True
                break
            if stop:
                break
            if advance:
                pos += 1
    except KeyboardInterrupt:
        print("\nDa dung bang Ctrl+C.")

    board.close()
    summary = summarize(records, out)
    print(f"\nTong: {summary['n_correct']}/{summary['n_total']} = "
          f"{summary['accuracy']*100:.2f}% (da luu {out / 'summary.json'})")
    if summary["top_confusions"]:
        print("Nham lan nhieu nhat:")
        for c in summary["top_confusions"][:10]:
            print(f"  '{c['true']}' -> '{c['pred']}': {c['count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
