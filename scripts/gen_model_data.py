# -*- coding: utf-8 -*-
"""Sinh main/model_data.h tu file .tflite va kiem tra lai byte-by-byte.

Cach dung:
  python gen_model_data.py <input.tflite> <output_model_data.h> [--backup-dir DIR]
"""
import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def build_header(data: bytes) -> str:
    lines = []
    lines.append("#ifndef EMNIST_MODEL_DATA_H_")
    lines.append("#define EMNIST_MODEL_DATA_H_")
    lines.append("")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.append(f"const unsigned int emnist_model_len = {len(data)};")
    lines.append(
        "const uint8_t emnist_model_data[] __attribute__((aligned(4))) = {"
    )
    per_line = 16
    for i in range(0, len(data), per_line):
        chunk = data[i : i + per_line]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    lines.append("};")
    lines.append("")
    lines.append("#endif // EMNIST_MODEL_DATA_H_")
    lines.append("")
    return "\n".join(lines)


def parse_header(text: str) -> bytes:
    m = re.search(r"emnist_model_len\s*=\s*(\d+)", text)
    if not m:
        raise ValueError("khong tim thay emnist_model_len")
    body = text[text.index("{", text.index("emnist_model_data")) + 1 : text.rindex("};")]
    data = bytes(int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{2})", body))
    if int(m.group(1)) != len(data):
        raise ValueError(
            f"emnist_model_len={m.group(1)} nhung so byte parse duoc={len(data)}"
        )
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tflite", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--backup-dir", type=Path, default=None)
    args = ap.parse_args()

    data = args.tflite.read_bytes()
    if len(data) < 16 or data[4:8] != b"TFL3":
        raise SystemExit(f"{args.tflite} khong phai file TFLite (thieu magic TFL3)")

    if args.backup_dir and args.output.exists():
        args.backup_dir.mkdir(parents=True, exist_ok=True)
        backup = args.backup_dir / (args.output.stem + "_backup.h")
        if not backup.exists():
            shutil.copy2(args.output, backup)
            print("Da backup header cu ->", backup)

    header = build_header(data)
    args.output.write_text(header, encoding="utf-8", newline="\n")

    # Kiem tra lai: parse header vua ghi va so sanh voi file goc
    parsed = parse_header(args.output.read_text(encoding="utf-8"))
    sha_src = hashlib.sha256(data).hexdigest()
    sha_hdr = hashlib.sha256(parsed).hexdigest()
    ok = parsed == data
    print(f"Input : {args.tflite} ({len(data)} bytes)")
    print(f"Output: {args.output} ({args.output.stat().st_size} bytes header)")
    print(f"SHA256 nguon : {sha_src}")
    print(f"SHA256 header: {sha_hdr}")
    print(f"Byte-by-byte khop: {ok}")
    if not ok:
        raise SystemExit("LOI: header sinh ra khong khop file goc!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
