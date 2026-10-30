"""Write records (convert_data.cpp format) as text: one position per line, 1,000,000 lines per file.

Each line is "<board> <score>". The board has 64 characters in the order a1, b1, ..., h1, a2, ..., h8: X is a disc
of the side to move, O a disc of the opponent, - an empty square (the format convert_data.cpp reads). The score is
the record's score (side to move). The files are named 0000000.txt, 0000001.txt, ... in the output folder; the last
file holds the remaining lines. Lines end with LF.

Usage:
    python src/tools/nnue/records_to_text.py --input ignored/e3_20261029/b/labels/train_d22.bin \
        --out ignored/e3_20261029/b/labels/train_d22_text
"""
import argparse
from pathlib import Path

import numpy as np

REC = np.dtype([("p", "<u8"), ("o", "<u8"), ("s", "i1"), ("e", "u1"), ("src", "u1"), ("r", "u1")])
BIT = (np.uint64(1) << np.arange(63, -1, -1, dtype=np.uint64))  # char k <-> bit 63 - k
LINES_PER_FILE = 1000000


def text_lines(recs):
    p = recs["p"][:, None] & BIT
    o = recs["o"][:, None] & BIT
    if ((p != 0) & (o != 0)).any():
        raise ValueError("a square holds discs of both sides")
    grid = np.full(p.shape, ord("-"), dtype=np.uint8)
    grid[p != 0] = ord("X")
    grid[o != 0] = ord("O")
    boards = grid.view("S64").ravel()
    return b"".join(b + b" %d\n" % s for b, s in zip(boards, recs["s"].tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a = np.memmap(args.input, dtype=REC, mode="r")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.txt")):
        raise SystemExit(f"{out} already has text files")
    n_files = (len(a) + LINES_PER_FILE - 1) // LINES_PER_FILE
    for k in range(n_files):
        recs = np.array(a[k * LINES_PER_FILE:(k + 1) * LINES_PER_FILE])
        (out / f"{k:07d}.txt").write_bytes(text_lines(recs))
    n = sum(f.read_bytes().count(b"\n") for f in sorted(out.glob("*.txt")))
    if n != len(a):
        raise SystemExit(f"wrote {n} lines for {len(a)} records")
    print(f"wrote {n} lines in {n_files} files to {out}")


if __name__ == "__main__":
    main()
