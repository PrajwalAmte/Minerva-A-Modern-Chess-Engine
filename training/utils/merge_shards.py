#!/usr/bin/env python3
"""Concatenate MFTS feature shards (from tools/datagen) into one MFTS file.

Usage: python merge_shards.py --out merged.bin shard1.bin shard2.bin ...
       python merge_shards.py --out merged.bin --glob 'dir/p_*.bin'

Streams in 64 MB chunks, so memory use stays small.  The training loader
shuffles across the whole file, so shard order does not matter.
"""
from __future__ import annotations
import argparse, glob, struct, sys
from pathlib import Path

MAGIC, HDR = b"MFTS", "<4sIQ"
REC = 136

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--glob", default="")
    ap.add_argument("shards", nargs="*")
    a = ap.parse_args()
    files = sorted(glob.glob(a.glob)) if a.glob else a.shards
    if not files:
        sys.exit("no shards given")
    total = 0
    with open(a.out, "wb") as out:
        out.write(struct.pack(HDR, MAGIC, 1, 0))
        for f in files:
            with open(f, "rb") as fh:
                m, v, c = struct.unpack(HDR, fh.read(16))
                if m != MAGIC or v != 1:
                    sys.exit(f"{f}: bad header")
                size = Path(f).stat().st_size
                if size != 16 + REC * c:
                    c = (size - 16) // REC          # shard not finalised: trust file size
                left = c * REC
                while left:
                    chunk = fh.read(min(left, 64 << 20))
                    if not chunk:
                        sys.exit(f"{f}: truncated")
                    out.write(chunk); left -= len(chunk)
                total += c
        out.seek(0); out.write(struct.pack(HDR, MAGIC, 1, total))
    print(f"merged {len(files)} shards -> {a.out}: {total:,} records ({a.out.stat().st_size/1e9:.2f} GB)")

if __name__ == "__main__":
    main()
