"""Stands in for scripts/matanyone2_worker.py in tests: same protocol, no model.
The "alpha" of each frame is its red channel, so results can be checked exactly.
Pure Python, no dependencies."""
import struct
import sys

inp, out = sys.stdin.buffer, sys.stdout.buffer


def read(n):
    buf = b""
    while len(buf) < n:
        chunk = inp.read(n - len(buf))
        if not chunk:
            raise SystemExit(0)
        buf += chunk
    return buf


out.write(b"CAMEOMA2" + struct.pack("<I", 1))
out.flush()
started = False
while True:
    kind = read(1)
    if kind == b"Q":
        break
    w, h = struct.unpack("<II", read(8))
    if kind == b"S":
        read(w * h)
        started = True
    elif kind == b"F":
        rgb = read(w * h * 3)
        assert started, "frame before mask"
        out.write(rgb[0::3])
        out.flush()
