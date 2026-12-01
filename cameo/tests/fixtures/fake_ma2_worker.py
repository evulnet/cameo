"""Stands in for scripts/matanyone2_worker.py in tests: same protocol, no model.
The "alpha" of each frame is its red channel (its luma, for a YUV frame), so results
can be checked exactly.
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


out.write(b"CAMEOMA2" + struct.pack("<I", 3))
out.flush()
started = False
history = []
while True:
    kind = read(1)
    if kind == b"Q":
        break
    w, h = struct.unpack("<II", read(8))
    if kind == b"S":
        read(w * h)
        started = True
        history = []
    elif kind in (b"F", b"Y"):
        if kind == b"F":
            alpha = read(w * h * 3)[0::3]
        else:
            cw, ch = (w + 1) // 2, (h + 1) // 2
            alpha = read(52 + w * h + 2 * cw * ch)[52:52 + w * h]
        assert started, "frame before mask"
        history.append(alpha)
        out.write(history[-1])
        out.flush()
    elif kind == b"R":
        (n,) = struct.unpack("<I", read(4))
        assert n <= len(history) - 1, "going back further than the run"
        for alpha in reversed(history[-1 - n:-1]):
            out.write(alpha)
        out.flush()
        history = []
