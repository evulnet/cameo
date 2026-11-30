"""MatAnyone 2 matting worker for Cameo.

Cameo starts this script (it's embedded in the cameo binary and written to its cache
directory) and talks to it over stdin/stdout. You don't run it yourself; see
scripts/setup-matanyone2.* for installing what it needs.

Protocol, all integers little-endian u32:
  worker -> cameo, once the model is loaded:  b"CAMEOMA2" + version
  cameo -> worker:
    b"S" w h + w*h bytes   start a new run with this mask (0/255) for its first frame
    b"F" w h + w*h*3 bytes RGB frame; the worker answers with w*h bytes of alpha
    b"Q"                   quit
Errors go to stderr, and the worker exits.

MatAnyone 2 (https://github.com/pq-yang/MatAnyone2) is under the NTU S-Lab License 1.0:
non-commercial use only.
"""
import argparse
import struct
import sys

PROTOCOL = 1


def read_exact(stream, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = stream.readinto(view[got:])
        if not k:
            raise EOFError
        got += k
    return buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-size", type=int, default=720,
                    help="shorter side of the frames the model sees; larger is sharper and slower")
    ap.add_argument("--warmup", type=int, default=10, help="extra passes over each run's first frame")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from matanyone2 import InferenceCore
    from matanyone2.model.matanyone2 import MatAnyone2
    from matanyone2.utils.inference_utils import gen_dilate, gen_erosion

    dev = a.device or ("cuda:0" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"matanyone2 worker: loading model on {dev}", file=sys.stderr, flush=True)
    net = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2").to(dev).eval()
    autocast = torch.amp.autocast("cuda", enabled=dev.startswith("cuda"))

    inp, out = sys.stdin.buffer, sys.stdout.buffer
    out.write(b"CAMEOMA2" + struct.pack("<I", PROTOCOL))
    out.flush()

    core = None
    mask = None
    first = False

    def inference_size(h, w):
        s = min(h, w)
        if a.max_size > 0 and s > a.max_size:
            return int(h / s * a.max_size), int(w / s * a.max_size)
        return h, w

    with torch.inference_mode(), autocast:
        while True:
            try:
                kind = read_exact(inp, 1)
            except EOFError:
                return
            if kind == b"Q":
                return
            w, h = struct.unpack("<II", read_exact(inp, 8))
            nh, nw = inference_size(h, w)
            if kind == b"S":
                m = np.frombuffer(read_exact(inp, w * h), np.uint8).reshape(h, w)
                # Same clean-up as MatAnyone 2's own video pipeline.
                m = gen_erosion(gen_dilate(m, 10, 10), 10, 10)
                mask = torch.from_numpy(np.ascontiguousarray(m)).float().to(dev)
                if (nh, nw) != (h, w):
                    mask = F.interpolate(mask[None, None], size=(nh, nw), mode="nearest")[0, 0]
                core = InferenceCore(net, device=dev)
                first = True
            elif kind == b"F":
                rgb = np.frombuffer(read_exact(inp, w * h * 3), np.uint8).reshape(h, w, 3)
                if core is None:
                    raise RuntimeError("frame before the first mask")
                img = torch.from_numpy(rgb).to(dev).permute(2, 0, 1).float() / 255.0
                if (nh, nw) != (h, w):
                    img = F.interpolate(img[None], size=(nh, nw), mode="area")[0]
                if first:
                    core.step(img, mask, objects=[1])
                    for _ in range(a.warmup):
                        prob = core.step(img, first_frame_pred=True)
                    first = False
                else:
                    prob = core.step(img)
                pha = core.output_prob_to_mask(prob).float()
                if (nh, nw) != (h, w):
                    pha = F.interpolate(pha[None, None], size=(h, w), mode="bilinear")[0, 0]
                pha = (pha.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
                out.write(pha.tobytes())
                out.flush()
            else:
                raise RuntimeError(f"unknown message {kind!r}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"matanyone2 worker: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        raise SystemExit(1)
