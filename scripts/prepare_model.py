#!/usr/bin/env python3
"""Specialize a Robust Video Matting ONNX model for one resolution.

The released RVM models accept any resolution and take the downsample ratio
as a runtime input. That flexibility costs a lot: accelerators (TensorRT,
CoreML, DirectML) can't optimize dynamic shapes well, and split the model
into many small pieces that bounce data through the CPU.

This script produces a model with:
  * a fixed input size and a baked-in downsample ratio, with all shape
    arithmetic constant-folded away;
  * optionally fp16 weights and math (inputs and outputs stay fp32/uint8);
  * optionally RGBA uint8 input and output (--rgba-io), so the colour
    conversion runs on the accelerator and the CPU only copies raw bytes.
    Input  `rgba`     uint8 [1, H, W, 4]  (alpha ignored)
    Output `rgba_out` uint8 [1, H, W, 4]  (RVM foreground colour + matte)

Every output model is checked against the original model on the CPU.

Usage:
  python scripts/prepare_model.py --width 1920 --height 1080 --fp16 --rgba-io
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

STATE_INPUTS = ["r1i", "r2i", "r3i", "r4i"]
STATE_OUTPUTS = ["r1o", "r2o", "r3o", "r4o"]


def default_ratio(width: int, height: int) -> float:
    # Matches cameo's runtime default: ~0.25 at 1080p, ~0.4 at 720p.
    return min(1.0, 512.0 / max(width, height))


def run_reference(model_path: Path, frames: list[np.ndarray], ratio: float) -> list[dict[str, np.ndarray]]:
    """Runs the original dynamic model on the CPU over a short clip."""
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    states = [np.zeros((1, 1, 1, 1), np.float32)] * 4
    results = []
    for src in frames:
        feeds = {"src": src, "downsample_ratio": np.array([ratio], np.float32)}
        feeds.update(dict(zip(STATE_INPUTS, states)))
        out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))
        states = [out[n] for n in STATE_OUTPUTS]
        results.append(out)
    return results


def set_static_shape(value: onnx.ValueInfoProto, shape: tuple[int, ...]) -> None:
    dims = value.type.tensor_type.shape.dim
    del dims[:]
    for d in shape:
        dims.add().dim_value = int(d)


def specialize(model: onnx.ModelProto, width: int, height: int, ratio: float, state_shapes: list[tuple[int, ...]]):
    g = model.graph
    # Bake the downsample ratio in as a constant.
    ratio_input = next(i for i in g.input if i.name == "downsample_ratio")
    g.input.remove(ratio_input)
    g.initializer.append(numpy_helper.from_array(np.array([ratio], np.float32), "downsample_ratio"))

    for value in g.input:
        if value.name == "src":
            set_static_shape(value, (1, 3, height, width))
        elif value.name in STATE_INPUTS:
            set_static_shape(value, state_shapes[STATE_INPUTS.index(value.name)])
    # Output shapes are re-inferred after folding.
    for value in g.output:
        value.type.tensor_type.ClearField("shape")
    return model


def add_rgba_io(model: onnx.ModelProto, width: int, height: int) -> onnx.ModelProto:
    """Wraps the model so it takes and returns interleaved RGBA uint8."""
    g = model.graph
    src = next(i for i in g.input if i.name == "src")
    g.input.remove(src)
    rgba_in = helper.make_tensor_value_info("rgba", TensorProto.UINT8, [1, height, width, 4])
    g.input.insert(0, rgba_in)

    def const(name, array):
        g.initializer.append(numpy_helper.from_array(np.asarray(array), name))
        return name

    pre = [
        helper.make_node("Cast", ["rgba"], ["_rgba_f"], to=TensorProto.FLOAT),
        helper.make_node(
            "Slice",
            ["_rgba_f", const("_rgb_starts", np.array([0], np.int64)), const("_rgb_ends", np.array([3], np.int64)),
             const("_rgb_axes", np.array([3], np.int64))],
            ["_rgb_f"],
        ),
        helper.make_node("Transpose", ["_rgb_f"], ["_rgb_nchw"], perm=[0, 3, 1, 2]),
        helper.make_node("Mul", ["_rgb_nchw", const("_inv255", np.array(1.0 / 255.0, np.float32))], ["src"]),
    ]
    post = [
        helper.make_node("Concat", ["fgr", "pha"], ["_fgra"], axis=1),
        helper.make_node("Transpose", ["_fgra"], ["_fgra_nhwc"], perm=[0, 2, 3, 1]),
        helper.make_node("Mul", ["_fgra_nhwc", const("_255", np.array(255.0, np.float32))], ["_scaled"]),
        helper.make_node("Add", ["_scaled", const("_half", np.array(0.5, np.float32))], ["_rounded"]),
        helper.make_node(
            "Clip", ["_rounded", const("_zero", np.array(0.0, np.float32)), const("_max", np.array(255.0, np.float32))],
            ["_clipped"],
        ),
        helper.make_node("Cast", ["_clipped"], ["rgba_out"], to=TensorProto.UINT8),
    ]
    nodes = pre + list(g.node) + post
    del g.node[:]
    g.node.extend(nodes)

    keep = [o for o in g.output if o.name in STATE_OUTPUTS]
    del g.output[:]
    g.output.append(helper.make_tensor_value_info("rgba_out", TensorProto.UINT8, [1, height, width, 4]))
    g.output.extend(keep)
    return model


def to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    from onnxconverter_common import float16

    # Keep I/O in fp32/uint8 so callers don't change. Resize scales must stay fp32.
    model = float16.convert_float_to_float16(model, keep_io_types=True, op_block_list=["Resize"])
    g = model.graph
    # With keep_io_types, the converter adds an fp32 Cast in front of each graph output, but
    # nodes inside the graph that also read that output get rewired to the fp32 copy too.
    # (RVM's recurrent states are both outputs and internal values.) Point them back at fp16.
    outputs = {o.name for o in g.output}
    fp16_source = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Cast" and n.output[0] in outputs}
    for node in g.node:
        if node.op_type == "Cast" and node.output[0] in outputs:
            continue
        for i, name in enumerate(node.input):
            if name in fp16_source:
                node.input[i] = fp16_source[name]
    # The converter also leaves stale intermediate type annotations; let shape inference redo them.
    del g.value_info[:]
    return model


def check(path: Path, reference: list[dict[str, np.ndarray]], frames: list[np.ndarray], rgba_io: bool,
          state_shapes, fp16: bool) -> None:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for value in sess.get_inputs() + sess.get_outputs():
        if any(not isinstance(d, int) for d in value.shape):
            sys.exit(f"error: {value.name} still has dynamic shape {value.shape}")
    states = [np.zeros(s, np.float32) for s in state_shapes]
    diffs = []
    for src, ref in zip(frames, reference):
        if rgba_io:
            rgb = np.round(src[0].transpose(1, 2, 0) * 255.0)
            rgba = np.concatenate([rgb, np.full(src.shape[2:] + (1,), 255.0)], axis=2).astype(np.uint8)[None]
            feeds = {"rgba": rgba}
        else:
            feeds = {"src": src}
        feeds.update(dict(zip(STATE_INPUTS, states)))
        out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))
        states = [out[n] for n in STATE_OUTPUTS]
        if rgba_io:
            alpha = out["rgba_out"][0, :, :, 3].astype(np.float32) / 255.0
        else:
            alpha = out["pha"][0, 0]
        diffs.append(np.abs(alpha - ref["pha"][0, 0]).ravel())
    d = np.concatenate(diffs)
    mean, p999, worst = float(d.mean()), float(np.quantile(d, 0.999)), float(d.max())
    # In alpha units (0..1). fp32 should match to within 8-bit rounding (~0.002).
    # fp16 is a precision trade-off: on the test figure ~0.1% of pixels, all on soft
    # edges, differ by up to ~0.1. These limits catch broken conversions (which are off
    # by 10-100x more), not small quality differences.
    limit = 0.08 if fp16 else 0.01
    ok = p999 <= limit and mean <= (0.005 if fp16 else 0.001)
    print(f"  verified against original: alpha difference mean {mean:.4f}, 99.9th pct {p999:.4f}, max {worst:.4f} "
          f"({'ok' if ok else 'TOO DIFFERENT'}, limit {limit})")
    if not ok:
        path.unlink(missing_ok=True)
        sys.exit(f"error: the converted model disagrees with the original; removed {path}")


def test_clip(width: int, height: int, n: int = 3) -> list[np.ndarray]:
    """A synthetic head-and-shoulders figure moving over a textured background.

    RVM only produces a non-trivial matte when it sees something person-like,
    so plain test patterns would make the comparison meaningless.
    """
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    s = height / 720.0  # figure geometry is laid out for 720p
    frames = []
    for t in range(n):
        bg = np.stack([0.35 + 0.15 * np.sin(x / 41 + t * 0.2), 0.45 + 0.1 * np.sin(y / 29),
                       0.3 + 0.1 * np.sin((x + y) / 63)])
        cx = width / 2 + t * 6 * s
        head = ((x - cx) / (95 * s)) ** 2 + ((y - 250 * s) / (125 * s)) ** 2 < 1
        neck = (np.abs(x - cx) < 45 * s) & (y > 350 * s) & (y < 420 * s)
        shoulders = (y > 400 * s) & (np.abs(x - cx) < 180 * s + (y - 400 * s) * 0.6)
        hair = (((x - cx) / (100 * s)) ** 2 + ((y - 200 * s) / (105 * s)) ** 2 < 1) & (y < 190 * s)
        img = np.where(head | neck, np.array([0.87, 0.68, 0.57])[:, None, None], bg)
        img = np.where(shoulders, np.array([0.15, 0.2, 0.55])[:, None, None], img)
        img = np.where(hair, np.array([0.2, 0.12, 0.08])[:, None, None], img)
        for ex in (-35, 35):
            img[:, ((x - (cx + ex * s)) ** 2 + (y - 230 * s) ** 2) < (10 * s) ** 2] = 0.1
        # Quantize to 8 bits, like real video, so --rgba-io sees the same input.
        frames.append((np.round(img * 255.0) / 255.0)[None].astype(np.float32))
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("models/rvm_mobilenetv3_fp32.onnx"))
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--ratio", type=float, help="downsample ratio (default: picked from the size)")
    ap.add_argument("--fp16", action="store_true",
                    help="convert weights and math to fp16: half the size and faster on some GPUs, "
                         "slightly less precise on soft edges")
    ap.add_argument("--rgba-io", action="store_true", help="take and return RGBA uint8")
    ap.add_argument("--output", type=Path, help="output path (default: derived from the options)")
    args = ap.parse_args()

    if args.width % 2 or args.height % 2:
        sys.exit("error: width and height must be even")
    ratio = args.ratio or default_ratio(args.width, args.height)
    out = args.output or args.input.with_name(
        f"{args.input.stem.replace('_fp32', '')}_{args.width}x{args.height}_r{ratio:.3g}"
        f"{'_fp16' if args.fp16 else '_fp32'}{'_rgba' if args.rgba_io else ''}.onnx"
    )

    print(f"specializing {args.input} for {args.width}x{args.height}, ratio {ratio:.3g}")
    frames = test_clip(args.width, args.height)
    reference = run_reference(args.input, frames, ratio)
    state_shapes = [tuple(reference[0][n].shape) for n in STATE_OUTPUTS]
    coverage = float((reference[-1]["pha"] > 0.5).mean())
    if not 0.05 < coverage < 0.6:
        sys.exit(f"error: test figure wasn't matted sensibly ({coverage:.0%} opaque); can't verify")
    print(f"  recurrent state shapes: {state_shapes}")

    import onnxslim

    model = specialize(onnx.load(str(args.input)), args.width, args.height, ratio, state_shapes)
    model = onnxslim.slim(model)
    # Convert before wrapping, so the uint8 <-> float wrapper stays fp32.
    if args.fp16:
        model = to_fp16(model)
    if args.rgba_io:
        model = add_rgba_io(model, args.width, args.height)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    onnx.save(model, str(out))

    from collections import Counter

    ops = Counter(n.op_type for n in model.graph.node)
    print(f"  {len(model.graph.node)} nodes (no Shape ops left: {ops.get('Shape', 0) == 0})")
    check(out, reference, frames, args.rgba_io, state_shapes, args.fp16)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
