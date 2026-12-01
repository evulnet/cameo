"""MatAnyone 2 matting worker for Cameo.

Cameo starts this script (it's embedded in the cameo binary and written to its cache
directory) and talks to it over stdin/stdout. You don't run it yourself; see
scripts/setup-matanyone2.* for installing what it needs.

Protocol, all integers little-endian u32:
  worker -> cameo, once the model is loaded:  b"CAMEOMA2" + version
  cameo -> worker:
    b"S" w h + w*h bytes   start a new run with this mask (0/255) for its first frame
    b"F" w h + w*h*3 bytes RGB frame; the worker answers with w*h bytes of alpha
    b"Y" w h + 13 f32s + YUV 4:2:0 planes
                           the same for a YUV frame: Y (w*h bytes), then U and V (each
                           ceil(w/2)*ceil(h/2) bytes), or with the f32s' last 1, NV12's
                           interleaved UV. The first 12 are the rows of the YUV -> RGB
                           matrix, each with its offset after (all values 0..1).
    b"R" w h + n           go back over the run's last n frames before the latest one,
                           newest first, in a second pass that starts from the latest
                           one's matte instead of the rough first mask. The worker answers
                           with n alphas (w*h bytes each). The run itself carries on.
    b"Q"                   quit
Cameo may send several frames before reading their results; they come back in order.
Errors go to stderr, and the worker exits.

On NVIDIA GPUs the model runs much faster than MatAnyone 2's own inference code, with the
same results (to within fp16 rounding); see speed_up(). --plain turns that off.
With torch_tensorrt installed, its convolutional parts run as TensorRT engines; otherwise,
with Triton installed, they're compiled with torch.compile. Either makes it about 40%
faster again. CAMEO_MA2_TENSORRT=0 or CAMEO_MA2_COMPILE=0 turns that one off (and =1 asks
for it, saying why if it can't be had). The first time for each frame size takes a minute
or two; --prepare does it before the worker says it's ready.

MatAnyone 2 (https://github.com/pq-yang/MatAnyone2) is under the NTU S-Lab License 1.0:
non-commercial use only.
"""
import argparse
import collections
import os
import queue
import struct
import sys
import threading

PROTOCOL = 3


def read_exact(stream, view):
    got = 0
    while got < len(view):
        k = stream.readinto(view[got:])
        if not k:
            raise EOFError
        got += k


def log(msg):
    print(f"matanyone2 worker: {msg}", file=sys.stderr, flush=True)


class TensorRT:
    """Runs parts of the network as TensorRT engines, one for each input signature, which
    are exported and built the first time and saved in cache_dir for later runs."""

    FORMAT = 1  # change when what's saved changes

    def __init__(self, net, torch_tensorrt, cache_dir):
        import hashlib
        import torch
        self.torch, self.trt, self.net, self.cache_dir = torch, torch_tensorrt, net, cache_dir
        # Saved engines hold the weights, so their names depend on them (and on what built them).
        with torch.no_grad():
            weights = repr([(n, tuple(p.shape), str(p.dtype), p.double().sum().item())
                            for n, p in net.state_dict().items()])
        self.base = repr((self.FORMAT, hashlib.sha256(weights.encode()).hexdigest(), torch.__version__,
                          torch_tensorrt.__version__, torch.cuda.get_device_name()))

    def part(self, fn, name, fallback):
        """fn as engines, or as fallback for input signatures that don't build."""
        engines = {}

        def run(*args, **kwargs):
            torch = self.torch
            from torch.utils._pytree import tree_flatten, tree_unflatten
            flat, spec = tree_flatten((args, kwargs))
            # TensorRT reads non-contiguous inputs as if they were contiguous.
            tensors = [x.contiguous() for x in flat if isinstance(x, torch.Tensor)]
            key = repr((self.base, name, repr(spec), [(tuple(x.shape), str(x.dtype))
                       if isinstance(x, torch.Tensor) else x for x in flat]))
            engine = engines.get(key)
            if engine is None:
                engine = engines[key] = self._engine(fn, name, key, flat, spec, tensors)
            if engine == "fallback":
                return fallback(*args, **kwargs)
            module, skeleton, out_spec = engine
            # The engine does its own fp16 conversions, and has no autocast kernel.
            with torch.autocast("cuda", enabled=False):
                out = iter(module(*tensors))
            return tree_unflatten([next(out) if x is TensorRT else x for x in skeleton], out_spec)

        return run

    def _engine(self, fn, name, key, flat, spec, tensors):
        import hashlib
        import time
        import warnings
        torch = self.torch
        from torch.utils._pytree import tree_flatten, tree_unflatten
        path = os.path.join(self.cache_dir, hashlib.sha256(key.encode()).hexdigest()[:32] + ".pt2")
        start = time.perf_counter()
        try:
            # What fn returns besides tensors (Nones, say) is put back around the engine's
            # tensors; TensorRT returns only tensors.
            args, kwargs = tree_unflatten(flat, spec)
            out_flat, out_spec = tree_flatten(fn(*args, **kwargs))
            skeleton = [TensorRT if isinstance(x, torch.Tensor) else x for x in out_flat]
            with torch.autocast("cuda", enabled=False), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if os.path.exists(path):
                    module = self.trt.load(path).module()
                    how = "loaded"
                else:
                    module = self._build(fn, flat, spec, tensors)
                    os.makedirs(self.cache_dir, exist_ok=True)
                    self.trt.save(module, path + ".tmp.pt2", output_format="exported_program",
                                  arg_inputs=tensors)
                    os.replace(path + ".tmp.pt2", path)
                    how = "built"
            log(f"TensorRT {name}: {how} in {time.perf_counter() - start:.1f} s")
            return module, skeleton, out_spec
        except Exception as e:
            log(f"TensorRT {name}: not using it for these inputs ({type(e).__name__}: {e})")
            return "fallback"

    def _build(self, fn, flat, spec, tensors):
        torch = self.torch
        from torch.utils._pytree import tree_flatten, tree_unflatten
        net = self.net

        class Part(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = net  # so export sees the weights

            def forward(self, *ts):
                it = iter(ts)
                args, kwargs = tree_unflatten(
                    [next(it) if isinstance(x, torch.Tensor) else x for x in flat], spec)
                with torch.autocast("cuda"):
                    out = tree_flatten(fn(*args, **kwargs))[0]
                return tuple(x for x in out if isinstance(x, torch.Tensor))

        with torch.no_grad():
            exported = torch.export.export(Part(), tuple(tensors), strict=False)
            # Strongly typed (torch_tensorrt's default here, which wants only fp32 listed):
            # each layer in the precision autocast gives it, as in PyTorch.
            return self.trt.dynamo.compile(exported, arg_inputs=tensors, min_block_size=1,
                                           enabled_precisions={torch.float32})


def speed_up(net, dev, cache_dir):
    """Makes MatAnyone 2 (at the commit the setup scripts install) fast on CUDA.

    Its inference code launches over a thousand small GPU kernels per frame, and Python
    spends longer launching them than the GPU spends running them. So:
    - The network's parts run as CUDA graphs: each is recorded once per input shape and then
      replayed with a single launch.
    - Memory read-out computes the similarity with the query on the rows, so the top-k runs
      along contiguous memory (about 3x faster), and reads out only the top-k values
      instead of multiplying by a mostly zero affinity matrix.
    - Weights are stored in fp16 where autocast would convert them on every use, batch norms
      are folded into the convolutions before them, bilinear upsampling stays in fp16, and
      "area" downsampling by whole factors uses a plain average pool.
    - A data-dependent index (a host sync, which CUDA graphs can't contain) is replaced by
      the equivalent masking.
    """
    import math
    import types

    import torch
    import torch.nn.functional as F
    from torch.utils._pytree import tree_flatten, tree_unflatten
    from matanyone2 import InferenceCore
    from matanyone2.inference import memory_manager
    from matanyone2.model import group_modules, modules
    from matanyone2.model.transformer import object_transformer

    # --- Changes that give the same results, without host syncs or wasted work.

    def get_aux_mask(self, logits, selector, seg_pass=False):
        # As QueryTransformer._get_aux_mask, but rows that would block attention to
        # everything are unblocked by masking instead of indexing.
        prob = logits.sigmoid() if selector is None else logits.sigmoid() * selector
        logits = object_transformer.aggregate(prob, dim=1)
        foreground = (logits[:, 1:] >= logits.max(dim=1, keepdim=True)[0]).flatten(start_dim=2)
        rep = (1, 1, self.num_heads, self.num_queries // 2, 1)
        fg = (~foreground).unsqueeze(2).unsqueeze(2).repeat(*rep).flatten(start_dim=0, end_dim=2)
        bg = foreground.unsqueeze(2).unsqueeze(2).repeat(*rep).flatten(start_dim=0, end_dim=2)
        mask = torch.cat([fg, bg], dim=1)
        return mask & ~mask.all(-1, keepdim=True)

    object_transformer.QueryTransformer._get_aux_mask = get_aux_mask

    def interpolate(input, size=None, scale_factor=None, mode="nearest", align_corners=None, **kw):
        # "area" by a whole factor is an average pool, which is much faster than the
        # adaptive pooling F.interpolate uses. (Sizes are padded to multiples of 16.)
        if mode == "area" and input.dim() == 4 and not kw:
            ih, iw = input.shape[-2:]
            if size is not None:
                oh, ow = (size, size) if isinstance(size, int) else size
            elif scale_factor is not None:
                sh, sw = ((scale_factor, scale_factor) if isinstance(scale_factor, (int, float))
                          else scale_factor)
                oh, ow = math.floor(ih * sh), math.floor(iw * sw)
            else:
                oh = ow = 0
            if oh > 0 and ow > 0 and ih % oh == 0 and iw % ow == 0:
                return input if (oh, ow) == (ih, iw) else F.avg_pool2d(input, (ih // oh, iw // ow))
        return F.interpolate(input, size, scale_factor, mode, align_corners, **kw)

    fast_f = types.ModuleType("matanyone2_functional")
    fast_f.__dict__.update(F.__dict__)
    fast_f.interpolate = interpolate
    for name, mod in list(sys.modules.items()):
        if name.startswith("matanyone2.") and getattr(mod, "F", None) is F:
            mod.F = fast_f

    def upsample_groups(g, ratio=2, mode="bilinear", align_corners=False):
        # Autocast would do this in fp32, widening the decoder's full-resolution features
        # only for the next convolution to narrow them again.
        with torch.autocast("cuda", enabled=False):
            return group_modules.interpolate_groups(g, ratio, mode, align_corners)

    group_modules.upsample_groups = upsample_groups
    modules.upsample_groups = upsample_groups

    # --- Weights: find the layers that run under autocast (MatAnyone 2 turns it off for some)
    # and the batch norms that take a convolution's output, with a short run on a dummy image.
    layers = [m for m in net.modules()
              if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear, torch.nn.MultiheadAttention))]
    convs = [m for m in layers if isinstance(m, torch.nn.Conv2d)]
    bns = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    autocast_in = {}
    conv_out = {}
    bn_in = {}

    def note_autocast(mod, _):
        autocast_in.setdefault(id(mod), set()).add(torch.is_autocast_enabled("cuda"))

    def note_conv(mod, _, out):
        conv_out[id(out)] = mod

    def note_bn(mod, inp):
        bn_in.setdefault(id(mod), set()).add(conv_out.get(id(inp[0])))

    hooks = [m.register_forward_pre_hook(note_autocast) for m in layers]
    hooks += [m.register_forward_hook(note_conv) for m in convs]
    hooks += [m.register_forward_pre_hook(note_bn) for m in bns]
    with torch.inference_mode(), torch.amp.autocast("cuda"):
        core = InferenceCore(net, device=dev)
        img = torch.rand(3, 128, 128, device=dev)
        mask = torch.zeros(128, 128, device=dev)
        mask[32:96, 48:80] = 255
        core.step(img, mask, objects=[1])
        core.step(img, first_frame_pred=True)
        for _ in range(7):  # past a memory frame
            core.step(img)
        del core
    for h in hooks:
        h.remove()

    with torch.no_grad():
        from torch.nn.utils.fusion import fuse_conv_bn_weights
        fold = {}
        for bn in bns:
            src = bn_in.get(id(bn), set())
            if len(src) == 1 and None not in src:
                fold.setdefault(id(next(iter(src))), []).append(bn)
        folded = set()
        for conv in convs:
            bn = fold.get(id(conv))
            if bn and len(bn) == 1:
                bn = bn[0]
                conv.weight, conv.bias = fuse_conv_bn_weights(
                    conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias)
                folded.add(id(bn))
        for parent in list(net.modules()):
            for name, child in list(parent.named_children()):
                if id(child) in folded:
                    setattr(parent, name, torch.nn.Identity())
        half = [m for m in layers if autocast_in.get(id(m)) == {True}]
        for m in half:
            for p in m.parameters(recurse=False):
                p.data = p.data.half()

    # --- Memory read-out.

    def read_core(qk, qe, mk, ms, v, k: int):
        # qk, qe: B x CK x HW (query key, selection); mk: B x CK x N (memory keys);
        # ms: B x 1 x N (shrinkage); v: B x CV x N (values). Returns B x CV x HW.
        # MatAnyone 2's similarity, -|mk|^2.qe + 2 mk.(qk*qe) - qe.qk^2, times ms/sqrt(CK),
        # as one matmul (padded to a multiple of 8 for tensor cores).
        ck = mk.shape[1]
        b_sq = (qe * qk.pow(2)).sum(1, keepdim=True)
        pad = -(2 * ck + 1) % 8
        q = torch.cat([qe, 2 * qk * qe, -b_sq, qe.new_zeros(qe.shape[0], pad, qe.shape[2])], 1)
        m = torch.cat([-mk.pow(2), mk, torch.ones_like(ms), ms.new_zeros(ms.shape[0], pad, ms.shape[2])], 1)
        m = m * (ms / math.sqrt(ck))
        sim = torch.bmm(q.transpose(1, 2).half(), m.half())  # B x HW x N, fp16 like the original's
        top, idx = torch.topk(sim, k=k, dim=2, sorted=False)
        w = top.exp_()
        w /= w.sum(2, keepdim=True)
        b, cv, _ = v.shape
        hw = idx.shape[1]
        g = torch.gather(v, 2, idx.view(b, 1, hw * k).expand(b, cv, hw * k)).view(b, cv, hw, k)
        return (g * w.to(g.dtype).unsqueeze(1)).sum(-1)

    orig_read = memory_manager.MemoryManager.read

    def read(self, pix_feat, query_key, selection, last_mask, network, uncert_output=None,
             last_msk_value=None, ti=None, last_pix_feat=None, last_pred_mask=None):
        # MemoryManager.read for what Cameo uses: one object, no long-term memory.
        buckets = self.work_mem.buckets
        if (self.use_long_term or uncert_output is not None or len(buckets) != 1
                or self.chunk_size >= 1 or self.save_aux or len(next(iter(buckets.values()))) != 1):
            return orig_read(self, pix_feat, query_key, selection, last_mask, network, uncert_output,
                             last_msk_value, ti, last_pix_feat, last_pred_mask)
        h, w = pix_feat.shape[-2:]
        bucket, objects = next(iter(buckets.items()))
        visual = read_core(query_key.flatten(start_dim=2), selection.flatten(start_dim=2),
                           self.work_mem.key[bucket], self.work_mem.shrinkage[bucket],
                           self.work_mem.value[objects[0]], self.top_k)
        visual = visual.view(pix_feat.shape[0], 1, self.CV, h, w)
        uncert = network.pred_uncertainty(last_pix_feat, pix_feat, last_pred_mask,
                                          visual[:, 0] - last_msk_value[:, 0])
        prob = uncert["prob"].unsqueeze(1)
        visual = visual * prob + last_msk_value * (1 - prob)
        pixel = network.pixel_fusion(pix_feat, visual, self._get_sensory_by_ids(objects),
                                     self._get_mask_by_ids(last_mask, objects))
        readout, _ = network.readout_query(pixel, self._get_object_mem_by_ids(objects).unsqueeze(2))
        return {objects[0]: readout[:, 0]}

    memory_manager.MemoryManager.read = read

    # --- CUDA graphs.

    class Graphed:
        """Runs fn eagerly the first time it sees an input signature, records it as a CUDA
        graph the second time, and replays that from then on. fn must have no side effects
        or host syncs. Outputs are copied out of the graph's buffers, so callers can keep
        them."""

        def __init__(self, fn, pool):
            self.fn, self.pool = fn, pool
            self.seen = {}

        def __call__(self, *args, **kwargs):
            flat, spec = tree_flatten((args, kwargs))
            key = (repr(spec), tuple((tuple(x.shape), x.dtype, x.stride(), x.device)
                                     if isinstance(x, torch.Tensor) else x for x in flat))
            entry = self.seen.get(key)
            if entry is None:
                self.seen[key] = False
                return self.fn(*args, **kwargs)
            if entry is False:
                try:
                    entry = self._capture(flat, spec)
                except Exception as e:
                    log(f"running {getattr(self.fn, '__name__', '?')} without a CUDA graph ({e})")
                    entry = "eager"
                self.seen[key] = entry
            if entry == "eager":
                return self.fn(*args, **kwargs)
            graph, static_in, static_out, out_spec = entry
            for s, x in zip(static_in, flat):
                if s is not None:
                    s.copy_(x)
            graph.replay()
            return tree_unflatten([o.clone() if isinstance(o, torch.Tensor) else o
                                   for o in static_out], out_spec)

        def _capture(self, flat, spec):
            static_in = [x.clone() if isinstance(x, torch.Tensor) else None for x in flat]
            args, kwargs = tree_unflatten([x if s is None else s for s, x in zip(static_in, flat)], spec)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self.fn(*args, **kwargs)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                out = self.fn(*args, **kwargs)
            out_flat, out_spec = tree_flatten(out)
            return graph, static_in, out_flat, out_spec

    # Where torch_tensorrt is installed, the convolutional parts run as TensorRT engines:
    # 69 fps at 720p on an RTX 5070 Ti, to 67 compiled (below) and 49 with neither, with
    # the first results of a run sooner than compiled and the least CPU. They're built the
    # first time for each frame size (a minute or so in all, and about 300 MB on disk) and
    # saved, so later runs load them in about a second. Not the object transformer
    # (TensorRT's gives NaNs) or the uncertainty head (it doesn't convert, and is tiny).
    # CAMEO_MA2_TENSORRT=0 turns them off; =1 says why when they can't be had.
    want_trt = os.environ.get("CAMEO_MA2_TENSORRT")
    tensorrt = None
    if want_trt != "0":
        import logging
        # Otherwise they log hundreds of lines for each engine built, and a notice about
        # quantization on import.
        for name in ["torch_tensorrt", "torch_tensorrt [TensorRT Conversion Context]",
                     "torch._library.fake_class_registry"]:
            logging.getLogger(name).setLevel(logging.ERROR)
        try:
            import torch_tensorrt
            tensorrt = TensorRT(net, torch_tensorrt, cache_dir)
        except ImportError as e:
            if want_trt == "1":
                log(f"CAMEO_MA2_TENSORRT needs torch_tensorrt ({e}); not using TensorRT")
    trt_parts = {"encode_image", "transform_key", "encode_mask", "pixel_fusion", "segment"}

    # Otherwise, where Triton is installed, torch.compile fuses the many small element-wise
    # steps (with TensorRT, it gains nothing more). It takes a minute or two the first time
    # for each frame size; later runs reuse its on-disk cache, in a few seconds. Not the
    # object transformer: compiled, its results drift visibly from the original's.
    # CAMEO_MA2_COMPILE=0 turns it off; =1 asks for it even with TensorRT.
    want_compile = os.environ.get("CAMEO_MA2_COMPILE")
    compiled = want_compile == "1" or (want_compile != "0" and not tensorrt)
    if compiled:
        import importlib.util
        if importlib.util.find_spec("triton") is None:
            if want_compile == "1":
                log("CAMEO_MA2_COMPILE needs Triton (on Windows: pip install \"triton-windows<3.8\"); not compiling")
            compiled = False

    class Compiled:
        """fn compiled, or fn itself if compiling fails (Triton builds a small C module the
        first time, say, and there may be no C compiler)."""

        def __init__(self, fn, name):
            self.fn, self.name, self.compiled = fn, name, torch.compile(fn, dynamic=False)
            self.__name__ = name

        def __call__(self, *args, **kwargs):
            if self.compiled is not None:
                try:
                    return self.compiled(*args, **kwargs)
                except Exception as e:
                    log(f"running {self.name} uncompiled ({type(e).__name__}: {str(e)[:500]})")
                    self.compiled = None
            return self.fn(*args, **kwargs)

    # Compiled, the convolutions are faster in channels-last layout (about 5% overall at
    # 720p on an RTX 5070 Ti). Not otherwise: uncompiled, the adds and upsampling between
    # them get slower in that layout by as much as the convolutions gain. (TensorRT picks
    # layouts itself.)
    if compiled and not tensorrt:
        net.to(memory_format=torch.channels_last)

    def wrap(fn, name):
        if tensorrt and name in trt_parts:
            fn = tensorrt.part(fn, name, Compiled(fn, name) if compiled else fn)
        elif compiled and name != "readout_query":
            fn = Compiled(fn, name)
        return Graphed(fn, pool)

    pool = torch.cuda.graph_pool_handle()
    read_core = wrap(read_core, "read_core")
    for name in ["encode_image", "transform_key", "encode_mask", "pred_uncertainty",
                 "pixel_fusion", "readout_query", "segment"]:
        setattr(net, name, wrap(getattr(net, name), name))
    log(f"sped up: CUDA graphs{', TensorRT' if tensorrt else ''}{', torch.compile' if compiled else ''}, "
        f"{len(half)} of {len(layers)} layers in fp16, {len(folded)} batch norms folded")
    return bool(tensorrt or compiled)


_area_weights = {}


def area_resize(img, nh, nw):
    """What F.interpolate(mode="area") gives for a (C, H, W) image, as two matrix products.
    It's an adaptive average pool (each output pixel the mean of a rectangle of input ones,
    rows and columns apart), which PyTorch doesn't implement on MPS for sizes that don't
    divide (1080 to 720, say)."""
    import torch

    def weights(n_in, n_out):
        key = (n_in, n_out, img.device, img.dtype)
        if key not in _area_weights:
            w = torch.zeros(n_out, n_in, dtype=img.dtype)
            for i in range(n_out):
                start, end = i * n_in // n_out, -(-(i + 1) * n_in // n_out)
                w[i, start:end] = 1.0 / (end - start)
            _area_weights[key] = w.to(img.device)
        return _area_weights[key]

    _, h, w = img.shape
    return weights(h, nh) @ img @ weights(w, nw).T


def chroma_grid(w, h, dev):
    """Where each pixel's chroma is, for grid_sample: sited with the left pixel of each pair
    and between the two rows, as cameo's overlay (yuv.wgsl) has it."""
    import torch
    cw, ch = (w + 1) // 2, (h + 1) // 2
    # In chroma texels, x / 2 and y / 2 - 1/4; normalised with texel centres at (i + 0.5).
    xs = (torch.arange(w, dtype=torch.float32) + 1) / cw - 1
    ys = (torch.arange(h, dtype=torch.float32) + 0.5) / ch - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], -1)[None].to(dev)


def yuv_to_rgb(buf, w, h, dev, cached):
    """A b"Y" message's payload (on the CPU) as 3 x h x w RGB, 0..1, on `dev`. `cached`
    keeps what's the same from frame to frame on `dev`: copying it there each time (from
    memory that isn't pinned) would wait for the GPU to finish the frame before."""
    import torch
    import torch.nn.functional as F
    cw, ch = (w + 1) // 2, (h + 1) // 2
    header = bytes(buf[:52].numpy())
    if header not in cached:
        params = torch.frombuffer(bytearray(header), dtype=torch.float32)
        cached[header] = (params[:12].view(3, 4).to(dev), params[12].item() > 0.5)
    m, nv12 = cached[header]
    data = buf[52:52 + w * h + 2 * cw * ch].to(dev, non_blocking=True)
    y = data[:w * h].view(1, h, w).float() / 255.0
    c = data[w * h:]
    uv = (c.view(ch, cw, 2).permute(2, 0, 1) if nv12 else c.view(2, ch, cw)).float() / 255.0
    if (w, h) not in cached:
        cached[(w, h)] = chroma_grid(w, h, dev)
    uv = F.grid_sample(uv[None], cached[(w, h)], mode="bilinear", padding_mode="border", align_corners=False)[0]
    yuv = torch.cat([y, uv]).view(3, -1)
    return torch.addmm(m[:, 3:], m[:, :3], yuv).clamp(0, 1).view(3, h, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-size", type=int, default=720,
                    help="shorter side of the frames the model sees; larger is sharper and slower")
    ap.add_argument("--warmup", type=int, default=10, help="extra passes over each run's first frame")
    ap.add_argument("--refine-max", type=int, default=150,
                    help="most frames a run's start can be gone back over (they're kept on the GPU)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--plain", action="store_true",
                    help="run MatAnyone 2's inference code as it is (much slower on CUDA)")
    ap.add_argument("--prepare", default=None, metavar="WxH",
                    help="before saying it's ready, build or load what frames this size need "
                         "(TensorRT engines, compiled code)")
    a = ap.parse_args()

    # Results go to a copy of stdout of our own; stdout itself goes to stderr, so whatever
    # else writes there (a library's download notice, from Python or C) shows in the log
    # instead of coming between results. (Downloading the backbone's weights, the first time
    # on a machine, printed to stdout and broke start-up.)
    out = os.fdopen(os.dup(1), "wb", buffering=1 << 20)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    import numpy as np
    import torch
    import torch.nn.functional as F
    from matanyone2 import InferenceCore
    from matanyone2.model.matanyone2 import MatAnyone2
    from matanyone2.utils.inference_utils import gen_dilate, gen_erosion

    dev = a.device or ("cuda:0" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    cuda = dev.startswith("cuda")
    log(f"loading model on {dev}")
    net = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2").to(dev).eval()
    built = False
    if cuda and not a.plain:
        built = speed_up(net, dev, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tensorrt"))

    def inference_size(h, w):
        s = min(h, w)
        if a.max_size > 0 and s > a.max_size:
            return int(h / s * a.max_size), int(w / s * a.max_size)
        return h, w

    autocast = torch.amp.autocast("cuda", enabled=cuda)
    if built and a.prepare:
        # TensorRT engines and compiled code are made for each input shape the first time it
        # comes, which is a minute or two for a frame size not seen before. Here that's
        # before Cameo starts measuring how fast matting goes, instead of during it: a
        # dummy run, long enough for the memory to reach its full size, and a short pass
        # back over its start (which has the same shapes).
        import time
        start = time.perf_counter()
        w, h = (int(x) for x in a.prepare.lower().split("x"))
        nh, nw = inference_size(h, w)
        log(f"getting ready for {w}x{h} frames")
        g = torch.Generator(device=dev).manual_seed(0)
        with torch.inference_mode(), autocast:
            img = torch.rand(3, nh, nw, device=dev, generator=g)
            m = torch.zeros(nh, nw, device=dev)
            m[nh // 4:nh * 3 // 4, nw // 3:nw * 2 // 3] = 255
            for n in [80, 10]:
                c = InferenceCore(net, device=dev)
                c.step(img, m, objects=[1])
                for _ in range(a.warmup):
                    c.step(img, first_frame_pred=True)
                for _ in range(n):
                    c.output_prob_to_mask(c.step(img))
                del c
        torch.cuda.synchronize()
        log(f"ready for {w}x{h} frames in {time.perf_counter() - start:.1f} s")

    inp = sys.stdin.buffer
    out.write(b"CAMEOMA2" + struct.pack("<I", PROTOCOL))
    out.flush()

    # stdin and stdout have threads of their own, so the next frame is read while the GPU
    # works on this one, and results are written while it works on the next. On CUDA the
    # buffers are pinned, so copies to and from the GPU don't wait for each other.
    nbuf = 3
    inbox = queue.Queue()
    free_in = queue.Queue()
    in_bufs = []

    def in_buf(n):
        b = free_in.get() if len(in_bufs) >= nbuf or not free_in.empty() else None
        if b is None or b.numel() < n:
            b = torch.empty(n, dtype=torch.uint8, pin_memory=cuda)
            in_bufs.append(b)
        return b

    def reader():
        try:
            while True:
                kind = bytearray(1)
                read_exact(inp, memoryview(kind))
                if kind == b"Q":
                    break
                hdr = bytearray(8)
                read_exact(inp, memoryview(hdr))
                w, h = struct.unpack("<II", hdr)
                cw, ch = (w + 1) // 2, (h + 1) // 2
                n = {b"F": w * h * 3, b"Y": 52 + w * h + 2 * cw * ch, b"R": 4}.get(bytes(kind), w * h)
                frame = kind in (b"F", b"Y")
                buf = in_buf(n) if frame else torch.empty(n, dtype=torch.uint8)
                read_exact(inp, memoryview(buf.numpy())[:n])
                inbox.put((bytes(kind), w, h, buf))
        except EOFError:
            pass
        except Exception as e:
            log(f"reading input: {type(e).__name__}: {e}")
            os._exit(1)
        inbox.put(None)

    outbox = queue.Queue()
    free_out = queue.Queue()
    out_bufs = []

    def out_buf(n):
        b = free_out.get() if len(out_bufs) >= nbuf else None
        if b is None or b.numel() < n:
            b = torch.empty(n, dtype=torch.uint8, pin_memory=cuda)
            out_bufs.append(b)
        return b

    def writer():
        try:
            while (item := outbox.get()) is not None:
                done, buf, n = item
                if done is not None:
                    done.synchronize()
                out.write(memoryview(buf.numpy())[:n])
                out.flush()
                free_out.put(buf)
        except Exception as e:
            log(f"writing output: {type(e).__name__}: {e}")
            os._exit(1)

    threading.Thread(target=reader, daemon=True).start()
    writing = threading.Thread(target=writer, daemon=True)
    writing.start()

    def emit(core, prob, w, h, nh, nw):
        """Sends a frame's alpha, at the frame's size."""
        pha = core.output_prob_to_mask(prob).float()
        if (nh, nw) != (h, w):
            pha = F.interpolate(pha[None, None], size=(h, w), mode="bilinear")[0, 0]
        pha = (pha.clamp(0, 1) * 255).round().to(torch.uint8).view(-1)
        res = out_buf(w * h)
        res[:w * h].copy_(pha, non_blocking=cuda)
        done = None
        if cuda:
            done = torch.cuda.Event()
            done.record()
        outbox.put((done, res, w * h))

    def closed_mask(m):
        """MatAnyone 2's own clean-up of a first-frame mask (0/255, h x w numpy)."""
        m = gen_erosion(gen_dilate(m, 10, 10), 10, 10)
        return torch.from_numpy(np.ascontiguousarray(m)).float().to(dev)

    core = None
    mask = None
    first = False
    # The run's frames so far (at the model's size, 8-bit, on the GPU) and the latest
    # result, for going back over its start; dropped once it has been.
    history = collections.deque(maxlen=a.refine_max + 1)
    keep = False
    last_prob = None
    cached = {}
    try:
        with torch.inference_mode(), autocast:
            while (item := inbox.get()) is not None:
                kind, w, h, buf = item
                nh, nw = inference_size(h, w)
                if kind == b"S":
                    mask = closed_mask(buf.numpy().reshape(h, w))
                    if (nh, nw) != (h, w):
                        mask = F.interpolate(mask[None, None], size=(nh, nw), mode="nearest")[0, 0]
                    core = InferenceCore(net, device=dev)
                    first = True
                    history.clear()
                    keep = True
                    last_prob = None
                elif kind in (b"F", b"Y"):
                    if core is None:
                        raise RuntimeError("frame before the first mask")
                    if kind == b"Y":
                        # In full precision, as the overlay would.
                        with torch.amp.autocast("cuda", enabled=False):
                            img = yuv_to_rgb(buf, w, h, dev, cached)
                    else:
                        rgb = buf[:w * h * 3].to(dev, non_blocking=True)
                        img = rgb.view(h, w, 3).permute(2, 0, 1).float() / 255.0
                    if cuda:
                        copied = torch.cuda.Event()
                        copied.record()
                    if (nh, nw) != (h, w) and dev == "mps":
                        img = area_resize(img, nh, nw)
                    elif (nh, nw) != (h, w):
                        img = F.interpolate(img[None], size=(nh, nw), mode="area")[0]
                    if keep:
                        history.append((img * 255).round().to(torch.uint8))
                    if first:
                        core.step(img, mask, objects=[1])
                        for _ in range(a.warmup):
                            prob = core.step(img, first_frame_pred=True)
                        first = False
                    else:
                        prob = core.step(img)
                    last_prob = prob
                    emit(core, prob, w, h, nh, nw)
                    if cuda:
                        copied.synchronize()
                    free_in.put(buf)
                elif kind == b"R":
                    (n,) = struct.unpack("<I", bytes(buf.numpy()[:4]))
                    if last_prob is None or n > len(history) - 1:
                        raise RuntimeError(f"can't go back over {n} frames; {len(history) - 1} kept")
                    frames = list(history)
                    seed = frames[-1].float() / 255.0
                    m = (core.output_prob_to_mask(last_prob) > 0.5).to(torch.uint8) * 255
                    back = InferenceCore(net, device=dev)
                    back.step(seed, closed_mask(m.cpu().numpy()), objects=[1])
                    for _ in range(a.warmup):
                        back.step(seed, first_frame_pred=True)
                    for img8 in reversed(frames[-1 - n:-1]):
                        emit(back, back.step(img8.float() / 255.0), w, h, nh, nw)
                    del back, frames
                    history.clear()
                    keep = False
                else:
                    raise RuntimeError(f"unknown message {kind!r}")
    finally:
        outbox.put(None)
        writing.join()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"{type(e).__name__}: {e}")
        sys.stderr.flush()
        os._exit(1)
