"""Export Immich's face models (antelopev2: SCRFD-10G detection, IResNet-100 "glintr100" recognition) to the engine
format: models/facedet.{json,bin}, models/facerec.{json,bin} (fp32 weights).

export_face.py [<model dir>]   default: <IV100_IMMICH_ML>/cache/facial-recognition/antelopev2

Graph rewrites:
- Detection: input fixed at [1, 3, 640, 640] (Immich's letterbox canvas); the shape arithmetic feeding the FPN Resize
  sizes is evaluated here and Resize gets constant scales instead.
- Conv -> BatchNormalization folds into the Conv (as onnxruntime does). Any other BatchNormalization becomes
  Mul + Add with k = gamma / sqrt(var + eps), c = beta - mean * k.
- PRelu(x, a) -> p = Relu(x), y = p - (p - x) * a: the same value as x < 0 ? a * x : x, as one fusable chain.
- Gemm (transB) -> MatMul with the transposed weight + Add; Flatten -> Reshape [0, -1].
- Detection heads: per stride s (8, 16, 32) the score (2 channels), box (8) and landmark (20) convolutions of the same
  input become one convolution "head<s>" with 32 channels (the last 2 zero) and the graph outputs; the transposes,
  reshapes, the sigmoid and the box scale are left to the caller (graph field "head_scales"): for batch 1 the NHWC
  output [H][W][32] already holds the rows of the three original outputs in their order (cell by cell, the 2 anchors
  of a cell next to each other)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

if __package__:
    from . import model_v2
else:
    import model_v2


def attrs_of(n):
    out = {}
    for a in n.attribute:
        v = onnx.helper.get_attribute_value(a)
        if isinstance(v, bytes):
            v = v.decode()
        elif isinstance(v, (list, tuple)):
            v = [x.decode() if isinstance(x, bytes) else x for x in v]
        elif isinstance(v, onnx.TensorProto):
            v = numpy_helper.to_array(v)
        out[a.name] = v
    return out


def fold(op, ins, a):
    if op == "Gather":
        return np.take(ins[0], ins[1], axis=a.get("axis", 0))
    if op == "Unsqueeze":
        r = ins[0]
        for ax in sorted(a["axes"]):
            r = np.expand_dims(r, ax)
        return r
    if op == "Slice":
        x, st, en = ins[0], ins[1], ins[2]
        axes = ins[3] if len(ins) > 3 and ins[3] is not None else np.arange(len(st))
        sl = [slice(None)] * x.ndim
        for s, e, ax in zip(st, en, axes):
            sl[int(ax)] = slice(int(s), int(min(e, 2**62)))
        return x[tuple(sl)]
    if op == "Concat":
        return np.concatenate(ins, axis=a["axis"])
    if op == "Cast":
        return ins[0].astype({1: np.float32, 7: np.int64}[a["to"]])
    raise NotImplementedError(op)


def export(src: Path, name: str, outdir: Path, fixed_hw=None, merge_heads=False) -> None:
    m = onnx.load(str(src))
    g = m.graph
    v2 = model_v2.is_v2(g)
    extra = {}
    if v2:
        extra = model_v2.lower(g, name)
        # v2 exports direct Resize scales and already merged SCRFD convolutions.
        fixed_hw = None
        merge_heads = False
    if fixed_hw:  # static input shape so every Shape folds
        dims = g.input[0].type.tensor_type.shape.dim
        dims[0].dim_value = 1
        dims[2].dim_value, dims[3].dim_value = fixed_hw
    if not v2:
        m = shape_inference.infer_shapes(m)
    g = m.graph
    shapes, ranks = {}, {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        d = vi.type.tensor_type.shape.dim
        ranks[vi.name] = len(d)
        if d and all(x.dim_value > 0 for x in d):
            shapes[vi.name] = [x.dim_value for x in d]
    if fixed_hw:  # shapes ONNX inference cannot see through (after a Resize with computed sizes): one onnxruntime run
        import onnxruntime as ort

        probe = onnx.ModelProto()
        probe.CopyFrom(m)
        want = sorted({n.input[0] for n in probe.graph.node if n.op_type in ("Shape", "Resize")} - set(shapes))
        for w in want:
            probe.graph.output.append(onnx.helper.make_empty_tensor_value_info(w))
        s = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
        names = [o.name for o in s.get_outputs()]
        vals = s.run(None, {g.input[0].name: np.zeros((1, 3) + tuple(fixed_hw), np.float32)})
        for k, v in zip(names, vals):
            shapes.setdefault(k, list(v.shape))
            ranks.setdefault(k, v.ndim)
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    consts = {k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in consts.items()}
    nodes = []
    for n in g.node:
        a = attrs_of(n)
        if n.op_type == "Constant":
            consts[n.output[0]] = np.asarray(a["value"])
            continue
        if n.op_type == "Shape" and n.input[0] in shapes:
            consts[n.output[0]] = np.array(shapes[n.input[0]], np.int64)
            continue
        if n.op_type in ("Gather", "Unsqueeze", "Slice", "Concat", "Cast") and all((x == "" or x in consts) for x in n.input):
            consts[n.output[0]] = np.asarray(fold(n.op_type, [consts[x] if x else None for x in n.input], a))
            continue
        nodes.append((n, a))

    users = {}
    for n, _ in nodes:
        for x in n.input:
            users.setdefault(x, []).append(n)
    out_names = [o.name for o in g.output]
    uid = [0]

    def const(arr, hint):
        uid[0] += 1
        k = f"{hint}__c{uid[0]}"
        consts[k] = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        return k

    rename = {}

    def res(x):
        while x in rename:
            x = rename[x]
        return x

    out = []
    skip = set()
    folded_bn = 0
    merged_at, head_scales = {}, []
    if merge_heads:
        by_w = {n.input[1]: (n, a) for n, a in nodes if n.op_type == "Conv" and len(n.input) > 1}
        for st in (8, 16, 32):
            cn, ca = by_w[f"bbox_head.stride_cls.({st}, {st}).weight"]
            rn, _ = by_w[f"bbox_head.stride_reg.({st}, {st}).weight"]
            kn, _ = by_w[f"bbox_head.stride_kps.({st}, {st}).weight"]
            assert cn.input[0] == rn.input[0] == kn.input[0], st
            ws = [consts[x.input[1]] for x in (cn, rn, kn)]
            bs = [consts[x.input[2]] for x in (cn, rn, kn)]
            assert [w.shape[0] for w in ws] == [2, 8, 20], [w.shape for w in ws]
            W = np.concatenate(ws + [np.zeros((2,) + ws[0].shape[1:], np.float32)])
            B = np.concatenate(bs + [np.zeros(2, np.float32)])
            mul = users[rn.output[0]]
            assert len(mul) == 1 and mul[0].op_type == "Mul", st
            sc = [x for x in mul[0].input if x != rn.output[0]][0]
            head_scales.append(float(consts[sc].reshape(-1)[0]))
            stack = [cn, rn, kn]  # the three convolutions and everything after them
            while stack:
                x = stack.pop()
                if id(x) in skip:
                    continue
                skip.add(id(x))
                for o in x.output:
                    stack.extend(users.get(o, []))
            merged_at[id(cn)] = {"op": "Conv", "name": f"head{st}", "inputs": [cn.input[0], const(W, f"head{st}_w"), const(B, f"head{st}_b")],
                                 "outputs": [f"head{st}"], "attrs": ca}
        out_names = ["head8", "head16", "head32"]
    for n, a in nodes:
        if id(n) in skip:
            if id(n) in merged_at:
                out.append(merged_at[id(n)])
            continue
        op = n.op_type
        ins = [res(x) for x in n.input]
        if op == "Conv":
            w = consts[ins[1]].copy()
            b = consts[ins[2]].copy() if len(ins) > 2 and ins[2] else np.zeros(w.shape[0], np.float32)
            o = n.output[0]
            us = users.get(o, [])
            if len(us) == 1 and us[0].op_type == "BatchNormalization" and o not in out_names:
                bn = us[0]
                gamma, beta, mean, var = (consts[x] for x in bn.input[1:5])
                eps = attrs_of(bn).get("epsilon", 1e-5)
                k = gamma / np.sqrt(var + np.float32(eps))
                w = w * k.reshape(-1, 1, 1, 1)
                b = (b - mean) * k + beta
                skip.add(id(bn))
                o = bn.output[0]
                folded_bn += 1
            wk, bk = const(w, n.name + "_w"), const(b, n.name + "_b")
            out.append({"op": "Conv", "name": n.name, "inputs": [ins[0], wk, bk], "outputs": [o], "attrs": a})
            continue
        if op == "BatchNormalization":
            gamma, beta, mean, var = (consts[x].astype(np.float64) for x in ins[1:5])
            k = gamma / np.sqrt(var + a.get("epsilon", 1e-5))
            c = beta - mean * k
            # The v2 ArcFace projection folds the final BN into Gemm. Only spatial BNs remain.
            rank = 4 if v2 else ranks[n.input[0]]
            shape = [-1] + [1] * (rank - 2)  # per channel (axis 1)
            t = n.name + "_scaled"
            out.append({"op": "Mul", "name": n.name + "_mul", "inputs": [ins[0], const(k.reshape(shape), n.name + "_k")], "outputs": [t], "attrs": {}})
            out.append({"op": "Add", "name": n.name + "_add", "inputs": [t, const(c.reshape(shape), n.name + "_c")], "outputs": [n.output[0]], "attrs": {}})
            continue
        if op == "PRelu":
            # one chain (each node consumes the previous one, so the engine fuses it into the convolution's epilogue):
            # p = relu(x); d = p - x (= relu(-x), exact); t = d * a; y = p - t  ->  x < 0: round(a * x), else x
            x, slope = ins[0], ins[1]
            p = n.name
            out.append({"op": "Relu", "name": p + "_rp", "inputs": [x], "outputs": [p + "_rp"], "attrs": {}})
            out.append({"op": "Sub", "name": p + "_rn", "inputs": [p + "_rp", x], "outputs": [p + "_rn"], "attrs": {}})
            out.append({"op": "Mul", "name": p + "_a", "inputs": [p + "_rn", slope], "outputs": [p + "_t"], "attrs": {}})
            out.append({"op": "Sub", "name": p, "inputs": [p + "_rp", p + "_t"], "outputs": [n.output[0]], "attrs": {}})
            continue
        if op == "Flatten":
            assert a.get("axis", 1) == 1, a
            out.append({"op": "Reshape", "name": n.name, "inputs": [ins[0], n.name + "_shape"], "outputs": list(n.output), "attrs": {}})
            consts[n.name + "_shape"] = np.array([0, -1], np.int64)
            continue
        if op == "Gemm":
            assert a.get("alpha", 1.0) == 1.0 and a.get("beta", 1.0) == 1.0 and not a.get("transA", 0), a
            w = consts[ins[1]]
            w = w.T if a.get("transB", 0) else w
            t = n.name + "_mm"
            out.append({"op": "MatMul", "name": n.name, "inputs": [ins[0], const(np.ascontiguousarray(w), n.name + "_w")], "outputs": [t], "attrs": {}})
            out.append({"op": "Add", "name": n.name + "_bias", "inputs": [t, ins[2]], "outputs": list(n.output), "attrs": {}})
            continue
        if op == "Resize":
            x = ins[0]
            sizes = consts[ins[3]] if len(ins) > 3 and ins[3] else None
            if sizes is not None:
                scales = sizes.astype(np.float64) / np.array(shapes[n.input[0]], np.float64)
                sk = const(scales.astype(np.float32), n.name + "_scales")
                out.append({"op": "Resize", "name": n.name, "inputs": [x, "", sk], "outputs": list(n.output), "attrs": a})
                continue
        out.append({"op": op, "name": n.name, "inputs": ins, "outputs": list(n.output), "attrs": a})

    for nd in out:
        nd["attrs"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in nd["attrs"].items()}
    used = {x for nd in out for x in nd["inputs"] if x in consts}
    blob = bytearray()
    tensors = {}
    for k in sorted(used):
        arr = consts[k]
        arr = np.ascontiguousarray(arr.astype(np.float32) if arr.dtype.kind == "f" else arr.astype(np.int64))
        while len(blob) % 64:
            blob.append(0)
        tensors[k] = {"offset": len(blob), "dtype": str(arr.dtype), "shape": list(arr.shape)}
        blob += arr.tobytes()
    graph = {"name": name, "source": src.relative_to(src.parent.parent).as_posix(), "inputs": [g.input[0].name], "outputs": out_names, "nodes": out, "tensors": tensors}
    graph.update(extra)
    if head_scales:
        graph["head_scales"] = head_scales
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{name}.bin").write_bytes(blob)
    (outdir / f"{name}.json").write_text(json.dumps(graph, indent=1), encoding="utf-8")
    ops = {}
    for nd in out:
        ops[nd["op"]] = ops.get(nd["op"], 0) + 1
    print(f"{name}: {len(g.node)} -> {len(out)} nodes {ops}, folded {folded_bn} BN, {len(tensors)} tensors, {len(blob) / 1e6:.1f} MB")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ["IV100_IMMICH_ML"]) / "cache" / "facial-recognition" / "antelopev2"
    export(d / "detection" / "model.onnx", "facedet", root / "models", fixed_hw=(640, 640), merge_heads=True)
    export(d / "recognition" / "model.onnx", "facerec", root / "models")
