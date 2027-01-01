"""Export Immich's CLIP visual encoder (nllb-clip-large-siglip__v1: SigLIP ViT-SO400M/14 @384) to the engine format:
models/clipv.json (graph) + models/clipv.bin (fp32 weights).

export_clip.py [<model dir>]   default: <IV100_IMMICH_ML>/cache/clip/nllb-clip-large-siglip__v1

Graph rewrites (results unchanged):
- Constant nodes become initializers; every node whose inputs are all constant (shape arithmetic, the attention
  scale sqrt(1 / sqrt(72)), the attention-pool query computed from the learned latent) is evaluated here.
- Shape of a statically shaped tensor becomes a constant (input fixed at [1, 3, 384, 384]).
- Squeeze with an axes input -> Squeeze with an axes attribute; Split -> one Slice per part.
- Gather(axis 1, index 0) of [1, 1, C] -> Reshape [1, C].
- Each transformer block's self-attention (qkv reshape / transpose / split, q and k scaling, QK^T, softmax, PV,
  transpose / reshape back) becomes one Attention node: [B, T, 3 * H * D] (q | k | v, head-major) -> [B, T, H * D],
  attributes heads, head_dim, q_scale, k_scale.
- The final L2 normalisation (ReduceL2 / Clip / Expand / Div) is dropped: the graph output is the pooled embedding
  "pooled" [1, 1152] and the caller normalises (x / max(||x||, 1e-12))."""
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


def fold_eval(op, ins, attrs, n):
    if op == "Cast":
        to = attrs["to"]
        return [ins[0].astype({1: np.float32, 7: np.int64, 6: np.int32, 9: np.bool_, 11: np.float64}[to])]
    if op == "Sqrt":
        return [np.sqrt(ins[0])]
    if op in ("Add", "Sub", "Mul", "Div"):
        a, b = ins
        r = {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.divide}[op](a, b)
        if a.dtype.kind in "iu" and b.dtype.kind in "iu" and op == "Div":
            r = (a // b)
        return [r.astype(np.result_type(a, b))]
    if op == "Equal":
        return [np.equal(ins[0], ins[1])]
    if op == "Where":
        return [np.where(ins[0], ins[1], ins[2])]
    if op == "ConstantOfShape":
        v = attrs.get("value")
        v = numpy_helper.to_array(v) if v is not None else np.zeros(1, np.float32)
        return [np.full(tuple(ins[0].tolist()), v.reshape(-1)[0], dtype=v.dtype)]
    if op == "Expand":
        shape = tuple(ins[1].tolist())
        return [ins[0] * np.ones(shape, dtype=ins[0].dtype)]
    if op == "MatMul":
        return [np.matmul(ins[0].astype(np.float32), ins[1].astype(np.float32))]
    if op == "Reshape":
        spec = ins[1].tolist()
        spec = [ins[0].shape[i] if s == 0 else s for i, s in enumerate(spec)]
        return [ins[0].reshape(spec)]
    if op == "Transpose":
        return [np.transpose(ins[0], attrs["perm"])]
    if op == "Concat":
        return [np.concatenate(ins, axis=attrs["axis"])]
    if op == "Slice":
        x, st, en = ins[0], ins[1], ins[2]
        axes = ins[3] if len(ins) > 3 and ins[3] is not None else np.arange(len(st))
        steps = ins[4] if len(ins) > 4 and ins[4] is not None else np.ones(len(st), np.int64)
        sl = [slice(None)] * x.ndim
        for s, e, a, p in zip(st, en, axes, steps):
            sl[int(a)] = slice(int(s), int(min(e, 2**62)), int(p))
        return [x[tuple(sl)]]
    if op == "Squeeze":
        axes = tuple(int(a) for a in ins[1]) if len(ins) > 1 else None
        return [np.squeeze(ins[0], axis=axes)]
    if op == "Unsqueeze":
        r = ins[0]
        for a in sorted(int(a) for a in ins[1]):
            r = np.expand_dims(r, a)
        return [r]
    if op == "Split":
        sizes = ins[1].tolist()
        idx = np.cumsum(sizes)[:-1]
        return list(np.split(ins[0], idx, axis=attrs.get("axis", 0)))
    raise NotImplementedError(f"fold {op} ({n.name})")


def export(src: Path, name: str, outdir: Path) -> None:
    m = onnx.load(str(src))
    extra = {}
    if model_v2.is_v2(m.graph):
        extra = model_v2.lower(m.graph, name)
    else:
        m = shape_inference.infer_shapes(m)
    g = m.graph
    shapes = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        d = vi.type.tensor_type.shape.dim
        if d and all(x.dim_value > 0 for x in d):
            shapes[vi.name] = [x.dim_value for x in d]
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    out_name = g.output[0].name
    nodes = []
    for n in g.node:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        if n.op_type == "Constant":
            consts[n.output[0]] = numpy_helper.to_array(attrs["value"])
            continue
        if n.op_type == "Shape" and n.input[0] in shapes:
            consts[n.output[0]] = np.array(shapes[n.input[0]], np.int64)
            continue
        ins = [x for x in n.input]
        if all((x == "" or x in consts) for x in ins) and n.op_type not in ("Conv",):
            vals = [consts[x] if x else None for x in ins]
            for o, v in zip(n.output, fold_eval(n.op_type, vals, attrs, n)):
                consts[o] = np.asarray(v)
            continue
        nodes.append((n, attrs))

    # drop the final L2 normalisation: output = the input of ReduceL2
    by_out = {o: (n, a) for n, a in nodes for o in n.output}
    div, _ = by_out[out_name]
    assert div.op_type == "Div", div.op_type
    pooled = div.input[0]
    dead = set()
    stack = [out_name]
    while stack:  # walk back from the output through the normalisation nodes only
        o = stack.pop()
        if o not in by_out or o == pooled:
            continue
        n, _ = by_out[o]
        if id(n) in dead:
            continue
        dead.add(id(n))
        stack.extend(x for x in n.input if x)
    nodes = [(n, a) for n, a in nodes if id(n) not in dead]

    # self-attention of every block -> Attention
    by_name = {n.name: (n, a) for n, a in nodes}
    attn_nodes = []
    for i in range(1000):
        pre = f"/visual/trunk/blocks/blocks.{i}/attn/"
        if pre + "Softmax" not in by_name:
            break
        inner = [(n, a) for n, a in nodes if n.name.startswith(pre) and not n.name.startswith((pre + "qkv/", pre + "proj/"))]
        qkv = pre + "qkv/Add_output_0"
        out = pre + "Reshape_1_output_0"
        ops = sorted(n.op_type for n, _ in inner)
        assert ops == sorted(["Reshape", "Transpose", "Slice", "Slice", "Slice", "Squeeze", "Squeeze", "Squeeze", "Transpose", "Mul",
                              "Mul", "MatMul", "Softmax", "MatMul", "Transpose", "Reshape"]) or ops == sorted(
            ["Reshape", "Transpose", "Split", "Squeeze", "Squeeze", "Squeeze", "Transpose", "Mul", "Mul", "MatMul", "Softmax", "MatMul",
             "Transpose", "Reshape"]), (pre, ops)
        shp = consts[by_name[pre + "Reshape"][0].input[1]].tolist()  # [B, T, 3, H, D]
        assert shp[2] == 3, shp
        qs = float(consts[by_name[pre + "Mul"][0].input[1]].reshape(-1)[0])
        ks = float(consts[by_name[pre + "Mul_1"][0].input[1]].reshape(-1)[0])
        assert by_name[pre + "Mul"][0].input[0] == pre + "Squeeze_output_0", "q scaling"
        dead_ids = {id(n) for n, _ in inner}
        attn_nodes.append((dead_ids, {"op": "Attention", "name": pre + "Attention", "inputs": [qkv], "outputs": [out],
                                      "attrs": {"heads": int(shp[3]), "head_dim": int(shp[4]), "q_scale": qs, "k_scale": ks}}))
    rm = set().union(*(d for d, _ in attn_nodes)) if attn_nodes else set()
    first_of = {}
    for d, an in attn_nodes:
        first = next(k for k, (n, _) in enumerate(nodes) if id(n) in d)
        first_of[first] = an
    nodes2 = []
    for k, (n, a) in enumerate(nodes):
        if k in first_of:
            nodes2.append((None, first_of[k]))
        if id(n) not in rm:
            nodes2.append((n, a))
    nodes = nodes2

    out_nodes = []
    uid = [0]

    def const(arr, hint):
        uid[0] += 1
        k = f"{hint}__c{uid[0]}"
        consts[k] = np.asarray(arr)
        return k

    for n, a in nodes:
        if n is None:  # a fused node built above
            out_nodes.append(a)
            continue
        op = n.op_type
        if op == "Squeeze" and len(n.input) > 1:
            out_nodes.append({"op": "Squeeze", "name": n.name, "inputs": [n.input[0]], "outputs": list(n.output),
                              "attrs": {"axes": [int(x) for x in consts[n.input[1]]]}})
            continue
        if op == "Split":
            axis = a.get("axis", 0)
            sizes = consts[n.input[1]].tolist()
            start = 0
            for k, (o, s) in enumerate(zip(n.output, sizes)):
                out_nodes.append({"op": "Slice", "name": f"{n.name}_{k}", "outputs": [o],
                                  "inputs": [n.input[0], const([start], n.name + "_s"), const([start + s], n.name + "_e"),
                                             const([axis], n.name + "_a")], "attrs": {}})
                start += s
            continue
        if op == "Gather":
            idx = consts[n.input[1]]
            shp = shapes.get(n.input[0])
            assert a.get("axis") == 1 and idx.ndim == 0 and int(idx) == 0 and shp and shp[1] == 1, (n.name, shp)
            new = [shp[0]] + shp[2:]
            out_nodes.append({"op": "Reshape", "name": n.name, "outputs": list(n.output),
                              "inputs": [n.input[0], const(new, n.name + "_shape")], "attrs": {}})
            continue

        def attr(v):
            if isinstance(v, bytes):
                return v.decode()
            if isinstance(v, (list, tuple)):
                return [x.decode() if isinstance(x, bytes) else x for x in v]
            if isinstance(v, onnx.TensorProto):
                return numpy_helper.to_array(v).tolist()
            return v

        out_nodes.append({"op": op, "name": n.name, "inputs": list(n.input), "outputs": list(n.output),
                          "attrs": {k: attr(v) for k, v in a.items()}})

    # rename the output
    for n in out_nodes:
        n["outputs"] = ["pooled" if o == pooled else o for o in n["outputs"]]
        n["inputs"] = ["pooled" if i == pooled else i for i in n["inputs"]]

    used = {x for n in out_nodes for x in n["inputs"] if x in consts}
    blob = bytearray()
    tensors = {}
    for k in sorted(used):
        arr = consts[k]
        arr = np.ascontiguousarray(arr.astype(np.float32) if arr.dtype.kind == "f" else arr.astype(np.int64))
        while len(blob) % 64:
            blob.append(0)
        tensors[k] = {"offset": len(blob), "dtype": str(arr.dtype), "shape": list(arr.shape)}
        blob += arr.tobytes()
    graph = {"name": name, "source": src.relative_to(src.parent.parent).as_posix(), "inputs": [g.input[0].name], "outputs": ["pooled"], "nodes": out_nodes,
             "tensors": tensors}
    graph.update(extra)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{name}.bin").write_bytes(blob)
    (outdir / f"{name}.json").write_text(json.dumps(graph, indent=1), encoding="utf-8")
    ops = {}
    for n in out_nodes:
        ops[n["op"]] = ops.get(n["op"], 0) + 1
    print(f"{name}: {len(g.node)} -> {len(out_nodes)} nodes {ops}, {len(tensors)} tensors, {len(blob) / 1e6:.1f} MB")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ["IV100_IMMICH_ML"]) / "cache" / "clip" / "nllb-clip-large-siglip__v1"
    export(d / "visual" / "model.onnx", "clipv", root / "models")
