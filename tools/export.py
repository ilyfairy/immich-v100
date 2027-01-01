"""Export a PP-OCR ONNX model to the engine format: models/<name>.json (simplified graph) + models/<name>.bin (fp32 weights).

Simplifications: drop Identity; fold Conv -> Add(const bias) into Conv bias; fold BatchNormalization that directly
follows a Conv into the Conv; keep everything else 1:1 so the engine can be checked node by node against onnxruntime."""
import os
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

if __package__:
    from . import model_v2
else:
    import model_v2


def export(src: Path, name: str, outdir: Path) -> None:
    m = onnx.load(str(src))
    g = m.graph
    extra = model_v2.lower(g, name) if model_v2.is_v2(g) else {}
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) if numpy_helper.to_array(i).dtype.kind == "f"
             else numpy_helper.to_array(i) for i in g.initializer}
    nodes = list(g.node)
    alias = {}

    def res(x):
        while x in alias:
            x = alias[x]
        return x

    kept = []
    for n in nodes:
        if n.op_type == "Identity":
            alias[n.output[0]] = n.input[0]
            continue
        kept.append(n)
    for n in kept:
        for i, x in enumerate(n.input):
            n.input[i] = res(x)
    users = {}
    for n in kept:
        for x in n.input:
            users.setdefault(x, []).append(n)
    removed = set()
    folded_bias = folded_bn = 0
    for n in kept:
        if n.op_type != "Conv" or id(n) in removed:
            continue
        w = inits[n.input[1]]
        b = inits[n.input[2]] if len(n.input) > 2 and n.input[2] else np.zeros(w.shape[0], np.float32)
        while True:
            us = users.get(n.output[0], [])
            if len(us) != 1:
                break
            u = us[0]
            if u.op_type == "Add":
                other = u.input[1] if u.input[0] == n.output[0] else u.input[0]
                if other in inits and inits[other].size == w.shape[0]:
                    b = b + inits[other].reshape(-1)
                    folded_bias += 1
                else:
                    break
            elif u.op_type == "BatchNormalization":
                scale, beta, mean, var = (inits[x] for x in u.input[1:5])
                eps = next((a.f for a in u.attribute if a.name == "epsilon"), 1e-5)
                k = scale / np.sqrt(var + eps)
                w = w * k.reshape(-1, 1, 1, 1)
                b = (b - mean) * k + beta
                folded_bn += 1
            else:
                break
            removed.add(id(u))
            n.output[0] = u.output[0]
            users[n.output[0]] = users.get(u.output[0], [])
        inits[n.input[1]] = w
        bname = n.input[1] + "__bias"
        inits[bname] = b.astype(np.float32)
        if len(n.input) > 2:
            n.input[2] = bname
        else:
            n.input.append(bname)
    final = [n for n in kept if id(n) not in removed]
    used = {x for n in final for x in n.input if x in inits}

    blob = bytearray()
    tensors = {}
    for k in sorted(used):
        a = inits[k]
        arr = np.ascontiguousarray(a.astype(np.float32) if a.dtype.kind == "f" else a.astype(np.int64))
        while len(blob) % 64:
            blob.append(0)
        tensors[k] = {"offset": len(blob), "dtype": str(arr.dtype), "shape": list(arr.shape)}
        blob += arr.tobytes()

    def attr(a):
        v = onnx.helper.get_attribute_value(a)
        if isinstance(v, bytes):
            return v.decode()
        if isinstance(v, (list, tuple)):
            return [x.decode() if isinstance(x, bytes) else x for x in v]
        if isinstance(v, onnx.TensorProto):
            return numpy_helper.to_array(v).tolist()
        return v

    graph = {
        "name": name,
        "source": src.relative_to(src.parent.parent).as_posix(),
        "inputs": [i.name for i in g.input if i.name not in inits],
        "outputs": [res(o.name) for o in g.output],
        "nodes": [{"op": n.op_type, "name": n.name, "inputs": list(n.input), "outputs": list(n.output),
                   "attrs": {a.name: attr(a) for a in n.attribute}} for n in final],
        "tensors": tensors,
    }
    graph.update(extra)
    outdir.mkdir(parents=True, exist_ok=True)
    meta = {p.key: p.value for p in m.metadata_props}
    if "character" in meta:  # recognition charset (PP-OCR: blank prepended and space appended by the decoder)
        chars = meta["character"].splitlines()  # exactly what Immich's CtcDecoder does
        (outdir / f"{name}_charset.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
        graph["charset"] = f"{name}_charset.json"
    (outdir / f"{name}.bin").write_bytes(blob)
    (outdir / f"{name}.json").write_text(json.dumps(graph, indent=1), encoding="utf-8")
    print(f"{name}: {len(nodes)} -> {len(final)} nodes (folded {folded_bias} bias Add, {folded_bn} BN), "
          f"{len(tensors)} tensors, {len(blob) / 1e6:.1f} MB")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    # default: Immich ML's model cache (IV100_IMMICH_ML = the Immich ML installation)
    src_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ["IV100_IMMICH_ML"]) / "cache" / "ocr" / "PP-OCRv6_medium"
    export(src_dir / "detection" / "model.onnx", "det", root / "models")
    export(src_dir / "recognition" / "model.onnx", "rec", root / "models")
