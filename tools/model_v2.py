"""Lower the Immich v2 image models to the operations used by the native V100 engines.

This is an export-time transformation only. The external safetensors must be next
to their ONNX graph. No v1 graph or parameters are used in these transformations.
"""
from math import sqrt

import numpy as np
from onnx import TensorProto, helper, numpy_helper


def is_v2(graph):
    return graph.input[0].type.tensor_type.elem_type == TensorProto.UINT8


def require(condition, message):
    if not condition:
        raise ValueError(f"Unsupported Immich v2 graph: {message}")


def attr(node, key, default=None):
    return next((helper.get_attribute_value(a) for a in node.attribute if a.name == key), default)


def op(kind, inputs, output, **attrs):
    return helper.make_node(kind, inputs, [output], name=f"iv_{output}", **attrs)


def lower_input(graph, name, nodes, weights):
    # Native preprocessing delivers normalized FP32 RGB (BGR for PP-OCR).
    # Absorb the inverse affine transform into the first filter, including the
    # offset in CLIP's unpadded patch projection. Other models subtract 127.5.
    prefix = ["Cast", "Transpose"]
    if name != "clipv":
        prefix.append("Sub")
    first = len(prefix)
    require([n.op_type for n in nodes[:first]] == prefix, "image preprocessing")
    require(attr(nodes[0], "to") == TensorProto.FLOAT and attr(nodes[1], "perm") == [0, 3, 1, 2], "RGB layout")
    image = graph.input[0]
    for node in nodes[:first]:
        require(node.input[0] == image.name, "image preprocessing chain")
        image.name = node.output[0]
    conv = nodes[first]
    require(conv.op_type == "Conv" and conv.input[0] == image.name, "first convolution")
    w, b = conv.input[1:]
    kernel = numpy_helper.to_array(weights[w])
    require(kernel.shape[1] == 3, "first filter channels")
    if name == "clipv":
        require(not any(attr(conv, "pads", [])), "padded CLIP projection")
        bias = numpy_helper.to_array(weights[b]) + kernel.sum(axis=(1, 2, 3)) * np.float32(127.5)
        weights[b].CopyFrom(numpy_helper.from_array(bias, b))
    else:
        require(numpy_helper.to_array(weights[nodes[2].input[1]]).item() == 127.5, "image center")
    if name in ("det", "rec"):
        kernel = kernel[:, ::-1]
    scale = 128.0 if name == "facedet" else 127.5
    weights[w].CopyFrom(numpy_helper.from_array(kernel * np.float32(scale), w))
    return nodes[first:]


def lower_face_heads(nodes, weights):
    # v2 packs [score, xyxy, landmarks] for each anchor, with box scaling
    # already folded into the filters. The native decoder groups by field.
    producer = {x: n for n in nodes for x in n.output}
    order = [0, 15, *range(1, 5), *range(16, 20), *range(5, 15), *range(20, 30)]
    heads = []
    for stride in (8, 16, 32):
        output = f"head{stride}"
        split = producer[f"boxes{stride}"]
        reshape = producer[split.input[0]]
        trans = producer[reshape.input[0]]
        conv = producer[trans.input[0]]
        require([conv.op_type, trans.op_type, reshape.op_type, split.op_type] ==
                ["Conv", "Transpose", "Reshape", "Split"], output)
        require(attr(trans, "perm") == [0, 2, 3, 1] and
                numpy_helper.to_array(weights[split.input[1]]).tolist() == [1, 4, 10], "SCRFD packing")
        for key in conv.input[1:]:
            tensor = numpy_helper.to_array(weights[key])
            require(tensor.shape[0] == 30, "two SCRFD anchors")
            packed = np.concatenate([tensor[order], np.zeros_like(tensor[:2])])
            weights[key].CopyFrom(numpy_helper.from_array(packed, key))
        conv.output[0] = output
        heads.append(output)
    return heads


def lower_gelu(node, const):
    # The existing pointwise optimizer fuses the exact erf formulation.
    require(attr(node, "approximate", b"none") == b"none", "approximate GELU")
    x, out = node.input[0], node.output[0]
    yield op("Div", [x, const(sqrt(2))], out + "_scaled")
    yield op("Erf", [out + "_scaled"], out + "_erf")
    yield op("Add", [out + "_erf", const(1.)], out + "_shift")
    yield op("Mul", [x, out + "_shift"], out + "_prod")
    yield op("Mul", [out + "_prod", const(0.5)], out)


def lower_layer_norm(node, const):
    # Engine 1 uses the primitive chain. Engine 2 folds it back to LayerNorm.
    require(attr(node, "axis", -1) == -1, "OCR layer norm axis")
    x, scale, bias = node.input
    y = node.output[0]
    yield op("ReduceMean", [x], y + "_mean", axes=[-1], keepdims=1)
    yield op("Sub", [x, y + "_mean"], y + "_center")
    yield op("Pow", [y + "_center", const(2.)], y + "_sq")
    yield op("ReduceMean", [y + "_sq"], y + "_var", axes=[-1], keepdims=1)
    yield op("Add", [y + "_var", const(attr(node, "epsilon", 1e-5))], y + "_eps")
    yield op("Sqrt", [y + "_eps"], y + "_std")
    yield op("Div", [y + "_center", y + "_std"], y + "_norm")
    yield op("Mul", [y + "_norm", scale], y + "_scale")
    yield op("Add", [y + "_scale", bias], y)


def lower_attention(node, producer, weights, const):
    q, k, v = node.input
    out = node.output[0]
    split = producer[k]
    heads = attr(node, "q_num_heads")
    require(heads == attr(node, "kv_num_heads") == 16 and not attr(node, "is_causal", 0)
            and not attr(node, "softcap", 0), "SigLIP attention")
    require(split.op_type == "Split" and list(split.output[-2:]) == [k, v]
            and attr(split, "axis") in (-1, 2), "SigLIP KV split")
    widths = numpy_helper.to_array(weights[split.input[1]]).tolist()
    require(widths == [1152] * len(split.output), "SigLIP head width")
    dim = widths[0] // heads
    scale = sqrt(attr(node, "scale", 1 / sqrt(dim)))
    if list(split.output) == [q, k, v]:
        yield op("Attention", [split.input[0]], out, heads=heads, head_dim=dim, q_scale=scale, k_scale=scale)
        return
    # Attention pooling uses one learned query and 729 key/value tokens.
    # The exporter broadcasts the query via a single image element times zero.
    add = producer[q]
    require(list(split.output) == [k, v] and add.op_type == "Add" and add.input[0] in weights, "pool query")
    expand = producer[add.input[1]]
    mul = producer[expand.input[0]]
    require(expand.op_type == "Unsqueeze" and mul.op_type == "Mul"
            and numpy_helper.to_array(weights[mul.input[1]]).item() == 0, "pool query broadcast")
    query = numpy_helper.to_array(weights[add.input[0]]).reshape(1, heads, 1, dim)
    yield op("Reshape", [split.input[0], const([1, -1, 2, heads, dim])], "pool_kv")
    yield op("Transpose", ["pool_kv"], "pool_heads", perm=[2, 0, 3, 1, 4])
    for i, part in enumerate(("pool_k", "pool_v")):
        yield op("Slice", ["pool_heads", const([i]), const([i + 1]), const([0])], part + "_slice")
        yield op("Squeeze", [part + "_slice"], part, axes=[0])
    yield op("Transpose", ["pool_k"], "pool_kt", perm=[0, 1, 3, 2])
    yield op("Mul", ["pool_kt", const(scale)], "pool_scaled_k")
    yield op("MatMul", [const(query * np.float32(scale)), "pool_scaled_k"], "pool_scores")
    yield op("Softmax", ["pool_scores"], "pool_prob", axis=-1)
    yield op("MatMul", ["pool_prob", "pool_v"], "pool_result")
    yield op("Transpose", ["pool_result"], "pool_transpose", perm=[0, 2, 1, 3])
    yield op("Reshape", ["pool_transpose", const([1, 1, 1152])], out)


def lower(graph, name):
    """Return extra runtime metadata and replace nodes in the loaded export graph."""
    weights = {t.name: t for t in graph.initializer}
    nodes = lower_input(graph, name, list(graph.node), weights)
    producer = {x: n for n in nodes for x in n.output}
    outputs = [vi.name for vi in graph.output]
    extra = {"model_revision": "v2"}
    constants = []

    def const(value):
        key = f"iv_const_{len(constants)}"
        array = np.asarray(value, dtype=np.int64 if isinstance(value, list) else np.float32)
        constants.append(numpy_helper.from_array(array, key))
        return key

    if name == "facedet":
        outputs = lower_face_heads(nodes, weights)
        extra["head_scales"] = [1., 1., 1.]
    elif name == "facerec":
        div = producer[outputs[0]]
        clip = producer[div.input[1]]
        norm = producer[clip.input[0]]
        require(div.op_type == "Div" and clip.op_type == "Clip" and norm.op_type == "ReduceL2"
                and norm.input[0] == div.input[0], "ArcFace normalization")
        extra["embedding_norm_floor"] = float(numpy_helper.to_array(weights[clip.input[1]]).item())
        outputs = [div.input[0]]
    elif name == "det":
        squeeze = producer[outputs[0]]
        require(squeeze.op_type == "Squeeze" and
                numpy_helper.to_array(weights[squeeze.input[1]]).tolist() == [1], "DBNet output")
        outputs = [squeeze.input[0]]
    elif name == "rec":
        # The existing CTC kernel fuses Softmax with argmax and computes max probability.
        cast = producer[outputs[0]]
        argmax = producer[cast.input[0]]
        require(cast.op_type == "Cast" and argmax.op_type == "ArgMax" and attr(argmax, "axis") == 2
                and producer[outputs[1]].op_type == "Reciprocal", "CTC outputs")
        nodes.append(op("Softmax", [argmax.input[0]], "ctc_probs", axis=2))
        outputs = ["ctc_probs"]
        # Immich pads the uint8 canvas with 127 before subtracting the center.
        extra["rec_pad"] = (127.0 - 127.5) / 127.5

    lowered = []
    for node in nodes:
        kind = node.op_type
        if kind == "Gelu":
            lowered.extend(lower_gelu(node, const))
        elif kind == "Attention":
            lowered.extend(lower_attention(node, producer, weights, const))
        elif kind == "LayerNormalization" and name == "rec":
            lowered.extend(lower_layer_norm(node, const))
        elif kind == "Split" and name == "rec":
            sizes = numpy_helper.to_array(weights[node.input[1]]).tolist()
            require(attr(node, "axis") == 1 and sizes == [8, 8, 8], "OCR QKV split")
            for i, output in enumerate(node.output):
                start = 8 * i
                lowered.append(op("Slice", [node.input[0], const([start]), const([start + 8]), const([1])], output))
        elif kind in ("Squeeze", "Unsqueeze", "ReduceMean") and len(node.input) == 2:
            axes = numpy_helper.to_array(weights[node.input[1]]).tolist()
            attrs = {"axes": axes}
            if kind == "ReduceMean":
                attrs["keepdims"] = attr(node, "keepdims", 1)
            lowered.append(op(kind, [node.input[0]], node.output[0], **attrs))
        else:
            lowered.append(node)

    # Discard the replaced input/output branches and the unused Q/K/V splits.
    needed = set(outputs)
    live = []
    for node in reversed(lowered):
        if needed.intersection(node.output):
            live.append(node)
            needed.update(x for x in node.input if x)
    graph.initializer.extend(constants)
    missing = needed - {t.name for t in graph.initializer} - {graph.input[0].name}
    missing.difference_update(x for node in live for x in node.output)
    require(not missing, f"missing inputs {missing}")
    del graph.node[:]
    graph.node.extend(reversed(live))
    del graph.output[:]
    graph.output.extend(helper.make_empty_tensor_value_info(x) for x in outputs)
    return extra
