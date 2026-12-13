# Reference CLIP image embeddings from Immich's own ONNX model on ONNX Runtime (CUDA, FP32), with Immich's
# preprocessing (Pillow decode, BICUBIC resize to 384 x 384, x / 255 * (1 / 0.5) - 0.5 / 0.5 in float32, in that order).
# Run with the Immich ML virtualenv: python tools/clip_reference.py <image dir> <out.npz>
# out.npz: one preprocessed [1, 3, 384, 384] input per file name, plus "V" = embeddings [n, 1152] in sorted name order
# (keys "V" and "names" are reserved).
import os
import pathlib
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

root = pathlib.Path(os.environ["IV100_IMMICH_ML"])  # the Immich ML installation
model = root / "cache" / "clip" / "nllb-clip-large-siglip__v1" / "visual" / "model.onnx"
imgs = sorted(p for p in pathlib.Path(sys.argv[1]).iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))  # as clip.exe


def pre(p):
    im = Image.open(p)
    im.load()
    if im.mode != "RGB":
        im = im.convert("RGB")
    a = np.asarray(im.resize((384, 384), resample=Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    a *= 1.0 / np.float32(0.5)
    a -= np.float32(0.5) / np.float32(0.5)
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])


ort.preload_dlls()
so = ort.SessionOptions()
so.enable_mem_pattern = False
so.add_session_config_entry("session.set_denormal_as_zero", "1")
prov = [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested", "device_id": 0, "cudnn_conv_algo_search": "EXHAUSTIVE"})]
s = ort.InferenceSession(str(model), so, providers=prov, disabled_optimizers=["MatMulAddFusion"])
X = {p.name: pre(p) for p in imgs}
names = sorted(X)
V = np.stack([s.run(None, {"image": X[n]})[0][0].astype(np.float32) for n in names])
np.savez(sys.argv[2], V=V, **X)
print(f"{len(names)} images -> {sys.argv[2]}")
