"""Layer-by-layer check of the engine against onnxruntime (fp32, CPU EP) on the original ONNX model.

  check.py det|rec <image> [--width W] [--size H W]
Builds a real input from a test image, runs the check tool with --all, runs ORT exposing the same intermediate tensors,
and reports per-tensor relative error (max|diff| / max|ref|) in execution order."""
import os
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

root = Path(__file__).resolve().parent.parent
SRC = Path(os.environ["IV100_IMMICH_ML"]) / "cache" / "ocr" / "PP-OCRv6_medium"  # the Immich ML installation


def make_input(kind, image, size, width):
    img = Image.open(image).convert("RGB")
    if kind == "det":
        h, w = size
        arr = np.asarray(img.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
    else:
        h, w = 48, width
        crop = img.crop((0, img.height // 3, img.width, img.height // 3 + max(img.height // 12, 8)))
        arr = np.asarray(crop.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32)
    x = arr[:, :, ::-1] / 127.5 - 1.0  # BGR, [-1, 1]
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["det", "rec"])
    ap.add_argument("image")
    ap.add_argument("--size", nargs=2, type=int, default=[736, 736])
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    out = root / "out" / f"check_{args.kind}"
    out.mkdir(parents=True, exist_ok=True)
    x = make_input(args.kind, args.image, args.size, args.width)
    np.save(out / "input.npy", x)
    command = [root / "run.cmd", "check"] if sys.platform == "win32" else [root / "build" / "check"]
    r = subprocess.run([*command, str(root / "models"), args.kind, str(out / "input.npy"), str(out / "eng"), "--all"] + (["--v2"] if args.v2 else []) + (["--fp16"] if args.fp16 else []),
                       capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    if r.returncode:
        sys.exit(r.returncode)
    manifest = [l.split("\t") for l in (out / "eng" / "manifest.txt").read_text().splitlines() if l]
    names = list(dict.fromkeys(n for n, _ in manifest))

    model = onnx.load(str(SRC / ("detection" if args.kind == "det" else "recognition") / "model.onnx"))
    existing = {o.name for o in model.graph.output}
    for n in names:
        if n not in existing:
            model.graph.output.append(onnx.helper.make_empty_tensor_value_info(n))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    avail = {o.name for o in sess.get_outputs()}
    fetch = [n for n in names if n in avail]
    refs = dict(zip(fetch, sess.run(fetch, {sess.get_inputs()[0].name: x})))

    worst, first_bad = [], None
    files = dict(manifest)
    for n in names:
        if n not in refs:
            continue
        e = np.load(out / "eng" / files[n])
        ref = refs[n].astype(np.float32)
        if e.shape != ref.shape:
            print(f"SHAPE MISMATCH {n}: engine {e.shape} vs ort {ref.shape}")
            first_bad = first_bad or n
            continue
        d = float(np.max(np.abs(e - ref))) if e.size else 0.0
        rel = d / (float(np.max(np.abs(ref))) + 1e-6)
        worst.append((rel, n, d, e.shape))
        if rel > args.tol and first_bad is None:
            first_bad = n
    worst.sort(reverse=True)
    print(f"compared {len(worst)} tensors; worst relative errors:")
    for rel, n, d, s in worst[:6]:
        print(f"  {rel:.2e}  maxdiff {d:.3e}  {n} {list(s)}")
    final = model.graph.output[0].name
    print(f"final output {final}: rel {next((w[0] for w in worst if w[1] == final), float('nan')):.2e}")
    print("RESULT:", "OK" if first_bad is None else f"first tensor above tol {args.tol}: {first_bad}")


if __name__ == "__main__":
    main()
