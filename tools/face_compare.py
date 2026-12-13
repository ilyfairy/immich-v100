# Compare two face result files (tools/face_reference.py / face.exe format): same faces in the same order, boxes,
# scores, embeddings (1 - cos). python tools/face_compare.py <ours.json> <reference.json>
import json
import sys

import numpy as np

a = json.load(open(sys.argv[1], encoding="utf-8"))["images"]
b = json.load(open(sys.argv[2], encoding="utf-8"))["images"]
n_img = n_faces = same_count = same_boxes = 0
max_ds, cos = 0.0, []
bad = []
for name in sorted(b):
    if name not in a:
        bad.append((name, "missing"))
        continue
    fa, fb = a[name]["faces"], b[name]["faces"]
    n_img += 1
    n_faces += len(fb)
    if len(fa) != len(fb):
        bad.append((name, f"{len(fa)} faces vs {len(fb)}"))
        continue
    same_count += 1
    ok = True
    for x, y in zip(fa, fb):
        if [float(v) for v in x["box"]] != [float(v) for v in y["box"]]:
            ok = False
            bad.append((name, f"box {x['box']} vs {y['box']}"))
        max_ds = max(max_ds, abs(float(x["score"]) - float(y["score"])))
        if x.get("embedding") and y.get("embedding"):
            u, v = np.asarray(x["embedding"], np.float64), np.asarray(y["embedding"], np.float64)
            cos.append(1.0 - u @ v / np.linalg.norm(u) / np.linalg.norm(v))
    same_boxes += ok
cs = f"1-cos max {max(cos):.2e}, median {float(np.median(cos)):.2e}" if cos else "no embeddings"
print(f"{n_img} images, {n_faces} reference faces: face counts equal in {same_count}, boxes equal in {same_boxes}; "
      f"max score diff {max_ds:.2e}; {cs}")
for x in bad[:20]:
    print("  ", *x)
