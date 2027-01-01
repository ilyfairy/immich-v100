# Reference face results from a running Immich ML service (detection + recognition, antelopev2): the exact responses
# Immich would store. python tools/face_reference.py <image dir> <out.json> [url] [min score]
# out.json: {"model": ..., "images": {file name: {"faces": [{"box": [x1, y1, x2, y2], "score": s, "embedding": [...]}],
#            "width": w, "height": h}}}
import json
import sys
from pathlib import Path

import httpx

url = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:3004"
min_score = float(sys.argv[4]) if len(sys.argv) > 4 else 0.7
entries = {"facial-recognition": {"detection": {"modelName": "antelopev2", "options": {"minScore": min_score}},
                                  "recognition": {"modelName": "antelopev2", "options": {}}}}
out = {"model": "antelopev2", "min_score": min_score, "images": {}}
files = sorted(p for p in Path(sys.argv[1]).iterdir()
               if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
if not files:
    sys.exit("No JPEG or PNG images found")
n_faces = 0
with httpx.Client(timeout=600) as c:
    for f in files:
        r = c.post(url + "/predict", data={"entries": json.dumps(entries)}, files={"image": (f.name, f.read_bytes(), "application/octet-stream")})
        r.raise_for_status()
        j = r.json()
        faces = [{"box": [b["boundingBox"][k] for k in ("x1", "y1", "x2", "y2")], "score": b["score"],
                  "embedding": json.loads(b["embedding"]) if isinstance(b["embedding"], str) else b["embedding"]}
                 for b in j["facial-recognition"]]
        n_faces += len(faces)
        out["images"][f.name] = {"faces": faces, "width": j.get("imageWidth"), "height": j.get("imageHeight")}
Path(sys.argv[2]).write_text(json.dumps(out), encoding="utf-8")
with_faces = sum(1 for v in out["images"].values() if v["faces"])
print(f"{len(files)} images, {with_faces} with faces, {n_faces} faces -> {sys.argv[2]}")
