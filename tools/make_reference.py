"""Ground truth for end-to-end checks: run Immich's own OCR code (TextDetector + TextRecognizer, the exact /predict path)
on every image in testdata/<set>/ and write testdata/ref/<set>.json with boxes, texts and scores.

Must run with the Immich ML venv (it imports immich_ml), e.g. (IV100_IMMICH_ML = the Immich ML installation):
  tools\\immich_env.cmd & "%IMMICH_PY%" tools\\make_reference.py <set> 736
"""
import json
import sys
from pathlib import Path

import numpy as np

from immich_ml.models.ocr.detection import TextDetector
from immich_ml.models.ocr.recognition import TextRecognizer
from immich_ml.models.transforms import decode_pil
from immich_ml.schemas import TextDetectionOptions, TextRecognitionOptions

root = Path(__file__).resolve().parent.parent
name, res = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 736
files = sorted((p for p in (root / "testdata" / name).iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
               key=lambda p: (len(p.stem), p.stem))
if not files:
    sys.exit("No JPEG or PNG images found")
det_opt, rec_opt = TextDetectionOptions(max_resolution=res), TextRecognitionOptions()
det = TextDetector.create("PP-OCRv6_medium", det_opt)
rec = TextRecognizer.create("PP-OCRv6_medium", rec_opt)
det.load()
rec.load()
out = {"model": "PP-OCRv6_medium", "max_resolution": res, "images": {}}
for f in files:
    img = decode_pil(f.read_bytes())
    boxes = det.predict(img, options=det_opt)
    raw_boxes = boxes["boxes"].copy()
    r = rec.predict(img, boxes, options=rec_opt)
    out["images"][f.name] = {
        "size": [img.width, img.height],
        "det_boxes": np.asarray(raw_boxes, dtype=float).round(2).tolist(),
        "det_scores": [float(v) for v in np.asarray(boxes["scores"], dtype=np.float32)],  # full float32
        "texts": list(r["text"]),
        "text_scores": [float(v) for v in np.asarray(r["textScore"], dtype=np.float32)],
    }
dst = root / "testdata" / "ref" / f"{name}.json"
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
n_text = sum(len(v["texts"]) for v in out["images"].values())
print(f"{name}: {len(files)} images, {n_text} texts -> {dst}")
