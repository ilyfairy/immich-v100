"""Compare the immich-v100 service (:3003) with Immich ML (:3004) over HTTP on the test images.

python http_check.py <image dir>... [--front URL] [--immich URL] [--repeat N]
Checks OCR-only requests for exact equality (texts, float32 boxes/scores), then a mixed request
(CLIP visual + faces + OCR) and pure pass-through requests, and reports per-request latency.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import httpx
import numpy as np

OCR = {"ocr": {"detection": {"modelName": "PP-OCRv6_medium", "options": {"maxResolution": 736, "minScore": 0.5}},
               "recognition": {"modelName": "PP-OCRv6_medium", "options": {"minScore": 0.9}}}}
CLIP = {"clip": {"visual": {"modelName": "nllb-clip-large-siglip__v1", "options": {}}}}
FACES = {"facial-recognition": {"detection": {"modelName": "antelopev2", "options": {"minScore": 0.7}},
                                "recognition": {"modelName": "antelopev2", "options": {}}}}


def post(c, url, entries, data=None, text=None):
    files = {"image": ("img", data, "application/octet-stream")} if data is not None else None
    form = {"entries": json.dumps(entries)}
    if text is not None:
        form["text"] = text
    t = time.perf_counter()
    r = c.post(url + "/predict", data=form, files=files)
    dt = (time.perf_counter() - t) * 1e3
    r.raise_for_status()
    return r.json(), dt


def ocr_diffs(a, b):
    """{field: max abs difference (or a reason)} for every field that is not bit-identical (float32)."""
    d = {}
    if a["imageWidth"] != b["imageWidth"] or a["imageHeight"] != b["imageHeight"]:
        d["size"] = "image size"
    x, y = a["ocr"], b["ocr"]
    if x["text"] != y["text"]:
        d["text"] = f"{x['text']} vs {y['text']}"
    for k in ("box", "boxScore", "textScore"):
        u, v = np.asarray(x[k], np.float32), np.asarray(y[k], np.float32)
        if u.shape != v.shape:
            d[k] = "count"
        elif not np.array_equal(u, v):
            d[k] = float(np.abs(u - v).max())
    return d


def same_ocr(a, b):
    d = ocr_diffs(a, b)
    return ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items()) or None


def clip_cos(a, b):
    x, y = np.array(json.loads(a), np.float64), np.array(json.loads(b), np.float64)
    return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--front", default="http://127.0.0.1:3003")
    ap.add_argument("--immich", default="http://127.0.0.1:3004")
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()
    imgs = sorted(p for d in a.dirs for p in Path(d).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    c = httpx.Client(timeout=600)
    for _ in range(120):  # the service loads its models first (CLIP: ~30 s)
        try:
            if c.get(a.front + "/ping").text == "pong":
                break
        except httpx.TransportError:
            pass
        time.sleep(1)
    assert c.get(a.front + "/ping").text == "pong" and c.get(a.front + "/").json() == {"message": "Immich ML"}

    bad, t_front, t_immich = 0, [], []
    per_field, worst = {}, {}
    for p in imgs:
        data = p.read_bytes()
        ref, _ = post(c, a.immich, OCR, data)  # warm both
        out, _ = post(c, a.front, OCR, data)
        for _ in range(a.repeat):
            t_immich.append(post(c, a.immich, OCR, data)[1])
            t_front.append(post(c, a.front, OCR, data)[1])
        d = ocr_diffs(out, ref)
        for k, v in d.items():
            per_field[k] = per_field.get(k, 0) + 1
            if isinstance(v, float):
                worst[k] = max(worst.get(k, 0.0), v)
        if set(d) - {"boxScore", "textScore"} or any(not isinstance(v, float) for v in d.values()):
            bad += 1  # text / boxes / counts: a real difference
            print(f"DIFF {p.name}: {same_ocr(out, ref)}")
    n = len(imgs)
    print(f"OCR-only, {n} images: texts + boxes identical on {n - bad}/{n}")
    for k in ("text", "box", "boxScore", "textScore"):
        extra = f" (max abs diff {worst[k]:.3g})" if k in worst else ""
        print(f"  {k:9s} bit-identical on {n - per_field.get(k, 0)}/{n}{extra}")
    print(f"  median latency: immich {statistics.median(t_immich):.1f} ms, immich-v100 {statistics.median(t_front):.1f} ms")

    # CLIP image embeddings: cosine similarity to Immich's (1 - cos <= 1e-6 accepted) and latency
    cos_min, c_front, c_immich, dims_ok = 1.0, [], [], True
    for p in imgs:
        data = p.read_bytes()
        ref, _ = post(c, a.immich, CLIP, data)
        out, _ = post(c, a.front, CLIP, data)
        for _ in range(a.repeat):
            c_immich.append(post(c, a.immich, CLIP, data)[1])
            c_front.append(post(c, a.front, CLIP, data)[1])
        cos_min = min(cos_min, clip_cos(out["clip"], ref["clip"]))
        dims_ok &= (out.get("imageHeight"), out.get("imageWidth")) == (ref.get("imageHeight"), ref.get("imageWidth"))
    clip_bad = 1 - cos_min > 1e-6 or not dims_ok
    print(f"CLIP visual, {n} images: max 1-cos {1 - cos_min:.2e}, image sizes identical {dims_ok}; "
          f"median latency: immich {statistics.median(c_immich):.1f} ms, immich-v100 {statistics.median(c_front):.1f} ms")

    data = imgs[0].read_bytes()
    mixed = {**CLIP, **FACES, **OCR}
    m_out, m_dt = post(c, a.front, mixed, data)
    m_ref, _ = post(c, a.immich, mixed, data)
    keys_ok = sorted(m_out) == sorted(m_ref)
    clip_ok = 1 - clip_cos(m_out["clip"], m_ref["clip"]) <= 1e-6
    faces_ok = len(m_out["facial-recognition"]) == len(m_ref["facial-recognition"])
    print(f"mixed: keys {keys_ok}, clip ok {clip_ok}, faces {len(m_out['facial-recognition'])} ({faces_ok}), "
          f"ocr {same_ocr(m_out, m_ref) or 'identical'}, {m_dt:.0f} ms")
    t_out, _ = post(c, a.front, {"clip": {"textual": {"modelName": "nllb-clip-large-siglip__v1", "options": {"language": "zh-CN"}}}}, text="一只猫")
    t_ref, _ = post(c, a.immich, {"clip": {"textual": {"modelName": "nllb-clip-large-siglip__v1", "options": {"language": "zh-CN"}}}}, text="一只猫")
    print(f"text pass-through identical: {t_out == t_ref}")
    r = c.post(a.front + "/predict", data={"entries": "{bad"})
    print(f"invalid entries -> {r.status_code}")
    return 1 if bad or clip_bad or not clip_ok else 0


if __name__ == "__main__":
    sys.exit(main())
