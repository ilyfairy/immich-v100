"""Check the running V100 service against the official Immich ML color transform.

Run with the matching Immich ML Python environment. Use an isolated V100 instance
with an unreachable upstream to also check that inference stays local.
"""

import argparse
from io import BytesIO
from pathlib import Path

import httpx
from immich_ml.models.transforms import decode_pil

from http_check import CLIP, FACES, OCR, post


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Include images with non-sRGB ICC profiles")
    parser.add_argument("--front", required=True, help="immich-v100 base URL")
    args = parser.parse_args()
    url = args.front.rstrip("/")
    entries = {**CLIP, **FACES, **OCR}
    count = 0
    with httpx.Client(timeout=180, trust_env=False) as client:
        for path in sorted(args.images.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".jpeg", ".jpg", ".png", ".jxl", ".webp"}:
                continue
            data = path.read_bytes()
            # Use an untagged, lossless reference. Both requests run on the same GPU
            # so differences between inference engines cannot mask a color error.
            image = decode_pil(data)
            reference = BytesIO()
            image.save(reference, "PNG", icc_profile=None, exif=b"")
            expected, _ = post(client, url, entries, data=reference.getvalue())
            actual, _ = post(client, url, entries, data=data)
            keys = set(entries) | {"imageWidth", "imageHeight"}
            if set(actual) != keys or actual != expected:
                diff = sorted(key for key in keys if key not in actual or actual[key] != expected.get(key))
                raise SystemExit(f"{path.name}: unexpected response or differences in {diff}")
            count += 1
    if not count:
        parser.error("No supported images found")
    print(f"{count} images matched the official sRGB input for CLIP, OCR and faces")


if __name__ == "__main__":
    main()
