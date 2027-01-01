"""Compare CLIP visual latency and throughput on two Immich ML endpoints, alternating their order."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from http_check import CLIP, post


def measure(client, url, images, workers, serial, concurrent):
    def predict(index):
        result, elapsed = post(client, url, CLIP, data=images[index % len(images)])
        return result["clip"], elapsed

    vectors = np.array([json.loads(predict(i)[0]) for i in range(len(images))], dtype=np.float64)
    if vectors.shape != (len(images), 1152) or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid CLIP embeddings from {url}")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError(f"Zero CLIP embedding from {url}")

    latency = [predict(i)[1] for i in range(serial)]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(predict, range(2 * workers)))
        start = time.perf_counter()
        for _ in pool.map(predict, range(concurrent)):
            pass
        duration = time.perf_counter() - start
    return vectors / norms, latency, duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Directory of JPEG and PNG samples")
    parser.add_argument("--front", required=True, help="immich-v100 URL")
    parser.add_argument("--immich", required=True, help="Reference Immich ML URL")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--serial", type=int, default=48)
    parser.add_argument("--concurrent", type=int, default=96)
    args = parser.parse_args()
    if min(args.workers, args.serial, args.concurrent) < 1:
        parser.error("Worker and request counts must be positive")
    images = [p.read_bytes() for p in sorted(args.images.iterdir())
              if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not images:
        parser.error("No JPEG or PNG samples")
    urls = {"immich-v100": args.front.rstrip("/"), "Immich ML": args.immich.rstrip("/")}
    samples = {name: [] for name in urls}
    similarities = []
    with httpx.Client(timeout=300, trust_env=False) as client:
        for order in (list(urls), list(reversed(urls))):
            vectors = []
            for name in order:
                emb, latency, duration = measure(client, urls[name], images, args.workers, args.serial, args.concurrent)
                samples[name].append((latency, duration))
                vectors.append(emb)
            similarities.extend(np.sum(vectors[0] * vectors[1], axis=1))
    print(f"{len(images)} images, {args.workers} concurrent requests, two rounds")
    for name, runs in samples.items():
        p50, p95 = np.percentile([latency for times, _ in runs for latency in times], [50, 95])
        rate = len(runs) * args.concurrent / sum(seconds for _, seconds in runs)
        print(f"{name}: serial P50/P95 {p50:.2f}/{p95:.2f} ms, throughput {rate:.2f} images/s")
    print(f"Minimum cosine similarity between endpoints: {min(similarities):.9f}")


if __name__ == "__main__":
    main()
