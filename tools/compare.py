"""compare.py <ref.json> <ours.json> [--json diffs.json]
Detailed comparison of an OCR run against Immich's reference: text lines that differ per image (classified as
changed / missing / extra), box and score differences, and the boxes of differing lines
(for looking at the images). Scores are only compared on images whose text list and box count are identical."""
import argparse
import difflib
import json

import numpy as np


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("ours")
    ap.add_argument("--json")
    a = ap.parse_args()
    ref = json.load(open(a.ref, encoding="utf-8"))["images"]
    got = json.load(open(a.ours, encoding="utf-8"))["images"]
    same_text = same_boxes = 0
    n_lines = n_changed = n_missing = n_extra = 0
    tdiff, bdiff = [], []
    examples = []
    for name in sorted(ref):
        r, g = ref[name], got[name]
        n_lines += len(r["texts"])
        if r["texts"] == g["texts"]:
            same_text += 1
        if np.asarray(r["det_boxes"]).shape == np.asarray(g["det_boxes"]).shape and np.allclose(r["det_boxes"], g["det_boxes"]):
            same_boxes += 1
        if r["texts"] == g["texts"] and len(r["det_scores"]) == len(g["det_scores"]):
            for x, y in zip(r["text_scores"], g["text_scores"]):
                tdiff.append(abs(x - y))
            for x, y in zip(r["det_scores"], g["det_scores"]):
                bdiff.append(abs(x - y))
            continue
        if r["texts"] == g["texts"]:
            continue
        # line-level diff in reading order
        sm = difflib.SequenceMatcher(a=r["texts"], b=g["texts"], autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                continue
            rl, gl = r["texts"][i1:i2], g["texts"][j1:j2]
            # pair similar lines as "changed"
            used = set()
            for x in rl:
                best, bj = None, None
                for j, y in enumerate(gl):
                    if j in used:
                        continue
                    d = edit_distance(x, y)
                    if d <= max(2, len(x) // 3) and (best is None or d < best):
                        best, bj = d, j
                if bj is not None:
                    used.add(bj)
                    n_changed += 1
                    examples.append({"image": name, "kind": "changed", "ref": x, "ours": gl[bj]})
                else:
                    n_missing += 1
                    examples.append({"image": name, "kind": "missing", "ref": x})
            for j, y in enumerate(gl):
                if j not in used:
                    n_extra += 1
                    examples.append({"image": name, "kind": "extra", "ours": y})
    n = len(ref)
    print(f"{n} images, {n_lines} reference lines")
    print(f"  identical text lists: {same_text}/{n}, identical boxes: {same_boxes}/{n}")
    print(f"  differing lines: {n_changed} changed, {n_missing} missing, {n_extra} extra")
    if tdiff:
        t, b = np.array(tdiff), np.array(bdiff)
        print(f"  textScore |diff| (images with identical text): median {np.median(t):.2e}, p99 {np.percentile(t, 99):.2e}, max {t.max():.2e}; "
              f"identical {int((t == 0).sum())}/{t.size}")
        print(f"  boxScore  |diff|: median {np.median(b):.2e}, p99 {np.percentile(b, 99):.2e}, max {b.max():.2e}; identical {int((b == 0).sum())}/{b.size}")
    for e in examples[:40]:
        if e["kind"] == "changed":
            print(f"    {e['image']}: changed  {e['ref']!r} -> {e['ours']!r}")
        elif e["kind"] == "missing":
            print(f"    {e['image']}: missing  {e['ref']!r}")
        else:
            print(f"    {e['image']}: extra    {e['ours']!r}")
    if a.json:
        json.dump(examples, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
