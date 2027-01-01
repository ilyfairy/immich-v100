"""End-to-end check against Immich's own output: e2e.py <set> [--res N] [--repeat N]
Runs the built OCR tool on testdata/<set>/, compares with testdata/ref/<set>.json: per image exact text-list equality,
line-level matches (multiset), detection box count / max coordinate difference."""
import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--res", type=int, default=736)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--show", type=int, default=5)
    ap.add_argument("--extra", nargs="*", default=[])
    args = ap.parse_args()
    out = root / "out" / f"e2e_{args.set}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [root / "run.cmd", "ocr"] if sys.platform == "win32" else [root / "build" / "ocr"]
    r = subprocess.run([*command, str(root / "models"), str(out), str(root / "testdata" / args.set),
                        "--res", str(args.res), "--repeat", str(args.repeat)] + [f"--{e}" for e in args.extra], capture_output=True, text=True, encoding="utf-8")
    print(r.stdout.strip())
    if r.returncode:
        print(r.stderr)
        sys.exit(1)
    got = json.loads(out.read_text(encoding="utf-8"))["images"]
    ref = json.loads((root / "testdata" / "ref" / f"{args.set}.json").read_text(encoding="utf-8"))["images"]
    exact = boxes_same = 0
    ref_lines = got_lines = matched = 0
    max_box = 0.0
    diffs = []
    for name, rv in ref.items():
        gv = got.get(name)
        if gv is None:
            diffs.append((name, "missing"))
            continue
        if gv["texts"] == rv["texts"]:
            exact += 1
        else:
            diffs.append((name, rv["texts"], gv["texts"]))
        c1, c2 = collections.Counter(rv["texts"]), collections.Counter(gv["texts"])
        ref_lines += sum(c1.values())
        got_lines += sum(c2.values())
        matched += sum((c1 & c2).values())
        rb, gb = rv["det_boxes"], gv["det_boxes"]
        if len(rb) == len(gb):
            d = max((abs(a - b) for p, q in zip(rb, gb) for pa, qa in zip(p, q) for a, b in zip(pa, qa)), default=0.0)
            max_box = max(max_box, d)
            boxes_same += d == 0
    n = len(ref)
    print(f"{args.set}: images with identical text {exact}/{n}; lines matched {matched}/{ref_lines} (ours {got_lines}); "
          f"images with identical boxes {boxes_same}/{n}; max box diff (same count) {max_box:.1f}px")
    for d in diffs[: args.show]:
        if len(d) == 3:
            only_ref = list((collections.Counter(d[1]) - collections.Counter(d[2])).elements())
            only_got = list((collections.Counter(d[2]) - collections.Counter(d[1])).elements())
            print(f"  {d[0]}: ref-only {only_ref[:4]}  ours-only {only_got[:4]}")
        else:
            print("  ", d)


if __name__ == "__main__":
    main()
