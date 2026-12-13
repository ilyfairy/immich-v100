# Compare `clip <models> <dir> <prefix>` output (prefix.npy embeddings, prefix.txt names, prefix_in0.npy first input
# [384, 384, 3]) with a reference from tools/clip_reference.py: python tools/clip_compare.py <prefix> <ref.npz>
import sys

import numpy as np

pre, ref = sys.argv[1], np.load(sys.argv[2])
E = np.load(pre + ".npy")
names = open(pre + ".txt", encoding="utf-8").read().splitlines()
idx = {n: i for i, n in enumerate(sorted(k for k in ref.files if k not in ("V", "names")))}
missing = [n for n in names if n not in idx]
if missing:
    sys.exit(f"{len(missing)} images are not in the reference (first: {missing[0]})")
V = ref["V"][[idx[n] for n in names]]
done = np.any(E != 0, axis=1)  # clip.exe leaves the row of an image it does not handle at zero
if not done[0]:
    print(f"input of {names[0]}: not handled by clip.exe")
else:
    in0 = np.load(pre + "_in0.npy").transpose(2, 0, 1)[None]
    r0 = ref[names[0]]
    print(f"input of {names[0]}: identical {np.array_equal(in0, r0)}, max|diff| {np.abs(in0 - r0).max():.3e}, differing {(in0 != r0).sum()}")
E, V = E[done], V[done]
c = np.sum(E.astype(np.float64) * V, 1) / np.linalg.norm(E, axis=1) / np.linalg.norm(V, axis=1)
print(f"{int(done.sum())} images ({int((~done).sum())} not handled), 1-cos vs ORT CUDA FP32: max {(1 - c).max():.2e}, "
      f"median {np.median(1 - c):.2e}; max|diff| {np.abs(E - V).max():.2e}")
