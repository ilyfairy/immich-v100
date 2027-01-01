"""Prepare local V100 graphs from Immich's shared model cache at service startup.

Run in a subprocess so ONNX and its working memory are released before CUDA starts.
Only the resulting directory map goes to stdout.
"""
import contextlib
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from filelock import FileLock


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fingerprint(source, parts, exporter):
    # Only hash files at the graph level. Provider-specific caches (cuda/, cpu/,
    # etc.), locks and the upstream text encoder are not inputs to these exports.
    files = []
    for part in parts:
        directory = source / part
        if not (directory / "model.onnx").is_file():
            raise FileNotFoundError(f"Missing {source.name}/{part}/model.onnx")
        files.extend(p for p in directory.iterdir()
                     if p.is_file() and not p.name.endswith((".lock", ".incomplete")))
    inputs = {p.relative_to(source).as_posix(): digest(p) for p in files}
    for module in (Path(__file__), Path(__file__).with_name("model_v2.py"), exporter):
        inputs[module.name] = digest(module)
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def cached(directory, outputs):
    try:
        checksums = json.loads((directory / "manifest.json").read_text())
        return set(checksums) == set(outputs) and all(
            digest(directory / name) == checksums[name] for name in outputs
        )
    except (OSError, ValueError, TypeError):
        return False


def prepare(root, source, task, exporter, parts, convert):
    outputs = [name + ext for name in parts.values() for ext in (".json", ".bin")]
    if task == "ocr":
        outputs.append("rec_charset.json")
    parent = root / task
    parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(parent / "prepare.lock")):
        key = fingerprint(source, parts, exporter)
        target = parent / key
        if cached(target, outputs):
            print(f"{task}: cache hit {key[:12]}", flush=True)
            return str(target)

        print(f"{task}: preparing native models", flush=True)
        with tempfile.TemporaryDirectory(dir=parent) as staging:
            tmp = Path(staging) / "models"
            for part, name in parts.items():
                options = {"fixed_hw": (640, 640), "merge_heads": True} if name == "facedet" else {}
                convert(source / part / "model.onnx", name, tmp, **options)
            if fingerprint(source, parts, exporter) != key:
                raise RuntimeError(f"{task} changed during export. Retry with a stable snapshot.")
            checksums = {name: digest(tmp / name) for name in outputs}
            (tmp / "manifest.json").write_text(json.dumps(checksums, indent=2))
            # Replace a damaged generation only after the full replacement is ready.
            if target.exists():
                target.rename(Path(staging) / "damaged")
            tmp.rename(target)
        print(f"{task}: cache ready {key[:12]}", flush=True)
        return str(target)


def main(cache, destination, revision, requested):
    import export
    import export_clip
    import export_face

    if not revision or revision in (".", "..") or Path(revision).name != revision:
        raise ValueError(f"Invalid model revision: {revision!r}")
    definitions = {
        "ocr": (export, {"detection": "det", "recognition": "rec"}),
        "clip": (export_clip, {"visual": "clipv"}),
        "facial-recognition": (export_face, {"detection": "facedet", "recognition": "facerec"}),
    }
    result = {}
    for task, model in requested.items():
        module, parts = definitions[task]
        source = cache / task / model
        if revision != "main":
            source = source / revision
        result[task] = prepare(destination, source, task, Path(module.__file__), parts, module.export)
    return result


if __name__ == "__main__":
    cache, destination, revision, requested = sys.argv[1:]
    with contextlib.redirect_stdout(sys.stderr):
        paths = main(Path(cache).resolve(), Path(destination).resolve(), revision, json.loads(requested))
    print(json.dumps(paths))
