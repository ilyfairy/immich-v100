"""Immich-compatible ML front: OCR (PP-OCRv6 medium), CLIP image embeddings (nllb-clip-large-siglip__v1) and facial
recognition (antelopev2) on immich_v100.dll, everything else proxied to Immich ML.

Listens where Immich expects its ML service (default 0.0.0.0:3003). In a /predict request, an "ocr" entry using
PP-OCRv6_medium, a "clip" visual entry using nllb-clip-large-siglip__v1 and a "facial-recognition" entry (detection +
recognition) using antelopev2 (JPEG and PNG images) are answered by immich_v100.dll; other entries (text queries, other
models) are forwarded unchanged to the upstream Immich ML (IV100_UPSTREAM, required: the Immich ML Immich uses), and mixed
requests are split and merged. A task whose image the GPU path does not handle (a format Pillow decodes differently,
see the README) goes to the upstream on its own; failures send the whole request there.

Environment: IV100_PRECISION 0 exact (default) / 1 balanced (FP16 recognition) / 2 fast, IV100_WORKERS (OCR handles,
0 = proxy OCR too), IV100_CLIP_WORKERS (CLIP handles, 0 = proxy CLIP too; default 1 if models/clipv.json exists: the GPU is the limit, a
second one adds 6% throughput), IV100_FACE_WORKERS (face handles, 0 = proxy faces; default 2 if models/facedet.json
exists: the CPU-side JPEG decoding of one request overlaps the GPU work of the other, +40% throughput, weights shared),
IV100_UPSTREAM, IV100_HOST, IV100_PORT, IV100_CUDA_PATH (CUDA 12.9 root; default CUDA_PATH_V12_9, then CUDA_PATH).

Layout (tools/deploy.ps1 creates it): this file next to bin/ (immich_v100.dll, the OpenCV and cuDNN DLLs, numpy's
OpenBLAS) and models/ (the exported models and the tuning caches).
"""
import asyncio
import ctypes
import json
import logging
import os
import queue
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
import orjson
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

ROOT = Path(__file__).resolve().parent
UPSTREAM = os.environ.get("IV100_UPSTREAM", "").rstrip("/")
PRECISION = int(os.environ.get("IV100_PRECISION", "0"))
WORKERS = int(os.environ.get("IV100_WORKERS", "2"))
MODEL = "PP-OCRv6_medium"
CLIP_MODEL = "nllb-clip-large-siglip__v1"
CLIP_DIM = 1152
CLIP_WORKERS = int(os.environ.get("IV100_CLIP_WORKERS", "1" if (ROOT / "models" / "clipv.json").exists() else "0"))
FACE_MODEL = "antelopev2"
FACE_RECORD, FACE_DIM = 527, 512  # IV100_FACE_RECORD: box (4), score, landmarks (10), embedding (512)
FACE_WORKERS = int(os.environ.get("IV100_FACE_WORKERS", "2" if (ROOT / "models" / "facedet.json").exists() else "0"))
CUDA_ROOT = os.environ.get("IV100_CUDA_PATH") or os.environ.get("CUDA_PATH_V12_9") or os.environ.get("CUDA_PATH")

log = logging.getLogger("immich-v100")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per proxied request otherwise

if not UPSTREAM:
    raise SystemExit("IV100_UPSTREAM is not set: point it at the Immich ML that answers everything else (e.g. http://<immich-server>:3003)")
if not (ROOT / "bin" / "immich_v100.dll").exists():
    raise SystemExit(f"{ROOT / 'bin' / 'immich_v100.dll'} not found: run this file from a deployed service directory (see the README)")
if not CUDA_ROOT or not (Path(CUDA_ROOT) / "bin").is_dir():
    raise SystemExit("CUDA 12.9 not found: set IV100_CUDA_PATH (or CUDA_PATH) to the toolkit root")
CUDA_BIN = str(Path(CUDA_ROOT) / "bin")
# cuDNN loads its sub-libraries (cudnn_graph64_9.dll, ...) with plain LoadLibrary, which only searches PATH
os.environ["PATH"] = os.pathsep.join([str(ROOT / "bin"), CUDA_BIN, os.environ.get("PATH", "")])
os.add_dll_directory(str(ROOT / "bin"))
os.add_dll_directory(CUDA_BIN)
lib = ctypes.CDLL(str(ROOT / "bin" / "immich_v100.dll"))
lib.iv100_create.restype = ctypes.c_void_p
lib.iv100_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
lib.iv100_run.restype = ctypes.c_int
lib.iv100_run.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_float, ctypes.c_float,
                          ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
lib.iv100_free.argtypes = [ctypes.c_void_p]
lib.iv100_destroy.argtypes = [ctypes.c_void_p]
lib.iv100_solver.restype = ctypes.c_char_p
lib.iv100_clip_create.restype = ctypes.c_void_p
lib.iv100_clip_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
lib.iv100_clip_run.restype = ctypes.c_int
lib.iv100_clip_run.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_float),
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_int]
lib.iv100_clip_destroy.argtypes = [ctypes.c_void_p]
lib.iv100_face_create.restype = ctypes.c_void_p
lib.iv100_face_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
lib.iv100_face_run.restype = ctypes.c_int
lib.iv100_face_run.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_int]
lib.iv100_face_destroy.argtypes = [ctypes.c_void_p]

handles: "queue.Queue[int]" = queue.Queue()
clip_handles: "queue.Queue[int]" = queue.Queue()
face_handles: "queue.Queue[int]" = queue.Queue()
client: httpx.AsyncClient


def run_ocr(data: bytes, max_res: int, det_min: float, rec_min: float):
    """Immich ML's JSON for the OCR entry, or None if the image is not handled here."""
    h = handles.get()
    try:
        out = ctypes.c_void_p()
        n = ctypes.c_size_t()
        rc = lib.iv100_run(h, data, len(data), max_res, det_min, rec_min, ctypes.byref(out), ctypes.byref(n))
        try:
            payload = ctypes.string_at(out.value, n.value)
        finally:
            lib.iv100_free(out)
        if rc == 1:
            return None
        if rc:
            raise RuntimeError(payload.decode("utf-8", "replace"))
        return payload
    finally:
        handles.put(h)


def run_clip(data: bytes):
    """(embedding string as Immich serializes it, width, height), or None if the image is not handled here."""
    h = clip_handles.get()
    try:
        out = (ctypes.c_float * CLIP_DIM)()
        w, ht = ctypes.c_int(), ctypes.c_int()
        err = ctypes.create_string_buffer(1024)
        rc = lib.iv100_clip_run(h, data, len(data), out, ctypes.byref(w), ctypes.byref(ht), err, len(err))
    finally:
        clip_handles.put(h)
    if rc == 1:
        return None
    if rc:
        raise RuntimeError(err.value.decode("utf-8", "replace"))
    emb = np.frombuffer(out, dtype=np.float32).copy()
    return orjson.dumps(emb, option=orjson.OPT_SERIALIZE_NUMPY).decode(), w.value, ht.value


def run_face(data: bytes, min_score: float):
    """(faces as FaceRecognizer.postprocess builds them, width, height), or None if the image is not handled here."""
    h = face_handles.get()
    try:
        out = ctypes.c_void_p()
        n, w, ht = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        err = ctypes.create_string_buffer(1024)
        rc = lib.iv100_face_run(h, data, len(data), min_score, 1, ctypes.byref(out), ctypes.byref(n), ctypes.byref(w), ctypes.byref(ht), err, len(err))
        try:
            rec = np.frombuffer(ctypes.string_at(out.value, n.value * FACE_RECORD * 4), dtype=np.float32).reshape(-1, FACE_RECORD) if n.value else None
            rec = rec.copy() if rec is not None else None
        finally:
            if out.value:
                lib.iv100_free(out)
    finally:
        face_handles.put(h)
    if rc == 1:
        return None
    if rc:
        raise RuntimeError(err.value.decode("utf-8", "replace"))
    faces = []
    for r in (rec if rec is not None else []):  # numpy float32 scalars and the embedding string, as Immich returns them
        faces.append({"boundingBox": {"x1": r[0], "y1": r[1], "x2": r[2], "y2": r[3]},
                      "embedding": orjson.dumps(r[15:15 + FACE_DIM], option=orjson.OPT_SERIALIZE_NUMPY).decode(), "score": r[4]})
    return faces, w.value, ht.value


@asynccontextmanager
async def lifespan(app: FastAPI):
    global client
    err = ctypes.create_string_buffer(2048)
    for _ in range(WORKERS):
        h = lib.iv100_create(str(ROOT / "models").encode(), PRECISION, err, len(err))
        if not h:
            raise RuntimeError("iv100_create failed: " + err.value.decode("utf-8", "replace"))
        handles.put(h)
    for _ in range(CLIP_WORKERS):
        h = lib.iv100_clip_create(str(ROOT / "models").encode(), err, len(err))
        if not h:
            raise RuntimeError("iv100_clip_create failed: " + err.value.decode("utf-8", "replace"))
        clip_handles.put(h)
    for _ in range(FACE_WORKERS):
        h = lib.iv100_face_create(str(ROOT / "models").encode(), err, len(err))
        if not h:
            raise RuntimeError("iv100_face_create failed: " + err.value.decode("utf-8", "replace"))
        face_handles.put(h)
    client = httpx.AsyncClient(timeout=httpx.Timeout(600.0))
    log.info(f"immich-v100 ready: {WORKERS} OCR handle(s), {CLIP_WORKERS} CLIP handle(s), {FACE_WORKERS} face handle(s), precision {PRECISION}, "
             f"upstream {UPSTREAM}, crop solver {lib.iv100_solver().decode(errors='replace')}")
    yield
    await client.aclose()
    while not handles.empty():
        lib.iv100_destroy(handles.get())
    while not clip_handles.empty():
        lib.iv100_clip_destroy(clip_handles.get())
    while not face_handles.empty():
        lib.iv100_face_destroy(face_handles.get())


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def root():
    return JSONResponse({"message": "Immich ML"})


@app.get("/ping")
async def ping():
    return PlainTextResponse("pong")


async def upstream(**kwargs) -> httpx.Response:
    # Immich ML may be restarting (with MACHINE_LEARNING_MODEL_TTL it exits after idling and whatever supervises it
    # starts it again): wait for it to come back
    for attempt in range(60):
        try:
            return await client.post(UPSTREAM + "/predict", **kwargs)
        except httpx.ConnectError:
            if attempt == 59:
                raise
            await asyncio.sleep(1)
    raise AssertionError


async def proxy(body: bytes, content_type: str) -> Response:
    r = await upstream(content=body, headers={"content-type": content_type})
    return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))


@app.post("/predict")
async def predict(request: Request):
    body = await request.body()
    content_type = request.headers.get("content-type", "")
    form = await request.form()
    try:
        entries = json.loads(form["entries"])
    except Exception:
        return await proxy(body, content_type)
    image = form.get("image")
    ocr = entries.get("ocr") or {}
    det, recog = ocr.get("detection") or {}, ocr.get("recognition") or {}
    local_ocr = image is not None and WORKERS > 0 and det.get("modelName") == MODEL and recog.get("modelName") == MODEL
    clip = entries.get("clip") or {}
    local_clip = (image is not None and CLIP_WORKERS > 0 and set(clip) == {"visual"}
                  and (clip["visual"] or {}).get("modelName") == CLIP_MODEL)
    face = entries.get("facial-recognition") or {}
    fdet, frec = face.get("detection") or {}, face.get("recognition") or {}
    local_face = (image is not None and FACE_WORKERS > 0 and set(face) == {"detection", "recognition"}
                  and fdet.get("modelName") == FACE_MODEL and frec.get("modelName") == FACE_MODEL)
    if not (local_ocr or local_clip or local_face):
        return await proxy(body, content_type)

    data = await image.read()
    det_opt, rec_opt = det.get("options") or {}, recog.get("options") or {}
    max_res = int(det_opt.get("maxResolution", 736))
    det_min = float(det_opt.get("minScore", 0.5))
    rec_min = float(rec_opt.get("minScore", 0.9))
    face_min = float((fdet.get("options") or {}).get("minScore", 0.7))
    others = {k: v for k, v in entries.items() if v and not (k == "ocr" and local_ocr) and not (k == "clip" and local_clip)
              and not (k == "facial-recognition" and local_face)}

    async def none():
        return None

    async def remote(part):
        if not part:
            return None
        files = {"image": (getattr(image, "filename", None) or "image", data, getattr(image, "content_type", None) or "application/octet-stream")}
        r = await upstream(data={"entries": json.dumps(part)}, files=files)
        r.raise_for_status()
        return r.json()

    t = time.perf_counter()
    try:
        ocr_json, clip_res, face_res, remote_json = await asyncio.gather(
            asyncio.to_thread(run_ocr, data, max_res, det_min, rec_min) if local_ocr else none(),
            asyncio.to_thread(run_clip, data) if local_clip else none(),
            asyncio.to_thread(run_face, data, face_min) if local_face else none(), remote(others))
        # a format the GPU path does not reproduce exactly: only that task goes to Immich ML
        left = {k: entries[k] for k, local, res in (("ocr", local_ocr, ocr_json), ("clip", local_clip, clip_res),
                                                    ("facial-recognition", local_face, face_res)) if local and res is None}
        left_json = await remote(left)
    except Exception as e:  # undecodable image, upstream error, ...: let Immich ML answer the whole request
        log.warning(f"split request failed ({type(e).__name__}: {e}); forwarding it to upstream")
        return await proxy(body, content_type)
    if ocr_json is not None and clip_res is None and face_res is None and remote_json is None and left_json is None:
        log.debug(f"ocr {len(data) / 1e3:.0f} kB in {(time.perf_counter() - t) * 1e3:.0f} ms")
        return Response(content=ocr_json, media_type="application/json")
    merged = json.loads(ocr_json) if ocr_json is not None else {}
    if clip_res is not None:
        merged["clip"] = clip_res[0]
        merged.setdefault("imageHeight", clip_res[2])
        merged.setdefault("imageWidth", clip_res[1])
    if face_res is not None:
        merged["facial-recognition"] = face_res[0]
        merged.setdefault("imageHeight", face_res[2])
        merged.setdefault("imageWidth", face_res[1])
    for part in (remote_json, left_json):
        if part is not None:
            merged.update({k: v for k, v in part.items() if k not in merged or k not in ("imageHeight", "imageWidth")})
    # orjson like Immich ML: numpy float32 scalars (face boxes / scores) as float32
    return Response(content=orjson.dumps(merged, option=orjson.OPT_SERIALIZE_NUMPY), media_type="application/json")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("IV100_HOST", "0.0.0.0"), port=int(os.environ.get("IV100_PORT", "3003")), log_level="warning")
