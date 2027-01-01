"""Immich-compatible ML front: OCR (PP-OCRv6 medium), CLIP image embeddings (nllb-clip-large-siglip__v1) and facial
recognition (antelopev2) on the native immich_v100 library, everything else proxied to Immich ML.

Listens where Immich expects its ML service (default 0.0.0.0:3003). In a /predict request, an "ocr" entry using
PP-OCRv6_medium, a "clip" visual entry using nllb-clip-large-siglip__v1 and a "facial-recognition" entry (detection +
recognition) using antelopev2 (including color-managed JPEG, PNG and JPEG XL) are answered locally; other entries (text queries, other
models) are forwarded unchanged to the upstream Immich ML (IV100_UPSTREAM, required: the Immich ML Immich uses), and mixed
requests are split and merged. A task whose image the GPU path does not handle (a format Pillow decodes differently,
see the README) goes to the upstream on its own; failures send the whole request there.

Environment: IV100_PRECISION 0 exact (default) / 1 balanced (FP16 recognition) / 2 fast, IV100_WORKERS (OCR handles,
0 = proxy OCR too), IV100_CLIP_WORKERS (default 4), IV100_FACE_WORKERS (default 2). Zero disables a task.
IV100_MODEL_CACHE or MACHINE_LEARNING_CACHE_FOLDER points at the official cache; MACHINE_LEARNING_MODEL_REVISION
defaults to v2. Without a cache path CLIP and faces default to off unless their exported models are present.

IV100_UPSTREAM, IV100_HOST, IV100_PORT, IV100_CUDA_PATH (CUDA 12.9 root; default CUDA_PATH_V12_9, then CUDA_PATH).

Layout: bin/ holds the shared library, tools/ the model preparer, and models/ the native caches. On Linux, CUDA, cuDNN and OpenCV use the system library search path.
"""
import asyncio
import ctypes
import json
import logging
import os
import queue
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
import orjson
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from starlette.datastructures import FormData
from starlette.formparsers import MultiPartException, MultiPartParser

from iv100_color import RGB, decode_srgb, needs_decode

ROOT = Path(__file__).resolve().parent
MODEL_CACHE = os.environ.get("IV100_MODEL_CACHE") or os.environ.get("MACHINE_LEARNING_CACHE_FOLDER")
REVISION = os.environ.get("MACHINE_LEARNING_MODEL_REVISION", "v2")

UPSTREAM = os.environ.get("IV100_UPSTREAM", "").rstrip("/")
PRECISION = int(os.environ.get("IV100_PRECISION", "0"))
WORKERS = int(os.environ.get("IV100_WORKERS", "2"))
MODEL = "PP-OCRv6_medium"
CLIP_MODEL = "nllb-clip-large-siglip__v1"
CLIP_DIM = 1152
CLIP_WORKERS = int(os.environ.get("IV100_CLIP_WORKERS", "4" if MODEL_CACHE or (ROOT / "models" / "clipv.json").exists() else "0"))
FACE_MODEL = "antelopev2"
FACE_RECORD, FACE_DIM = 527, 512  # IV100_FACE_RECORD: box (4), score, landmarks (10), embedding (512)
FACE_WORKERS = int(os.environ.get("IV100_FACE_WORKERS", "2" if MODEL_CACHE or (ROOT / "models" / "facedet.json").exists() else "0"))
CUDA_ROOT = os.environ.get("IV100_CUDA_PATH") or os.environ.get("CUDA_PATH_V12_9") or os.environ.get("CUDA_PATH")

log = logging.getLogger("immich-v100")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per proxied request otherwise

if not UPSTREAM:
    raise SystemExit("IV100_UPSTREAM is not set: point it at the Immich ML that answers everything else (e.g. http://<immich-server>:3003)")
library = ROOT / "bin" / ("immich_v100.dll" if os.name == "nt" else "libimmich_v100.so")
if not library.is_file():
    raise SystemExit(f"{library} not found: run this file from a deployed service directory (see the README)")
if os.name == "nt":
    if not CUDA_ROOT or not (Path(CUDA_ROOT) / "bin").is_dir():
        raise SystemExit("CUDA 12.9 not found: set IV100_CUDA_PATH (or CUDA_PATH) to the toolkit root")
    # cuDNN loads its sub-libraries with plain LoadLibrary, which only searches PATH.
    dll_dirs = [str(library.parent), str(Path(CUDA_ROOT) / "bin")]
    os.environ["PATH"] = os.pathsep.join([*dll_dirs, os.environ.get("PATH", "")])
    dll_handles = [os.add_dll_directory(d) for d in dll_dirs]
else:
    # Use the same ILP64 implementation as NumPy for OCR crops and face alignment.
    numpy_libs = Path(np.__file__).resolve().parents[1] / "numpy.libs"
    blas = next(numpy_libs.glob("libscipy_openblas64_*.so*"), None)
    if blas:
        os.environ.setdefault("IV100_LAPACK_DLL", str(blas))
lib = ctypes.CDLL(str(library))
lib.iv100_create.restype = ctypes.c_void_p
lib.iv100_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
lib.iv100_run.restype = ctypes.c_int
lib.iv100_run.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_float, ctypes.c_float,
                          ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
lib.iv100_free.argtypes = [ctypes.c_void_p]
lib.iv100_destroy.argtypes = [ctypes.c_void_p]
lib.iv100_solver.restype = ctypes.c_char_p
lib.iv100_clip_create_ex.restype = ctypes.c_void_p
lib.iv100_clip_create_ex.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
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

# Match the C ABI: the three RGB calls share the same leading handle, bytes, size and dimensions.
_rgb_args = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
lib.iv100_run_rgb.restype = ctypes.c_int
lib.iv100_run_rgb.argtypes = _rgb_args + [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_void_p),
                                         ctypes.POINTER(ctypes.c_size_t)]
lib.iv100_clip_run_rgb.restype = ctypes.c_int
lib.iv100_clip_run_rgb.argtypes = _rgb_args + [ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.c_int]
lib.iv100_face_run_rgb.restype = ctypes.c_int
lib.iv100_face_run_rgb.argtypes = _rgb_args + [ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                                              ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_int]

# Bound live decoded images, including those waiting for a free native handle.
color_slots = asyncio.Semaphore(max(1, WORKERS, CLIP_WORKERS, FACE_WORKERS))
handles: "queue.Queue[int]" = queue.Queue()
# Slot zero owns an extra latency plan when several streams are enabled. Queue priority lets an
# idle service pick it without waiting for more requests. Each slot runs at most one plan at a time.
clip_handles: "queue.PriorityQueue[tuple[int, int, int]]" = queue.PriorityQueue()
face_handles: "queue.Queue[int]" = queue.Queue()
client: httpx.AsyncClient


def run_ocr(data: bytes | RGB, max_res: int, det_min: float, rec_min: float):
    """Immich ML's JSON for the OCR entry, or None if the image is not handled here."""
    h = handles.get()
    try:
        out = ctypes.c_void_p()
        n = ctypes.c_size_t()
        args = (max_res, det_min, rec_min, ctypes.byref(out), ctypes.byref(n))
        if isinstance(data, RGB):
            rc = lib.iv100_run_rgb(h, data.pixels, len(data.pixels), data.width, data.height, *args)
        else:
            rc = lib.iv100_run(h, data, len(data), *args)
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


def run_clip(data: bytes | RGB):
    """(embedding string as Immich serializes it, width, height), or None if the image is not handled here."""
    slot, h, solo = clip_handles.get()
    try:
        # Queue depth is only a scheduling hint. Both plans are exclusively owned by this slot.
        handle = solo if solo and clip_handles.qsize() == CLIP_WORKERS - 1 else h
        out = (ctypes.c_float * CLIP_DIM)()
        w, ht = ctypes.c_int(), ctypes.c_int()
        err = ctypes.create_string_buffer(1024)
        if isinstance(data, RGB):
            w.value, ht.value = data.width, data.height
            rc = lib.iv100_clip_run_rgb(handle, data.pixels, len(data.pixels), data.width, data.height, out, err, len(err))
        else:
            rc = lib.iv100_clip_run(handle, data, len(data), out, ctypes.byref(w), ctypes.byref(ht), err, len(err))
    finally:
        clip_handles.put((slot, h, solo))
    if rc == 1:
        return None
    if rc:
        raise RuntimeError(err.value.decode("utf-8", "replace"))
    emb = np.frombuffer(out, dtype=np.float32).copy()
    return orjson.dumps(emb, option=orjson.OPT_SERIALIZE_NUMPY).decode(), w.value, ht.value


def run_face(data: bytes | RGB, min_score: float):
    """(faces as FaceRecognizer.postprocess builds them, width, height), or None if the image is not handled here."""
    h = face_handles.get()
    try:
        out = ctypes.c_void_p()
        n, w, ht = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        err = ctypes.create_string_buffer(1024)
        args = (min_score, 1, ctypes.byref(out), ctypes.byref(n))
        if isinstance(data, RGB):
            w.value, ht.value = data.width, data.height
            rc = lib.iv100_face_run_rgb(h, data.pixels, len(data.pixels), data.width, data.height, *args, err, len(err))
        else:
            rc = lib.iv100_face_run(h, data, len(data), *args, ctypes.byref(w), ctypes.byref(ht), err, len(err))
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


def model_directories() -> dict[str, str]:
    models = ROOT / "models"
    tasks = {"ocr": (MODEL, WORKERS), "clip": (CLIP_MODEL, CLIP_WORKERS),
             "facial-recognition": (FACE_MODEL, FACE_WORKERS)}
    enabled = {task: model for task, (model, workers) in tasks.items() if workers > 0}
    if not MODEL_CACHE or not enabled:
        return {task: str(models) for task in enabled}

    tools = ROOT / "tools"
    if not tools.is_dir():  # running service/app.py in the source tree
        tools = ROOT.parent / "tools"
    log.info("Loading official models (revision %s)", REVISION)
    command = [sys.executable, "-B", str(tools / "prepare_models.py"),
               MODEL_CACHE, str(models / "compiled"), REVISION, json.dumps(enabled)]
    paths = json.loads(subprocess.check_output(command))
    # Keep GPU-specific tuning data outside the content-addressed model directories.
    os.environ.setdefault("IV100_ALGO_CACHE", str(models / "cudnn_algos.txt"))
    return paths


@asynccontextmanager
async def lifespan(app: FastAPI):
    global client
    paths = model_directories()
    err = ctypes.create_string_buffer(2048)
    for _ in range(WORKERS):
        h = lib.iv100_create(paths["ocr"].encode(), PRECISION, err, len(err))
        if not h:
            raise RuntimeError("iv100_create failed: " + err.value.decode("utf-8", "replace"))
        handles.put(h)

    def create_clip(parallel: bool) -> int:
        handle = lib.iv100_clip_create_ex(paths["clip"].encode(), int(parallel), err, len(err))
        if not handle:
            raise RuntimeError("iv100_clip_create_ex failed: " + err.value.decode("utf-8", "replace"))
        return handle

    parallel_clip = CLIP_WORKERS > 1 and os.environ.get("IV100_GEMM_PREC", "4") == "4"
    for slot in range(CLIP_WORKERS):
        h = create_clip(parallel_clip)
        try:
            solo = create_clip(False) if slot == 0 and parallel_clip else 0
        except Exception:
            lib.iv100_clip_destroy(h)
            raise
        clip_handles.put((slot, h, solo))

    for _ in range(FACE_WORKERS):
        h = lib.iv100_face_create(paths["facial-recognition"].encode(), err, len(err))
        if not h:
            raise RuntimeError("iv100_face_create failed: " + err.value.decode("utf-8", "replace"))
        face_handles.put(h)
    client = httpx.AsyncClient(timeout=httpx.Timeout(600.0))
    log.info(f"immich-v100 ready: {WORKERS} OCR handle(s), {CLIP_WORKERS} CLIP handle(s), {FACE_WORKERS} face handle(s), OCR precision {PRECISION}, "
             f"crop solver {Path(lib.iv100_solver().decode(errors='replace')).name}")
    yield
    await client.aclose()
    while not handles.empty():
        lib.iv100_destroy(handles.get())
    while not clip_handles.empty():
        _, h, solo = clip_handles.get()
        lib.iv100_clip_destroy(h)
        if solo:
            lib.iv100_clip_destroy(solo)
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
    # Retain the original body for pass-through. For medium-sized uploads avoid also
    # spooling the image part to a temporary file and reading it back on a worker.
    multipart = content_type.partition(";")[0].strip().lower() == "multipart/form-data"
    if multipart and 1024 * 1024 < len(body) <= 8 * 1024 * 1024:
        parser = MultiPartParser(request.headers, request.stream())
        parser.spool_max_size = len(body)
        try:
            form = await parser.parse()
        except MultiPartException as exc:
            raise HTTPException(status_code=400, detail=exc.message) from exc
        try:
            return await predict_form(body, content_type, form)
        finally:
            await form.close()
    async with request.form() as form:
        return await predict_form(body, content_type, form)


async def predict_form(body: bytes, content_type: str, form: FormData) -> Response:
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

    async def dispatch(local_input: bytes | RGB) -> Response:
        t = time.perf_counter()
        if local_clip and not (local_ocr or local_face or others):
            try:
                result = await asyncio.to_thread(run_clip, local_input)
            except Exception as e:
                log.warning("CLIP failed (%s), forwarding to upstream", type(e).__name__)
                result = None
            if result is None:
                return await proxy(body, content_type)
            embedding, width, height = result
            return Response(content=orjson.dumps({"clip": embedding, "imageWidth": width, "imageHeight": height}),
                            media_type="application/json")

        try:
            ocr_json, clip_res, face_res, remote_json = await asyncio.gather(
                asyncio.to_thread(run_ocr, local_input, max_res, det_min, rec_min) if local_ocr else none(),
                asyncio.to_thread(run_clip, local_input) if local_clip else none(),
                asyncio.to_thread(run_face, local_input, face_min) if local_face else none(), remote(others))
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

    if not needs_decode(data):
        return await dispatch(data)
    async with color_slots:
        try:
            converted = await asyncio.to_thread(decode_srgb, data)
        except Exception as exc:
            # Never feed uncorrected pixels to the model on a profile error.
            log.warning("Color conversion failed (%s), forwarding original request", type(exc).__name__)
            return await proxy(body, content_type)
        # All local tasks share one conversion. Remote tasks still receive the original file.
        return await dispatch(converted if converted is not None else data)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("IV100_HOST", "0.0.0.0"), port=int(os.environ.get("IV100_PORT", "3003")), log_level="warning")
