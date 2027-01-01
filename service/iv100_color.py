"""Color management at the ML service boundary, before resizing or normalization."""

from functools import lru_cache
from io import BytesIO
from typing import NamedTuple

from PIL import Image, ImageCms
from pillow_jxl import JpegXLImagePlugin

# Parallelism is managed by the service, not by each JPEG XL decoder.
JpegXLImagePlugin.DECODE_THREADS = 0
_SRGB = ImageCms.createProfile("sRGB")


class RGB(NamedTuple):
    pixels: bytes
    width: int
    height: int


def needs_decode(data: bytes) -> bool:
    """Skip Pillow on ordinary native images. Pillow validates any candidate marker."""
    if data.startswith(b"\xff\xd8"):
        return b"ICC_PROFILE\x00" in data
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return b"iCCP" in data
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return b"ICCP" in data
    # Other containers can carry their own profile or expose one only after decoding.
    return True


def _build(profile: bytes):
    source = ImageCms.getOpenProfile(BytesIO(profile))
    return ImageCms.buildTransformFromOpenProfiles(source, _SRGB, "RGB", "RGB")


# Limit both the number and size of cached profiles. Large profiles are still honored.
_cached_transform = lru_cache(maxsize=16)(_build)


def decode_srgb(data: bytes) -> RGB | None:
    """Return sRGB pixels, or None to keep using the original encoded bytes."""
    with Image.open(BytesIO(data)) as source:
        source.load()
        profile = source.info.get("icc_profile")
        if not profile and source.format != "JXL":
            return None
        image = source if source.mode == "RGB" else source.convert("RGB")
        if profile:
            transform = (_cached_transform if len(profile) <= 1024 * 1024 else _build)(profile)
            ImageCms.applyTransform(image, transform, inPlace=True)
        return RGB(image.tobytes(), image.width, image.height)
