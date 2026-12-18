"""Safe image ingestion, EXIF orientation handling, resolution capping, and RGB normalization."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image, ImageOps, UnidentifiedImageError

import config

# Guard Pillow globally against extreme decompression bombs
Image.MAX_IMAGE_PIXELS = config.MAX_DECOMPRESSION_PIXELS


class ImageLoadError(ValueError):
    """Raised when an uploaded file or URL cannot be safely decoded as an image."""


@dataclass(frozen=True)
class LoadedImage:
    """Container holding the working RGB image, original bytes, and original dimensions."""

    image: Image.Image
    raw_bytes: bytes
    source_label: str
    detected_format: str
    original_size: tuple[int, int] | None = None


def cap_image_max_side(image: Image.Image, max_side: int) -> Image.Image:
    """Downscale image in-place copy if longest side exceeds `max_side`, preserving metadata."""
    if max_side <= 0 or max(image.size) <= max_side:
        return image

    orig_format = getattr(image, "format", None)
    orig_info = dict(getattr(image, "info", {}) or {})
    orig_quant = getattr(image, "quantization", None)

    resized = image.copy()
    resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    if orig_format:
        resized.format = orig_format
    for key, value in orig_info.items():
        if key not in ("transparency", "icc_profile"):
            resized.info[key] = value
    if orig_quant:
        resized.quantization = orig_quant
    return resized


def _preserve_metadata(
    src: Image.Image,
    dst: Image.Image,
    *,
    orig_format: str | None = None,
    orig_info: dict | None = None,
    orig_quant: Any = None,
) -> Image.Image:
    """Re-attach non-conflicting format, info, and JPEG quantization metadata to `dst`."""
    fmt = orig_format if orig_format is not None else getattr(src, "format", None)
    info = orig_info if orig_info is not None else dict(getattr(src, "info", {}) or {})
    quant = orig_quant if orig_quant is not None else getattr(src, "quantization", None)

    if fmt:
        dst.format = fmt
    for key, value in info.items():
        if key not in ("transparency", "icc_profile"):
            dst.info[key] = value
    if quant:
        dst.quantization = quant
    return dst


def normalize_image(image: Image.Image) -> Image.Image:
    """Normalize animated first-frame, EXIF orientation, alpha, CMYK, palette, and grayscale to RGB.

    - Composites RGBA/LA/PA/transparent-P over neutral gray `(128, 128, 128)`.
    - Preserves non-conflicting metadata (`format`, `info`, JPEG `quantization`).
    """
    if image is None:
        raise ImageLoadError("Received empty image object.")

    # Pin animated GIF/WEBP inputs to their first frame
    if getattr(image, "is_animated", False):
        try:
            image.seek(0)
        except Exception:
            pass

    orig_format = getattr(image, "format", None)
    orig_info = dict(getattr(image, "info", {}) or {})
    orig_quant = getattr(image, "quantization", None)

    # Respect EXIF orientation tags before pixel analysis
    try:
        oriented = ImageOps.exif_transpose(image)
    except Exception:
        oriented = image

    mode = oriented.mode
    if mode in ("RGBA", "LA", "PA") or (
        mode == "P" and "transparency" in oriented.info
    ):
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
        composited = Image.alpha_composite(background, rgba)
        rgb = composited.convert("RGB")
    elif mode.startswith("I;16"):
        arr16 = np.asarray(oriented, dtype=np.float32)
        arr8 = np.clip(arr16 / 257.0, 0.0, 255.0).astype(np.uint8)
        rgb = Image.fromarray(arr8, mode="L").convert("RGB")
    elif mode != "RGB":
        rgb = oriented.convert("RGB")
    else:
        rgb = oriented.copy()

    # Preserve non-conflicting metadata; take EXIF from `oriented` so cleared Orientation isn't restored
    merged_info = dict(orig_info)
    if "exif" in getattr(oriented, "info", {}):
        merged_info["exif"] = oriented.info["exif"]
    else:
        merged_info.pop("exif", None)

    return _preserve_metadata(
        oriented,
        rgb,
        orig_format=orig_format,
        orig_info=merged_info,
        orig_quant=orig_quant,
    )


def load_image_from_bytes(
    data: bytes,
    source_label: str = "Uploaded Image",
    *,
    max_working_side: int | None = None,
) -> LoadedImage:
    """Validate and decode raw image bytes into an aspect-capped working RGB image."""
    if not data:
        raise ImageLoadError("The provided image file is empty.")

    if len(data) > config.MAX_IMAGE_SIZE_BYTES:
        raise ImageLoadError(
            f"Image exceeds maximum allowed size of {config.MAX_IMAGE_SIZE_MB} MB."
        )

    # First pass: structural validation & decompression-bomb check before pixel allocation
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                detected_format = (probe.format or "UNKNOWN").upper()
                if probe.width * probe.height > config.MAX_DECOMPRESSION_PIXELS:
                    raise ImageLoadError(
                        "Image pixel count exceeds safe memory decoding limits."
                    )
                probe.verify()
    except ImageLoadError:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ImageLoadError(
            f"Image exceeds safe pixel decompression limits: {exc}"
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageLoadError(f"Unsupported or corrupted image file: {exc}") from exc

    if detected_format not in ("JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF"):
        raise ImageLoadError(f"Unsupported image format: {detected_format}.")

    # Second pass: full pixel decode (first frame + EXIF transpose), RGB normalization, and size cap
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as img:
                if getattr(img, "is_animated", False):
                    img.seek(0)
                img.load()
                if img.width <= 0 or img.height <= 0:
                    raise ImageLoadError("Image has invalid zero dimensions.")
                orig_format = getattr(img, "format", None)
                orig_info = dict(getattr(img, "info", {}) or {})
                orig_quant = getattr(img, "quantization", None)
                try:
                    transposed = ImageOps.exif_transpose(img)
                except Exception:
                    transposed = img
                merged_info = dict(orig_info)
                if "exif" in getattr(transposed, "info", {}):
                    merged_info["exif"] = transposed.info["exif"]
                else:
                    merged_info.pop("exif", None)
                _preserve_metadata(
                    img,
                    transposed,
                    orig_format=orig_format,
                    orig_info=merged_info,
                    orig_quant=orig_quant,
                )
                normalized = normalize_image(transposed)
    except ImageLoadError:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ImageLoadError(
            f"Image exceeds safe pixel decompression limits: {exc}"
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(f"Failed to decode image pixels: {exc}") from exc

    orig_size = normalized.size
    working_cap = (
        config.get_working_max_side() if max_working_side is None else max_working_side
    )
    if max(orig_size) > working_cap:
        normalized = cap_image_max_side(normalized, working_cap)
    normalized.info["_original_size"] = orig_size

    return LoadedImage(
        image=normalized,
        raw_bytes=data,
        source_label=source_label,
        detected_format=detected_format,
        original_size=orig_size,
    )


def load_image_from_url(
    url: str,
    timeout: int = config.URL_TIMEOUT_SECONDS,
) -> LoadedImage:
    """Safely download and validate an image from an HTTP/HTTPS URL."""
    cleaned_url = (url or "").strip()
    if not cleaned_url:
        raise ImageLoadError("Please enter a valid image URL.")

    parsed = urlparse(cleaned_url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ImageLoadError("Only valid http:// and https:// image URLs are supported.")

    headers = {
        "User-Agent": (
            "AIMediaForensicsStudio/1.0 (+https://localhost; forensic-image-fetch)"
        ),
        "Accept": "image/avif,image/webp,image/png,image/jpeg,image/*;q=0.8,*/*;q=0.5",
    }

    try:
        with requests.get(
            cleaned_url,
            headers=headers,
            timeout=timeout,
            stream=True,
        ) as response:
            response.raise_for_status()

            content_type = (response.headers.get("Content-Type") or "").lower()
            if content_type and not (
                content_type.startswith("image/")
                or "octet-stream" in content_type
            ):
                raise ImageLoadError(
                    f"URL did not return an image (Content-Type: {content_type})."
                )

            content_length = response.headers.get("Content-Length")
            if content_length and content_length.isdigit():
                if int(content_length) > config.MAX_IMAGE_SIZE_BYTES:
                    raise ImageLoadError(
                        f"Remote image exceeds {config.MAX_IMAGE_SIZE_MB} MB limit."
                    )

            chunks: list[bytes] = []
            total_bytes = 0
            for chunk in response.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > config.MAX_IMAGE_SIZE_BYTES:
                    raise ImageLoadError(
                        f"Remote image exceeds {config.MAX_IMAGE_SIZE_MB} MB limit."
                    )
                chunks.append(chunk)

            raw_bytes = b"".join(chunks)
    except ImageLoadError:
        raise
    except requests.Timeout as exc:
        raise ImageLoadError(
            f"Timed out after {timeout}s while fetching image URL."
        ) from exc
    except requests.RequestException as exc:
        raise ImageLoadError(f"Could not download image from URL: {exc}") from exc

    short_label = parsed.path.rsplit("/", 1)[-1] or parsed.netloc
    return load_image_from_bytes(raw_bytes, source_label=f"URL: {short_label}")
