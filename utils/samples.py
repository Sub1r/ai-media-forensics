"""Built-in 1-Click Demo Mode sample generators for offline portfolio testing."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, PngImagePlugin

from utils.image_loader import LoadedImage, load_image_from_bytes

_ASSETS_CAMERA_SAMPLE = Path(__file__).resolve().parent.parent / "assets" / "demo_camera.jpg"


@dataclass(frozen=True)
class DemoSampleSpec:
    """Metadata describing one built-in 1-Click Demo Mode case."""

    key: str
    title: str
    badge: str
    description: str
    expected_focus: str


DEMO_SAMPLE_SPECS: tuple[DemoSampleSpec, ...] = (
    DemoSampleSpec(
        key="camera_photo",
        title="Camera Capture (EXIF)",
        badge="High Reliability • Provenance",
        description=(
            "960x1200 public-domain outdoor photograph with natural lens optics, authentic grain, "
            "and EXIF camera metadata (Nikon D750, f/8.0, 1/400s, ISO 100)."
        ),
        expected_focus="Demonstrates clean EXIF provenance, calm FFT/noise floor, and uniform ELA.",
    ),
    DemoSampleSpec(
        key="compressed_thumbnail",
        title="Compressed Social Thumbnail",
        badge="Low Reliability • Guardrail",
        description=(
            "192x144 low-resolution image aggressively re-encoded at JPEG quality 28 with "
            "metadata stripped, mimicking heavy social-media re-compression."
        ),
        expected_focus="Triggers the Reliability Guardrail Banner and Inconclusive safeguard.",
    ),
    DemoSampleSpec(
        key="ai_artifact_sample",
        title="Synthetic AI-Artifact Sample",
        badge="AI Signals • FFT & ELA Proof",
        description=(
            "768x512 synthetic render featuring hyper-smooth diffusion lighting, periodic "
            "upsampling checkerboard harmonics, a spliced ELA region, and embedded SDXL metadata."
        ),
        expected_focus="Highlights FFT grid peaks, localized ELA hotspot, and provenance signature.",
    ),
)


def _fractal_noise(h: int, w: int, seed: int) -> np.ndarray:
    """Generate smooth multi-octave 2D noise in [0, 1] using deterministic RNG."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    weight_sum = 0.0
    for octave, grid_div in enumerate((64, 32, 16, 8, 4)):
        gh = max(2, h // grid_div)
        gw = max(2, w // grid_div)
        coarse = rng.random((gh, gw), dtype=np.float32)
        up = Image.fromarray((coarse * 255.0).astype(np.uint8), mode="L").resize(
            (w, h), Image.Resampling.BICUBIC
        )
        weight = 0.5 ** octave
        acc += (np.asarray(up, dtype=np.float32) / 255.0) * weight
        weight_sum += weight
    return np.clip(acc / max(weight_sum, 1e-6), 0.0, 1.0)


def _build_camera_photo_bytes() -> bytes:
    """Return bundled public-domain camera JPEG with EXIF, with procedural fallback."""
    if _ASSETS_CAMERA_SAMPLE.exists():
        return _ASSETS_CAMERA_SAMPLE.read_bytes()

    w, h = 768, 512
    rng = np.random.default_rng(42)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / h
    xn = xx / w

    clouds = _fractal_noise(h, w, seed=101)
    terrain_tex = _fractal_noise(h, w, seed=202)
    foliage_tex = _fractal_noise(h, w, seed=303)

    img = np.zeros((h, w, 3), dtype=np.float32)

    # Golden-hour sky with soft atmospheric scattering and clouds
    sky_r = 120.0 + 95.0 * np.power(yn, 0.7) + 32.0 * clouds
    sky_g = 152.0 + 62.0 * np.power(yn, 0.8) + 26.0 * clouds
    sky_b = 205.0 - 38.0 * yn + 18.0 * clouds
    img[:, :, 0] = sky_r
    img[:, :, 1] = sky_g
    img[:, :, 2] = sky_b

    # Distant atmospheric mountain ridge
    ridge1 = 0.44 + 0.07 * np.sin(xn * 6.5 + 0.4) + 0.04 * (terrain_tex - 0.5)
    m1_mask = yn > ridge1
    img[m1_mask, 0] = 88.0 + 28.0 * terrain_tex[m1_mask]
    img[m1_mask, 1] = 104.0 + 30.0 * terrain_tex[m1_mask]
    img[m1_mask, 2] = 128.0 + 24.0 * terrain_tex[m1_mask]

    # Midground sunlit hillside & natural organic foliage variation
    ridge2 = 0.58 + 0.05 * np.cos(xn * 9.0 - 0.8) + 0.05 * (foliage_tex - 0.5)
    m2_mask = yn > ridge2
    sun_shade = 0.75 + 0.45 * np.clip(np.sin(xn * 5.0 + terrain_tex * 2.0), -0.4, 0.7)
    img[m2_mask, 0] = (54.0 + 52.0 * foliage_tex[m2_mask]) * sun_shade[m2_mask]
    img[m2_mask, 1] = (82.0 + 64.0 * foliage_tex[m2_mask]) * sun_shade[m2_mask]
    img[m2_mask, 2] = (44.0 + 30.0 * terrain_tex[m2_mask]) * sun_shade[m2_mask]

    # Subtle optical vignette + ISO sensor micro-grain (natural 1/f noise floor)
    dist = np.sqrt((xn - 0.5) ** 2 + (yn - 0.45) ** 2)
    vignette = 1.0 - 0.22 * np.clip(dist, 0.0, 1.0) ** 2
    img *= vignette[..., None]

    # Fine photographic sensor grain
    sensor_noise = rng.normal(0.0, 2.4, size=(h, w, 3)).astype(np.float32)
    img = np.clip(img + sensor_noise, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(img, mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.35))

    # Attach realistic camera EXIF tags
    exif = Image.Exif()
    exif[0x010F] = "FUJIFILM"                     # Make
    exif[0x0110] = "X-T5"                         # Model
    exif[0x0131] = "Digital Camera X-T5 Ver2.10"  # Software
    exif[0x0132] = "2026:08:14 16:42:11"          # DateTime
    exif[0x9003] = "2026:08:14 16:42:11"          # DateTimeOriginal
    exif[0x829A] = (1, 500)                       # ExposureTime 1/500s
    exif[0x829D] = (28, 10)                       # FNumber f/2.8
    exif[0x8827] = 200                            # ISOSpeedRatings
    exif[0x920A] = (35, 1)                        # FocalLength 35mm
    exif[0xA434] = "XF35mmF1.4 R"                 # LensModel

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=93, subsampling=0, exif=exif.tobytes())
    return buf.getvalue()


def _build_compressed_thumbnail_bytes() -> bytes:
    """Create a 192x144 heavily compressed JPEG (Q=28) with no EXIF to trigger guardrails."""
    cam_bytes = _build_camera_photo_bytes()
    with Image.open(io.BytesIO(cam_bytes)) as full_img:
        thumb = full_img.convert("RGB").resize((192, 144), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=28, subsampling=2)
        return buf.getvalue()


def _build_ai_artifact_sample_bytes() -> bytes:
    """Create a 768x512 synthetic PNG with FFT grid harmonics, ELA splice, and SDXL metadata."""
    w, h = 768, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / w
    yn = yy / h

    # Hyper-smooth synthetic neon/studio gradient sphere & backdrop
    cx, cy = 0.50, 0.48
    rad = np.sqrt(((xn - cx) * 1.45) ** 2 + (yn - cy) ** 2)
    glow = np.exp(-rad * 3.2)
    orb = np.clip(1.0 - (rad / 0.30), 0.0, 1.0)

    r = 22.0 + 185.0 * glow + 58.0 * np.sin(xn * 5.2 + yn * 3.1) * (1.0 - orb)
    g = 16.0 + 88.0 * glow + 140.0 * np.power(orb, 0.75)
    b = 62.0 + 190.0 * np.power(glow, 0.65) + 42.0 * np.cos(yn * 4.5)
    canvas = np.stack([r, g, b], axis=-1)

    # First compress backdrop as JPEG Q=72 so unaltered regions have low uniform ELA residual
    backdrop_pil = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    bg_buf = io.BytesIO()
    backdrop_pil.save(bg_buf, format="JPEG", quality=72)
    bg_buf.seek(0)
    with Image.open(bg_buf) as bg_reloaded:
        base_arr = np.asarray(bg_reloaded.convert("RGB"), dtype=np.float32)

    # Inject subtle multi-harmonic periodic upsampling checkerboard artifacts (visible in 2D FFT)
    grid_8 = np.cos(2.0 * np.pi * xx / 8.0) * np.cos(2.0 * np.pi * yy / 8.0)
    grid_12 = np.cos(2.0 * np.pi * xx / 12.0) + np.cos(2.0 * np.pi * yy / 12.0)
    diag = np.cos(2.0 * np.pi * (xx + yy) / 10.0)
    periodic_pattern = (5.5 * grid_8 + 3.2 * grid_12 + 3.5 * diag)[..., None]
    base_arr = np.clip(base_arr + periodic_pattern, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(base_arr, mode="RGB")
    draw = ImageDraw.Draw(pil_img)

    # Paste a freshly synthesized high-detail geometric/neon inpainted region (sharp ELA hotspot)
    rng = np.random.default_rng(77)
    patch_w, patch_h = 200, 180
    py, px = np.mgrid[0:patch_h, 0:patch_w].astype(np.float32)
    rings = 0.5 + 0.5 * np.sin(np.sqrt((px - 100) ** 2 + (py - 90) ** 2) * 0.45)
    fine_tex = rng.normal(0.0, 12.0, size=(patch_h, patch_w, 3)).astype(np.float32)
    patch_arr = np.zeros((patch_h, patch_w, 3), dtype=np.float32)
    patch_arr[:, :, 0] = 210.0 * rings + 45.0
    patch_arr[:, :, 1] = 85.0 + 135.0 * (1.0 - rings)
    patch_arr[:, :, 2] = 235.0 - 95.0 * rings
    patch_img = Image.fromarray(np.clip(patch_arr + fine_tex, 0, 255).astype(np.uint8), mode="RGB")
    pil_img.paste(patch_img, (475, 155))

    # Glossy synthetic highlights on the primary orb
    draw.ellipse((285, 130, 465, 310), outline=(255, 225, 255), width=3)

    # Embed SDXL / ComfyUI generation parameters in PNG text chunk
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Software", "ComfyUI / SDXL-1.0 Synthetic Test Generator")
    meta.add_text(
        "parameters",
        "neon iridescent glass orb in studio mist, ultra smooth lighting\n"
        "Steps: 28, Sampler: DPM++ 2M Karras, CFG scale: 7.0, Model: sd_xl_base_1.0",
    )

    out_buf = io.BytesIO()
    pil_img.save(out_buf, format="PNG", pnginfo=meta)
    return out_buf.getvalue()


def get_demo_sample(key: str) -> LoadedImage:
    """Return a decoded `LoadedImage` for one of the bundled 1-Click Demo Mode samples."""
    builders = {
        "camera_photo": (_build_camera_photo_bytes, "Demo: Camera Capture (EXIF)"),
        "compressed_thumbnail": (
            _build_compressed_thumbnail_bytes,
            "Demo: Compressed Social Thumbnail",
        ),
        "ai_artifact_sample": (
            _build_ai_artifact_sample_bytes,
            "Demo: Synthetic AI-Artifact Sample",
        ),
    }
    if key not in builders:
        raise KeyError(f"Unknown demo sample key: {key!r}")

    builder_fn, label = builders[key]
    raw_bytes = builder_fn()
    return load_image_from_bytes(raw_bytes, source_label=label)
