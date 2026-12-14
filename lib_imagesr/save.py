"""Save API-direct ImageSR outputs under output/imagesr-upscale/[date]/."""

from __future__ import annotations

import itertools
import logging
import os
import threading

logger = logging.getLogger(__name__)

# Placeholder seed that increments for each API-saved image (process lifetime).
_seed_lock = threading.Lock()
_seed_counter = itertools.count(1)


def next_placeholder_seed() -> int:
    with _seed_lock:
        return next(_seed_counter)


def imagesr_output_root() -> str:
    """``<data>/output/imagesr-upscale`` (or under outdir_samples parent when overridden)."""
    from modules import shared
    from modules.paths_internal import default_output_dir

    override = str(getattr(shared.opts, "outdir_samples", "") or "").strip()
    if override:
        # outdir_samples usually points at a leaf like .../txt2img-images; keep sibling of that tree.
        parent = os.path.dirname(os.path.abspath(override)) or default_output_dir
        return os.path.join(parent, "imagesr-upscale")
    return os.path.join(default_output_dir, "imagesr-upscale")


def should_save_api(explicit: bool | None) -> bool:
    """API ``save`` overrides Settings; omitted → Settings ``imagesr_api_save`` (default True)."""
    if explicit is not None:
        return bool(explicit)
    from modules import shared

    return bool(getattr(shared.opts, "imagesr_api_save", True))


def build_info(*, scale: float, creativity: int, pass_mode: str, dtype_mode: str, width: int, height: int) -> str:
    return (
        f"Kandinsky ImageSR | scale={scale} | creativity={creativity} | "
        f"pass_mode={pass_mode} | dtype={dtype_mode} | Size: {width}x{height}"
    )


def save_api_image(image, *, scale: float, creativity: int, pass_mode: str, dtype_mode: str) -> tuple[str | None, int | None]:
    """Save via Forge ``images.save_image``. Returns (full_path, seed) or (None, None) on failure."""
    from types import SimpleNamespace

    from modules import images, shared

    seed = next_placeholder_seed()
    path = imagesr_output_root()
    info = build_info(
        scale=scale,
        creativity=creativity,
        pass_mode=pass_mode,
        dtype_mode=dtype_mode,
        width=image.width,
        height=image.height,
    )
    # Minimal stub so FilenameGenerator patterns that touch ``p`` do not crash.
    p = SimpleNamespace(
        seed=seed,
        all_seeds=[seed],
        batch_size=1,
        batch_index=0,
        iteration=0,
        n_iter=1,
        steps=1,
        cfg_scale=1.0,
        distilled_cfg_scale=1.0,
        styles=[],
        sampler_name="",
        prompt="Kandinsky ImageSR",
        negative_prompt="",
        denoising_strength=None,
        user="",
        sd_model_hash="",
        job_timestamp=getattr(getattr(shared, "state", None), "job_timestamp", "0"),
        override_settings={},
    )
    try:
        # save_to_dirs=True + default [date] → output/imagesr-upscale/YYYY-MM-DD/
        fullfn, _txt = images.save_image(
            image,
            path,
            "",
            seed=seed,
            prompt="Kandinsky ImageSR",
            extension=getattr(shared.opts, "samples_format", None) or "png",
            info=info,
            p=p,
            short_filename=False,
            no_prompt=False,
            grid=False,
            save_to_dirs=True,
        )
        logger.info("ImageSR API saved %s (seed=%s)", fullfn, seed)
        return fullfn, seed
    except Exception:
        logger.exception("ImageSR API save failed")
        return None, seed
