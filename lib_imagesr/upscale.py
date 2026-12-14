"""Stage planning and PIL upscale entry points."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image

from lib_imagesr import PASS_MODES, RESIZE_METHODS
from lib_imagesr.progress import (
    TileProgressPlan,
    begin_stage,
    finish_job_progress,
    preview_image,
    prime_job_progress,
    set_status,
)
from lib_imagesr.runtime import LoadedPipeline, ensure_loaded_from_session, get_loaded
from lib_imagesr.vram import imagesr_vram_scope, should_unload_sd

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_PIL_RESAMPLE = {
    "lanczos": Image.Resampling.LANCZOS,
    "bicubic": Image.Resampling.BICUBIC,
    "bilinear": Image.Resampling.BILINEAR,
    "area": Image.Resampling.BOX,
    "nearest-exact": Image.Resampling.NEAREST,
}


def pick_internal_upscale_factor(scale: float) -> int:
    """Pick calibrated ImageSR factor {1,2,4}, preferring F >= scale so post-resize is downscale-only."""
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    if abs(scale - 1.0) <= 1e-6:
        return 1
    if scale <= 2.0:
        return 2
    return 4


def plan_upscale_stages(scale: float, pass_mode: str) -> list[tuple[int, float]]:
    """Return (sr_factor, cumulative_scale) stages from the original image."""
    if pass_mode not in PASS_MODES:
        raise ValueError(f"pass_mode must be one of {PASS_MODES}, got {pass_mode!r}")
    use_cascade = pass_mode == "cascade" or (pass_mode == "auto" and scale > 4.0)
    if use_cascade and scale > 4.0:
        mid = scale / 4.0
        return [(pick_internal_upscale_factor(mid), mid), (4, scale)]
    return [(pick_internal_upscale_factor(scale), scale)]


def count_tiles(
    height: int,
    width: int,
    factor: int,
    tile_size: int = 1024,
    overlap: float = 0.25,
) -> int:
    """Match KandinskyImageSRPipeline tiling math for progress totals."""
    from kandinsky_image_sr.tiling import tile_positions

    lq_tile = tile_size // factor
    padded_h = max(height, lq_tile)
    padded_w = max(width, lq_tile)
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    return len(tile_positions(padded_h, lq_tile, stride)) * len(tile_positions(padded_w, lq_tile, stride))


def build_tile_progress_plan(
    pipe,
    width: int,
    height: int,
    stages: list[tuple[int, float]],
) -> TileProgressPlan:
    tile_size = int(getattr(pipe.config, "tile_size", 1024))
    overlap = float(getattr(pipe.config, "overlap", 0.25))
    counts: list[int] = []
    factors: list[int] = []
    cur_h, cur_w = height, width
    for factor, cum_scale in stages:
        counts.append(count_tiles(cur_h, cur_w, factor, tile_size=tile_size, overlap=overlap))
        factors.append(factor)
        cur_h = max(1, int(round(height * cum_scale)))
        cur_w = max(1, int(round(width * cum_scale)))
    total = max(1, sum(counts))
    return TileProgressPlan(total_tiles=total, stage_tile_counts=counts, stage_factors=factors)


def resize_pil(image: Image.Image, width: int, height: int, method: str) -> Image.Image:
    if image.size == (width, height):
        return image
    if method not in _PIL_RESAMPLE:
        raise ValueError(f"resize_method must be one of {RESIZE_METHODS}, got {method!r}")
    return image.resize((width, height), resample=_PIL_RESAMPLE[method])


def _pil_to_chw01(image: Image.Image) -> torch.Tensor:
    rgb = image.convert("RGB")
    arr = np.asarray(rgb).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _chw01_to_pil(tensor: torch.Tensor) -> Image.Image:
    t = tensor.detach().float().clamp(0.0, 1.0).cpu()
    if t.ndim == 4:
        t = t[0]
    if t.ndim == 3 and t.shape[0] in (1, 3, 4):
        arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    else:
        raise ValueError(f"unexpected tensor shape for PIL conversion: {tuple(t.shape)}")
    return Image.fromarray(arr)


def _check_interrupted() -> None:
    try:
        from modules.shared import state
    except ImportError:
        return
    if state is None:
        return
    if getattr(state, "interrupted", False) or getattr(state, "skipped", False):
        raise InterruptedError("ImageSR interrupted")


def _wrap_progress(callback: Callable[[int, int], None] | None) -> Callable[[int, int], None]:
    """Always poll interrupt between tiles (Forge Stop / POST /sdapi/v1/interrupt)."""

    def wrapped(done: int, total: int) -> None:
        _check_interrupted()
        if callback is not None:
            callback(done, total)
        _check_interrupted()

    return wrapped


def _upscale_pil_impl(
    image: Image.Image,
    *,
    scale: float,
    target_width: int | None,
    target_height: int | None,
    pass_mode: str,
    creativity: int,
    resize_method: str,
    loaded: LoadedPipeline,
    progress_callback: Callable[[int, int], None] | None,
    report_progress: bool,
) -> Image.Image:
    pipe = loaded.pipeline
    stages = plan_upscale_stages(min(scale, 8.0) if scale > 8.0 else scale, pass_mode)
    if scale > 8.0:
        stages = plan_upscale_stages(8.0, "cascade" if pass_mode == "auto" else pass_mode)

    for factor, _ in stages:
        if factor not in pipe.upscale_factors:
            raise ValueError(f"Choose a model bundle that supports internal x{factor}.")

    current = image.convert("RGB")
    base_w, base_h = current.size
    plan = build_tile_progress_plan(pipe, base_w, base_h, stages) if report_progress else None
    if plan is not None:
        prime_job_progress(plan)

    for stage_index, (factor, cum_scale) in enumerate(stages):
        _check_interrupted()

        if progress_callback is not None:
            inner = progress_callback
        elif plan is not None:
            inner = begin_stage(plan, stage_index, factor)
        else:
            inner = None
        on_progress = _wrap_progress(inner)

        chw = _pil_to_chw01(current)
        with torch.inference_mode():
            result = pipe(
                chw,
                upscale_factor=factor,
                creativity=creativity,
                output_type="pt",
                progress_callback=on_progress,
            )
        out = result.images
        if isinstance(out, list):
            current = out[0]
        else:
            current = _chw01_to_pil(out)

        tw = max(1, int(round(base_w * cum_scale)))
        th = max(1, int(round(base_h * cum_scale)))
        current = resize_pil(current, tw, th, resize_method)
        preview_image(current)

    if target_width and target_height:
        current = resize_pil(current, int(target_width), int(target_height), resize_method)
    elif scale > 8.0:
        current = resize_pil(
            current,
            max(1, int(round(base_w * scale))),
            max(1, int(round(base_h * scale))),
            resize_method,
        )

    if plan is not None:
        try:
            from modules.shared import state

            if state is not None:
                state.sampling_step = plan.total_tiles
                set_status(f"Kandinsky ImageSR: finished {plan.total_tiles} tiles")
        except ImportError:
            pass

    preview_image(current)
    return current


def upscale_pil(
    image: Image.Image,
    *,
    scale: float | None = None,
    target_width: int | None = None,
    target_height: int | None = None,
    pass_mode: str | None = None,
    creativity: int | None = None,
    resize_method: str | None = None,
    loaded: LoadedPipeline | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    manage_vram: bool | None = None,
    report_progress: bool = True,
) -> Image.Image:
    """Upscale a PIL image with Kandinsky ImageSR. Uses session defaults when args are None."""
    from lib_imagesr.settings import session

    if scale is None and target_width and target_height and image.width and image.height:
        scale = max(target_width / image.width, target_height / image.height)
    if scale is None:
        scale = float(session.scale)
    scale = float(scale)
    if not 1.0 <= scale <= 8.0 and target_width is None:
        if not (target_width or target_height):
            raise ValueError(f"scale must be in [1.0, 8.0], got {scale}")

    pass_mode = pass_mode or session.pass_mode
    creativity = session.creativity if creativity is None else int(creativity)
    resize_method = resize_method or session.resize_method
    do_vram = should_unload_sd() if manage_vram is None else bool(manage_vram)

    try:
        with imagesr_vram_scope(unload_sd=do_vram):
            if report_progress:
                set_status("Kandinsky ImageSR: loading model…")
            loaded = loaded or get_loaded() or ensure_loaded_from_session()
            if report_progress:
                set_status("Kandinsky ImageSR: upscaling…")

            return _upscale_pil_impl(
                image,
                scale=scale,
                target_width=target_width,
                target_height=target_height,
                pass_mode=pass_mode,
                creativity=creativity,
                resize_method=resize_method,
                loaded=loaded,
                progress_callback=progress_callback,
                report_progress=report_progress,
            )
    finally:
        # Standalone / script path (no outer state.begin): clear owned timer so later polls don't NPE.
        # API path uses state.begin/end in api._run_with_forge_progress; this is then a no-op.
        if report_progress:
            finish_job_progress()


def target_size_from_hr(
    width: int,
    height: int,
    *,
    hr_scale: float,
    hr_resize_x: int = 0,
    hr_resize_y: int = 0,
) -> tuple[int, int, float]:
    """Compute Hires target size the same way users expect from Forge HR fields."""
    if hr_resize_x > 0 or hr_resize_y > 0:
        tx = hr_resize_x if hr_resize_x > 0 else int(round(width * hr_scale))
        ty = hr_resize_y if hr_resize_y > 0 else int(round(height * hr_scale))
        if hr_resize_x > 0 and hr_resize_y == 0:
            ty = int(round(height * (hr_resize_x / width)))
        if hr_resize_y > 0 and hr_resize_x == 0:
            tx = int(round(width * (hr_resize_y / height)))
        scale = max(tx / max(width, 1), ty / max(height, 1))
        return tx, ty, float(scale)
    scale = float(hr_scale) if hr_scale else 2.0
    return max(1, int(round(width * scale))), max(1, int(round(height * scale))), scale
