"""Forge UI progress for tiled ImageSR (internal + /sdapi/v1/progress)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image


def _state():
    try:
        from modules.shared import state
    except ImportError:
        return None
    return state


@dataclass
class TileProgressPlan:
    total_tiles: int
    stage_tile_counts: list[int]
    stage_factors: list[int]


def prime_job_progress(plan: TileProgressPlan, *, label: str = "Kandinsky ImageSR") -> None:
    """Initialize job_count / sampling_steps so /internal/progress advances during tiles."""
    st = _state()
    if st is None:
        return
    total = max(1, plan.total_tiles)
    if not st.job_count or st.job_count < 1:
        st.job_count = 1
    st.job_no = 0
    st.sampling_steps = total
    st.sampling_step = 0
    st.textinfo = f"{label}: 0/{total} tiles"
    st.job = label


def begin_stage(
    plan: TileProgressPlan,
    stage_index: int,
    factor: int,
    *,
    label: str = "Kandinsky ImageSR",
) -> Callable[[int, int], None]:
    """Return a progress_callback for pipeline.__call__ for stage `stage_index`."""
    base = sum(plan.stage_tile_counts[:stage_index])
    st = _state()
    if st is not None:
        st.textinfo = f"{label}: x{factor} pass ({stage_index + 1}/{len(plan.stage_factors)})"
        st.job = st.textinfo

    def callback(done: int, _stage_total: int) -> None:
        st = _state()
        if st is None:
            return
        global_done = min(base + int(done), plan.total_tiles)
        st.sampling_step = global_done
        st.textinfo = f"{label}: tile {global_done}/{plan.total_tiles} (x{factor})"
        st.job = st.textinfo

    return callback


def preview_image(image: Image.Image | None) -> None:
    """Push a PIL preview into Forge live-preview channel when enabled."""
    if image is None:
        return
    st = _state()
    if st is None:
        return
    try:
        from modules.shared import opts

        if not getattr(opts, "live_previews_enable", False):
            return
        st.assign_current_image(image.convert("RGB"))
    except Exception:
        pass


def set_status(message: str) -> None:
    st = _state()
    if st is None:
        return
    st.textinfo = message
    st.job = message
