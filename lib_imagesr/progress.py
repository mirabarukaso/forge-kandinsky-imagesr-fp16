"""Forge UI progress for tiled ImageSR (internal + /sdapi/v1/progress)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image

_OWNER_ATTR = "_imagesr_progress_owner"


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
    """Initialize job_count / sampling_steps so /sdapi/v1/progress advances during tiles.

    Forge's progressapi does ``time.time() - state.time_start`` whenever ``job_count > 0``.
    Standalone ImageSR API calls never go through ``state.begin()``, so ``time_start`` must
    be filled here or the ASGI progress poll crashes with TypeError.
    """
    st = _state()
    if st is None:
        return
    total = max(1, plan.total_tiles)
    if not st.job_count or st.job_count < 1:
        st.job_count = 1
    st.job_no = 0
    # Always overwrite — leftover sampling_step==sampling_steps from a prior job reads as 100%.
    st.sampling_steps = total
    st.sampling_step = 0
    st.textinfo = f"{label}: 0/{total} tiles"
    st.job = label
    # Own the timer only when no outer Forge job already started one (API / standalone).
    if getattr(st, "time_start", None) is None:
        st.time_start = time.time()
        setattr(st, _OWNER_ATTR, True)


def finish_job_progress(*, label: str | None = None) -> None:
    """Clear ImageSR-owned progress so later /progress polls take the job_count==0 path."""
    st = _state()
    if st is None:
        return
    if label is not None:
        st.textinfo = label
    if not getattr(st, _OWNER_ATTR, False):
        return
    st.job_count = 0
    st.job_no = 0
    st.sampling_step = 0
    st.sampling_steps = 0
    st.time_start = None
    st.job = ""
    setattr(st, _OWNER_ATTR, False)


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
        if getattr(st, "time_start", None) is None:
            st.time_start = time.time()
            setattr(st, _OWNER_ATTR, True)

    def callback(done: int, _stage_total: int) -> None:
        st = _state()
        if st is None:
            return
        global_done = min(base + int(done), plan.total_tiles)
        st.sampling_step = global_done
        st.textinfo = f"{label}: tile {global_done}/{plan.total_tiles} (x{factor})"
        st.job = st.textinfo

    return callback


def preview_image(image: Image.Image | None, *, force: bool = True) -> None:
    """Push a PIL preview for UI live-preview and GET /sdapi/v1/progress current_image."""
    if image is None:
        return
    st = _state()
    if st is None:
        return
    try:
        if not force:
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
    # Early status updates (load/unload) can run while a frontend already polls progress.
    # Ensure ETA math never sees job_count>0 with time_start=None.
    if (st.job_count or 0) > 0 and getattr(st, "time_start", None) is None:
        st.time_start = time.time()
        setattr(st, _OWNER_ATTR, True)
