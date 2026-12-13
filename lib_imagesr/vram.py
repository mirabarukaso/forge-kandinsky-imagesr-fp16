"""Unload Forge checkpoints while ImageSR runs, then restore when needed."""

from __future__ import annotations

import logging
from contextlib import contextmanager

logger = logging.getLogger(__name__)


def _had_sd_checkpoint() -> bool:
    from modules.sd_models import FakeInitialModel, model_data

    return not isinstance(model_data.sd_model, FakeInitialModel)


def should_unload_sd() -> bool:
    from modules import shared

    return bool(getattr(shared.opts, "imagesr_unload_sd_checkpoint", True))


@contextmanager
def imagesr_vram_scope(*, unload_sd: bool | None = None, unload_imagesr_after: bool | None = None):
    """Free SD weights for ImageSR, optionally drop ImageSR before reloading SD."""
    from lib_imagesr import runtime

    do_unload_sd = should_unload_sd() if unload_sd is None else bool(unload_sd)
    had_sd = do_unload_sd and _had_sd_checkpoint()

    if had_sd:
        from lib_imagesr.progress import set_status

        set_status("Kandinsky ImageSR: unloading SD checkpoint…")
        logger.info("ImageSR: unloading SD checkpoint to free VRAM")
        from modules import sd_models

        sd_models.unload_model_weights()

    try:
        yield had_sd
    finally:
        drop_imagesr = had_sd if unload_imagesr_after is None else bool(unload_imagesr_after)
        if drop_imagesr:
            from lib_imagesr.progress import set_status

            set_status("Kandinsky ImageSR: releasing ImageSR weights…")
            runtime.unload()

        if had_sd:
            from lib_imagesr.progress import set_status

            set_status("Kandinsky ImageSR: reloading SD checkpoint…")
            logger.info("ImageSR: reloading SD checkpoint")
            from modules.sd_models import forge_model_reload

            forge_model_reload()
