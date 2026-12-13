"""Register Kandinsky ImageSR as a Forge sd_upscaler for Hires. fix Mode B."""

from __future__ import annotations

import logging

from PIL import Image

from lib_imagesr import UPSCALER_NAME
from modules.upscaler import Upscaler, UpscalerData

logger = logging.getLogger(__name__)


class UpscalerKandinskyImageSR(Upscaler):
    name = UPSCALER_NAME

    def __init__(self) -> None:
        super().__init__(create_dirs=False)
        self.scalers = [UpscalerData(UPSCALER_NAME, None, self, scale=4)]

    def load_model(self, path: str):
        return None

    def do_upscale(self, img: Image.Image, selected_model: str):
        # Fallback if something calls do_upscale directly — use session scale.
        from lib_imagesr.settings import session

        return self.upscale(img, float(session.scale) or 4.0, selected_model)

    def upscale(self, img: Image.Image, scale: float, selected_model: str = None):
        from lib_imagesr.upscale import upscale_pil

        logger.info("Kandinsky ImageSR upscaler: %sx on %sx%s", scale, img.width, img.height)
        return upscale_pil(img, scale=float(scale))


_registered = False


def register_upscaler() -> None:
    """Append to shared.sd_upscalers once (idempotent)."""
    global _registered
    from modules import shared

    existing = [x for x in shared.sd_upscalers if x.name == UPSCALER_NAME]
    if existing:
        _registered = True
        return

    upscaler = UpscalerKandinskyImageSR()
    shared.sd_upscalers.extend(upscaler.scalers)
    _registered = True
    logger.info("Registered upscaler: %s", UPSCALER_NAME)
