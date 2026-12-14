"""Shared opts + session config for UI / upscaler / API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lib_imagesr import (
    ATTENTION_MODES,
    DTYPE_MODES,
    MODE_OFF,
    PASS_MODES,
    RESIZE_METHODS,
)


@dataclass
class SessionConfig:
    """Last UI / API values consumed by the registered Upscaler and postprocess."""

    mode: str = MODE_OFF
    model_path: str = ""
    dtype_mode: str = "fp16_cast"
    scale: float = 4.0
    pass_mode: str = "auto"
    creativity: int = 4
    resize_method: str = "lanczos"
    attention: str = "native"
    compile_vae_decoder: bool = False
    compile_vae_encoder: bool = False
    compile_dit: bool = False
    # Stashed when Mode A disables built-in HR
    pending_direct: bool = False
    hr_scale: float = 2.0
    hr_resize_x: int = 0
    hr_resize_y: int = 0
    base_width: int = 0
    base_height: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


session = SessionConfig()


def apply_ui_to_session(
    *,
    mode: str,
    model_path: str,
    dtype_mode: str,
    scale: float,
    pass_mode: str,
    creativity: int,
    resize_method: str,
    attention: str,
    compile_vae_decoder: bool = False,
    compile_vae_encoder: bool = False,
    compile_dit: bool = False,
) -> SessionConfig:
    session.mode = mode
    session.model_path = (model_path or "").strip()
    session.dtype_mode = dtype_mode if dtype_mode in DTYPE_MODES else "fp16_cast"
    session.scale = float(scale)
    session.pass_mode = pass_mode if pass_mode in PASS_MODES else "auto"
    session.creativity = int(creativity)
    session.resize_method = resize_method if resize_method in RESIZE_METHODS else "lanczos"
    session.attention = attention if attention in ATTENTION_MODES else "native"
    session.compile_vae_decoder = bool(compile_vae_decoder)
    session.compile_vae_encoder = bool(compile_vae_encoder)
    session.compile_dit = bool(compile_dit)
    return session


def resolve_model_path(explicit: str | None = None) -> str:
    """Prefer explicit path, then session, then shared.opts. Empty means unset."""
    from modules import shared

    for candidate in (
        (explicit or "").strip(),
        (session.model_path or "").strip(),
        str(getattr(shared.opts, "imagesr_model_path", "") or "").strip(),
    ):
        if candidate:
            return candidate
    return ""


def on_ui_settings() -> None:
    import gradio as gr

    from modules import shared

    section = ("kandinsky_imagesr", "Kandinsky ImageSR")
    shared.opts.add_option(
        "imagesr_model_path",
        shared.OptionInfo(
            "",
            "Default ImageSR model path",
            section=section,
        ).info(
            "Local Diffusers bundle directory. Leave empty to require a path in the script UI / API. "
            r"Example: F:\Kandinsky-ImageSR"
        ),
    )
    shared.opts.add_option(
        "imagesr_dtype_mode",
        shared.OptionInfo(
            "fp16_cast",
            "Default ImageSR dtype_mode",
            gr.Dropdown,
            {"choices": list(DTYPE_MODES)},
            section=section,
        ).info("bf16 needs native bfloat16; on Turing GPUs use fp16_cast or fp32"),
    )
    shared.opts.add_option(
        "imagesr_unload_sd_checkpoint",
        shared.OptionInfo(
            True,
            "Unload SD checkpoint during ImageSR",
            section=section,
        ).info(
            "Free VRAM before ImageSR runs, then reload the checkpoint afterward when one was loaded. "
            "Strongly recommended for speed and to avoid OOM."
        ),
    )
    shared.opts.add_option(
        "imagesr_api_save",
        shared.OptionInfo(
            True,
            "Auto-save ImageSR API upscales",
            section=section,
        ).info(
            "When using POST /kandinsky-imagesr/v1/upscale(‑batch), save under "
            "output/imagesr-upscale/[date]/ with Forge filename patterns. "
            "API body field save=false disables for that request only; omitted uses this setting. "
            "Does not affect img2img Script or Hires override paths."
        ),
    )
