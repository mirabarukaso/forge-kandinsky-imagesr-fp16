"""Forge script: Kandinsky ImageSR standalone img2img + Hires.fix override."""

from __future__ import annotations

import logging

import gradio as gr
from lib_imagesr import (
    ATTENTION_MODES,
    DTYPE_MODES,
    MODE_AMPLIFIER,
    MODE_DIRECT,
    MODE_OFF,
    MODEL_PATH_EXAMPLE,
    PASS_MODES,
    RESIZE_METHODS,
    SCRIPT_TITLE,
    UPSCALER_NAME,
)
from lib_imagesr.api import add_api_endpoints
from lib_imagesr.settings import apply_ui_to_session, on_ui_settings, session
from lib_imagesr.upscale import target_size_from_hr, upscale_pil
from lib_imagesr.upscaler import register_upscaler
from PIL import Image

import modules.scripts as scripts
from modules import errors, images, script_callbacks, shared
from modules.processing import Processed
from modules.shared import opts, state

logger = logging.getLogger(__name__)


def _ui_controls(*, include_mode: bool, include_scale: bool):
    components = []
    mode = None
    if include_mode:
        mode = gr.Radio(
            label="Hires.fix override",
            choices=[MODE_OFF, MODE_DIRECT, MODE_AMPLIFIER],
            value=MODE_OFF,
            elem_id="imagesr_mode",
            info="Direct: replace second pass with ImageSR. Amplifier: ImageSR upscale then Forge 2nd pass.",
        )
        components.append(mode)

    model_path = gr.Textbox(
        label="Model path",
        value="",
        placeholder=MODEL_PATH_EXAMPLE,
        elem_id="imagesr_model_path",
        info="Local Diffusers bundle. Empty uses Settings default. Missing path/files raises an error.",
    )
    components.append(model_path)

    with gr.Row():
        dtype_mode = gr.Dropdown(
            label="dtype_mode",
            choices=list(DTYPE_MODES),
            value=getattr(shared.opts, "imagesr_dtype_mode", None) or "fp16_cast",
            elem_id="imagesr_dtype_mode",
        )
        attention = gr.Dropdown(
            label="attention",
            choices=list(ATTENTION_MODES),
            value="native",
            elem_id="imagesr_attention",
        )
    components.extend([dtype_mode, attention])

    scale = None
    if include_scale:
        scale = gr.Slider(
            label="Scale",
            minimum=1.0,
            maximum=8.0,
            step=0.1,
            value=4.0,
            elem_id="imagesr_scale",
        )
        components.append(scale)

    with gr.Row():
        pass_mode = gr.Dropdown(
            label="pass_mode",
            choices=list(PASS_MODES),
            value="auto",
            elem_id="imagesr_pass_mode",
        )
        creativity = gr.Slider(
            label="creativity",
            minimum=0,
            maximum=8,
            step=1,
            value=4,
            elem_id="imagesr_creativity",
        )
        resize_method = gr.Dropdown(
            label="resize_method",
            choices=list(RESIZE_METHODS),
            value="lanczos",
            elem_id="imagesr_resize_method",
        )
    components.extend([pass_mode, creativity, resize_method])

    with gr.Accordion("torch.compile (optional)", open=False):
        compile_vae_decoder = gr.Checkbox(label="compile_vae_decoder", value=False)
        compile_vae_encoder = gr.Checkbox(label="compile_vae_encoder", value=False)
        compile_dit = gr.Checkbox(label="compile_dit", value=False)
    components.extend([compile_vae_decoder, compile_vae_encoder, compile_dit])

    return components


def _apply_args(args, *, has_mode: bool, has_scale: bool):
    idx = 0
    mode = MODE_OFF
    if has_mode:
        mode = args[idx]
        idx += 1
    model_path = args[idx]
    idx += 1
    dtype_mode = args[idx]
    idx += 1
    attention = args[idx]
    idx += 1
    scale = 4.0
    if has_scale:
        scale = args[idx]
        idx += 1
    pass_mode = args[idx]
    idx += 1
    creativity = args[idx]
    idx += 1
    resize_method = args[idx]
    idx += 1
    compile_vae_decoder = args[idx]
    idx += 1
    compile_vae_encoder = args[idx]
    idx += 1
    compile_dit = args[idx]
    apply_ui_to_session(
        mode=mode if has_mode else MODE_OFF,
        model_path=model_path,
        dtype_mode=dtype_mode,
        scale=scale,
        pass_mode=pass_mode,
        creativity=int(creativity),
        resize_method=resize_method,
        attention=attention,
        compile_vae_decoder=bool(compile_vae_decoder),
        compile_vae_encoder=bool(compile_vae_encoder),
        compile_dit=bool(compile_dit),
    )
    return session


def _annotate_params(p, *, mode: str) -> None:
    p.extra_generation_params["ImageSR mode"] = mode
    p.extra_generation_params["ImageSR dtype"] = session.dtype_mode
    p.extra_generation_params["ImageSR creativity"] = session.creativity
    p.extra_generation_params["ImageSR pass_mode"] = session.pass_mode
    if session.model_path:
        p.extra_generation_params["ImageSR model"] = session.model_path


def _upscale_processed_images(processed: Processed, *, scale: float, target_wh: tuple[int, int] | None = None):
    start = getattr(processed, "index_of_first_image", 0) or 0
    out_images = list(processed.images)
    for i in range(start, len(out_images)):
        img = out_images[i]
        if not isinstance(img, Image.Image):
            continue
        if state.interrupted:
            break
        tw = th = None
        if target_wh:
            tw, th = target_wh
        out_images[i] = upscale_pil(img, scale=scale, target_width=tw, target_height=th)
    processed.images = out_images
    return processed


class Script(scripts.Script):
    def title(self):
        return SCRIPT_TITLE

    def show(self, is_img2img):
        if is_img2img:
            return True
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        if is_img2img:
            gr.HTML(
                "<p>Standalone Kandinsky ImageSR upscale on the img2img init image "
                "(no SD diffusion). Prefer scale 1 / 2 / 4.</p>"
            )
            return _ui_controls(include_mode=False, include_scale=True)

        with gr.Accordion(SCRIPT_TITLE, open=False):
            gr.HTML(
                "<p>When <b>Hires. fix</b> is enabled, override it with Kandinsky ImageSR. "
                f"<b>Direct</b> skips the 2nd pass; <b>Amplifier</b> uses <code>{UPSCALER_NAME}</code> "
                "then Forge's 2nd pass.</p>"
            )
            return _ui_controls(include_mode=True, include_scale=False)

    def run(self, p, *args):
        """img2img selectable script: pure ImageSR on init image."""
        _apply_args(args, has_mode=False, has_scale=True)
        if not p.init_images:
            raise RuntimeError("Kandinsky ImageSR requires an init image.")

        init_img = images.flatten(p.init_images[0], opts.img2img_background_color)
        _annotate_params(p, mode="standalone")
        result = upscale_pil(init_img, scale=float(session.scale))

        info = (
            f"Kandinsky ImageSR standalone | scale={session.scale} | "
            f"dtype={session.dtype_mode} | creativity={session.creativity} | "
            f"size={init_img.width}x{init_img.height} -> {result.width}x{result.height}"
        )
        if opts.samples_save:
            images.save_image(
                result,
                p.outpath_samples,
                "",
                p.seed,
                p.prompt,
                opts.samples_format,
                info=info,
                p=p,
            )
        return Processed(p, [result], p.seed, info)

    def process(self, p, *args):
        """txt2img AlwaysVisible: Mode A disables HR; Mode B forces ImageSR upscaler."""
        from modules.processing import StableDiffusionProcessingTxt2Img

        if not isinstance(p, StableDiffusionProcessingTxt2Img):
            return

        _apply_args(args, has_mode=True, has_scale=False)
        session.pending_direct = False

        if session.mode == MODE_OFF or not getattr(p, "enable_hr", False):
            return

        _annotate_params(p, mode=session.mode)

        # Gallery sparkle / firstpass: keep HR path so firstpass_image is used.
        has_firstpass = getattr(p, "firstpass_image", None) is not None or getattr(p, "txt2img_upscale", False)

        if session.mode == MODE_AMPLIFIER or (session.mode == MODE_DIRECT and has_firstpass):
            register_upscaler()
            p.hr_upscaler = UPSCALER_NAME
            if session.mode == MODE_DIRECT and has_firstpass:
                # Approximate pure ImageSR: upscale via registered upscaler, no denoise change to content.
                p.denoising_strength = 0.0
                p.extra_generation_params["ImageSR note"] = "gallery/direct via upscaler+denoise0"
            return

        # Mode A — Direct: disable built-in HR; upscale in postprocess.
        session.hr_scale = float(getattr(p, "hr_scale", 2.0) or 2.0)
        session.hr_resize_x = int(getattr(p, "hr_resize_x", 0) or 0)
        session.hr_resize_y = int(getattr(p, "hr_resize_y", 0) or 0)
        session.base_width = int(getattr(p, "width", 0) or 0)
        session.base_height = int(getattr(p, "height", 0) or 0)
        session.pending_direct = True
        p.enable_hr = False
        logger.info(
            "ImageSR Direct: disabled built-in Hires.fix (hr_scale=%s resize=%sx%s)",
            session.hr_scale,
            session.hr_resize_x,
            session.hr_resize_y,
        )

    def postprocess(self, p, processed, *args):
        if not session.pending_direct:
            return
        session.pending_direct = False
        if state.interrupted:
            return

        start = getattr(processed, "index_of_first_image", 0) or 0
        samples = [im for im in processed.images[start:] if isinstance(im, Image.Image)]
        if not samples:
            return

        sample = samples[0]
        tw, th, scale = target_size_from_hr(
            sample.width,
            sample.height,
            hr_scale=session.hr_scale,
            hr_resize_x=session.hr_resize_x,
            hr_resize_y=session.hr_resize_y,
        )
        p.extra_generation_params["ImageSR scale"] = round(scale, 4)
        p.extra_generation_params["ImageSR target"] = f"{tw}x{th}"

        try:
            _upscale_processed_images(processed, scale=scale, target_wh=(tw, th))
        except Exception:
            errors.report("Kandinsky ImageSR Direct postprocess failed", exc_info=True)
            raise


def _on_app_started(demo, app):
    try:
        register_upscaler()
    except Exception:
        errors.report("Failed to register Kandinsky ImageSR upscaler", exc_info=True)
    try:
        add_api_endpoints(demo, app)
    except Exception:
        errors.report("Failed to register Kandinsky ImageSR API", exc_info=True)


try:
    register_upscaler()
except Exception:
    # sd_upscalers may not exist yet during very early import
    pass

script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_app_started(_on_app_started)
