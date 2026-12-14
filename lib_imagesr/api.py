"""REST API for Kandinsky ImageSR under /kandinsky-imagesr/v1."""

from __future__ import annotations

import base64
import io
from typing import Any

from pydantic import BaseModel, Field

from lib_imagesr import (
    ATTENTION_MODES,
    DTYPE_MODES,
    PASS_MODES,
    RESIZE_METHODS,
    __version__,
)


class LoadRequest(BaseModel):
    model_path: str = Field(..., description="Local Diffusers bundle directory")
    dtype_mode: str = Field("fp16_cast", description=f"One of {list(DTYPE_MODES)}")
    attention: str = Field("native", description=f"One of {list(ATTENTION_MODES)}")
    compile_vae_decoder: bool = False
    compile_vae_encoder: bool = False
    compile_dit: bool = False
    force_reload: bool = False


class UpscaleRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded image (optionally data-URL prefixed)")
    scale: float = Field(4.0, ge=1.0, le=8.0)
    creativity: int = Field(4, ge=0, le=8)
    pass_mode: str = Field("auto", description=f"One of {list(PASS_MODES)}")
    resize_method: str = Field("lanczos", description=f"One of {list(RESIZE_METHODS)}")
    model_path: str | None = Field(None, description="Optional; loads if not already loaded")
    dtype_mode: str | None = None
    attention: str | None = None
    compile_vae_decoder: bool = False
    compile_vae_encoder: bool = False
    compile_dit: bool = False
    save: bool | None = Field(
        None,
        description="If omitted, use Settings → Auto-save ImageSR API upscales. false skips disk save for this request.",
    )
    force_task_id: str | None = Field(
        None,
        description="Optional task id for GET /sdapi/v1/progress correlation (same idea as txt2img force_task_id).",
    )


class UpscaleBatchRequest(BaseModel):
    images: list[str] = Field(..., min_length=1)
    scale: float = Field(4.0, ge=1.0, le=8.0)
    creativity: int = Field(4, ge=0, le=8)
    pass_mode: str = "auto"
    resize_method: str = "lanczos"
    model_path: str | None = None
    dtype_mode: str | None = None
    attention: str | None = None
    compile_vae_decoder: bool = False
    compile_vae_encoder: bool = False
    compile_dit: bool = False
    save: bool | None = Field(
        None,
        description="If omitted, use Settings → Auto-save ImageSR API upscales. false skips disk save for this request.",
    )
    force_task_id: str | None = Field(
        None,
        description="Optional task id for GET /sdapi/v1/progress correlation.",
    )


def _decode_image(data: str):
    from PIL import Image

    raw = data.split(",", 1)[-1] if data.startswith("data:") else data
    buf = io.BytesIO(base64.b64decode(raw))
    return Image.open(buf).convert("RGB")


def _encode_image(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def add_api_endpoints(_demo, app) -> None:
    from fastapi import HTTPException

    from lib_imagesr import runtime
    from lib_imagesr.progress import set_status
    from lib_imagesr.upscale import upscale_pil
    from modules import call_queue, shared
    from modules import progress as progress_module

    @app.get("/kandinsky-imagesr/v1/version")
    async def version():
        pkg = None
        try:
            from kandinsky_image_sr import __version__ as pkg_version

            pkg = pkg_version
        except Exception:
            pkg = None
        return {"version": __version__, "kandinsky_image_sr": pkg, "extension": "forge-kandinsky-imagesr-fp16"}

    @app.get("/kandinsky-imagesr/v1/status")
    async def api_status():
        st = runtime.status()
        st["opts_model_path"] = str(getattr(shared.opts, "imagesr_model_path", "") or "")
        st["current_task"] = progress_module.current_task
        st["job"] = getattr(shared.state, "job", None)
        st["textinfo"] = getattr(shared.state, "textinfo", None)
        st["sampling_step"] = getattr(shared.state, "sampling_step", 0)
        st["sampling_steps"] = getattr(shared.state, "sampling_steps", 0)
        return st

    @app.get("/kandinsky-imagesr/v1/schema")
    async def schema():
        return {
            "LoadRequest": LoadRequest.model_json_schema(),
            "UpscaleRequest": UpscaleRequest.model_json_schema(),
            "UpscaleBatchRequest": UpscaleBatchRequest.model_json_schema(),
        }

    @app.post("/kandinsky-imagesr/v1/load")
    async def api_load(body: LoadRequest):
        try:
            loaded = runtime.load(
                body.model_path,
                dtype_mode=body.dtype_mode,
                attention=body.attention,
                compile_vae_decoder=body.compile_vae_decoder,
                compile_vae_encoder=body.compile_vae_encoder,
                compile_dit=body.compile_dit,
                force_reload=body.force_reload,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "ok": True,
            "model_path": loaded.model_path,
            "dtype_mode": loaded.dtype_mode,
            "attention": loaded.attention,
            "device": str(loaded.device),
        }

    @app.post("/kandinsky-imagesr/v1/unload")
    async def api_unload():
        runtime.unload()
        return {"ok": True}

    def _prepare_session_for_body(body_like: Any) -> None:
        """Push request load options into session so load happens inside VRAM scope."""
        from lib_imagesr.settings import resolve_model_path, session

        path = resolve_model_path(getattr(body_like, "model_path", None))
        if path:
            session.model_path = path
        dtype = getattr(body_like, "dtype_mode", None)
        if dtype:
            session.dtype_mode = dtype
        attn = getattr(body_like, "attention", None)
        if attn:
            session.attention = attn
        session.compile_vae_decoder = bool(getattr(body_like, "compile_vae_decoder", False))
        session.compile_vae_encoder = bool(getattr(body_like, "compile_vae_encoder", False))
        session.compile_dit = bool(getattr(body_like, "compile_dit", False))

    def _upscale_one(body_like: Any, image_b64: str) -> dict[str, Any]:
        from lib_imagesr.save import save_api_image, should_save_api
        from lib_imagesr.settings import resolve_model_path, session

        # Same VRAM path as WebUI: unload SD → load ImageSR → upscale → unload ImageSR → reload SD.
        _prepare_session_for_body(body_like)
        dtype_mode = session.dtype_mode or "fp16_cast"
        model_path = resolve_model_path()

        img = _decode_image(image_b64)
        out = upscale_pil(
            img,
            scale=float(body_like.scale),
            creativity=int(body_like.creativity),
            pass_mode=body_like.pass_mode,
            resize_method=body_like.resize_method,
            loaded=None,
        )
        saved_path = None
        save_seed = None
        do_save = should_save_api(getattr(body_like, "save", None))
        if do_save:
            saved_path, save_seed = save_api_image(
                out,
                scale=float(body_like.scale),
                creativity=int(body_like.creativity),
                pass_mode=str(body_like.pass_mode),
                dtype_mode=str(dtype_mode),
            )
        return {
            "image": _encode_image(out),
            "width": out.width,
            "height": out.height,
            "saved_path": saved_path,
            "meta": {
                "scale": float(body_like.scale),
                "creativity": int(body_like.creativity),
                "pass_mode": body_like.pass_mode,
                "resize_method": body_like.resize_method,
                "dtype_mode": dtype_mode,
                "model_path": model_path,
                "saved": bool(saved_path),
                "seed": save_seed,
            },
        }

    def _reset_idle_progress() -> None:
        """Forge state.end() leaves sampling_* behind; clear so the next poll is not stuck at 100%."""
        shared.state.sampling_step = 0
        shared.state.sampling_steps = 0
        shared.state.textinfo = None
        shared.state.current_image = None

    def _run_with_forge_progress(body_like: Any, work):
        """Mirror txt2imgapi: queue lock + task id + state.begin so /sdapi/v1/progress works.

        Must run from a sync route (threadpool). An ``async def`` handler that calls this
        on the event loop blocks GET /sdapi/v1/progress until the upscale finishes, which
        looks like 0%→100% then a stuck 100% on the next run.
        """
        task_id = getattr(body_like, "force_task_id", None) or progress_module.create_task_id("imagesr")
        progress_module.add_task_to_queue(task_id)

        with call_queue.queue_lock:
            try:
                shared.state.begin(job="imagesr")
                progress_module.start_task(task_id)
                # Visible to progress polls before tile plan exists (unload / load phases).
                # begin() does not clear sampling_steps; reset both so leftover 100% cannot stick.
                shared.state.job_count = 1
                shared.state.job_no = 0
                shared.state.sampling_steps = 1
                shared.state.sampling_step = 0
                set_status("Kandinsky ImageSR: starting…")

                result = work()
                if isinstance(result, dict):
                    meta = result.setdefault("meta", {})
                    meta["task_id"] = task_id
                    result["task_id"] = task_id
                progress_module.finish_task(task_id)
                return result
            except InterruptedError as exc:
                progress_module.finish_task(task_id)
                set_status("Kandinsky ImageSR: interrupted")
                raise HTTPException(status_code=499, detail=str(exc) or "ImageSR interrupted") from exc
            except HTTPException:
                progress_module.finish_task(task_id)
                raise
            except Exception as exc:
                progress_module.finish_task(task_id)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            finally:
                shared.state.end()
                _reset_idle_progress()
                shared.total_tqdm.clear()

    # Sync handlers → FastAPI threadpool (same as Forge txt2imgapi). Do not use async def.
    @app.post("/kandinsky-imagesr/v1/upscale")
    def api_upscale(body: UpscaleRequest):
        return _run_with_forge_progress(body, lambda: _upscale_one(body, body.image))

    @app.post("/kandinsky-imagesr/v1/upscale-batch")
    def api_upscale_batch(body: UpscaleBatchRequest):
        def _batch():
            results = [_upscale_one(body, item) for item in body.images]
            return {"images": results, "count": len(results), "meta": {}}

        return _run_with_forge_progress(body, _batch)
