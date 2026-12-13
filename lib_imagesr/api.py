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


def _decode_image(data: str):
    from PIL import Image

    raw = data.split(",", 1)[-1] if data.startswith("data:") else data
    buf = io.BytesIO(base64.b64decode(raw))
    return Image.open(buf).convert("RGB")


def _encode_image(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _ensure_pipeline(
    *,
    model_path: str | None,
    dtype_mode: str | None,
    attention: str | None,
    compile_vae_decoder: bool = False,
    compile_vae_encoder: bool = False,
    compile_dit: bool = False,
):
    from lib_imagesr import runtime
    from lib_imagesr.settings import resolve_model_path, session

    path = resolve_model_path(model_path)
    dtype = dtype_mode or session.dtype_mode or "fp16_cast"
    attn = attention or session.attention or "native"
    return runtime.load(
        path,
        dtype_mode=dtype,
        attention=attn,
        compile_vae_decoder=compile_vae_decoder,
        compile_vae_encoder=compile_vae_encoder,
        compile_dit=compile_dit,
    )


def add_api_endpoints(_demo, app) -> None:
    from fastapi import HTTPException

    from lib_imagesr import runtime
    from lib_imagesr.upscale import upscale_pil
    from modules import shared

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

    def _upscale_one(body_like: Any, image_b64: str) -> dict[str, Any]:
        loaded = _ensure_pipeline(
            model_path=getattr(body_like, "model_path", None),
            dtype_mode=getattr(body_like, "dtype_mode", None),
            attention=getattr(body_like, "attention", None),
            compile_vae_decoder=bool(getattr(body_like, "compile_vae_decoder", False)),
            compile_vae_encoder=bool(getattr(body_like, "compile_vae_encoder", False)),
            compile_dit=bool(getattr(body_like, "compile_dit", False)),
        )
        img = _decode_image(image_b64)
        out = upscale_pil(
            img,
            scale=float(body_like.scale),
            creativity=int(body_like.creativity),
            pass_mode=body_like.pass_mode,
            resize_method=body_like.resize_method,
            loaded=loaded,
        )
        return {
            "image": _encode_image(out),
            "width": out.width,
            "height": out.height,
            "meta": {
                "scale": float(body_like.scale),
                "creativity": int(body_like.creativity),
                "pass_mode": body_like.pass_mode,
                "resize_method": body_like.resize_method,
                "dtype_mode": loaded.dtype_mode,
                "model_path": loaded.model_path,
            },
        }

    @app.post("/kandinsky-imagesr/v1/upscale")
    async def api_upscale(body: UpscaleRequest):
        try:
            return _upscale_one(body, body.image)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/kandinsky-imagesr/v1/upscale-batch")
    async def api_upscale_batch(body: UpscaleBatchRequest):
        try:
            results = [_upscale_one(body, item) for item in body.images]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"images": results, "count": len(results)}
