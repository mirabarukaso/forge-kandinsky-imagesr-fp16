"""Load / unload / cache Kandinsky ImageSR pipelines."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from lib_imagesr import DTYPE_MODES, MODEL_LAYOUT_HINT, MODEL_PATH_EXAMPLE

logger = logging.getLogger(__name__)


def _ensure_package_importable() -> None:
    """Put the extension root on sys.path so `kandinsky_image_sr` resolves."""
    ext_root = Path(__file__).resolve().parent.parent
    root_s = str(ext_root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)


def validate_model_path(model_path: str) -> Path:
    path = (model_path or "").strip()
    if not path:
        raise ValueError(
            "Kandinsky ImageSR model path is empty. Set it in the script UI, Settings → "
            f"Kandinsky ImageSR, or the API load body.\nExample: {MODEL_PATH_EXAMPLE}\n{MODEL_LAYOUT_HINT}"
        )
    root = Path(path)
    if not root.is_dir():
        raise ValueError(
            f"Kandinsky ImageSR model path is not a directory: {root}\n"
            f"Example: {MODEL_PATH_EXAMPLE}\n{MODEL_LAYOUT_HINT}"
        )
    index = root / "model_index.json"
    transformer = root / "transformer"
    vae = root / "vae"
    missing = [str(p) for p in (index, transformer, vae) if not p.exists()]
    if missing:
        raise ValueError(
            "Kandinsky ImageSR bundle is incomplete. Missing:\n  - "
            + "\n  - ".join(missing)
            + f"\n{MODEL_LAYOUT_HINT}"
        )
    return root


def _keep_fp32_name(name: str, keep: list[str]) -> bool:
    return any(key in name.split(".") for key in keep)


def cast_transformer_compute_dtype(transformer: torch.nn.Module, dtype: torch.dtype) -> None:
    """Cast floating params/buffers to `dtype`, preserving `_keep_in_fp32_modules`."""
    keep = list(getattr(transformer, "_keep_in_fp32_modules", ()))
    for name, param in transformer.named_parameters():
        if not param.is_floating_point() or _keep_fp32_name(name, keep):
            continue
        param.data = param.data.to(dtype=dtype)
    for name, buf in transformer.named_buffers():
        if not torch.is_floating_point(buf) or _keep_fp32_name(name, keep):
            continue
        buf.data = buf.data.to(dtype=dtype)


@dataclass
class LoadedPipeline:
    pipeline: Any
    model_path: str
    dtype_mode: str
    attention: str
    device: torch.device


_loaded: LoadedPipeline | None = None


def status() -> dict[str, Any]:
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    info: dict[str, Any] = {
        "loaded": _loaded is not None,
        "model_path": _loaded.model_path if _loaded else "",
        "dtype_mode": _loaded.dtype_mode if _loaded else "",
        "attention": _loaded.attention if _loaded else "",
        "device": str(_loaded.device if _loaded else device),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        try:
            info["vram_allocated_bytes"] = int(torch.cuda.memory_allocated())
            info["vram_reserved_bytes"] = int(torch.cuda.memory_reserved())
            info["device_name"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
    return info


def unload() -> None:
    global _loaded
    if _loaded is None:
        return
    try:
        pipe = _loaded.pipeline
        # Avoid pipe.to("cpu") on fp16 weights (Diffusers warns / can fail on CPU).
        for name in ("transformer", "vae"):
            mod = getattr(pipe, name, None)
            if mod is not None and hasattr(mod, "to"):
                try:
                    mod.to("cpu")
                except Exception:
                    pass
        del pipe
    except Exception:
        logger.exception("ImageSR unload failed")
    _loaded = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        from modules import devices

        devices.torch_gc()
    except Exception:
        pass


def get_loaded() -> LoadedPipeline | None:
    return _loaded


def load(
    model_path: str,
    *,
    dtype_mode: str = "fp16_cast",
    attention: str = "native",
    compile_vae_decoder: bool = False,
    compile_vae_encoder: bool = False,
    compile_dit: bool = False,
    force_reload: bool = False,
) -> LoadedPipeline:
    global _loaded

    root = validate_model_path(model_path)
    model_path = str(root)
    if dtype_mode not in DTYPE_MODES:
        raise ValueError(f"dtype_mode must be one of {DTYPE_MODES}, got {dtype_mode!r}")

    if (
        not force_reload
        and _loaded is not None
        and _loaded.model_path == model_path
        and _loaded.dtype_mode == dtype_mode
        and _loaded.attention == attention
    ):
        return _loaded

    if not torch.cuda.is_available():
        raise ValueError("Kandinsky ImageSR currently requires a CUDA device.")

    device = torch.device("cuda")
    if dtype_mode == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError(
            f"Kandinsky ImageSR bf16 mode requires native bfloat16 on {torch.cuda.get_device_name(device)}."
        )

    unload()
    _ensure_package_importable()

    from diffusers import __version__ as diffusers_version
    from packaging.version import Version

    if Version(diffusers_version) < Version("0.41.0"):
        logger.warning(
            "Diffusers %s < 0.41.0; ImageSR upstream expects 0.41+. "
            "Continuing because Forge may ship backports.",
            diffusers_version,
        )

    from diffusers.models.attention_dispatch import attention_backend
    from kandinsky_image_sr import KandinskyImageSRPipeline
    from kandinsky_image_sr.attention import AttentionBackend, configure_attention

    # Diffusers <0.41 typically wants torch_dtype=; newer builds accept dtype=.
    _use_dtype_kw = Version(diffusers_version) >= Version("0.41.0")

    def _from_pretrained(torch_dtype: torch.dtype):
        if _use_dtype_kw:
            try:
                return KandinskyImageSRPipeline.from_pretrained(model_path, dtype=torch_dtype)
            except TypeError:
                return KandinskyImageSRPipeline.from_pretrained(model_path, torch_dtype=torch_dtype)
        return KandinskyImageSRPipeline.from_pretrained(model_path, torch_dtype=torch_dtype)

    if dtype_mode == "bf16":
        pipe = _from_pretrained(torch.bfloat16)
    else:
        # Even if `dtype=` is ignored on older Diffusers, we load then cast explicitly.
        pipe = _from_pretrained(torch.float32)
        if dtype_mode == "fp16_cast":
            cast_transformer_compute_dtype(pipe.transformer, torch.float16)
            pipe.vae.to(dtype=torch.float16)
        else:
            pipe.transformer.to(dtype=torch.float32)
            pipe.vae.to(dtype=torch.float32)

    with attention_backend():
        configure_attention(pipe.transformer, AttentionBackend(attention), device)

    if compile_vae_decoder:
        pipe.compile_vae_decoder()
    if compile_vae_encoder:
        pipe.compile_vae_encoder()
    if compile_dit:
        pipe.compile_transformer_blocks()

    pipe.to(device)
    _loaded = LoadedPipeline(
        pipeline=pipe,
        model_path=model_path,
        dtype_mode=dtype_mode,
        attention=attention,
        device=device,
    )
    logger.info("Loaded Kandinsky ImageSR from %s (%s, attention=%s)", model_path, dtype_mode, attention)
    return _loaded


def ensure_loaded_from_session() -> LoadedPipeline:
    from lib_imagesr.settings import resolve_model_path, session

    path = resolve_model_path()
    return load(
        path,
        dtype_mode=session.dtype_mode,
        attention=session.attention,
        compile_vae_decoder=session.compile_vae_decoder,
        compile_vae_encoder=session.compile_vae_encoder,
        compile_dit=session.compile_dit,
    )
