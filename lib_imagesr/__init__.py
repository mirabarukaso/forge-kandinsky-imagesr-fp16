"""Forge runtime helpers for Kandinsky ImageSR 2.0."""

from __future__ import annotations

__version__ = "1.0.0"

UPSCALER_NAME = "Kandinsky ImageSR"
SCRIPT_TITLE = "Kandinsky ImageSR FP16"

MODE_OFF = "Off"
MODE_DIRECT = "Direct (no 2nd pass)"
MODE_AMPLIFIER = "Upscaler then 2nd pass"

DTYPE_MODES = ("fp16_cast", "bf16", "fp32")
PASS_MODES = ("auto", "single", "cascade")
RESIZE_METHODS = ("lanczos", "bicubic", "bilinear", "area", "nearest-exact")
ATTENTION_MODES = ("native", "auto", "flash", "flash3")

MODEL_PATH_EXAMPLE = r"F:\Kandinsky-ImageSR"
MODEL_LAYOUT_HINT = (
    "Expected Diffusers bundle layout (example):\n"
    r"  F:\Kandinsky-ImageSR\model_index.json" "\n"
    r"  F:\Kandinsky-ImageSR\transformer\diffusion_pytorch_model.safetensors" "\n"
    r"  F:\Kandinsky-ImageSR\vae\diffusion_pytorch_model.safetensors"
)
