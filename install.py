"""Soft dependency check for forge-kandinsky-imagesr-fp16. Does not pin Forge root deps."""

from __future__ import annotations

import launch


def _warn(msg: str) -> None:
    print(f"[forge-kandinsky-imagesr-fp16] {msg}")


try:
    import importlib.metadata as metadata

    diffusers_version = metadata.version("diffusers")
except Exception:
    diffusers_version = None
    _warn("Diffusers is not installed. ImageSR load will fail until Diffusers is available.")

if diffusers_version is not None:
    try:
        from packaging.version import Version

        if Version(diffusers_version) < Version("0.41.0"):
            _warn(
                f"Diffusers {diffusers_version} is older than upstream ImageSR's 0.41.0 requirement. "
                "Forge may still work if transformer_kandinsky / attention_backend are backported. "
                "If load fails, upgrade Diffusers in this venv (do not change Forge root requirements.txt lightly)."
            )
        else:
            _warn(f"Diffusers {diffusers_version} OK.")
    except Exception as exc:
        _warn(f"Could not parse Diffusers version ({diffusers_version!r}): {exc}")

if not launch.is_installed("accelerate"):
    _warn("accelerate is not installed; ImageSR may fail to load. Install accelerate>=0.31.0 in the Forge venv.")
