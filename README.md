# forge-kandinsky-imagesr-fp16

Forge Neo extension that ports [Kandinsky ImageSR 2.0](https://github.com/kandinskylab/kandinsky-image-sr) (via the miraSubPack Diffusers runtime) into Stable Diffusion WebUI Forge.

- **Standalone img2img**: Scripts dropdown → pure ImageSR upscale of the init image (Comfy `LoadImage → Upscale` equivalent).
- **Hires. fix override** (txt2img accordion), two modes:
  - **Direct (no 2nd pass)** — recommended default experience: disable Forge’s second diffusion pass and upscale with ImageSR.
  - **Upscaler then 2nd pass** — register/use `Kandinsky ImageSR` as the Hires upscaler, then run the normal Forge second pass (closer to “ImageSR as amplifier” graphs).
- **REST API**: `/kandinsky-imagesr/v1/*` — see [docs/api.md](docs/api.md).
- **License**: MIT (same as miraSubPack).

## Requirements

- Forge Neo with CUDA
- A local Diffusers ImageSR bundle (transformer + FLUX VAE)
- Diffusers with Kandinsky transformer support. Upstream ImageSR documents `diffusers>=0.41.0`; Forge may ship an older pin with backports — use the Forge venv as-is and only upgrade Diffusers if load fails. See `requirements.txt` / `install.py`.

On GPUs without native bf16 (e.g. Titan RTX), use **`fp16_cast`** (default) or `fp32`. Prefer `fp16_cast`.

## Performance reference (miraSubPack, Titan RTX)

The extension vendors the same `kandinsky_image_sr` runtime and `fp16_cast` path as miraSubPack ImageSR. The table below is copied from the miraSubPack README benchmark (not re-run inside Forge). Your timings may differ slightly with Forge’s Diffusers pin, driver, or SD unload/reload overhead.

### ImageSR dtype benchmark (Titan RTX, sm75)

- GPU: Titan RTX (no native bf16). Env: `venv-sage22`, Python 3.12, torch 2.14.1+cu132, diffusers 0.43.0, native SDPA attention.
- Input: 1088×768 test image, creativity 4, local bundle `F:\Kandinsky-ImageSR`.
- 1 warmup + mean of 2 timed runs (**model load excluded**). Peak VRAM = `torch.cuda.max_memory_allocated` during the timed run.
- `bf16` refused on this GPU (same gate as the loader).

| dtype_mode | x2 s/image | x2 peak VRAM | x4 s/image | x4 peak VRAM |
|---|---:|---:|---:|---:|
| bf16 | n/a | n/a | n/a | n/a |
| fp32 | 28.9 | 18.3 GiB | 108.0 | 18.5 GiB |
| fp16_cast | 8.6 | 11.0 GiB | 33.5 | 11.2 GiB |

On this GPU, `fp16_cast` is about **3.4× faster** than `fp32` and saves roughly **7 GiB** peak VRAM versus fp32. Raw JSON from miraSubPack: `miraSubPack/examples/Kandinsky_ImageSR_bench.json` (mean seconds: fp32 x2 28.875, x4 108.013; fp16_cast x2 8.595, x4 33.529).

## Model layout (example)

Default path in the UI is **empty**. Set it in the script, in **Settings → Kandinsky ImageSR**, or in the API `load` body. Example directory:

```text
F:\Kandinsky-ImageSR\
  model_index.json
  transformer\
    config.json
    diffusion_pytorch_model.safetensors
  vae\
    config.json
    diffusion_pytorch_model.safetensors
```

If the path is empty or files are missing, the extension raises a clear error with this layout hint.

## Progress and VRAM

During upscale, the extension drives Forge’s progress bar and `textinfo` (tile `n/N`, pass `x2` / `x4`, loading / unloading messages). With **live previews** enabled, a preview updates after each SR stage.

By default (**Settings → Kandinsky ImageSR → Unload SD checkpoint during ImageSR**), the loaded diffusion checkpoint is unloaded before ImageSR runs and reloaded afterward when one was in memory. ImageSR weights are released before reload so both models do not sit on the GPU at once. Turn this off only if you have spare VRAM and accept slower / OOM-prone runs.

## Install

1. Place this folder at `extensions/forge-kandinsky-imagesr-fp16` (already the case in this workspace).
2. Restart WebUI so `install.py` can soft-check Diffusers / accelerate.
3. Point the model path at your bundle (example `F:\Kandinsky-ImageSR`).

## UI usage

### img2img standalone

1. Open **img2img**, load an image.
2. Scripts → **Kandinsky ImageSR FP16**.
3. Set model path (or Settings default), scale (prefer **1 / 2 / 4**), creativity, `pass_mode`.
4. Generate — output is ImageSR only (no SD sampling).

### txt2img Hires override

1. Enable **Hires. fix** and set `hr_scale` / resize targets as usual.
2. Open accordion **Kandinsky ImageSR FP16**.
3. Choose:
   - **Direct (no 2nd pass)** — first pass at base size, then ImageSR to the Hires target.
   - **Upscaler then 2nd pass** — forces Hires upscaler to `Kandinsky ImageSR`, then Forge’s denoising second pass.
4. Set model path / dtype / creativity as needed.

Gallery “upscale” (sparkle) with Direct mode uses the registered upscaler path and `denoising_strength=0` so the firstpass image is kept.

### Controls (shared)

| Control | Notes |
|--------|--------|
| `dtype_mode` | `fp16_cast` (default), `bf16`, `fp32` |
| `scale` | 1.0–8.0; calibrated presets **1 / 2 / 4** |
| `pass_mode` | `auto` (cascade when scale>4), `single`, `cascade` |
| `creativity` | 0–8 (default 4) |
| `resize_method` | lanczos / bicubic / bilinear / area / nearest-exact |
| `attention` | `native` default; flash*/auto need matching GPUs/packages |
| compile_* | optional `torch.compile`; leave off unless batching many images |

## API save (direct upscale only)

`POST /kandinsky-imagesr/v1/upscale` and `upscale-batch` can write under `output/imagesr-upscale/[date]/`. **Settings → Kandinsky ImageSR → Auto-save ImageSR API upscales** defaults to on. Send `"save": false` on a request to skip saving that call; omit the field to follow Settings. Placeholder seeds increment per process. img2img Script / Hires override use Forge’s normal save paths instead.

Cancel an in-flight API upscale with Forge’s normal **`POST /sdapi/v1/interrupt`** (same as generation Stop). Poll progress with **`GET /sdapi/v1/progress`** the same way as txt2img (tile steps, `textinfo`, optional preview). ImageSR also follows the same SD unload / reload VRAM path as the WebUI when that setting is on.

## API

Full reference: [docs/api.md](docs/api.md).

Quick check:

```bash
curl http://127.0.0.1:7860/kandinsky-imagesr/v1/version
curl http://127.0.0.1:7860/kandinsky-imagesr/v1/status
```

Load + upscale:

- `POST /kandinsky-imagesr/v1/load`
- `POST /kandinsky-imagesr/v1/upscale`
- `POST /kandinsky-imagesr/v1/upscale-batch`
- `POST /kandinsky-imagesr/v1/unload`

txt2img / img2img can also drive the script via `alwayson_scripts` / `script_name` (argument order documented in `docs/api.md`).

## Credits

- [kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr)
- miraSubPack Kandinsky ImageSR nodes (Diffusers runtime + `fp16_cast` path)
