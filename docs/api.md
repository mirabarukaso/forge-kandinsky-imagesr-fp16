# Kandinsky ImageSR API

Base URL is the WebUI origin (example `http://127.0.0.1:7860`). All routes below are under `/kandinsky-imagesr/v1`.

If the WebUI is started with `--api-auth`, send HTTP Basic auth on these routes the same way as `/sdapi/v1/*`.

## Endpoints

### `GET /kandinsky-imagesr/v1/version`

```json
{
  "version": "1.0.0",
  "kandinsky_image_sr": "1.1.2",
  "extension": "forge-kandinsky-imagesr-fp16"
}
```

### Progress polling (same as Forge generation)

API upscale registers a Forge task and calls `state.begin` / `state.end` like `txt2imgapi`, so you can poll the normal endpoint. Upscale routes are **sync** (threadpool), so progress requests are not blocked by the running job:

```http
GET /sdapi/v1/progress
```

Optional query/body field depending on client: `skip_current_image=true`.

Response fields used during ImageSR:

| Field | Meaning |
| --- | --- |
| `progress` | 0–1 from tile `sampling_step / sampling_steps` |
| `eta_relative` | ETA in seconds |
| `textinfo` | e.g. `Kandinsky ImageSR: tile 12/40 (x2)` or load/unload status |
| `state.sampling_step` / `state.sampling_steps` | tile counters |
| `state.job` | current ImageSR phase |
| `current_image` | latest stage preview (base64) when available |
| `current_task` | active task id (also returned as `task_id` / `meta.task_id` on the upscale response) |

You may pass `force_task_id` on `/upscale` (same idea as txt2img) so the client knows which task id to watch before the response returns.

### Cancel (same as Forge)

Use Forge’s existing interrupt endpoint — **do not** invent a separate ImageSR cancel URL:

```http
POST /sdapi/v1/interrupt
```

Body: `{}`. Response: `{}` (identical to a normal Forge generation interrupt).

ImageSR watches `shared.state.interrupted` between tiles (same flag as txt2img/img2img). After interrupt, the in-flight `/kandinsky-imagesr/v1/upscale` request fails with HTTP **499** and detail `ImageSR interrupted`. VRAM cleanup (release ImageSR / reload SD when applicable) still runs in `finally`.

`POST /sdapi/v1/skip` also stops ImageSR (treats `state.skipped` the same way).

### VRAM (API direct = WebUI)

API upscale uses the same path as the WebUI: optionally unload the SD checkpoint → load ImageSR → upscale → unload ImageSR → reload SD (Settings → **Unload SD checkpoint during ImageSR**, default on).

### `GET /kandinsky-imagesr/v1/status`

```json
{
  "loaded": false,
  "model_path": "",
  "dtype_mode": "",
  "attention": "",
  "device": "cuda",
  "cuda_available": true,
  "opts_model_path": ""
}
```

When loaded, also includes `vram_allocated_bytes`, `vram_reserved_bytes`, and `device_name` when CUDA is available.

### `GET /kandinsky-imagesr/v1/schema`

Returns JSON Schema for `LoadRequest`, `UpscaleRequest`, and `UpscaleBatchRequest`.

### `POST /kandinsky-imagesr/v1/load`

```json
{
  "model_path": "F:\\Kandinsky-ImageSR",
  "dtype_mode": "fp16_cast",
  "attention": "native",
  "compile_vae_decoder": false,
  "compile_vae_encoder": false,
  "compile_dit": false,
  "force_reload": false
}
```

`dtype_mode`: `fp16_cast` | `bf16` | `fp32`  
`attention`: `native` | `auto` | `flash` | `flash3`

Empty / missing bundle → HTTP 400 with a message that includes the expected layout.

### `POST /kandinsky-imagesr/v1/unload`

Body optional. Response: `{ "ok": true }`.

### `POST /kandinsky-imagesr/v1/upscale`

```json
{
  "image": "<base64 png/jpeg>",
  "scale": 2.0,
  "creativity": 4,
  "pass_mode": "auto",
  "resize_method": "lanczos",
  "model_path": "F:\\Kandinsky-ImageSR",
  "dtype_mode": "fp16_cast",
  "attention": "native",
  "save": null,
  "force_task_id": null
}
```

`model_path` / `dtype_mode` / `attention` are optional when a pipeline is already loaded (or Settings default path is set).

**Disk save (API direct only):**

- Settings → Kandinsky ImageSR → **Auto-save ImageSR API upscales** (default **on**).
- Request field `save`: omit → follow Settings; `false` → do not write this request; `true` → force save.
- Files go to `output/imagesr-upscale/YYYY-MM-DD/` (Forge date subdir). Filenames use Forge `samples_filename_pattern` with an incrementing placeholder seed (`1`, `2`, … for the WebUI process).
- PNG `parameters` text: `Kandinsky ImageSR | scale=… | creativity=… | pass_mode=… | dtype=… | Size: WxH`.
- Does **not** apply to img2img Script / Hires override paths.

Response:

```json
{
  "image": "<base64 png>",
  "width": 2176,
  "height": 1536,
  "saved_path": "F:\\sd-webui-forge-neo\\output\\imagesr-upscale\\2026-12-14\\00001-1.png",
  "task_id": "task(imagesr-XXXXXXX)",
  "meta": {
    "scale": 2.0,
    "creativity": 4,
    "pass_mode": "auto",
    "resize_method": "lanczos",
    "dtype_mode": "fp16_cast",
    "model_path": "F:\\Kandinsky-ImageSR",
    "saved": true,
    "seed": 1,
    "task_id": "task(imagesr-XXXXXXX)"
  }
}
```

### `POST /kandinsky-imagesr/v1/upscale-batch`

Same options as `/upscale`, but `images` is a list of base64 strings. Response:

```json
{
  "count": 2,
  "images": [ { "image": "...", "width": 0, "height": 0, "meta": {} } ]
}
```

## curl examples

```bash
curl -s http://127.0.0.1:7860/kandinsky-imagesr/v1/version

curl -s -X POST http://127.0.0.1:7860/kandinsky-imagesr/v1/load ^
  -H "Content-Type: application/json" ^
  -d "{\"model_path\":\"F:\\\\Kandinsky-ImageSR\",\"dtype_mode\":\"fp16_cast\",\"attention\":\"native\"}"

curl -s -X POST http://127.0.0.1:7860/kandinsky-imagesr/v1/upscale ^
  -H "Content-Type: application/json" ^
  -d "{\"image\":\"$(python -c "import base64,pathlib; print(base64.b64encode(pathlib.Path('in.png').read_bytes()).decode())")\",\"scale\":2,\"creativity\":4}"
```

## WebUI generation API (script wiring)

### txt2img — Hires override (always-on script)

Include the always-on script by title `Kandinsky ImageSR FP16`. Argument order matches the txt2img accordion:

1. mode: `Off` | `Direct (no 2nd pass)` | `Upscaler then 2nd pass`
2. model_path
3. dtype_mode
4. attention
5. pass_mode
6. creativity
7. resize_method
8. compile_vae_decoder
9. compile_vae_encoder
10. compile_dit

Enable Forge **Hires. fix** on the same request. Direct mode turns off the built-in second pass and runs ImageSR after the first sample. Amplifier mode forces the Hires upscaler to `Kandinsky ImageSR` and keeps the second diffusion pass.

```json
{
  "prompt": "example",
  "enable_hr": true,
  "hr_scale": 2.0,
  "denoising_strength": 0.35,
  "alwayson_scripts": {
    "Kandinsky ImageSR FP16": {
      "args": [
        "Direct (no 2nd pass)",
        "F:\\Kandinsky-ImageSR",
        "fp16_cast",
        "native",
        "auto",
        4,
        "lanczos",
        false,
        false,
        false
      ]
    }
  }
}
```

### img2img — standalone Script dropdown

Select script name `Kandinsky ImageSR FP16`. Argument order:

1. model_path
2. dtype_mode
3. attention
4. scale
5. pass_mode
6. creativity
7. resize_method
8. compile_vae_decoder
9. compile_vae_encoder
10. compile_dit

This path does **not** run SD diffusion; it ImageSR-upscales `init_images[0]`.
