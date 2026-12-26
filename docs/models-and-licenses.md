# Model Catalog & Licensing

Models are **not bundled** in the plugin or Docker images. They are downloaded on demand with SHA256 verification into `<AIUPSCALE_DATA_DIR>/models/`, and compiled TensorRT engines are cached per `(model hash, GPU compute capability, TensorRT version, precision, shape profile)` under `<AIUPSCALE_DATA_DIR>/engines/`.

## Curated Catalog (`worker/aiupscale_worker/models/models.json`)

| Model ID | Name | Architecture | Scale | Content | Tier | License | Non-Commercial? |
|---|---|---|---:|---|---|---|:-:|
| `2x_digitalfilm_superultracompact` | 2x DigitalFilm SuperUltraCompact (Ultra-Fast Anime) | SRVGGNetCompact | 2× | Animation | Real-time | WTFPL | No |
| `2x_hfa2k_compact` | 2x HFA2k Compact (Fast Anime) | SRVGGNetCompact | 2× | Animation | Real-time | CC-BY-4.0 | No |
| `2x_animejanai_v2_span` | 2x ModernSpanimation V1 (SPAN) | SPAN | 2× | Animation | Real-time | MIT | No |
| `2x_hfa2k_span` | 2x HFA2k SPAN (Anime) | SPAN | 2× | Animation | Real-time | CC-BY-4.0 | No |
| `2x_realesr_animevideo_v3` | RealESR-AnimeVideo v3 (4x Compact) | SRVGGNetCompact | 4× | Animation | Real-time | BSD-3-Clause | No |
| `3x_realcugan_conservative` | Real-CUGAN 3x Conservative (Anime) | RealCUGAN | 3× | Animation | Real-time | MIT | No |
| `4x_animesharp` | 4x AnimeSharp (ESRGAN) | ESRGAN (RRDBNet) | 4× | Animation | Quality (pre-upscale) | CC-BY-4.0 | No |
| `2x_parimg_compact` | 2x Parimg Compact (Fast Live Action) | SRVGGNetCompact | 2× | Live action | Real-time | CC-BY-4.0 | No |
| `2x_liveaction_span` | 2x NomosUni SPAN (Live Action) | SPAN | 2× | Live action | Real-time | CC-BY-4.0 | No |
| `3x_swinir_s` | SwinIR-S 3x (Live Action) | SwinIR | 3× | Live action | Quality (pre-upscale) | Apache-2.0 | No |
| `4x_realesr_general_v3` | RealESR-General v3 (4x Compact) | SRVGGNetCompact | 4× | Live action | Real-time | BSD-3-Clause | No |
| `4x_nomos8k_span` | 4x NomosUni SPAN (Live Action) | SPAN | 4× | Live action | Quality (pre-upscale) | CC-BY-4.0 | No |
| `4x_realesrgan_x4plus` | Real-ESRGAN x4plus | ESRGAN (RRDBNet) | 4× | Live action | Quality (pre-upscale) | BSD-3-Clause | No |
| `lanczos_2x` | Lanczos 2x (Built-in Fallback) | Lanczos | 2× | General | Real-time | GPL-3.0 | No |

> Always review model license terms before installing, particularly if you drop in third-party models with non-commercial licenses.

## Adding Custom Spandrel Models

Any `.pth`, `.pt`, or `.safetensors` image super-resolution architecture supported by [Spandrel](https://github.com/chaiNNer-org/spandrel) can be added in two ways:

1. **Drop-in file:** Place the weight file in `<AIUPSCALE_DATA_DIR>/models/`. It is automatically discovered as `custom_<filename>` and can be compiled to TensorRT from the Dashboard.
2. **Custom catalog entries:** Add entries to `<AIUPSCALE_DATA_DIR>/custom_models.json` following the same schema as `models.json` to specify exact scale, content type (`animation` / `live_action`), speed tier, and license metadata.
