# WorldVerse-AR T8

[简体中文](README.md) · **English**

Plan a camera move from a still image. Preview a push, truck or orbit, compare takes, reshoot from a checkpoint, then export a video or an image sequence.

[Releases](https://github.com/T8mars/Comfyui-WorldVerse-T8/releases/latest) · [Models](https://huggingface.co/t8star/Worldverse-Comfy) · [ComfyUI Registry](https://registry.comfy.org/nodes/worldverse-t8) · [Studio source](https://github.com/T8mars/Comfyui-WorldVerse-T8/tree/studio)

## Choose an interface

| | Install | Start creating |
|---|---|---|
| **ComfyUI** | Search Manager for `worldverse-t8` by `t8star` and select 1.2.0 or later. If unavailable, install manually below | Search for `WV ·` to find 23 native V3 nodes. Try [workflow 00](example_workflows) for camera planning or 11 for editing. Both work without weights |
| **Windows Studio** | Extract the `Windows-App.zip` release asset to a writable folder. Existing portable installations can reuse their runtime | Run `启动工作室.cmd`. Choose the model folder under **模型与输出**. Open **更新** for automatic updates and rollback |

Each application runs independently. Both can use the same local model directory. GitHub releases omit weights and the Python runtime. For a fresh Studio setup, install 64-bit Python 3.12 and run `Setup.cmd` to install dependencies into a local `.venv`. Studio and the included workflow annotations use Chinese labels.

### Manual node installation

Extract `ComfyUI-WorldVerse-AR-T8-*.zip` under `ComfyUI/custom_nodes/`. Keep one copy of the node pack. Run this command from the ComfyUI directory using **ComfyUI’s Python**, then restart ComfyUI.

```sh
python -m pip install -r custom_nodes/ComfyUI-WorldVerse-AR-T8/requirements.txt
```

## First shot

1. Download **one complete folder** from [Hugging Face](https://huggingface.co/t8star/Worldverse-Comfy). Start with `WorldVerse-AR-GGUF-Q4_K` (about 24.16 GiB). Keep the encoders, VAE, tokenizer and configuration together. The node includes its own GGUF reader.
2. Place that folder under `ComfyUI/models/worldverse/` or configure [an external model path](extra_model_paths.yaml.example). Studio can select the same folder directly.
3. Open [workflow 16](example_workflows), choose a reference image and describe the scene. Try 416 × 240 at 8 fps for 32 frames. Switch to **workflow 15** once you like the move.

**Try another ending.** Open **17** from the 18 examples. The second take reuses the first 24 frames of a 32-frame shot and renders the last eight. Set `keep` to 0 to change the seed or the entire route. In Studio, use **镜头库 → 同路线多种子连拍** to queue 2–8 seeds for one camera move.

| Profile | Use |
|---|---|
| `motion8` | Scout a move with up to 8 generated views and motion interpolation, up to 32 output frames. Occlusions and apparent travel may differ from a full render |
| `turbo` | Render every frame with four inference steps and checkpoints. Compatible GPUs can requantize Q4_K to NVFP4 in memory, which may change detail |
| `saver8` | Plan around a 7 GiB budget. Actual VRAM usage depends on the shot |

Generation requires an NVIDIA CUDA GPU with BF16 support. To iterate across restarts, enable local condition reuse in advanced settings. It stores input encodings in the output directory and is off by default.

**Studio timing**　On an RTX 5090 Laptop with a 7 GiB budget, a Q4_K shot at 416 × 240 with 32 native frames took 86.69 seconds. Two more seeds with the model loaded took about 31 seconds each. The three takes used 29% less time than 1.1.1. [Test setup and limitations (中文)](实测报告.md)

[Node manual (中文)](ComfyUI.md) · [Creative guide (中文)](创作指南.md) · [Q4_K (中文)](GGUF-Q4.md) · [Upstream WorldVerse](https://github.com/YuxueYang1204/WorldVerse) · [Apache 2.0](LICENSE)

### T8star

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [Free gallery](https://www.openzhenzhen.com) · [Online AI apps](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI bundle](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
