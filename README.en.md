# WorldVerse Studio

[简体中文](README.md) · **English**

Plan and compare camera moves from a reference image, reshoot part of a take, and export frames or MP4 on Windows. Studio runs independently and can share a model folder with the [ComfyUI node pack](https://github.com/T8mars/Comfyui-WorldVerse-T8/tree/main).

[Get the app](https://github.com/T8mars/Comfyui-WorldVerse-T8/releases/latest) · [Download models](https://huggingface.co/t8star/Worldverse-Comfy) · [Studio guide (中文)](使用说明.md) · [Benchmarks (中文)](docs/实测报告.md)

## Get started

1. Extract `Windows-App.zip` into a writable folder. Release assets omit weights and the Python runtime. For a fresh installation, install 64-bit Python 3.12 and run `Setup.cmd`. Dependencies go into the local `.venv`.
2. Upgrading a v1.0 portable installation? Close Studio, back up `app`, then copy the new `app` and launcher scripts into the existing folder. Keep `runtime`, `models`, `settings`, `projects` and `outputs`.
3. Run `启动工作室.cmd`. Select the complete `WorldVerse-AR-GGUF-Q4_K` folder under **模型与输出**. Generation requires an NVIDIA CUDA GPU with BF16 support. Studio uses a Chinese interface.
4. Try 416 × 240, 32 frames at 8 fps. Use **运镜快看** for eight model views plus interpolated in-between frames and **全帧加速** for full-frame inference. Two included practice shots are available under **导入** without a model.
5. Select **镜头库 → 同路线多种子连拍** to queue 2–8 consecutive seeds for one camera move. Compatible takes can reuse the loaded weights. Use **队列 → 停止并释放显存** to cancel the current job, pause the queue and release Studio’s model memory.

With Q4_K on an RTX 5090 Laptop and a 7 GiB budget, a 416 × 240 shot with 32 native frames took 86.69 seconds. Additional seeds took about 31 seconds each. Speed varies with hardware and system load.

## Updates

Studio checks GitHub stable releases in the background, verifies the application ZIP using SHA-256 and activates it on the next launch. If startup fails, the following launch restores the working version. Use **更新** to disable automatic checks, download manually or roll back. Updates leave the runtime, models, preferences, projects and output intact. Version 1.2 can read checkpoints and cached inputs from 1.1.x.

### T8star

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [Free gallery](https://www.openzhenzhen.com) · [Online AI apps](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI bundle](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
