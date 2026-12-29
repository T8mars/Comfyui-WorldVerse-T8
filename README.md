# WorldVerse-AR T8

**简体中文** · [English](README.en.md)　

从一张图设计相机运动。先预演推近、横移或环绕，再生成镜头、对比机位、改拍后半段，最后导出视频或逐帧图像。

[下载发布包](https://github.com/T8mars/Comfyui-WorldVerse-T8/releases/latest) · [模型下载](https://huggingface.co/t8star/Worldverse-Comfy) · [ComfyUI Registry](https://registry.comfy.org/nodes/worldverse-t8) · [Studio 源码](https://github.com/T8mars/Comfyui-WorldVerse-T8/tree/studio)

## 选择使用方式

| | 安装 | 开始创作 |
|---|---|---|
| **ComfyUI** | 在 Manager 搜索 `worldverse-t8`（发布者 `t8star`），选 1.2.0 或更新版本。未列出时可手动安装 | 23 个原生 V3 节点，搜索 `WV ·`。先试 [00 相机预演](example_workflows) 或 11 工作台剪辑，无需模型 |
| **Windows Studio** | 下载 Release 的 `Windows-App.zip`，解压到可写目录。已有旧版运行环境可直接沿用 | 双击 `启动工作室.cmd`，从「模型与输出」选择模型目录。右上角「更新」可设置自动更新和回退 |

两个程序各自推理，可以共用同一份模型。GitHub 发布包均不含模型和 Python 运行环境。全新安装 Studio 需先安装 64 位 Python 3.12，再运行 `Setup.cmd`，它会在本地 `.venv` 安装依赖。

### 手动安装节点

解压 `ComfyUI-WorldVerse-AR-T8-*.zip` 到 `ComfyUI/custom_nodes/`，同一节点只保留一份。用 **ComfyUI 自己的 Python** 在 ComfyUI 根目录执行以下命令，再重启宿主。

```sh
python -m pip install -r custom_nodes/ComfyUI-WorldVerse-AR-T8/requirements.txt
```

## 第一个镜头

1. 从 [Hugging Face](https://huggingface.co/t8star/Worldverse-Comfy) 下载 **一个完整目录**，推荐 `WorldVerse-AR-GGUF-Q4_K`，约 24.16 GiB。保留编码器、VAE、分词器和配置。无需另装 GGUF 节点。
2. 放到 `ComfyUI/models/worldverse/`，或在 [外部路径配置](extra_model_paths.yaml.example) 中指定已有模型目录。Studio 也可直接选择该目录。
3. 打开 [示例工作流](example_workflows) **16**，选择自己的首图，写一句场景描述。先用 416 × 240、32 帧、8 fps 选镜，满意后用 **15** 逐帧生成。

**选另一种结尾**　18 套示例中的 **17** 会连续拍两条 32 帧镜头，第二条沿用前 24 帧，只生成新的 8 帧。要换种子或整条换路线，把「B 沿用 A 前几帧」设为 0。Studio 可在「镜头库 → 同路线多种子连拍」一次排入 2–8 条。

| 性能档 | 适合 |
|---|---|
| `motion8` 运镜快看 | 最多 8 帧由模型生成，其余用运动补偿补齐，最长 32 帧。快速检查方向与节奏，遮挡和位移可能失真 |
| `turbo` 全帧加速 | 每帧都参与四步推理，支持续算。兼容设备可将 Q4_K 在内存转为 NVFP4，细节可能变化 |
| `saver8` 省显存 | 按 7 GiB 上限规划，优先节省显存。实际占用随镜头变化 |

生成需要支持 BF16 的 NVIDIA CUDA 显卡。反复调整同一镜头时，可在高级选项中开启「跨启动复用」，编码仅保存在本地输出目录，默认关闭。

**Studio 连拍实测**　同一张首图，Q4_K、416 × 240、32 个原生帧，RTX 5090 Laptop 限额 7 GiB。首条 86.69 秒，复用模型换种子每条约 31 秒。三条合计比 1.1.1 节省 29%。[测试条件与限制](实测报告.md)

[节点手册](ComfyUI.md) · [创作指南](创作指南.md) · [Q4_K 说明](GGUF-Q4.md) · [上游 WorldVerse](https://github.com/YuxueYang1204/WorldVerse) · [Apache 2.0](LICENSE)

### T8star

[哔哩哔哩](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线 AI 应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
