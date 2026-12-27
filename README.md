# WorldVerse Studio

**简体中文** · [English](README.en.md)

Windows 本地运镜与剪辑工作室。用一张照片预演相机、比较镜头、续拍后半段，再导出帧序列和 MP4。可独立运行，也能与 [ComfyUI 版本](https://github.com/T8mars/Comfyui-WorldVerse-T8/tree/main) 共用模型目录。

[下载应用包](https://github.com/T8mars/Comfyui-WorldVerse-T8/releases/latest) · [下载模型](https://huggingface.co/t8star/Worldverse-Comfy) · [使用说明](使用说明.md) · [实测数据](docs/实测报告.md)

## 开始使用

1. 解压 `Windows-App.zip` 到可写目录。发布包不含模型和 Python。首次安装请准备 64 位 Python 3.12，运行 `Setup.cmd`，在应用目录创建独立的 `.venv`。
2. 已有 v1.0 便携版时，先关闭工作室，备份旧版 `app`。将新版 `app` 和启动脚本复制到原目录，保留 `runtime`、`models`、`settings`、`projects` 和 `outputs`。
3. 双击 `启动工作室.cmd`。在「模型与输出」选择完整的 `WorldVerse-AR-GGUF-Q4_K` 文件夹。生成需要支持 BF16 的 NVIDIA CUDA 显卡。
4. 初试用 416 × 240、32 帧、8 fps。「运镜快看」用 8 个原生机位补间选镜，「全帧加速」每帧都由模型生成。也可以在「导入」选择工作台练习镜头，无需模型。

## 自动更新

启动后自动检查 GitHub 稳定版。应用包经 SHA-256 验证后下次启动切换，首次启动异常会回退。右上角「更新」可关闭、手动检查或回退。模型路径、运行环境、设置、工程和输出保持不变。从 1.1.0 升到 1.1.1 时，原有断点和输入编码缓存仍可使用。

### T8star

[哔哩哔哩](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线 AI 应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
