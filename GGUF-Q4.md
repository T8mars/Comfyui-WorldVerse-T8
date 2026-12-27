# WorldVerse-AR · GGUF Q4_K 使用说明

## 选哪个文件

工作室和 ComfyUI 节点都选择 **`WorldVerse-AR-GGUF-Q4_K` 整个目录**。两边可以直接读取同一目录，分别启动和运行。从 [Hugging Face](https://huggingface.co/t8star/Worldverse-Comfy) 下载该目录。GitHub 发布包不含模型。独立使用节点只需要这份模型目录和节点本身。

| 位置 | 操作 |
| --- | --- |
| WorldVerse Studio | 在「模型与输出」点击「重新扫描」，选择带 GGUF Q4_K 的目录。点击「快速检查」和「保存路径」。若此前保存了 NVFP4 试拍或 BF16 对照，点「匹配当前模型精度」 |
| ComfyUI | 放到 `ComfyUI/models/worldverse/` 下，或按下文配置外置路径。重新启动宿主，打开 `01` 工作流，在「WV · 模型与显存」中选择该目录 |
| 性能 | 精度用「自动」或 `q4_k`。首选自动档。显存有限时可选省显存档，每组 1 层，关闭预取，使用 Lite 解码。无需启用磁盘权重转换缓存 |
| 暂时不生成 | 工作室只看「构图」或「几何」预览。节点用 `00` 相机预演，不接生成节点。已有两条成片时可用 `11` 的工作台素材练习对比与剪辑 |

例如在 `ComfyUI/extra_model_paths.yaml` 中添加以下条目。保持原有配置不动，修改示例路径以匹配实际位置。离线包解压后的模型同样可以指定。

```yaml
t8_worldverse_q4:
  worldverse: D:/AI/models/WorldVerse-AR-GGUF-Q4_K
```

**请保留同目录的配套文件。** `WorldVerse-AR-Q4_K.gguf` 是去噪主干和控制分支，约 10.58 GiB。目录合计约 24.16 GiB，另有 UMT5、CLIP、Wan VAE、分词器、Lite 和估深模型。没有原始七分片也能使用。`config.json` 和原版索引仅描述架构，实际加载文件由 `t8_compact.json` 指定。`conversion.json` 是转换记录，`SHA256SUMS.txt` 为逐文件校验值。

两边都有自己的 GGUF 读取和逐层解码代码，不必安装 llama.cpp、Ollama、ComfyUI-GGUF 或外置推理服务。请用专用的 WorldVerse-AR 节点。普通 Wan 模型不含本模型需要的相机条件、控制分支、AR 历史与蒸馏输出结构。通用 GGUF 容器支持不等于架构支持。可参看 [WorldVerse-AR 配置](https://huggingface.co/Yuppie1204/WorldVerse-AR/blob/706672f6e8392e015944ab6d7c3cac0cd4b240dc/config.json) 和 [ComfyUI-GGUF 的架构分派](https://github.com/city96/ComfyUI-GGUF/blob/main/loader.py)。

## 体积、速度与主存

- 主权重源数据为 17,283,876,416 个 FP32 参数，裸数据约 64.39 GiB。Q4_K 与 BF16 混合后约 10.58 GiB。与同项目 FP4 精简文件的体积接近，编码器仍占额外空间。仅指磁盘权重，显存与系统内存还要容纳激活、历史和其他模型。
- Q4_K 以压缩字节驻留，进入对应线性层才解码成 BF16 参与矩阵乘法。支持按层卸载和预取。CUDA 解码在真正生成时先做小块数值比对。未通过则用分块 PyTorch 解码。运行记录中的 `gguf_backend` 可查看路径。`turbo` 和 `motion8` 在原生 NVFP4 检测通过后会于内存中重新量化主干矩阵，可分层卸载。查看 `matrix_backend` 可确认实际运算方式。细节可能变化，精度选择仍保留 `auto`。
- 单图 32 帧时，原有 FP8 / NVFP4 实测的末块 INT8 历史从 832 × 480 的约 10.80 GiB 增至 1280 × 720 的约 24.92 GiB。权重位宽不会改变这部分的令牌数。本次 Q4_K 验证只运行 416 × 240。请勿用小画幅的数据推算 480p、720p 或实体低显存卡的表现。
- 自动历史在本版 Q4_K 的估算 BF16 历史达到 8 GiB 时优先改用 INT8，可能影响细节。需要 BF16 历史可明确选混合或主存，容量不足时改为重算。主存保护保留画幅、轨迹、参考图和帧数。历史重算可能很慢。
- 对像素数达到 1280 × 720 的镜头，权重、预填充或采样阶段若连续两次采样可用主存低于 2 GiB，或一次低于 1 GiB，会在检查点中止并保留已写出的内容。工作室会暂停后续队列，节点将报告该任务的错误。该机制只在算子间检查，不能保证避免所有系统卡顿。日常先用低清或相机预览确认运镜。

## v1.0 低显存试拍记录

单图教室推近，水平视场角 65°，位移 0.65，种子 42。输出为 416 × 240、32 帧、8 fps、4 秒。两端都将 Q4_K 主干按层解码到 BF16，使用 SDPA、Lite 解码器和主存历史，每组 1 层，关闭预取，规划预算 7 GiB。运行记录的 `plan.precision` 为 `q4_k`，`gguf_backend` 为 `nvrtc`。两个 MP4 的摘要完全相同。

要复现实测设置，可在工作室选择单图推进，或在 ComfyUI 使用示例 15，切换到 `saver8`、7 GiB 预算，使用自己的首图。试拍参数是低画幅起点。工作室另设的 7 GiB 分配器上限只用于本次验证，工程保存的是规划预算。详见 [实测报告](实测报告.md)。

## 转换和文件检查

本机从 [Yuppie1204/WorldVerse-AR 的固定版本](https://huggingface.co/Yuppie1204/WorldVerse-AR/tree/706672f6e8392e015944ab6d7c3cac0cd4b240dc) 直接转换。检索时未发现已验证的对应 Q4_K 发布物。本文件是第三方本地转换。

| 规则 | 结果 |
| --- | --- |
| 主干的自注意力、交叉注意力和前馈线性矩阵 | 480 个 Q4_K 张量，16,148,070,400 个参数 |
| 控制分支、相机及输入输出投影、PDD 头、归一化、偏置等 | 1,579 个 BF16 张量，1,135,806,016 个参数 |
| GGUF v3 | 小端，32 字节对齐，架构 `worldversear`，量化版本 2。三个时域核为 1 的五维卷积保留原形状元数据，加载时还原 |
| Q4_K | 每 256 个数使用 144 字节，含 4 位量化值、比例与最小值。总成本为每个参数 4.5 位。见 [GGUF 说明](https://huggingface.co/docs/hub/gguf) 与 [GGML 参考实现](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) |

源码目录的 `tools/make_gguf.py` 通过 ggml-base 的 `ggml_quantize_chunk` 调用 Q4_K 参考量化器。默认两个低优先级 CPU 线程，按约 4 MiB 输入分块，读取目标上限 96 MiB/s。低于 6 GiB 可用主存时暂停下一块。仅转换阶段用到该库。

转换时逐片对照上游 SHA-256，用 gguf-py 核对 2,059 个张量的类型、形状、位置与字节数。在每个 Q4_K 矩阵的第一批数据中取首、中、尾三个完整块，共 368,640 个值，记录相对 L2 误差。该指标检查量化数值，不能衡量镜头的视觉质量。GGUF 布局见 [格式规范](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)。

保留原始 LICENSE、README 和来源信息。LightVAE 与 Depth Anything 分别来自 [lightx2v/LightVAE](https://huggingface.co/lightx2v/LightVAE) 和 [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)。
