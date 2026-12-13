# immich-v100

为 [Immich](https://immich.app) 的机器学习服务（Immich ML）在 NVIDIA Tesla V100 上手写的推理加速前端。

它提供和 Immich ML 一样的 HTTP 接口，自己处理下表中的任务，其余请求（其他模型、文本查询等）原样转发给原来的 Immich ML（比如 Immich 服务器自带的）。Immich 这边只要把机器学习地址指向它。

| 任务 | 模型 | 输入 |
|---|---|---|
| OCR（文字检测 + 识别） | PP-OCRv6_medium | 任意图片格式 |
| 智能搜索图片向量（CLIP 视觉） | nllb-clip-large-siglip__v1 | JPEG、PNG（其他格式转发给 Immich ML） |
| 人脸检测 + 人脸特征 | antelopev2 | JPEG、PNG（其他格式转发给 Immich ML） |

三项任务都不处理 CMYK、损坏或截断的 JPEG，以及 16 位灰度和动画 PNG：这类图片 Pillow 的解码结果与本项目的解码器不同，或者直接报错（16 位灰度 PNG 在 Pillow 里几乎变成全白），所以交给 Immich ML。一个请求里只有处理不了的那项转发，其余照常在本服务完成。

## 性能

测试环境：Tesla V100 32 GB，Windows 10，对比对象是 Immich ML（onnxruntime 1.27 CUDA，FP32），两边都通过 HTTP 请求。

- 每项都用新启动的服务实例：先预热一遍，再测单路请求，然后逐级增加并发。
- "多路"取吞吐不再明显增加（再加一路涨幅不到 10%）的最低并发数，两边用同一个并发数。
- 显存是进程的独占显存，内存是进程的私有内存（含 CUDA 运行时和库）。
- immich-v100 用默认配置：OCR 2 个句柄，CLIP 1 个，人脸 2 个。

测试图：
- OCR 和 CLIP：140 张（40 张真实照片 + 100 张合成图）。
- 人脸（有人脸）：70 张，由 7 张有人脸的照片缩放、翻转、裁剪、旋转、转灰度得到，平均每张 1.4 张脸。
- 人脸（无人脸）：40 张没有人脸的真实照片。
- 全部任务：同样 40 张真实照片，每张各发 OCR、CLIP、人脸三种请求。

**单请求延迟（中位数，越低越好）**

| 任务 | Immich ML | immich-v100 | 快 |
|---|---|---|---|
| OCR | 170 ms | 43 ms | 4.0 倍 |
| CLIP 图片向量 | 86 ms | 33 ms | 2.6 倍 |
| 人脸（有人脸） | 29 ms | 12 ms | 2.4 倍 |
| 人脸（无人脸） | 23 ms | 8 ms | 2.8 倍 |
| 全部任务（三种请求混在一起） | 87 ms | 33 ms | 2.6 倍 |

**吞吐（每秒处理的请求数，越高越好）**

| 任务 | 并发 | Immich ML | immich-v100 | 提升 |
|---|---|---|---|---|
| OCR | 1 路 | 5.4 次/秒 | 21.1 次/秒 | 3.9 倍 |
| OCR | 2 路 | 7.1 次/秒 | 22.8 次/秒 | 3.2 倍 |
| CLIP 图片向量 | 1 路 | 11.3 次/秒 | 29.7 次/秒 | 2.6 倍 |
| CLIP 图片向量 | 2 路 | 14.3 次/秒 | 30.8 次/秒 | 2.2 倍 |
| 人脸（有人脸） | 1 路 | 31.3 次/秒 | 77.4 次/秒 | 2.5 倍 |
| 人脸（有人脸） | 3 路 | 60.6 次/秒 | 123.9 次/秒 | 2.0 倍 |
| 人脸（无人脸） | 1 路 | 45.8 次/秒 | 115.6 次/秒 | 2.5 倍 |
| 人脸（无人脸） | 3 路 | 101.3 次/秒 | 187.9 次/秒 | 1.9 倍 |
| 全部任务 | 1 路 | 8.2 次/秒 | 28.3 次/秒 | 3.5 倍 |
| 全部任务 | 2 路 | 10.8 次/秒 | 31.4 次/秒 | 2.9 倍 |

**显存（越低越好）**

| 任务 | 并发 | Immich ML | immich-v100 | 变化 |
|---|---|---|---|---|
| OCR | 1 路 | 2.90 GB | 1.71 GB | −41% |
| OCR | 2 路 | 3.88 GB | 1.71 GB | −56% |
| CLIP 图片向量 | 1 路 | 2.22 GB | 1.35 GB | −39% |
| CLIP 图片向量 | 2 路 | 2.25 GB | 1.35 GB | −40% |
| 人脸（有人脸） | 1 路 | 1.18 GB | 1.05 GB | −11% |
| 人脸（有人脸） | 3 路 | 1.40 GB | 1.05 GB | −25% |
| 人脸（无人脸）\* | 1 路 | 0.41 GB | 1.03 GB | +152% |
| 人脸（无人脸）\* | 3 路 | 0.59 GB | 1.03 GB | +73% |
| 全部任务 | 1 路 | 4.70 GB | 3.36 GB | −28% |
| 全部任务 | 2 路 | 5.41 GB | 3.36 GB | −38% |

**内存（越低越好）**

| 任务 | 并发 | Immich ML | immich-v100 | 变化 |
|---|---|---|---|---|
| OCR | 1 路 | 7.3 GB | 4.2 GB | −42% |
| OCR | 2 路 | 8.4 GB | 4.2 GB | −50% |
| CLIP 图片向量 | 1 路 | 4.2 GB | 3.3 GB | −21% |
| CLIP 图片向量 | 2 路 | 4.2 GB | 3.3 GB | −21% |
| 人脸（有人脸） | 1 路 | 3.4 GB | 3.1 GB | −10% |
| 人脸（有人脸） | 3 路 | 3.7 GB | 3.1 GB | −15% |
| 人脸（无人脸）\* | 1 路 | 2.2 GB | 3.0 GB | +37% |
| 人脸（无人脸）\* | 3 路 | 2.4 GB | 3.0 GB | +25% |
| 全部任务 | 1 路 | 9.1 GB | 5.9 GB | −35% |
| 全部任务 | 2 路 | 9.9 GB | 6.0 GB | −40% |

\* 没有人脸的图里，Immich ML 只加载了人脸检测模型；遇到第一张人脸才加载人脸特征模型，显存和内存随之升到"人脸（有人脸）"那一行的水平（显存 1.2~1.4 GB），都比 immich-v100 高。immich-v100 启动时两个模型都已加载，没有首次加载的等待。

immich-v100 的显存不随并发增加，因为所有请求共用同一组引擎和显存池；Immich ML 每多一路并发都要多占显存。显存本身更低，是因为 Tensor Core 读取的权重只在显存里保留一份 fp16 拆分，不再另存 FP32 原件，激活值的显存按计划复用。

## 准确性

- **OCR 文字和框：** 在 440 张测试图（真实照片和合成图）上，识别出的文字和框与 Immich 逐位一致。唯一例外：Immich 用的 numpy `argsort` 不稳定，宽高比相同的文本框可能被分到不同批次，440 张里有 1 行文字因此不同，人工核对是 Immich 那边错了。
- **OCR 分数：** 检测分数、识别分数与 Immich 的差在 1e-5 量级。两边都在 GPU 上算，求和顺序不同；onnxruntime 自己的 CPU 和 GPU 结果之间也有这个量级的差。
- **CLIP 向量：** 前处理（解码、BICUBIC 缩放、归一化）与 Immich 逐位一致。线性层默认用降一档的精度（权重只取 fp16、Tensor Core 直接累加，见下文），300 张测试图上向量与 Immich 的余弦差（1 - cos）最大 3.7e-7，对相似度搜索没有影响；`IV100_GEMM_PREC=0` 回到 FP32 精度（1e-8 量级，模型慢约 10 ms）。
- **人脸：** 在测试图上（370 张图、114 张脸），检测到的人脸数和框（取整后）与 Immich 完全一致，分数差 < 1e-6。对齐（Umeyama + `warpAffine`）在关键点相同时与 Immich 逐位一致；关键点与 Immich 只差 float32 的最后一位，但会让对齐图上少数像素变化，所以特征向量的余弦差最大 3.5e-5（101 张脸）。这比 Immich 自己用 onnxruntime 在 CPU 和 GPU 上算出的差（5.6e-5）还小。
- **输出确定：** 同一张图反复请求结果逐位相同，并发与串行结果也相同。Immich ML 在 GPU 上做不到这一点。
- **调优缓存：** 每个卷积和矩阵乘用哪种内核，是首次运行时按实测耗时选出来的，结果记在 `models/cudnn_algos.txt`，之后固定不变。不同机器选出的组合可能不同，这只影响分数的末位：用全新的调优缓存复测 440 张图，输出的文字和框不变，OCR 分数的变化不超过 3e-5。

## 原理概要

- **自写推理引擎：** 读入从 ONNX 导出的计算图，在主机端做算子融合、布局转换和显存规划，再用 CUDA Graph 一次性提交。卷积、矩阵乘和逐元素运算的内核都是运行时用 NVRTC 生成的。
- **FP32 精度的 Tensor Core 计算（tc2）：** 用 `mma.sync.m8n8k4` 做 3xFP16：把每个数拆成高、低两半，算三项乘积再用 FP32 累加；权重按输出通道缩放到 2 的幂，避免低半部分掉进 fp16 的次正规数。误差与 cuDNN FP32 相当，速度约为它的 1.5~2 倍。
  - CLIP 的线性层用降一档的精度：权重只保留 fp16（每步两项乘积，共享内存里的权重减半），Tensor Core 直接累加到 FP32 累加器，块更大，矩阵乘约快三分之一。
  - 人脸模型的特征图小（7×7、14×14）、批次小，按 K 维切分到多个线程块再按固定顺序归约（split-K），才能占满 GPU；同一张图的几张脸一起算。
- **识别跳过填充列：** 识别批次里补零的列离文字足够远（感受野之外）时，骨干网络只算文字附近的列，其余由常量列复制；SE 均值按全宽的求和顺序计算，结果逐位不变。
- **与 Immich 位精确的前处理：** 在 GPU 上复现 Pillow 的 LANCZOS / BICUBIC 缩放、OpenCV 的 INTER_LINEAR / INTER_AREA 缩放，以及 numpy 的求和顺序。透视变换系数调用和 Immich 同一个 OpenBLAS 库求解。
- **流水线：** libjpeg-turbo SIMD 解码时分段上传（每段立即提交，Windows 的 WDDM 驱动否则会把拷贝攒到解码结束）；OCR 检测结果先只下载掩码，人脸检测只下载候选框；同宽度的识别批次合并；多个请求共用同一组引擎和显存池。

## 环境要求

- Windows 10 x64。
- NVIDIA Volta 架构 GPU（sm_70，例如 Tesla V100）。内核只为 sm_70 编译。
- 编译工具链：
  - Visual Studio 2022/2026，需要安装 MSVC v143 14.44 工具集（CUDA 12.9 不支持 v145）。
  - CUDA 12.9。
- 克隆时带上子模块：`git clone --recursive`（已经克隆的：`git submodule update --init`）。子模块在 `third_party/`：`libjpeg-turbo-src` 是 libjpeg-turbo 3.1.2 源码，`nlohmann-json` 是 nlohmann/json 3.11.3。
- 需要另外下载的二进制（官方只提供二进制包，不能做成子模块），放到 `third_party/`：
  - cuDNN 9.10 → `third_party/cudnn/{include,lib/x64,bin}`。
  - OpenCV 4.14 Windows 预编译包 → `third_party/opencv/`。
  - NASM 2.16.03 → `third_party/nasm-2.16.03/`，然后用 `tools/build_libjpeg_turbo.cmd` 编出静态库 `third_party/libjpeg-turbo/`。
- Python 3.13（推荐用 [uv](https://docs.astral.sh/uv/) 管理），仓库根目录建 `.venv`，装 `cmake ninja numpy onnx onnxruntime pillow httpx`。
- 本机一份 Immich ML 的安装（不需要运行它）：
  - 模型从它的缓存目录导出。
  - 生成参考答案时要调用它自己的代码。
  - 部署时从它的 Python 环境复制 numpy 自带的 OpenBLAS。
- 一个在运行的 Immich ML 接收转发，一般就是 Immich 服务器自带的那个。

## 编译和部署

```bat
rem 1. 告诉工具 Immich ML 装在哪（模型缓存、参考答案、OpenBLAS 都从这里取）、服务装到哪、其余请求转发给谁
setx IV100_IMMICH_ML D:\path\to\immich-ml
setx IV100_DEST D:\path\to\immich-v100-service
setx IV100_UPSTREAM http://<Immich 服务器>:3003

rem 2. 导出模型：models\{det,rec}.{json,bin} + rec_charset.json（OCR）、clipv.*（CLIP）、facedet.* / facerec.*（人脸）
.venv\Scripts\python.exe tools\export.py
.venv\Scripts\python.exe tools\export_clip.py
.venv\Scripts\python.exe tools\export_face.py

rem 3. 编译（Release，Ninja）
build.cmd

rem 4. 部署为服务（管理员）：本服务占用 :3003，计划任务 "Immich V100" 开机启动
powershell -ExecutionPolicy Bypass -File tools\deploy.ps1
```

最后在 Immich 的管理设置里，把机器学习地址改成本服务（`http://<本机>:3003`）。

不用部署脚本的话，手动摆出服务目录：

```
<服务目录>\app.py     service\app.py
<服务目录>\bin\      build\immich_v100.dll、OpenCV 的 opencv_world4140.dll、cuDNN 的全部 DLL、numpy 自带的 libscipy_openblas64_*.dll
<服务目录>\models\   models\ 下导出的模型，以及 cudnn_algos.txt 和 jit_cache\（调优和内核缓存，没有也能运行，首次启动会重新生成）
```

1. 给服务建一个 Python 环境，装 `fastapi uvicorn httpx python-multipart numpy orjson`。
2. 设置 `IV100_UPSTREAM` 指向原来的 Immich ML，运行 `python app.py`。
3. 在 Immich 的管理设置里把机器学习地址改成本服务。

numpy 的 OpenBLAS 要取自和 Immich ML 相同版本的 numpy，否则 OCR 裁剪和人脸对齐不保证与 Immich 逐位一致。导出模型和生成参考答案仍然需要能访问 Immich ML 的模型缓存和 Python 环境。

## 配置

都是环境变量，前缀 `IV100_`。

| 变量 | 作用 | 默认 |
|---|---|---|
| `IV100_HOST` / `IV100_PORT` | 服务监听地址 | `0.0.0.0` / `3003` |
| `IV100_UPSTREAM` | 转发目标：原来的 Immich ML（比如 Immich 服务器自带的），必填 | — |
| `IV100_WORKERS` | 服务的 OCR 句柄数（并发请求数），0 = 转发给 Immich ML。共用一组引擎，2 个基本跑满 GPU | 2 |
| `IV100_PRECISION` | OCR：0 = 精确（默认，FP32 精度）；1 = 识别用 FP16；2 = 全 FP16 | 0 |
| `IV100_CLIP_WORKERS` | CLIP 句柄数，0 = 转发给 Immich ML。瓶颈在 GPU，第二个句柄只多 6% 吞吐 | 导出了模型就是 1 |
| `IV100_FACE_WORKERS` | 人脸句柄数，0 = 转发给 Immich ML。一个请求在 CPU 上解码时另一个在用 GPU，2 个比 1 个多约 40% 吞吐（权重共享） | 导出了模型就是 2 |
| `IV100_GEMM_PREC` | CLIP 线性层的精度档：3 = 权重 fp16 + 直接累加（默认）；0 = FP32 精度 | 3 |
| `IV100_IMMICH_ML` | Immich ML 安装目录（工具和部署用） | — |
| `IV100_DEST` | 部署目录 | — |
| `IV100_CUDA_PATH` | CUDA 12.9 的安装目录（编译时用；服务也从它的 `bin` 加载 CUDA 的 DLL） | `CUDA_PATH_V12_9`，其次 `CUDA_PATH` |
| `IV100_VCVARS` | `vcvars64.bat` 的路径（编译时用） | 自动查找 |
| `IV100_LAPACK_DLL` | numpy 自带的 OpenBLAS：OCR 透视系数和人脸对齐与 Immich 位精确要靠它 | 部署时从 Immich ML 复制 |

调试和对比用的开关（`IV100_NO_*`、`IV100_TRACE*` 等）见源码注释。

## 目录

```
src/          引擎（engine2.cu、cg.cpp：卷积 / tc2 内核生成）、OCR / CLIP / 人脸流程（ocr.cpp、clip.cpp、face.cpp）、前处理（prep.cu、pil.cpp）、C 接口（capi）
service/      Immich 兼容的 HTTP 前端（FastAPI）
tools/        模型导出、参考答案、端到端 / HTTP 对比、部署、工具链脚本
bench/        内核基准（tc2bench、cgbench、croptest……）
third_party/  子模块（libjpeg-turbo 源码、nlohmann/json）；cuDNN、OpenCV、NASM 需自行下载
models/       导出的模型和调优缓存（不入库）
testdata/     测试图片和参考答案（不入库）
```

## 测试

测试图片不随仓库发布，请用自己的图库：
1. 把图片放进 `testdata/<集合名>/`。
2. 用 Immich ML 的 Python 环境运行 `tools/make_reference.py <集合名> 736`，生成 Immich 自己的输出作为标准答案。
3. 运行 `tools/e2e.py <集合名>` 逐行对比。

CLIP：用 Immich ML 的 Python 环境运行 `tools/clip_reference.py testdata\<集合名> testdata\ref\clip_<集合名>.npz` 生成参考向量，再运行 `run.cmd clip models testdata\<集合名> out\clip` 和 `tools/clip_compare.py out\clip testdata\ref\clip_<集合名>.npz` 对比。

人脸：`tools/face_reference.py testdata\<集合名> testdata\ref\faces_<集合名>.json [Immich ML 地址]` 记录正在运行的 Immich ML 返回的人脸结果（地址默认 `http://127.0.0.1:3004`），再运行 `run.cmd face models testdata\<集合名> out\faces.json` 和 `tools/face_compare.py out\faces.json testdata\ref\faces_<集合名>.json` 对比。

服务部署后，用 `tools/http_check.py <图片目录> --immich <Immich ML 地址>` 通过 HTTP 对比两边（地址默认 `http://127.0.0.1:3004`）。

这两项对比的是正在运行的 Immich ML：要逐位一致，它得和生成参考答案时一样在 GPU 上运行。跑在 CPU 上的 Immich ML 本身就和 GPU 版有细微差别（OCR 个别空格、字符或分行不同），不适合做逐位对比。

## 局限

- 只支持 Windows 和 sm_70。
- 只接管这三个模型：OCR `PP-OCRv6_medium`、CLIP `nllb-clip-large-siglip__v1`（只有图片向量；搜索时的文本向量转发）、人脸 `antelopev2`。其他模型转发给 Immich ML。
- 与 Immich 位精确依赖 Immich 的预处理实现和 numpy 版本。Immich 升级后需要重新生成参考答案并跑一遍对比。

## 许可

[MIT](LICENSE)。第三方组件的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

仓库不包含任何模型文件：模型都从你自己的 Immich ML 缓存导出，许可以模型原作者为准（例如人脸模型 antelopev2 来自 InsightFace，只许非商业使用）。

本项目与 Immich 官方无关，不包含 Immich 的代码；它兼容 Immich ML 的 HTTP 接口，并复现其数值行为。
