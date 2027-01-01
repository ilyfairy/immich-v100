# immich-v100

**支持 Windows 和 Linux（x86-64）**，面向 NVIDIA Volta（`sm_70`）。本项目为 [Immich](https://immich.app) 提供兼容 Immich ML HTTP 接口的推理服务，在 Tesla V100 上使用自研 C++ 和 CUDA 引擎处理图片。

| 任务 | 官方模型 | 本地处理范围 |
|---|---|---|
| OCR | `PP-OCRv6_medium` | 文字检测和识别，支持 JPEG、PNG 及 OpenCV 可解码的其他格式 |
| 智能搜索 | `nllb-clip-large-siglip__v1` | JPEG、PNG、JPEG XL 图片编码，输出 1152 维向量 |
| 人脸识别 | `antelopev2` | JPEG、PNG、JPEG XL 人脸检测、对齐和 512 维特征提取 |

在 Immich 的机器学习设置中把本服务放在首位。文本查询、其他模型和本地解码器无法处理的图片由 `IV100_UPSTREAM` 指向的上游 Immich ML 处理。对于包含多种任务的请求，服务会拆分任务并合并结果。上游应使用独立的地址，避免循环转发。

### 推理前的色彩管理

HTTP 服务按 [Immich ML v4.0.1 的解码流程](https://github.com/immich-app/immich/blob/v4.0.1/machine-learning/immich_ml/models/transforms.py) 处理嵌入式 ICC 配置。带配置的图片先由 Pillow 和 Little CMS 转为 8 位 sRGB，再交给 V100 缩放和推理。CLIP、OCR 和人脸识别在一次请求中共用同一份 RGB 数据。未携带 ICC 的普通 JPEG 和 PNG 仍使用原生解码路径。

服务通过 `pillow-jxl-plugin` 解码 JPEG XL，能处理解码器提供 ICC 配置的 Display P3、Rec.2100 PQ 和 HLG 图片。这里的目标是与官方模型输入一致。服务不生成 HDR 预览、不合并 Ultra HDR 增益图，也不修改原文件。遇到无法转换的配置，服务将原始请求交给上游。

独立的 C++ 命令行工具和接收编码文件的旧版 C 接口不解析 ICC。直接集成时，应先完成色彩转换，再使用 `src/capi.h` 中的 `*_rgb` 接口。下方性能数据来自无 ICC 的普通 JPEG，带配置的图片还需计入解码和色彩转换时间。

## 快速导航

- [Linux 编译和部署](#linux-编译和部署) · [Windows 编译和部署](#windows-编译和部署)
- [加载官方模型](#加载官方模型) · [手动导出与命令行测试](#手动导出与命令行测试) · [配置](#配置)
- [Linux 实测](#linux-实测) · [复测 CLIP](#复测-clip) · [如何验证](#如何验证)

## Linux 实测

在同一张 Tesla V100 上，CLIP 图片编码的单请求中位耗时为 **18.89 ms**，比 Immich ML 低 **39.8%**。四并发吞吐量为 **78.57 张/秒**，比 Immich ML 高 **30.1%**。

| 任务 | immich-v100 P50 / P95（ms） | Immich ML P50 / P95（ms） | immich-v100 四并发（张/s） | Immich ML 四并发（张/s） |
|---|---:|---:|---:|---:|
| OCR 检测和识别 | **24.64 / 29.60** | 69.45 / 82.30 | **49.33** | 29.79 |
| CLIP 图片编码 | **18.89 / 27.27** | 31.38 / 54.44 | **78.57** | 60.38 |
| 人脸检测和识别 | **12.58 / 21.69** | 24.42 / 44.48 | **134.02** | 79.20 |
| 人脸检测（无人脸） | **5.74 / 7.24** | 10.76 / 13.94 | **309.03** | 187.00 |

P50 和 P95 分别是串行请求耗时的中位数和第 95 百分位，包含 HTTP 往返、图片解码、预处理、推理和后处理。吞吐量按四个并发请求的总完成数除以总耗时计算。

单独做 CLIP 持续压测时，使用同一批 24 张图，四并发交替测试两轮，每轮每端计时 480 次。immich-v100 两轮分别为 **80.24、81.66 张/秒**，Immich ML 分别为 **61.38、61.39 张/秒**。每次请求都执行推理，未缓存图片向量。

### 测试环境与方法

- Ubuntu 26.04.1 LTS，Linux 7.0.0-56-generic，Tesla V100 PCIe 32 GB，NVIDIA 驱动 580.196.11。
- immich-v100 使用 CUDA Toolkit 12.9.86、cuDNN 9.10.2、GCC 14.3、Python 3.12.16、uvloop 0.24.0 和 httptools 0.9.0。OCR 精度档为 `0`，CLIP 精度档为 `4`，OCR 和人脸各有 2 个并发槽位，CLIP 有 4 个并发槽位。
- 对照服务使用 Immich ML v4.0.1 CUDA 镜像、ONNX Runtime 1.27.1 和一个工作进程。两端加载相同的官方 `v2` 权重。在这张 V100 上，默认的 FP16 文字检测图输出 NaN。对照服务仅将 OCR 检测切换为 CUDA FP32，其余模型保留默认精度。
- 通过本机 HTTP `/predict` 交替测试两轮。每轮每项预热一遍，串行计时 48 次，四并发预热 8 次后计时 96 次。每项每端共计 96 次串行和 192 次并发计时请求。计时从预热完成后开始。
- 24 张 JPEG 包含 8 张合成文字图（每张 2–9 行）、8 张人像变体（每张 1–2 张脸）和 8 张无人脸样例变体。文字图分辨率为 1100 × 720，人像和无人脸样例通过缩放、翻转或拼接生成。OCR 使用文字组，CLIP 使用全部图片，两类人脸任务分别使用对应组。重复请求用于测量性能，独立样本量为 24 张。
- OCR 的 `maxResolution` 为 736，检测和识别阈值分别为 0.5、0.9，人脸检测阈值为 0.7。

### CLIP 图片尺寸对比

在同一张 V100 上，将上一个版本和当前版本按相反顺序交替测试两轮。每组每端共计 96 次串行请求和 192 次四并发请求。旧版使用 CPU 做 JPEG 色彩转换以及默认的 asyncio 和 h11，当前版本启用分负载解码、更新后的矩阵分块和 Linux HTTP 组件。本表是独立测试，比较对象为两个自研版本。

| JPEG 样本 | 上一版 P50（ms） | 当前版 P50（ms） | 上一版四并发（张/s） | 当前版四并发（张/s） |
|---|---:|---:|---:|---:|
| 常规 24 张 | 19.34 | 18.73 | 76.79 | 79.81 |
| 1920 × 1080 | 24.44 | 23.97 | 67.31 | 75.56 |
| 3840 × 2160 | 45.22 | 41.44 | 47.98 | 58.27 |

大图组各 8 张，从人像样例缩放后加入轻微亮度噪声，以 JPEG 质量 90 编码。40 张图片的 CLIP 向量在两版、两种并发设置下逐位一致。实际表现还受压缩率和图片内容影响。

### 复测 CLIP

准备一组 JPEG 或 PNG，确认两个服务都使用相同的模型和 GPU，并且图片请求由各自的服务在本机处理。以下命令只测图片编码。先把两个服务的根地址分别赋给环境变量 `FRONT_URL` 和 `IMMICH_ML_URL`。

```sh
python tools/clip_bench.py testdata/images --front "$FRONT_URL" --immich "$IMMICH_ML_URL"
```

脚本按相反顺序交替测试两轮，汇总串行 P50、P95、四并发吞吐量和预热样本的最低余弦相似度。可用 `--workers` 调节并发数，`--serial` 和 `--concurrent` 分别控制每轮的串行和并发请求总数。

### 推理进程资源占用

两轮图片测试结束后，用 `nvidia-smi` 和 `ps` 对各自的 GPU 推理进程采样一次。下表记录当时的显存和常驻内存（RSS）。容器其他进程、首次编译及加载时的峰值未计入。

| 推理进程 | 显存（MiB） | RSS（MiB） |
|---|---:|---:|
| immich-v100 | 3,232 | 835 |
| Immich ML | 5,296 | 2,219 |

### 输出对比

| 检查项 | 同批 Linux 样本的结果 |
|---|---|
| OCR | 8 张图共 44 行，文本一致，归一化框坐标最大绝对差约为 2.95 × 10⁻⁸ |
| CLIP | 24 个图片向量与对照服务的最低余弦相似度为 0.99998158 |
| 人脸 | 16 张图的人脸数量全部一致，12 张脸的特征向量最低余弦相似度为 0.999951 |

另用官方原始 ONNX 图在 CUDA FP32 下验证 CLIP，24 对向量的最低余弦相似度为 0.999999620。以上数据反映这批样例的输出一致性，实际吞吐量受图片尺寸、文字密度、人脸数量和并发设置影响。

## 实现概览

- 服务从官方 Immich ML 缓存读取 ONNX 图及外置权重，转换为本地计算图。CUDA 引擎进行算子融合、布局转换和显存规划，通过 NVRTC 生成内核，使用 CUDA Graph 提交推理。
- Tensor Core 路径使用 `mma.sync.m8n8k4`。高精度路径将输入拆分为高、低两部分，计算三项 FP16 乘积并用 FP32 累加。CLIP 默认把权重按每组 32 个输入通道重排，在线性层之间传递连续的 FP16 激活值，以 FP32 累加。权重重排在加载时完成，无需修改官方模型文件。
- 在默认精度档下，CLIP 根据请求负载选择矩阵分块。空闲时优先使用低延迟方案，多个请求重叠时使用适合并行流的方案。请求无需等待凑批。并发数大于 1 时，第一个槽位另有一个低延迟推理句柄，所有句柄共享权重。
- SigLIP 的归一化层用一个 warp 将每个图像块的 1152 个值保存在寄存器中，重复使用它们计算均值、方差和输出。
- CLIP 的注意力内核直接读取 Q、K、V，在片上完成分块 softmax。利用 Volta 的 `row.row` 指令直接计算概率矩阵与 V 的乘积，省去单独转置 V 的步骤。检测到 FP16 超出范围时，这张图片会自动改用 FP32 重算。
- OCR 识别跳过远离文字的重复填充列，在计算全局均值和进入识别头时恢复相应列的贡献。人脸模型按批处理对齐后的裁剪图。
- CLIP 单张推理时，对常见的 8 位 4:2:0 JPEG，libjpeg-turbo 输出分块的 Y、Cb、Cr 数据，GPU 完成色度上采样和 RGB 转换。并发推理时由 CPU 完成 RGB 转换，与其他图片的 GPU 推理重叠。GPU 复现 Pillow 的 LANCZOS、BICUBIC 缩放和 OpenCV 的线性缩放。服务在本地缓存内核和调优结果，多个请求共享权重和显存池。

## Linux 编译和部署

在仓库根目录执行以下命令。需要 CMake 3.28 以上、Ninja、CUDA 12.9（含 nvcc、cuBLAS、NVRTC 和开发头文件）、cuDNN 9、支持 CUDA 12.9 的驱动、Python 和 [uv](https://docs.astral.sh/uv/)。

`build.sh` 默认使用 `g++-14`，可以通过 `CXX` 指定编译器。脚本从环境变量、`PATH` 或系统的 CUDA 12 alternatives 定位工具链。安装了多个版本时，用 `IV100_CUDA_PATH` 指定 CUDA 12.9 根目录。对于 glibc 2.41 及以上，脚本在构建目录内处理 CUDA 头文件中的 C23 数学函数声明。

### 编译

```bash
sudo apt install build-essential g++-14 cmake ninja-build libjpeg-dev libpng-dev \
  libopencv-core-dev libopencv-imgproc-dev libopencv-imgcodecs-dev libopencv-dnn-dev
git submodule update --init third_party/nlohmann-json
bash build.sh
build/toolcheck
```

如需与测试环境保持一致，可使用 OpenCV 4.14.0。以下命令构建静态库并安装到仓库的 `third_party/opencv`。如果已用系统版 OpenCV 配置过项目，请在新的构建目录中重新配置，或先清除旧的 CMake 缓存。

```bash
git clone --branch 4.14.0 --depth 1 https://github.com/opencv/opencv.git build/opencv-src
cmake -S build/opencv-src -B build/opencv-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_LIST=core,imgproc,imgcodecs,dnn -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DWITH_PROTOBUF=OFF -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_LAPACK=OFF -DWITH_EIGEN=OFF \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_opencv_apps=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/third_party/opencv"
cmake --build build/opencv-build --parallel 6
cmake --install build/opencv-build
bash build.sh
```

### 加载官方模型

先用官方 Immich ML 准备好模型缓存。将 `IV100_MODEL_CACHE` 指向包含以下目录的缓存根目录，保留 ONNX 文件旁的权重和字符表。

```text
ocr/PP-OCRv6_medium/v2/
clip/nllb-clip-large-siglip__v1/v2/
facial-recognition/antelopev2/v2/
```

Linux 服务启动时检查模型和转换工具的 SHA-256，按任务生成本地缓存 `models/compiled/`。更新官方缓存后，重启服务即可重建有变化的任务。若使用旧版的目录布局，设置 `MACHINE_LEARNING_MODEL_REVISION=main`。手动导出方式见下文。

### 部署为 systemd 用户服务

以下 Bash 示例会询问部署目录、缓存根目录和上游地址。请使用绝对路径。运行服务的用户需要能读取模型缓存，并能写入部署目录。

```bash
read -r -p '部署目录: ' dest
read -r -p 'Immich ML 模型缓存根目录: ' cache
read -r -p '上游 Immich ML URL: ' upstream

mkdir -p "$dest/bin" "$dest/models" "$dest/tools"
cp service/{app.py,iv100_color.py,requirements.txt} "$dest/"
cp build/libimmich_v100.so "$dest/bin/"
cp tools/{prepare_models,model_v2,export,export_clip,export_face}.py "$dest/tools/"
printf 'IV100_MODEL_CACHE=%s\nMACHINE_LEARNING_MODEL_REVISION=v2\n' "$cache" > "$dest/models.env"

uv venv --python 3.12 "$dest/.venv"
uv pip install --python "$dest/.venv" -r "$dest/requirements.txt"
python3 - "$dest" "$upstream" <<'PY'
from pathlib import Path
import sys

dest = Path(sys.argv[1]).resolve()
template = Path("service/immich-v100.service.in").read_text()
unit = template.replace("@SERVICE_DIR@", str(dest)).replace("@UPSTREAM@", sys.argv[2])
(dest / "immich-v100.service").write_text(unit)
PY

sudo loginctl enable-linger "$USER"
systemctl --user enable --now "$dest/immich-v100.service"
journalctl --user -u immich-v100 -f
```

首次启动需要编译模型和 CUDA 内核。运行 `curl http://127.0.0.1:3003/ping`，返回 `pong` 即可接入 Immich。修改服务文件后执行 `systemctl --user daemon-reload`，再执行 `systemctl --user restart immich-v100`。更新程序时可保留 `models/jit_cache/` 和 `models/cudnn_algos.txt`。

## Windows 编译和部署

### 环境要求

- Windows x64 和支持 Volta 的 NVIDIA 驱动。
- Visual Studio 2022 或 2026，安装 MSVC v143 14.44 工具集。CUDA 12.9 可搭配该版本构建。可用 `IV100_VCVARS` 指定 `vcvars64.bat`。
- CUDA Toolkit 12.9、Python 3.13 和 uv。
- 执行 `git submodule update --init --recursive` 获取 libjpeg-turbo 3.1.2 和 nlohmann/json 3.11.3。
- 将 cuDNN 9.10 放在 `third_party/cudnn/`，包含 `include`、`lib/x64`、`bin`。将 OpenCV 4.14 Windows 预编译包放在 `third_party/opencv/`，将 NASM 2.16.03 解压到 `third_party/nasm-2.16.03/`。
- 部署脚本需要一份 Immich ML 安装，包含 `cache` 和 `machine-learning\.venv`，用于读取模型和复制 NumPy 的 OpenBLAS DLL。

### 构建和启动

在仓库根目录打开管理员命令提示符（cmd.exe），依次执行以下命令。Windows 计划任务部署脚本使用预先导出的模型。示例使用 `v2`，旧版 `main` 将三个模型目录末尾的 `\v2` 去掉即可。

```bat
set /p "IV100_IMMICH_ML=Immich ML installation directory: "
set /p "IV100_DEST=Service directory: "
set /p "IV100_UPSTREAM=Upstream Immich ML URL: "

uv venv --python 3.13 .venv
uv pip install --python .venv cmake ninja numpy onnx onnxruntime pillow httpx
call tools\build_libjpeg_turbo.cmd
call build.cmd

set "CACHE=%IV100_IMMICH_ML%\cache"
.venv\Scripts\python.exe tools\export.py "%CACHE%\ocr\PP-OCRv6_medium\v2"
.venv\Scripts\python.exe tools\export_clip.py "%CACHE%\clip\nllb-clip-large-siglip__v1\v2"
.venv\Scripts\python.exe tools\export_face.py "%CACHE%\facial-recognition\antelopev2\v2"
powershell -ExecutionPolicy Bypass -File tools\deploy.ps1
```

`tools/deploy.ps1` 创建开机启动的计划任务 `Immich V100`。手动部署时，把仓库的 `service/app.py` 和 `service/iv100_color.py` 复制到部署目录根部，并安装 `service/requirements.txt` 中的依赖。将 Python 环境放在 `.venv/`，导出文件放在 `models/`，并在 `bin/` 中放入 `immich_v100.dll`、OpenCV、cuDNN 和 NumPy OpenBLAS DLL。建议与参考环境使用相同的 NumPy 版本，以减少裁剪和对齐时的舍入差异。

## 手动导出与命令行测试

两个平台共用同一组导出脚本。脱离服务单独使用 CLI 时，先准备 `models/` 中的图、权重和 OCR 字符表。以下是 Linux 的 v2 示例。

```bash
read -r -p 'Immich ML 模型缓存根目录: ' cache
uv venv --python 3.12 .venv
uv pip install --python .venv numpy onnx onnxruntime pillow httpx
.venv/bin/python tools/export.py "$cache/ocr/PP-OCRv6_medium/v2"
.venv/bin/python tools/export_clip.py "$cache/clip/nllb-clip-large-siglip__v1/v2"
.venv/bin/python tools/export_face.py "$cache/facial-recognition/antelopev2/v2"
```

v2 导出会在 JSON 中记录 `model_revision`。部署时一起更新动态库、计算图和权重，确保 OCR 填充值和人脸向量归一化逻辑与模型匹配。

## 配置

| 环境变量 | 用途 | 默认值 |
|---|---|---|
| `IV100_HOST` / `IV100_PORT` | 监听地址和端口 | `0.0.0.0` / `3003` |
| `IV100_UPSTREAM` | 接收转发请求的 Immich ML 地址 | 必填 |
| `IV100_MODEL_CACHE` | 官方模型缓存根目录。自动加载需要部署 `tools/` 中的准备脚本并安装 `service/requirements.txt` | 也可使用 `MACHINE_LEARNING_CACHE_FOLDER`，都未设置时读取手动导出的模型 |
| `MACHINE_LEARNING_MODEL_REVISION` | 自动加载的模型修订版 | `v2` |
| `IV100_WORKERS` | OCR 推理句柄数 | 2 |
| `IV100_CLIP_WORKERS` | CLIP 图片编码最大并发数。设为 1 时只加载低延迟方案 | 4 |
| `IV100_FACE_WORKERS` | 人脸推理句柄数 | 2 |
| `IV100_PRECISION` | OCR 精度。0 为高精度，1 为识别 FP16，2 为检测和识别 FP16 | 0 |
| `IV100_GEMM_PREC` | CLIP 精度。4 使用紧凑 FP16 线性层和注意力，3 保留原先的高低位拆分激活值，0 为高精度 | 4 |
| `IV100_IMMICH_ML` / `IV100_DEST` | Windows 工具使用的 Immich ML 安装目录和服务部署目录 | 由用户指定 |
| `IV100_CUDA_PATH` | CUDA Toolkit 根目录 | Linux 自动查找，Windows 依次使用 `CUDA_PATH_V12_9` 和 `CUDA_PATH` |
| `IV100_VCVARS` | Windows 编译环境脚本 `vcvars64.bat` | 自动查找 |
| `IV100_LAPACK_DLL` | NumPy 自带的 ILP64 OpenBLAS 库 | Linux 从服务环境的 `numpy.libs` 中查找，Windows 从 Immich ML 复制 |

升级时请一起更新 `app.py`、`iv100_color.py`、原生库和模型转换脚本，并按 `service/requirements.txt` 更新服务依赖。要恢复早期的 CLIP 精度和并发设置，将 `IV100_GEMM_PREC` 设为 `3`、`IV100_CLIP_WORKERS` 设为 `1`，然后重启推理服务。切换精度档会影响向量末位，首次使用新档位时会编译并测量内核。

某项任务的句柄数设为 0 时，该任务转发给上游。手动导出模式下，缺少 CLIP 或人脸模型时，对应任务默认关闭。调试开关见源码中的 `IV100_TRACE` 和 `IV100_NO_` 系列变量。

Linux CPython 环境下，服务的依赖清单包含 `uvloop` 和 `httptools`。对于已读入内存且总大小超过 1 MiB、不超过 8 MiB 的 multipart 请求，服务直接在内存中解析图片，避免临时文件读写。更大的请求沿用框架的默认处理方式。

## 目录

```text
src/          CUDA 引擎、图片预处理、OCR、CLIP、人脸识别和 C 接口
service/      FastAPI 服务、依赖清单和 systemd 模板
tools/        模型准备、导出、参考结果、测试和部署脚本
bench/        CUDA 内核基准、JPEG 解码和裁剪测试
third_party/  子模块及外部依赖
models/       本地模型和调优缓存，Git 忽略
testdata/     本地测试图片和参考结果，Git 忽略
```

## 如何验证

将自己的测试图片放在 `testdata/<集合名>/`。Linux 使用 `build/clip` 和 `build/face`，Windows 使用 `run.cmd clip` 和 `run.cmd face`。

- **OCR**：在 Immich ML 的 Python 环境中运行 `tools/make_reference.py <集合名> 736` 生成参考输出，再用 `tools/e2e.py <集合名>` 比较文本和框。
- **ICC 色彩管理**可在官方 Immich ML 的 Python 环境中运行 `python tools/color_check.py testdata/color --front "$FRONT_URL"`。请加入非 sRGB 图片，测试会比较原图和官方解码后生成的无配置 PNG 在本服务上的推理结果。
- **JPEG 解码**可用 `build/jpegcheck testdata/images` 验证。测试目录至少应有一张宽高均不小于 16 像素的 8 位 4:2:0 JPEG。工具逐字节比较 GPU 和 libjpeg 的 RGB 输出，并统计回退和拒绝的文件数。
- **CLIP**：在 Immich ML 的 Python 环境中运行 `tools/clip_reference.py <图片目录> <参考文件.npz> <CLIP 模型目录>`。用 `clip models <图片目录> <输出前缀>` 生成本地结果，再运行 `tools/clip_compare.py <输出前缀> <参考文件.npz>`。v2 的模型目录以 `v2` 结尾，下面包含 `visual/`。
- **人脸**：使用 `tools/face_reference.py <图片目录> <参考文件.json> [上游地址]` 获取参考结果，用 `face models <图片目录> <输出文件.json>` 生成本地结果，最后用 `tools/face_compare.py <输出文件.json> <参考文件.json>` 对比。
- **HTTP**：运行 `tools/http_check.py <图片目录> --front <本服务地址> --immich <对照服务地址>` 检查两端返回结果。脚本对数值差异的判定较严格，使用 FP16 对照服务时应结合余弦相似度、文本和检测框判断。

## 适用范围

- CUDA 内核针对 Volta `sm_70`。本文性能数据来自上述 Linux 环境和模型版本。
- 本地解码与 Pillow 的处理方式可能存在差异。原生解码器无法处理的 CMYK、损坏或截断的 JPEG，以及 16 位灰度和动画 PNG 等输入，若未由色彩管理路径接管，会转发给上游。
- 更新 Immich、模型修订版、NumPy 或 OpenCV 后，建议用同一批输入重新对比结果。

## 许可

[MIT](LICENSE)。第三方组件的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

仓库不包含任何模型文件：模型都从你自己的 Immich ML 缓存导出，许可以模型原作者为准（例如人脸模型 antelopev2 来自 InsightFace，只许非商业使用）。

本项目与 Immich 官方无关，不包含 Immich 的代码；它兼容 Immich ML 的 HTTP 接口，并复现其数值行为。
