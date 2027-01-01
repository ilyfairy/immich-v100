# 第三方组件

## 子模块（`git clone --recursive` 时取得）

| 组件 | 位置 | 用途 | 许可 |
|---|---|---|---|
| libjpeg-turbo 3.1.2 | `third_party/libjpeg-turbo-src` | 编出静态库，链接进 `immich_v100.dll`（JPEG 解码） | IJG License、Modified BSD、zlib License |
| nlohmann/json 3.11.3 | `third_party/nlohmann-json` | 只用头文件 `single_include/nlohmann/json.hpp`（读写 JSON） | MIT |

## 编译或部署时链接 / 复制（不入库，需自行获取）

| 组件 | 用途 | 许可 |
|---|---|---|
| OpenCV 4.14 | OCR 的轮廓提取和部分缩放, JPEG 以外格式的解码, 人脸的 NMS 和对齐仿射变换. Windows 使用 `opencv_world`, Linux 可链接独立模块 | Apache-2.0 |
| libjpeg-turbo (Linux) | 通过系统的 libjpeg 接口解码 JPEG | IJG License, Modified BSD, zlib License |
| NVIDIA CUDA Toolkit 12.9（cudart、cuBLAS、NVRTC） | 运行时 | NVIDIA CUDA EULA |
| NVIDIA cuDNN 9.10 | 部分卷积 | NVIDIA cuDNN Software License Agreement |
| OpenBLAS (NumPy 自带的 ILP64 版本) | OCR 透视变换系数求解和人脸对齐. Linux 从 `numpy.libs` 加载, Windows 部署时复制 DLL | BSD-3-Clause |

## Python 服务

依赖清单见 [service/requirements.txt](service/requirements.txt)。Pillow 的 ImageCms 模块调用 Little CMS 进行 ICC 色彩转换，pillow-jxl-plugin 提供 JPEG XL 解码。Linux CPython 环境额外使用 uvloop 和 httptools。安装包与其依赖的许可及声明见各包附带的元数据和许可文件。

## 模型（不随本项目分发，从 Immich ML 的模型缓存导出）

| 模型 | 导出工具 | 许可 |
|---|---|---|
| PaddleOCR PP-OCRv6_medium（文字检测、识别） | `tools/export.py` | Apache-2.0 |
| nllb-clip-large-siglip__v1（CLIP 视觉编码器） | `tools/export_clip.py` | 以模型发布方为准 |
| InsightFace antelopev2（SCRFD-10G 人脸检测、IResNet-100 人脸特征） | `tools/export_face.py` | 以 InsightFace 为准，只许非商业研究使用 |

## 按算法复现的实现

为了与 Immich 的输出逐位一致，下列行为在本项目中按原实现的算法和运算顺序重新实现。源码位置见对应注释。

| 被复现的实现 | 本项目位置 | 原许可 |
|---|---|---|
| Pillow：LANCZOS / BICUBIC 重采样（定点系数、先横后纵）、透视变换 BICUBIC | `src/pil.cpp`、`src/prep.cu` | MIT-CMU（HPND） |
| OpenCV：`resize` 的 INTER_LINEAR 定点表、整数倍 INTER_AREA | `src/prep.cu` | Apache-2.0 |
| libjpeg-turbo 的 JPEG 4:2:0 色度上采样和 YCbCr 到 RGB 定点转换 | `src/pil.cpp`、`src/prep.cu` | IJG License、Modified BSD、zlib License |
| numpy：float32 pairwise summation 的分块顺序 | `src/npcompat.h` | BSD-3-Clause |

Pillow 许可要求保留以下声明：

> The Python Imaging Library (PIL) is Copyright © 1997-2011 by Secret Labs AB, Copyright © 1995-2011 by Fredrik Lundh and contributors. Pillow is the friendly PIL fork. It is Copyright © 2010 by Jeffrey 'Alex' Clark and contributors.
>
> Permission to use, copy, modify, and distribute this software and its associated documentation for any purpose and without fee is hereby granted, provided that the above copyright notice appears in all copies, and that both that copyright notice and this permission notice appear in supporting documentation, and that the name of Secret Labs AB or the author not be used in advertising or publicity pertaining to distribution of the software without specific, written prior permission.

## 参考与致谢

- **Immich**（AGPL-3.0）：本项目兼容 Immich ML 的 HTTP 接口，并复现其 OCR、CLIP、人脸前后处理的数值行为。本项目不包含 Immich 的代码；`tools/make_reference.py` 等工具会在运行时调用用户本机安装的 Immich ML。
- **tc2 内核设计参考：**
  - NVIDIA CUTLASS（BSD-3-Clause）的 sm70 `mma.sync` 共享内存布局思路。
  - llama.cpp（MIT）中 Volta `mma` 的用法。
  - 本项目未直接复制它们的代码。
