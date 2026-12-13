cmake_minimum_required(VERSION 3.28)
# before project(): afterwards CMake has already filled in its default architecture
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 70)   # Tesla V100 (sm_70: mma.sync.m8n8k4)
endif()
project(immich_v100 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
set(CUDNN_ROOT "${CMAKE_SOURCE_DIR}/third_party/cudnn" CACHE PATH "cuDNN 9.10 root (include/, lib/x64/, bin/)")
find_path(CUDNN_INCLUDE_DIR cudnn.h HINTS "${CUDNN_ROOT}/include" REQUIRED)
find_library(CUDNN_LIBRARY cudnn HINTS "${CUDNN_ROOT}/lib/x64" "${CUDNN_ROOT}/lib" REQUIRED)

add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo;-Wno-deprecated-gpu-targets>")

add_executable(toolcheck bench/toolcheck.cu)
target_include_directories(toolcheck PRIVATE ${CUDNN_INCLUDE_DIR})
target_link_libraries(toolcheck PRIVATE CUDA::cudart CUDA::cublas ${CUDNN_LIBRARY})

add_library(iv100_engine STATIC src/engine.cu src/kernels.cu src/engine2.cu src/kernels2.cu src/attn.cu src/jit.cpp src/cg.cpp)
list(GET CUDAToolkit_INCLUDE_DIRS 0 IV100_CUDA_INC)
target_compile_definitions(iv100_engine PRIVATE IV100_CUDA_INCLUDE_DIR="${IV100_CUDA_INC}")
target_include_directories(iv100_engine PUBLIC src ${CUDNN_INCLUDE_DIR} third_party/nlohmann-json/single_include)
target_link_libraries(iv100_engine PUBLIC CUDA::cudart CUDA::cublas CUDA::nvrtc CUDA::cuda_driver ${CUDNN_LIBRARY})
find_package(OpenMP REQUIRED)
target_link_libraries(iv100_engine PRIVATE OpenMP::OpenMP_CXX)
set_target_properties(iv100_engine PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(cgbench bench/cgbench.cu)
target_link_libraries(cgbench PRIVATE iv100_engine)

add_executable(tc2bench bench/tc2bench.cu)
target_link_libraries(tc2bench PRIVATE iv100_engine)

add_executable(check src/check_main.cpp)
target_link_libraries(check PRIVATE iv100_engine)

set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/third_party/opencv/build/x64/vc16/lib" CACHE PATH "OpenCV 4.14 prebuilt")
find_package(OpenCV REQUIRED core imgproc imgcodecs dnn)
add_library(iv100_ocr STATIC src/ocr.cpp src/clip.cpp src/face.cpp src/pil.cpp src/prep.cu)
find_package(OpenMP REQUIRED)
target_link_libraries(iv100_ocr PUBLIC iv100_engine ${OpenCV_LIBS} OpenMP::OpenMP_CXX)
target_include_directories(iv100_ocr PUBLIC ${OpenCV_INCLUDE_DIRS})
# libjpeg-turbo 3.1.2 with SIMD, static (tools\build_libjpeg_turbo.cmd)
set(LIBJPEG_TURBO_ROOT "${CMAKE_SOURCE_DIR}/third_party/libjpeg-turbo" CACHE PATH "libjpeg-turbo install prefix")
target_include_directories(iv100_ocr PRIVATE "${LIBJPEG_TURBO_ROOT}/include")
target_link_libraries(iv100_ocr PUBLIC "${LIBJPEG_TURBO_ROOT}/lib/turbojpeg-static.lib")
add_executable(ocr src/ocr_main.cpp)
target_link_libraries(ocr PRIVATE iv100_ocr)
add_executable(clip src/clip_main.cpp)
target_link_libraries(clip PRIVATE iv100_ocr)
add_executable(face src/face_main.cpp)
target_link_libraries(face PRIVATE iv100_ocr)

add_executable(croptest bench/croptest.cpp)
target_link_libraries(croptest PRIVATE iv100_ocr)

add_library(immich_v100 SHARED src/capi.cpp)
target_link_libraries(immich_v100 PRIVATE iv100_ocr)
