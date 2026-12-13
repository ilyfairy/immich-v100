// Engine v1a: generic static-shape executor for the exported PP-OCR graphs (FP32, NCHW).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace iv100 {

struct ValueInfo {
  std::string name;
  std::vector<int64_t> shape;
  bool is_int = false;  // int64, host only
  bool device = false;  // float tensor living on the GPU
};

// Common interface of the reference engine (v1, FP32) and the optimized engine (v2, FP16).
class IEngine {
 public:
  virtual ~IEngine() = default;
  virtual void prepare(const std::vector<int64_t>& input_shape, bool keep_all = false) = 0;
  virtual void run(const float* host_input, bool sync = true) = 0;
  virtual std::vector<int64_t> fetch(const std::string& name, std::vector<float>& out) const = 0;
  virtual float* device(const std::string& name) const = 0;
  virtual const std::vector<std::string>& outputs() const = 0;
  virtual std::vector<ValueInfo> node_outputs() const = 0;
  virtual size_t device_bytes() const = 0;
  virtual cudaStream_t stream() const = 0;
};

class Engine : public IEngine {
 public:
  Engine(const std::string& graph_json, const std::string& weights_bin);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Static shape planning for one input shape; `keep_all` keeps every intermediate alive (for dumps).
  void prepare(const std::vector<int64_t>& input_shape, bool keep_all = false) override;
  // Upload input, run all steps on the engine stream; synchronize unless `sync` is false.
  void run(const float* host_input, bool sync = true) override;
  // Copy a float value to host (after run). Returns its shape.
  std::vector<int64_t> fetch(const std::string& name, std::vector<float>& out) const override;

  // Device pointer of a float value (valid after prepare(); contents valid after run()).
  float* device(const std::string& name) const override;
  const std::vector<std::string>& outputs() const override;
  std::vector<ValueInfo> node_outputs() const override;  // in execution order
  size_t device_bytes() const override;
  cudaStream_t stream() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace iv100
