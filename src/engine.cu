#include <cublas_v2.h>
#include <cudnn.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "engine.h"
#include "kernels.cuh"
#include "nlohmann/json.hpp"

using json = nlohmann::json;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + #x + ": " + cudaGetErrorString(e_)); } while (0)
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cuBLAS ") + #x + " = " + std::to_string((int)e_)); } while (0)
#define CD(x) do { cudnnStatus_t e_ = (x); if (e_ != CUDNN_STATUS_SUCCESS) throw std::runtime_error(std::string("cuDNN ") + #x + ": " + cudnnGetErrorString(e_)); } while (0)

namespace iv100 {
namespace {

using Shape = std::vector<int64_t>;

int64_t numel(const Shape& s) { return std::accumulate(s.begin(), s.end(), int64_t{1}, std::multiplies<>()); }
Shape strides_of(const Shape& s) {
  Shape st(s.size(), 1);
  for (int i = static_cast<int>(s.size()) - 2; i >= 0; --i) st[i] = st[i + 1] * s[i + 1];
  return st;
}

struct Value {
  std::string name;
  Shape shape;
  bool is_int = false;
  bool host = false;          // host data valid (ints / small float consts)
  std::vector<int64_t> hi;
  std::vector<float> hf;
  bool weight = false;        // float constant uploaded once
  float* wptr = nullptr;      // device pointer for weights
  int buf = -1;               // activation buffer id
  int producer = -1;          // node index, -1 for input/constant
  int last_use = -1;
};

struct Node {
  std::string op, name;
  std::vector<int> in, out;
  json attrs;
};

template <class T> T attr(const json& a, const char* k, T def) { return a.contains(k) ? a[k].get<T>() : def; }

}  // namespace

struct Engine::Impl {
  std::vector<Value> vals;
  std::unordered_map<std::string, int> idx;
  std::vector<Node> nodes;
  int input = -1;
  std::vector<int> outs;
  std::vector<std::string> out_names;

  cudaStream_t stream{};
  cudnnHandle_t dnn{};
  cublasHandle_t blas{};
  std::vector<float*> bufs;
  std::vector<size_t> buf_sizes;
  float* workspace = nullptr;
  size_t workspace_size = 0;
  std::vector<std::function<void()>> steps;
  bool prepare_called = false, planned = false;  // prepare() entered / completed
  struct ConvDesc { cudnnTensorDescriptor_t x, y, b; cudnnFilterDescriptor_t w; cudnnConvolutionDescriptor_t c; };
  std::vector<ConvDesc> convs;
  float* zero_scratch = nullptr;  // padded-input scratch for asymmetric conv pads
  size_t pad_scratch_size = 0;

  int value(const std::string& name) {
    auto it = idx.find(name);
    if (it != idx.end()) return it->second;
    Value v;
    v.name = name;
    vals.push_back(v);
    return idx[name] = static_cast<int>(vals.size()) - 1;
  }
  float* ptr(int v) const {
    const Value& x = vals[v];
    if (x.weight) return x.wptr;
    if (x.buf < 0) throw std::runtime_error("value has no buffer: " + x.name);
    return bufs[x.buf];
  }

  void free_plan() {
    for (auto& c : convs) {
      cudnnDestroyTensorDescriptor(c.x); cudnnDestroyTensorDescriptor(c.y); cudnnDestroyTensorDescriptor(c.b);
      cudnnDestroyFilterDescriptor(c.w); cudnnDestroyConvolutionDescriptor(c.c);
    }
    convs.clear();
    for (auto* b : bufs) cudaFree(b);
    bufs.clear();
    buf_sizes.clear();
    if (workspace) cudaFree(workspace);
    workspace = nullptr;
    workspace_size = 0;
    if (zero_scratch) cudaFree(zero_scratch);
    zero_scratch = nullptr;
    pad_scratch_size = 0;
    steps.clear();
  }
};

Engine::Engine(const std::string& graph_json, const std::string& weights_bin) : p_(std::make_unique<Impl>()) {
  auto& P = *p_;
  std::ifstream jf(graph_json);
  if (!jf) throw std::runtime_error("cannot open " + graph_json);
  json g = json::parse(jf);
  std::ifstream bf(weights_bin, std::ios::binary);
  if (!bf) throw std::runtime_error("cannot open " + weights_bin);
  std::vector<char> blob((std::istreambuf_iterator<char>(bf)), std::istreambuf_iterator<char>());

  CK(cudaStreamCreateWithFlags(&P.stream, cudaStreamNonBlocking));
  CD(cudnnCreate(&P.dnn));
  CD(cudnnSetStream(P.dnn, P.stream));
  CB(cublasCreate(&P.blas));
  CB(cublasSetStream(P.blas, P.stream));
  CB(cublasSetMathMode(P.blas, CUBLAS_PEDANTIC_MATH));  // fp32 reference path

  for (auto& [name, t] : g["tensors"].items()) {
    int v = P.value(name);
    Value& x = P.vals[v];
    x.shape = t["shape"].get<Shape>();
    size_t off = t["offset"].get<size_t>();
    int64_t n = numel(x.shape);
    if (off > blob.size() || static_cast<size_t>(n) * (t["dtype"] == "int64" ? 8 : 4) > blob.size() - off)
      throw std::runtime_error(weights_bin + ": tensor " + name + " lies outside the file (truncated, or not exported together with " + graph_json + ")");
    if (t["dtype"] == "int64") {
      x.is_int = true;
      x.host = true;
      x.hi.resize(n);
      std::memcpy(x.hi.data(), blob.data() + off, n * 8);
    } else {
      x.weight = true;
      const float* f = reinterpret_cast<const float*>(blob.data() + off);
      if (n <= 64) { x.host = true; x.hf.assign(f, f + n); }
      CK(cudaMalloc(&x.wptr, std::max<int64_t>(n, 1) * sizeof(float)));
      CK(cudaMemcpy(x.wptr, f, n * sizeof(float), cudaMemcpyHostToDevice));
    }
  }
  P.input = P.value(g["inputs"][0].get<std::string>());
  for (auto& n : g["nodes"]) {
    Node node;
    node.op = n["op"];
    node.name = n["name"];
    node.attrs = n["attrs"];
    for (auto& i : n["inputs"]) node.in.push_back(i.get<std::string>().empty() ? -1 : P.value(i));
    for (auto& o : n["outputs"]) node.out.push_back(P.value(o));
    P.nodes.push_back(std::move(node));
  }
  for (auto& o : g["outputs"]) {
    P.out_names.push_back(o);
    P.outs.push_back(P.value(o));
  }
}

Engine::~Engine() {
  if (!p_) return;
  auto& P = *p_;
  P.free_plan();
  for (auto& v : P.vals)
    if (v.wptr) cudaFree(v.wptr);
  if (P.blas) cublasDestroy(P.blas);
  if (P.dnn) cudnnDestroy(P.dnn);
  if (P.stream) cudaStreamDestroy(P.stream);
}

const std::vector<std::string>& Engine::outputs() const { return p_->out_names; }
float* Engine::device(const std::string& name) const {
  auto it = p_->idx.find(name);
  if (it == p_->idx.end()) throw std::runtime_error("no value " + name);
  return p_->ptr(it->second);
}
cudaStream_t Engine::stream() const { return p_->stream; }
size_t Engine::device_bytes() const {
  size_t s = p_->workspace_size;
  for (auto b : p_->buf_sizes) s += b;
  return s;
}

std::vector<ValueInfo> Engine::node_outputs() const {
  std::vector<ValueInfo> r;
  for (auto& n : p_->nodes)
    for (int o : n.out) {
      const Value& v = p_->vals[o];
      r.push_back({v.name, v.shape, v.is_int, !v.host && !v.is_int});
    }
  return r;
}

void Engine::prepare(const Shape& input_shape, bool keep_all) {
  auto& P = *p_;
  // one plan per engine; if this throws the plan stays incomplete and the engine unusable
  if (P.prepare_called) throw std::runtime_error("Engine::prepare called twice");
  P.prepare_called = true;
  for (auto& v : P.vals)
    if (!v.weight && !(v.is_int && v.producer < 0 && v.host)) { v.buf = -1; v.last_use = -1; }
  // reset non-constant values
  for (auto& n : P.nodes)
    for (int o : n.out) { auto& v = P.vals[o]; v.host = false; v.is_int = false; v.hi.clear(); v.hf.clear(); }
  Value& in = P.vals[P.input];
  in.shape = input_shape;

  // ---------- pass 1: shapes + host evaluation ----------
  auto host_int = [&](int v) -> const std::vector<int64_t>& {
    const Value& x = P.vals[v];
    if (!x.is_int || !x.host) throw std::runtime_error("expected host int tensor: " + x.name);
    return x.hi;
  };
  auto norm_axis = [](int64_t a, size_t rank) { return a < 0 ? a + static_cast<int64_t>(rank) : a; };
  auto bcast = [](const Shape& a, const Shape& b) {
    size_t r = std::max(a.size(), b.size());
    Shape o(r);
    for (size_t i = 0; i < r; ++i) {
      int64_t da = i < r - a.size() ? 1 : a[i - (r - a.size())];
      int64_t db = i < r - b.size() ? 1 : b[i - (r - b.size())];
      if (da != db && da != 1 && db != 1) throw std::runtime_error("broadcast mismatch");
      o[i] = std::max(da, db);
    }
    return o;
  };

  for (int ni = 0; ni < static_cast<int>(P.nodes.size()); ++ni) {
    Node& n = P.nodes[ni];
    Value& out = P.vals[n.out[0]];
    out.producer = ni;
    auto I = [&](int k) -> Value& { return P.vals[n.in[k]]; };
    const std::string& op = n.op;
    const json& a = n.attrs;
    try {
      if (op == "Conv" || op == "ConvTranspose") {
        Shape x = I(0).shape, w = I(1).shape;
        auto pads = attr<Shape>(a, "pads", {0, 0, 0, 0});
        auto st = attr<Shape>(a, "strides", {1, 1});
        auto dl = attr<Shape>(a, "dilations", {1, 1});
        int64_t g = attr<int64_t>(a, "group", 1);
        std::string ap = attr<std::string>(a, "auto_pad", "NOTSET");
        if (op == "Conv" && (ap == "SAME_UPPER" || ap == "SAME_LOWER")) {
          // resolve auto_pad into explicit (possibly asymmetric) pads; later passes read "pads"
          for (int d = 0; d < 2; ++d) {
            int64_t o = (x[2 + d] + st[d] - 1) / st[d];
            int64_t total = std::max<int64_t>((o - 1) * st[d] + dl[d] * (w[2 + d] - 1) + 1 - x[2 + d], 0);
            int64_t lo = ap == "SAME_UPPER" ? total / 2 : total - total / 2;
            pads[d] = lo;
            pads[d + 2] = total - lo;
          }
          n.attrs["pads"] = pads;
          n.attrs.erase("auto_pad");
        }
        if (op == "Conv") {
          int64_t oh = (x[2] + pads[0] + pads[2] - dl[0] * (w[2] - 1) - 1) / st[0] + 1;
          int64_t ow = (x[3] + pads[1] + pads[3] - dl[1] * (w[3] - 1) - 1) / st[1] + 1;
          out.shape = {x[0], w[0], oh, ow};
        } else {
          auto op_ = attr<Shape>(a, "output_padding", {0, 0});
          int64_t oh = (x[2] - 1) * st[0] - pads[0] - pads[2] + dl[0] * (w[2] - 1) + 1 + op_[0];
          int64_t ow = (x[3] - 1) * st[1] - pads[1] - pads[3] + dl[1] * (w[3] - 1) + 1 + op_[1];
          out.shape = {x[0], w[1] * g, oh, ow};
        }
      } else if (op == "MaxPool" || op == "AveragePool") {
        Shape x = I(0).shape;
        auto ks = attr<Shape>(a, "kernel_shape", {});
        auto st = attr<Shape>(a, "strides", {1, 1});
        std::string ap = attr<std::string>(a, "auto_pad", "NOTSET");
        int64_t oh, ow;
        if (ap == "SAME_UPPER" || ap == "SAME_LOWER") {
          oh = (x[2] + st[0] - 1) / st[0];
          ow = (x[3] + st[1] - 1) / st[1];
        } else {
          auto pads = attr<Shape>(a, "pads", {0, 0, 0, 0});
          oh = (x[2] + pads[0] + pads[2] - ks[0]) / st[0] + 1;
          ow = (x[3] + pads[1] + pads[3] - ks[1]) / st[1] + 1;
        }
        out.shape = {x[0], x[1], oh, ow};
      } else if (op == "Relu" || op == "Sigmoid" || op == "Erf" || op == "Sqrt" || op == "HardSigmoid" || op == "Softmax") {
        out.shape = I(0).shape;
      } else if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div" || op == "Pow") {
        out.shape = bcast(I(0).shape, I(1).shape);
      } else if (op == "ReduceMean") {
        Shape x = I(0).shape;
        auto axes = attr<Shape>(a, "axes", {});
        bool keep = attr<int64_t>(a, "keepdims", 1) != 0;
        std::set<int64_t> ax;
        for (auto v : axes) ax.insert(norm_axis(v, x.size()));
        Shape o;
        for (size_t i = 0; i < x.size(); ++i) {
          if (ax.count(i)) { if (keep) o.push_back(1); } else o.push_back(x[i]);
        }
        out.shape = o;
      } else if (op == "Resize") {
        Shape x = I(0).shape;
        const Value& sc = I(2);
        if (!sc.host || sc.hf.size() != 4) throw std::runtime_error("Resize needs constant scales[4]");
        out.shape = x;
        for (int i = 0; i < 4; ++i) out.shape[i] = static_cast<int64_t>(std::floor(x[i] * sc.hf[i]));
      } else if (op == "Concat") {
        int64_t ax = norm_axis(attr<int64_t>(a, "axis", 0), I(0).shape.size());
        bool all_int = true;
        for (size_t k = 0; k < n.in.size(); ++k) all_int &= I(k).is_int && I(k).host;
        out.shape = I(0).shape;
        out.shape[ax] = 0;
        for (size_t k = 0; k < n.in.size(); ++k) out.shape[ax] += I(k).shape[ax];
        if (all_int) {
          out.is_int = out.host = true;
          for (size_t k = 0; k < n.in.size(); ++k) out.hi.insert(out.hi.end(), I(k).hi.begin(), I(k).hi.end());
        }
      } else if (op == "Shape") {
        out.is_int = out.host = true;
        out.hi = I(0).shape;
        out.shape = {static_cast<int64_t>(out.hi.size())};
      } else if (op == "Slice") {
        Value& x = I(0);
        auto starts = host_int(n.in[1]), ends = host_int(n.in[2]);
        Shape axes(starts.size()), steps(starts.size(), 1);
        std::iota(axes.begin(), axes.end(), 0);
        if (n.in.size() > 3 && n.in[3] >= 0) axes = host_int(n.in[3]);
        if (n.in.size() > 4 && n.in[4] >= 0) steps = host_int(n.in[4]);
        out.shape = x.shape;
        Shape st0(x.shape.size(), 0);
        for (size_t k = 0; k < axes.size(); ++k) {
          int64_t ax = norm_axis(axes[k], x.shape.size()), d = x.shape[ax];
          int64_t s = starts[k] < 0 ? starts[k] + d : starts[k], e = ends[k] < 0 ? ends[k] + d : ends[k];
          s = std::clamp<int64_t>(s, 0, d);
          e = std::clamp<int64_t>(e, 0, d);
          if (steps[k] != 1) throw std::runtime_error("Slice step != 1 unsupported");
          out.shape[ax] = std::max<int64_t>(e - s, 0);
          st0[ax] = s;
        }
        if (x.is_int && x.host) {
          if (x.shape.size() != 1) throw std::runtime_error("host Slice only 1-D");
          out.is_int = out.host = true;
          out.hi.assign(x.hi.begin() + st0[0], x.hi.begin() + st0[0] + out.shape[0]);
        }
        n.attrs["__start"] = st0;  // remembered for the device copy
      } else if (op == "Squeeze" || op == "Unsqueeze") {
        Value& x = I(0);
        auto axes = attr<Shape>(a, "axes", {});
        Shape o = x.shape;
        if (op == "Squeeze") {
          std::set<int64_t> ax;
          for (auto v : axes) ax.insert(norm_axis(v, o.size()));
          Shape r;
          for (size_t i = 0; i < o.size(); ++i)
            if (!ax.count(i)) r.push_back(o[i]);
          o = r;
        } else {
          size_t rank = o.size() + axes.size();
          std::vector<int64_t> sorted;
          for (auto v : axes) sorted.push_back(norm_axis(v, rank));
          std::sort(sorted.begin(), sorted.end());
          for (auto v : sorted) o.insert(o.begin() + v, 1);
        }
        out.shape = o;
        if (x.is_int && x.host) { out.is_int = out.host = true; out.hi = x.hi; }
      } else if (op == "Reshape") {
        Value& x = I(0);
        auto spec = host_int(n.in[1]);
        Shape o(spec.size());
        int64_t known = 1, neg = -1;
        for (size_t i = 0; i < spec.size(); ++i) {
          if (spec[i] == 0) o[i] = x.shape.at(i);
          else if (spec[i] == -1) { neg = static_cast<int64_t>(i); continue; }
          else o[i] = spec[i];
          known *= o[i];
        }
        if (neg >= 0) o[neg] = numel(x.shape) / known;
        out.shape = o;
        if (x.is_int && x.host) { out.is_int = out.host = true; out.hi = x.hi; }
      } else if (op == "Transpose") {
        auto perm = attr<Shape>(a, "perm", {});
        Shape x = I(0).shape, o(x.size());
        for (size_t i = 0; i < perm.size(); ++i) o[i] = x[perm[i]];
        out.shape = o;
      } else if (op == "MatMul") {
        Shape A = I(0).shape, B = I(1).shape;
        Shape o = A;
        o.back() = B.back();
        if (B.size() > 2 && B.size() != A.size()) throw std::runtime_error("MatMul batch rank mismatch");
        out.shape = o;
      } else {
        throw std::runtime_error("unsupported op");
      }
    } catch (const std::exception& e) {
      throw std::runtime_error("shape inference failed at node " + std::to_string(ni) + " " + op + " (" + n.name + "): " + e.what());
    }
  }

  // ---------- pass 2: liveness + buffers ----------
  auto is_dev = [&](int v) { const Value& x = P.vals[v]; return !x.weight && !(x.is_int); };
  auto aliasing = [](const std::string& op) { return op == "Reshape" || op == "Squeeze" || op == "Unsqueeze"; };
  for (int ni = 0; ni < static_cast<int>(P.nodes.size()); ++ni)
    for (int v : P.nodes[ni].in)
      if (v >= 0) P.vals[v].last_use = ni;
  for (int o : P.outs) P.vals[o].last_use = static_cast<int>(P.nodes.size());

  std::vector<int> refcnt;          // live values per buffer
  std::vector<int> free_list;
  auto alloc = [&](size_t bytes) {
    int best = -1;
    for (size_t k = 0; k < free_list.size(); ++k) {
      int b = free_list[k];
      if (P.buf_sizes[b] >= bytes && (best < 0 || P.buf_sizes[b] < P.buf_sizes[free_list[best]])) best = static_cast<int>(k);
    }
    if (best >= 0) { int b = free_list[best]; free_list.erase(free_list.begin() + best); refcnt[b] = 0; return b; }
    P.buf_sizes.push_back(bytes);
    refcnt.push_back(0);
    return static_cast<int>(P.buf_sizes.size()) - 1;
  };
  in.buf = alloc(numel(in.shape) * sizeof(float));
  refcnt[in.buf] = 1;
  for (int ni = 0; ni < static_cast<int>(P.nodes.size()); ++ni) {
    Node& n = P.nodes[ni];
    for (int o : n.out) {
      Value& v = P.vals[o];
      if (!is_dev(o) || v.host) continue;
      if (aliasing(n.op) && n.in[0] >= 0 && P.vals[n.in[0]].buf >= 0) v.buf = P.vals[n.in[0]].buf;
      else v.buf = alloc(std::max<int64_t>(numel(v.shape), 1) * sizeof(float));
      refcnt[v.buf]++;
      if (v.last_use < 0 && !keep_all) v.last_use = ni;  // dead output: release right after
    }
    if (keep_all) continue;
    std::set<int> seen;
    for (int v : n.in) {
      if (v < 0 || !seen.insert(v).second) continue;
      Value& x = P.vals[v];
      if (x.buf >= 0 && x.last_use == ni && --refcnt[x.buf] == 0) free_list.push_back(x.buf);
    }
    for (int o : n.out) {
      Value& x = P.vals[o];
      if (x.buf >= 0 && x.last_use == ni && --refcnt[x.buf] == 0) free_list.push_back(x.buf);
    }
  }
  P.bufs.resize(P.buf_sizes.size());
  for (size_t b = 0; b < P.bufs.size(); ++b) CK(cudaMalloc(&P.bufs[b], P.buf_sizes[b]));

  // ---------- pass 3: build steps ----------
  auto dims_for = [](const Shape& shape, const Shape& sa, const Shape& sb) {
    k::Dims d;
    d.n = static_cast<int>(shape.size());
    if (d.n > k::kMaxDims) throw std::runtime_error("rank > 6");
    for (int i = 0; i < d.n; ++i) { d.shape[i] = shape[i]; d.sa[i] = sa[i]; d.sb[i] = sb[i]; }
    return d;
  };
  auto bstrides = [](const Shape& s, const Shape& out) {  // broadcast strides of s against out
    Shape st = strides_of(s), r(out.size(), 0);
    size_t off = out.size() - s.size();
    for (size_t i = 0; i < s.size(); ++i) r[off + i] = (s[i] == 1 && out[off + i] != 1) ? 0 : st[i];
    return r;
  };
  size_t ws_need = 0;
  for (int ni = 0; ni < static_cast<int>(P.nodes.size()); ++ni) {
    Node& n = P.nodes[ni];
    Value& out = P.vals[n.out[0]];
    if (out.host || out.is_int) continue;  // computed on host
    const std::string& op = n.op;
    const json& a = n.attrs;
    int o = n.out[0];
    std::vector<int> in = n.in;
    auto S = [&](int k) { return P.vals[in[k]].shape; };
    cudaStream_t st = P.stream;
    Impl* pp = &P;

    if (op == "Conv" || op == "ConvTranspose") {
      Shape x = S(0), w = S(1);
      auto pads = attr<Shape>(a, "pads", {0, 0, 0, 0});
      auto sd = attr<Shape>(a, "strides", {1, 1});
      auto dl = attr<Shape>(a, "dilations", {1, 1});
      int g = static_cast<int>(attr<int64_t>(a, "group", 1));
      bool sym = pads[0] == pads[2] && pads[1] == pads[3];
      Shape xin = x;
      if (op == "Conv" && !sym) {  // pre-pad into scratch
        xin = {x[0], x[1], x[2] + pads[0] + pads[2], x[3] + pads[1] + pads[3]};
        P.pad_scratch_size = std::max<size_t>(P.pad_scratch_size, numel(xin) * sizeof(float));
      }
      Impl::ConvDesc cd{};
      CD(cudnnCreateTensorDescriptor(&cd.x)); CD(cudnnCreateTensorDescriptor(&cd.y)); CD(cudnnCreateTensorDescriptor(&cd.b));
      CD(cudnnCreateFilterDescriptor(&cd.w)); CD(cudnnCreateConvolutionDescriptor(&cd.c));
      Shape y = out.shape;
      if (op == "Conv") {
        CD(cudnnSetTensor4dDescriptor(cd.x, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, xin[0], xin[1], xin[2], xin[3]));
        CD(cudnnSetFilter4dDescriptor(cd.w, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, w[0], w[1], w[2], w[3]));
        int ph = sym ? static_cast<int>(pads[0]) : 0, pw = sym ? static_cast<int>(pads[1]) : 0;
        CD(cudnnSetConvolution2dDescriptor(cd.c, ph, pw, sd[0], sd[1], dl[0], dl[1], CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
      } else {
        if (!sym) throw std::runtime_error("asymmetric ConvTranspose pads unsupported");
        // backward-data: "dy" = our input x (N, Cin, H, W), filter (K=Cin, C=Cout/g), "dx" = our output y
        CD(cudnnSetTensor4dDescriptor(cd.x, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, x[0], x[1], x[2], x[3]));
        CD(cudnnSetFilter4dDescriptor(cd.w, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, w[0], w[1], w[2], w[3]));
        CD(cudnnSetConvolution2dDescriptor(cd.c, pads[0], pads[1], sd[0], sd[1], dl[0], dl[1], CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
      }
      CD(cudnnSetConvolutionGroupCount(cd.c, g));
      CD(cudnnSetConvolutionMathType(cd.c, CUDNN_DEFAULT_MATH));
      CD(cudnnSetTensor4dDescriptor(cd.y, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, y[0], y[1], y[2], y[3]));
      CD(cudnnSetTensor4dDescriptor(cd.b, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, y[1], 1, 1));
      P.convs.push_back(cd);
      int has_bias = in.size() > 2 && in[2] >= 0;
      if (op == "Conv") {
        int got = 0;
        cudnnConvolutionFwdAlgoPerf_t perf[8];
        CD(cudnnGetConvolutionForwardAlgorithm_v7(P.dnn, cd.x, cd.w, cd.c, cd.y, 8, &got, perf));
        int pick = 0;  // first usable deterministic algorithm of the heuristic's ranking
        while (pick < got && !(perf[pick].status == CUDNN_STATUS_SUCCESS && perf[pick].determinism == CUDNN_DETERMINISTIC)) ++pick;
        if (pick >= got) throw std::runtime_error("no deterministic cuDNN forward algorithm for " + n.name);
        cudnnConvolutionFwdAlgo_t algo = perf[pick].algo;
        size_t ws = 0;
        CD(cudnnGetConvolutionForwardWorkspaceSize(P.dnn, cd.x, cd.w, cd.c, cd.y, algo, &ws));
        ws_need = std::max(ws_need, ws);
        Shape xs = x, xp = xin, pd = pads;
        P.steps.push_back([pp, cd, algo, in, o, has_bias, sym, xs, xp, pd, y, st] {
          const float* src = pp->ptr(in[0]);
          if (!sym) {
            CK(cudaMemsetAsync(pp->zero_scratch, 0, numel(xp) * sizeof(float), st));
            k::Dims d;
            d.n = 4;
            Shape ss = strides_of(xs), sp = strides_of(xp);
            for (int i = 0; i < 4; ++i) { d.shape[i] = xs[i]; d.sa[i] = ss[i]; d.sb[i] = sp[i]; }
            k::strided_copy(src, pp->zero_scratch, d, 0, pd[0] * sp[2] + pd[1] * sp[3], st);
            src = pp->zero_scratch;
          }
          float one = 1.f, zero = 0.f;
          CD(cudnnConvolutionForward(pp->dnn, &one, cd.x, src, cd.w, pp->ptr(in[1]), cd.c, algo, pp->workspace,
                                     pp->workspace_size, &zero, cd.y, pp->ptr(o)));
          if (has_bias) k::add_bias_nchw(pp->ptr(o), pp->ptr(in[2]), y[0], y[1], y[2] * y[3], st);
        });
      } else {
        int got = 0;
        cudnnConvolutionBwdDataAlgoPerf_t perf[8];
        CD(cudnnGetConvolutionBackwardDataAlgorithm_v7(P.dnn, cd.w, cd.x, cd.c, cd.y, 8, &got, perf));
        int pick = 0;
        while (pick < got && !(perf[pick].status == CUDNN_STATUS_SUCCESS && perf[pick].determinism == CUDNN_DETERMINISTIC)) ++pick;
        if (pick >= got) throw std::runtime_error("no deterministic cuDNN backward-data algorithm for " + n.name);
        cudnnConvolutionBwdDataAlgo_t algo = perf[pick].algo;
        size_t ws = 0;
        CD(cudnnGetConvolutionBackwardDataWorkspaceSize(P.dnn, cd.w, cd.x, cd.c, cd.y, algo, &ws));
        ws_need = std::max(ws_need, ws);
        P.steps.push_back([pp, cd, algo, in, o, has_bias, y, st] {
          float one = 1.f, zero = 0.f;
          CD(cudnnConvolutionBackwardData(pp->dnn, &one, cd.w, pp->ptr(in[1]), cd.x, pp->ptr(in[0]), cd.c, algo,
                                          pp->workspace, pp->workspace_size, &zero, cd.y, pp->ptr(o)));
          if (has_bias) k::add_bias_nchw(pp->ptr(o), pp->ptr(in[2]), y[0], y[1], y[2] * y[3], st);
        });
      }
    } else if (op == "MaxPool" || op == "AveragePool") {
      Shape x = S(0), y = out.shape;
      auto ks = attr<Shape>(a, "kernel_shape", {});
      auto sd = attr<Shape>(a, "strides", {1, 1});
      std::string ap = attr<std::string>(a, "auto_pad", "NOTSET");
      int ph = 0, pw = 0;
      if (ap == "SAME_UPPER" || ap == "SAME_LOWER") {
        int64_t th = std::max<int64_t>((y[2] - 1) * sd[0] + ks[0] - x[2], 0);
        int64_t tw = std::max<int64_t>((y[3] - 1) * sd[1] + ks[1] - x[3], 0);
        ph = static_cast<int>(ap == "SAME_UPPER" ? th / 2 : th - th / 2);
        pw = static_cast<int>(ap == "SAME_UPPER" ? tw / 2 : tw - tw / 2);
      } else {
        auto pads = attr<Shape>(a, "pads", {0, 0, 0, 0});
        ph = static_cast<int>(pads[0]);
        pw = static_cast<int>(pads[1]);
      }
      bool is_max = op == "MaxPool";
      bool count_pad = attr<int64_t>(a, "count_include_pad", 0) != 0;
      P.steps.push_back([pp, in, o, x, y, ks, sd, ph, pw, is_max, count_pad, st] {
        k::pool2d(is_max, pp->ptr(in[0]), pp->ptr(o), x[0], x[1], x[2], x[3], y[2], y[3], ks[0], ks[1], sd[0], sd[1], ph,
                  pw, count_pad, st);
      });
    } else if (op == "Relu" || op == "Sigmoid" || op == "Erf" || op == "Sqrt") {
      k::Unary u = op == "Relu" ? k::Unary::Relu : op == "Sigmoid" ? k::Unary::Sigmoid : op == "Erf" ? k::Unary::Erf : k::Unary::Sqrt;
      int64_t cnt = numel(out.shape);
      P.steps.push_back([pp, in, o, u, cnt, st] { k::unary(u, pp->ptr(in[0]), pp->ptr(o), cnt, st); });
    } else if (op == "HardSigmoid") {
      float al = attr<float>(a, "alpha", 0.2f), be = attr<float>(a, "beta", 0.5f);
      int64_t cnt = numel(out.shape);
      P.steps.push_back([pp, in, o, al, be, cnt, st] { k::hard_sigmoid(pp->ptr(in[0]), pp->ptr(o), cnt, al, be, st); });
    } else if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div" || op == "Pow") {
      k::Binary b = op == "Add" ? k::Binary::Add : op == "Sub" ? k::Binary::Sub : op == "Mul" ? k::Binary::Mul
                  : op == "Div" ? k::Binary::Div : k::Binary::Pow;
      k::Dims d = dims_for(out.shape, bstrides(S(0), out.shape), bstrides(S(1), out.shape));
      P.steps.push_back([pp, in, o, b, d, st] { k::binary(b, pp->ptr(in[0]), pp->ptr(in[1]), pp->ptr(o), d, st); });
    } else if (op == "ReduceMean") {
      Shape x = S(0);
      auto axes = attr<Shape>(a, "axes", {});
      std::set<int64_t> ax;
      for (auto v : axes) ax.insert(v < 0 ? v + static_cast<int64_t>(x.size()) : v);
      if (ax.empty()) throw std::runtime_error("ReduceMean without an axes attribute");
      int64_t first = *ax.begin();
      if (*ax.rbegin() != static_cast<int64_t>(x.size()) - 1 || static_cast<int64_t>(ax.size()) != static_cast<int64_t>(x.size()) - first)
        throw std::runtime_error("ReduceMean only over trailing axes");
      int64_t inner = 1, outer = 1;
      for (size_t i = 0; i < x.size(); ++i) (static_cast<int64_t>(i) >= first ? inner : outer) *= x[i];
      P.steps.push_back([pp, in, o, outer, inner, st] { k::reduce_mean_trailing(pp->ptr(in[0]), pp->ptr(o), outer, inner, st); });
    } else if (op == "Softmax") {
      Shape x = S(0);
      int64_t ax = attr<int64_t>(a, "axis", 1);
      if (ax < 0) ax += x.size();
      int64_t inner = 1, outer = 1;  // opset<13: flatten to [prod(:axis), prod(axis:)]
      for (size_t i = 0; i < x.size(); ++i) (static_cast<int64_t>(i) >= ax ? inner : outer) *= x[i];
      P.steps.push_back([pp, in, o, outer, inner, st] { k::softmax_last(pp->ptr(in[0]), pp->ptr(o), outer, inner, st); });
    } else if (op == "Resize") {
      Shape x = S(0), y = out.shape;
      float sh = P.vals[in[2]].hf[2], sw = P.vals[in[2]].hf[3];
      if (attr<std::string>(a, "mode", "nearest") != "nearest") throw std::runtime_error("Resize mode unsupported");
      P.steps.push_back([pp, in, o, x, y, sh, sw, st] {
        k::resize_nearest(pp->ptr(in[0]), pp->ptr(o), static_cast<int>(x[0] * x[1]), x[2], x[3], y[2], y[3], sh, sw, st);
      });
    } else if (op == "Concat") {
      int64_t ax = attr<int64_t>(a, "axis", 0);
      if (ax < 0) ax += out.shape.size();
      Shape ost = strides_of(out.shape);
      int64_t offset = 0;
      for (size_t k2 = 0; k2 < in.size(); ++k2) {
        Shape s = S(static_cast<int>(k2));
        k::Dims d = dims_for(s, strides_of(s), ost);
        int64_t off = offset * ost[ax];
        int src = in[k2];
        P.steps.push_back([pp, src, o, d, off, st] { k::strided_copy(pp->ptr(src), pp->ptr(o), d, 0, off, st); });
        offset += s[ax];
      }
    } else if (op == "Slice") {
      Shape x = S(0), xs = strides_of(x);
      auto st0 = a["__start"].get<Shape>();
      int64_t off = 0;
      for (size_t i = 0; i < x.size(); ++i) off += st0[i] * xs[i];
      k::Dims d = dims_for(out.shape, xs, strides_of(out.shape));
      P.steps.push_back([pp, in, o, d, off, st] { k::strided_copy(pp->ptr(in[0]), pp->ptr(o), d, off, 0, st); });
    } else if (op == "Transpose") {
      auto perm = attr<Shape>(a, "perm", {});
      Shape x = S(0), xs = strides_of(x), sa(perm.size());
      for (size_t i = 0; i < perm.size(); ++i) sa[i] = xs[perm[i]];
      k::Dims d = dims_for(out.shape, sa, strides_of(out.shape));
      P.steps.push_back([pp, in, o, d, st] { k::strided_copy(pp->ptr(in[0]), pp->ptr(o), d, 0, 0, st); });
    } else if (op == "Reshape" || op == "Squeeze" || op == "Unsqueeze") {
      if (P.vals[o].buf != P.vals[in[0]].buf) {  // not aliased (input not a plain buffer): copy
        int64_t cnt = numel(out.shape);
        P.steps.push_back([pp, in, o, cnt, st] {
          CK(cudaMemcpyAsync(pp->ptr(o), pp->ptr(in[0]), cnt * sizeof(float), cudaMemcpyDeviceToDevice, st));
        });
      }
    } else if (op == "MatMul") {
      Shape A = S(0), B = S(1);
      int64_t K = A.back(), N = B.back(), M = A[A.size() - 2];
      if (B.size() == 2) {  // [.., M, K] x [K, N]
        int64_t rows = numel(A) / K;
        P.steps.push_back([pp, in, o, rows, K, N] {
          float one = 1.f, zero = 0.f;
          CB(cublasSgemm(pp->blas, CUBLAS_OP_N, CUBLAS_OP_N, N, rows, K, &one, pp->ptr(in[1]), N, pp->ptr(in[0]), K, &zero,
                         pp->ptr(o), N));
        });
      } else {
        int64_t batch = numel(A) / (M * K);
        P.steps.push_back([pp, in, o, batch, M, K, N] {
          float one = 1.f, zero = 0.f;
          CB(cublasSgemmStridedBatched(pp->blas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, pp->ptr(in[1]), N, K * N,
                                       pp->ptr(in[0]), K, M * K, &zero, pp->ptr(o), N, M * N, batch));
        });
      }
    } else {
      throw std::runtime_error("no kernel for op " + op);
    }
  }
  if (ws_need) { CK(cudaMalloc(&P.workspace, ws_need)); P.workspace_size = ws_need; }
  if (P.pad_scratch_size) CK(cudaMalloc(&P.zero_scratch, P.pad_scratch_size));
  P.planned = true;
}

void Engine::run(const float* host_input, bool sync) {
  auto& P = *p_;
  if (!P.planned) throw std::runtime_error("Engine: no complete plan (prepare() missing or failed)");
  const Value& in = P.vals[P.input];
  CK(cudaMemcpyAsync(P.ptr(P.input), host_input, numel(in.shape) * sizeof(float), cudaMemcpyHostToDevice, P.stream));
  for (auto& s : P.steps) s();
  if (sync) CK(cudaStreamSynchronize(P.stream));
  CK(cudaGetLastError());
}

std::vector<int64_t> Engine::fetch(const std::string& name, std::vector<float>& out) const {
  auto& P = *p_;
  auto it = P.idx.find(name);
  if (it == P.idx.end()) throw std::runtime_error("no value " + name);
  const Value& v = P.vals[it->second];
  if (v.is_int) {
    out.resize(v.hi.size());
    std::transform(v.hi.begin(), v.hi.end(), out.begin(), [](int64_t x) { return static_cast<float>(x); });
    return v.shape;
  }
  out.resize(numel(v.shape));
  CK(cudaMemcpy(out.data(), P.ptr(it->second), out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  return v.shape;
}

}  // namespace iv100
