#include <cublas_v2.h>
#include <cudnn.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "engine2.h"
#include "attn.cuh"
#include "cg.h"
#include "jit.h"
#include "kernels2.cuh"
#include "nlohmann/json.hpp"

using json = nlohmann::json;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("CUDA ") + #x + ": " + cudaGetErrorString(e_)); } while (0)
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cuBLAS ") + #x + " = " + std::to_string((int)e_)); } while (0)
#define CD(x) do { cudnnStatus_t e_ = (x); if (e_ != CUDNN_STATUS_SUCCESS) throw std::runtime_error(std::string("cuDNN ") + #x + ": " + cudnnGetErrorString(e_)); } while (0)

namespace iv100 {
namespace {

using Shape = std::vector<int64_t>;
enum class Layout { Plain, NHWC };

int64_t numel(const Shape& s) { return std::accumulate(s.begin(), s.end(), int64_t{1}, std::multiplies<>()); }
Shape contiguous(const Shape& s) {
  Shape st(s.size(), 1);
  for (int i = static_cast<int>(s.size()) - 2; i >= 0; --i) st[i] = st[i + 1] * s[i + 1];
  return st;
}
template <class T> T attr(const json& a, const char* k, T def) { return a.contains(k) ? a[k].get<T>() : def; }

// Process-wide cuDNN algorithm choices keyed by the full convolution configuration, persisted to a text file.
// FindEx picks by timing, so two engines (or two runs) could otherwise pick different algorithms for the same layer
// and produce results that differ in the last bits; with the cache every engine and every restart uses the same
// (deterministic) algorithm, and FindEx runs once per configuration ever. File: <models>/cudnn_algos.txt, or
// IV100_ALGO_CACHE; the first line identifies cuDNN version + GPU and a mismatch discards the file.
struct AlgoChoice { int algo; size_t ws; };
std::recursive_mutex g_algo_mu;  // recursive: a cg choice measures cuDNN through algo_choice too
std::map<std::string, AlgoChoice> g_algos;
std::string g_algo_file, g_algo_tag;

void algo_cache_init(const std::string& graph_json) {
  std::lock_guard<std::recursive_mutex> lk(g_algo_mu);
  if (!g_algo_file.empty()) return;
  if (const char* e = std::getenv("IV100_ALGO_CACHE")) g_algo_file = e;
  else {
    size_t cut = graph_json.find_last_of("/\\");
    g_algo_file = (cut == std::string::npos ? std::string(".") : graph_json.substr(0, cut)) + "/cudnn_algos.txt";
  }
  {  // NVRTC cubins next to the algorithm cache
    size_t cut = g_algo_file.find_last_of("/\\");
    jit::set_cache_dir((cut == std::string::npos ? std::string(".") : g_algo_file.substr(0, cut)) + "/jit_cache");
  }
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, dev);
  std::string name = prop.name;
  std::replace(name.begin(), name.end(), ' ', '_');
  g_algo_tag = "cudnn" + std::to_string(cudnnGetVersion()) + " " + name;
  std::ifstream f(g_algo_file);
  std::string line;
  if (!f || !std::getline(f, line) || line != g_algo_tag) return;
  // one entry per line; a line that does not parse is skipped, and an unterminated last line (an interrupted write)
  // is dropped and closed off so that later entries start on their own line
  bool torn = f.eof();
  while (!torn && std::getline(f, line)) {
    if (f.eof()) { torn = true; break; }
    std::istringstream ls(line);
    std::string key, rest;
    int algo;
    size_t ws;
    if (ls >> key >> algo >> ws && !(ls >> rest)) g_algos[key] = {algo, ws};
  }
  f.close();
  if (torn) std::ofstream(g_algo_file, std::ios::app) << "\n";
}

// Returns the cached choice for `key`, or runs `find` (which must return a deterministic algorithm) and records it.
template <class Find> AlgoChoice algo_choice(const std::string& key, Find find) {
  std::lock_guard<std::recursive_mutex> lk(g_algo_mu);
  if (auto it = g_algos.find(key); it != g_algos.end()) return it->second;
  AlgoChoice c = find();
  bool fresh = g_algos.empty();
  g_algos[key] = c;
  std::ofstream f(g_algo_file, fresh ? std::ios::trunc : std::ios::app);
  if (f) {
    if (fresh) f << g_algo_tag << "\n";
    f << key << " " << c.algo << " " << c.ws << "\n";
  }
  return c;
}

constexpr size_t kFindWsBytes = 512ull << 20;

std::string conv_key(const char* kind, bool fp16, const Shape& x, const Shape& w, const Shape& y, const Shape& pads,
                     const Shape& sd, const Shape& dl, int g) {
  std::ostringstream o;
  o << kind << (fp16 ? "h" : "f");
  auto put = [&](char t, const Shape& s) { o << "_" << t; for (auto v : s) o << "." << v; };
  put('x', x); put('w', w); put('y', y); put('p', pads); put('s', sd); put('d', dl);
  o << "_g" << g;
  return o.str();
}

// tc2 split-K factors tried for layers with few output tiles (results depend on the factor: chosen per shape)
constexpr int kSplits[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};

// Geometry of a groups-1 NHWC convolution for the fused kernels (pointers filled in by the caller).
cg::Params conv_params(const Shape& x, const Shape& w, const Shape& y, const json& a) {
  auto pads = attr<Shape>(a, "pads", {0, 0, 0, 0});
  auto sd = attr<Shape>(a, "strides", {1, 1});
  auto dl = attr<Shape>(a, "dilations", {1, 1});
  cg::Params p;
  p.M = static_cast<int>(y[0] * y[2] * y[3]); p.N = static_cast<int>(y[1]); p.K = static_cast<int>(w[1] * w[2] * w[3]);
  p.C = static_cast<int>(x[1]); p.H = static_cast<int>(x[2]); p.W = static_cast<int>(x[3]);
  p.OH = static_cast<int>(y[2]); p.OW = static_cast<int>(y[3]); p.KH = static_cast<int>(w[2]); p.KW = static_cast<int>(w[3]);
  p.sh = static_cast<int>(sd[0]); p.sw = static_cast<int>(sd[1]); p.ph = static_cast<int>(pads[0]); p.pw = static_cast<int>(pads[1]);
  p.dh = static_cast<int>(dl[0]); p.dw = static_cast<int>(dl[1]); p.ldo = p.N;
  return p;
}

struct Value {
  std::string name;
  Shape shape;
  bool is_int = false, host = false;
  std::vector<int64_t> hi;
  std::vector<float> hf;
  bool weight = false;
  void* wptr = nullptr;  // device weight (fp16 for conv/convT/matmul weights, fp32 otherwise)
  bool w_half = false;
  int buf = -1;
  Layout layout = Layout::Plain;
  bool half = true;
  int last_use = -1;
  // channel slice of another NHWC value (a concat output its producer writes into directly): channels start at
  // view_c0, pixel stride = that value's channel count
  int view_of = -1;
  int64_t view_c0 = 0;
};

const std::set<std::string> kPointwise = {"Add", "Sub", "Mul", "Div", "Pow", "Relu", "Sigmoid", "Erf", "Sqrt", "HardSigmoid"};

struct Node {
  std::string op, name;
  std::vector<int> in, out;
  json attrs;
  // lowered: Pointwise
  std::vector<int> members;  // original node indices fused (for summaries)
  std::vector<k2::Instr> prog;
  std::vector<int> prog_in;  // value per input slot
  int result = 0;
  float eps = 0;             // LayerNorm
  Layout to = Layout::Plain; // Convert
  // ConvFused: in = {x, w[, scale]}, prog_in = value per epilogue slot (-1 = the convolution result)
  cg::Epilogue epi;
  int cfg = -1, loader = 0;
  const cg::Tc2Config* clip_tile = nullptr;
  bool pro = false;
  bool tc = false;  // tensor-core 3xFP16 kernel tc2 (cfg indexes cg::kTc2Configs)
  std::vector<int> prog_in2;  // FULLS slots: the per-(image, channel) scale value (also listed in `in` for liveness)
  bool dw = false;  // depthwise (cg::dw_*), in[1] = weights transposed to [kh][kw][C]
  bool split_out = false;  // tc2 output written pre-split for its single kGemmSplit consumer
  int prec = 0;  // GemmFused: tc2 precision tier (cg::Tc2Config::prec); != 0: cfg indexes cg::kTc2PConfigs
  int ks = 1;    // tc2 split-K factor (set_split_k engines only)
};

// tc2 configuration of a lowered ConvFused / GemmFused node (its precision tier applied)
cg::Tc2Config tc2_config(const Node& n) {
  cg::Tc2Config c = n.clip_tile ? *n.clip_tile : (n.prec ? cg::kTc2PConfigs[n.cfg] : cg::kTc2Configs[n.cfg]);
  c.prec = n.prec;
  c.ks = n.ks;
  return c;
}

// Parsed graph + device weights of one (graph, weights, precision), shared by every engine built from it: engines
// differ only by input shape. Owns the device weights; their contents never change, but fp32 copies that are only
// read through a tensor-core split can be released and read back (see below).
struct ModelData {
  std::vector<Value> vals;
  std::unordered_map<std::string, int> idx;
  std::vector<Node> nodes;
  int input = -1;
  std::vector<int> outs;
  std::vector<std::string> out_names;
  // tensor-core split weights (interleaved fp16 [N][Kp / 4][hi4 | lo4], see cg::tc2_*) per weight value, built on
  // first use, shared by all engines
  struct Split { void* hi = nullptr; float* un = nullptr; int kp = 0; };
  std::mutex split_mu;
  std::map<int, Split> split;
  std::map<int, Split> packed16;  // [Kp/32][N][32], independent of the legacy W16 cache
  std::map<int, Split> split16;  // fp16 hi only, [N][Kp / 8][hi8] (the W16 tier)
  // fp32 device copies of weights only used through their split (released by Engine2::release_split_weights) are
  // read back from the weights file (MatMul [K, N]: the file layout; convolutions: permuted to KRSC again) when a
  // plan needs them (g_model_mu held). fp32_refs: how many live plans read a weight in fp32 (never released then).
  std::string bin;
  std::map<int, size_t> woff;  // fp32 weight value -> byte offset in bin
  std::set<int> conv_layout;   // stored permuted [K][R][S][C] (file: [K][C][R][S])
  std::set<int> released;
  std::map<int, int> fp32_refs;
  void restore(int v) {
    if (!released.count(v)) return;
    std::ifstream f(bin, std::ios::binary);
    const int64_t n = numel(vals[v].shape);
    std::vector<float> buf(static_cast<size_t>(n));
    f.seekg(static_cast<std::streamoff>(woff.at(v)));
    f.read(reinterpret_cast<char*>(buf.data()), n * 4);
    if (!f) throw std::runtime_error("restore weight: read " + bin);
    if (conv_layout.count(v)) {
      const Shape& sh = vals[v].shape;
      const int64_t K = sh[0], C = sh[1], R = sh[2], S = sh[3];
      std::vector<float> t(buf.size());
      for (int64_t k = 0; k < K; ++k)
        for (int64_t c = 0; c < C; ++c)
          for (int64_t r = 0; r < R; ++r)
            for (int64_t q = 0; q < S; ++q) t[((k * R + r) * S + q) * C + c] = buf[((k * C + c) * R + r) * S + q];
      buf.swap(t);
    }
    void* p = nullptr;
    if (cudaMalloc(&p, n * 4) != cudaSuccess || cudaMemcpy(p, buf.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess)
      throw std::runtime_error("restore weight: upload");
    vals[v].wptr = p;
    released.erase(v);
  }
  ~ModelData() {
    for (auto& v : vals)
      if (v.weight && v.wptr) cudaFree(v.wptr);
    for (auto* m : {&split, &split16, &packed16})
      for (auto& [v, sp] : *m) { cudaFree(sp.hi); cudaFree(sp.un); }
  }
};
std::mutex g_model_mu;
std::map<std::string, std::weak_ptr<ModelData>> g_models;

}  // namespace

#define CUD(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); throw std::runtime_error(std::string("CUDA driver ") + #x + ": " + (m_ ? m_ : "?")); } } while (0)

namespace {
CUmemAllocationProp arena_prop(int device) {
  CUmemAllocationProp p{};
  p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  p.location.id = device;
  return p;
}
}  // namespace

bool DeviceArena::supported() {
  int dev = 0, vmm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  cudaFree(nullptr);  // make sure the primary context exists for the driver API
  CUdevice d;
  if (cuDeviceGet(&d, dev) != CUDA_SUCCESS) return false;
  if (cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, d) != CUDA_SUCCESS) return false;
  return vmm != 0;
}

DeviceArena::DeviceArena(size_t reserve_bytes) {
  CK(cudaGetDevice(&device_));
  cudaFree(nullptr);
  CUmemAllocationProp prop = arena_prop(device_);
  CUD(cuMemGetAllocationGranularity(&gran_, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
  reserved_ = (reserve_bytes + gran_ - 1) / gran_ * gran_;
  CUdeviceptr p = 0;
  CUD(cuMemAddressReserve(&p, reserved_, 0, 0, 0));
  base_ = p;
}

DeviceArena::~DeviceArena() {
  if (!base_) return;
  cudaDeviceSynchronize();
  if (mapped_) cuMemUnmap(base_, mapped_);
  for (auto h : handles_) cuMemRelease(h);
  cuMemAddressFree(base_, reserved_);
}

void DeviceArena::ensure(size_t bytes) {
  if (bytes <= mapped_) return;
  // grow in steps of at least 64 MB so a handful of physical allocations cover every plan
  size_t want = std::max(bytes - mapped_, size_t{64} << 20);
  want = (want + gran_ - 1) / gran_ * gran_;
  if (mapped_ + want > reserved_) throw std::runtime_error("DeviceArena: reservation exhausted");
  CUmemAllocationProp prop = arena_prop(device_);
  CUmemGenericAllocationHandle h;
  CUD(cuMemCreate(&h, want, &prop, 0));
  CUdeviceptr at = base_ + mapped_;
  if (CUresult r = cuMemMap(at, want, 0, h, 0); r != CUDA_SUCCESS) {
    cuMemRelease(h);
    CUD(r);
  }
  CUmemAccessDesc acc{};
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUD(cuMemSetAccess(at, want, &acc, 1));
  handles_.push_back(h);
  mapped_ += want;
}

struct Engine2::Impl {
  std::shared_ptr<ModelData> model;  // keeps the shared weights alive
  std::shared_ptr<DeviceArena> arena;  // plan memory (activations, workspaces) when shared with other engines
  bool own_stream = true;
  bool plan_in_arena = false;         // bufs / workspace / scratch of the current plan point into the arena
  size_t arena_off = 0;               // bytes of the arena used by the current plan
  std::vector<Value> vals;
  std::unordered_map<std::string, int> idx;
  std::vector<Node> nodes;  // original graph
  std::vector<Node> L;      // lowered plan
  bool fp16 = false;
  bool fused_argmax = false;
  bool gemm_tc = false;
  bool parallel_gemm = false;
  int gemm_prec = 0;  // tc2 precision tier of the GemmFused linear layers
  bool tc = false;
  int* ext_ovf = nullptr;  // shared overflow flag (not owned)
  int pskip_max_wv = 0;     // padding skip: largest virtual width (input pixels); 0 = off
  int* pskip = nullptr;     // device [batch][2]: S, Wv per image (plan_allocs)
  bool pskip_exact = true;  // no spatial convolution on cuDNN (whose kernels may depend on the width)
  int tune_w = 0;           // tuning keys of spatial convolutions as if the input width were tune_w
  bool split_k = false;     // tc2 layers may split K (set_split_k)
  std::set<int> fp32_need;  // weights the current plan reads in fp32 (counted in ModelData::fp32_refs)
  size_t part_size = 0;     // split-K partial sums, the largest layer's (bytes)
  float* part_ws = nullptr;
  int* am_idx = nullptr;
  float* am_prob = nullptr;
  int input = -1;
  std::vector<int> outs;
  std::vector<std::string> out_names;

  cudaStream_t stream{};
  cudnnHandle_t dnn{};
  cublasHandle_t blas{};
  bool own_handles = true;
  void* blas_ws_arena = nullptr;  // this engine's cuBLAS workspace slice of the arena (set before graph capture)
  size_t blas_ws_arena_size = 0;
  std::vector<void*> bufs;
  std::vector<size_t> buf_sizes;
  void* workspace = nullptr;
  size_t workspace_size = 0;
  void* blas_ws = nullptr;
  float* staging = nullptr;  // host input upload (fp32 NCHW)
  void* pad_scratch = nullptr;
  float* reduce_scratch = nullptr;  // fp32 accumulators for NHWC spatial means
  size_t reduce_scratch_size = 0;
  size_t pad_scratch_size = 0;
  std::vector<void*> plan_allocs;  // per-plan device buffers (e.g. transposed depthwise weights)
  int* ovf_flag = nullptr;          // set by tensor-core kernels when an input exceeds the fp16 range (plan_allocs)
  ModelData::Split split_weights(int v, int N, int K, bool kn = false, bool hi_only = false) {
    std::lock_guard<std::mutex> lk(model->split_mu);
    const bool tiled = kn && hi_only && gemm_prec == cg::kPackedGemm;
    auto& sp = (tiled ? model->packed16 : hi_only ? model->split16 : model->split)[v];
    // interleaved hi/lo, every output channel scaled to max |w| in [2^11, 2^12) so lo stays out of the fp16 subnormals
    // (the same exact power-of-two scaling for the hi-only form)
    if (!sp.hi) cg::tc2_split_weights(static_cast<const float*>(vals[v].wptr), N, K, &sp.hi, &sp.kp, 12, &sp.un, kn, hi_only, tiled);
    return sp;
  }
  std::vector<std::function<void()>> steps;
  struct ConvDesc { cudnnTensorDescriptor_t x, y; cudnnFilterDescriptor_t w; cudnnConvolutionDescriptor_t c; };
  std::vector<ConvDesc> convs;
  cudaGraphExec_t graph_exec = nullptr;
  cudaGraph_t graph = nullptr;
  bool prepare_called = false, planned = false;  // prepare() entered / completed
  void check_planned() const {
    if (!planned) throw std::runtime_error("Engine2: no complete plan (prepare() missing or failed)");
  }
  std::vector<std::string> step_names;

  int value(const std::string& name) {
    auto it = idx.find(name);
    if (it != idx.end()) return it->second;
    Value v;
    v.name = name;
    vals.push_back(v);
    return idx[name] = static_cast<int>(vals.size()) - 1;
  }
  int new_value(const std::string& name, const Shape& shape) {
    int v = value(name);
    vals[v].shape = shape;
    return v;
  }
  void* ptr(int v) const {
    const Value& x = vals[v];
    if (x.weight) return x.wptr;
    if (x.buf < 0) throw std::runtime_error("value has no buffer: " + x.name);
    if (x.view_of >= 0) return static_cast<char*>(bufs[x.buf]) + x.view_c0 * (x.half ? 2 : 4);
    return bufs[x.buf];
  }
  // physical strides of value v expressed over its logical dims
  Shape strides(int v) const {
    const Value& x = vals[v];
    if (x.layout == Layout::NHWC && x.shape.size() == 4) {
      int64_t C = x.shape[1], H = x.shape[2], W = x.shape[3];
      return {H * W * C, 1, W * C, C};
    }
    return contiguous(x.shape);
  }
  void free_plan() {
    if (model && !fp32_need.empty()) {
      std::lock_guard<std::mutex> lk(g_model_mu);
      for (int v : fp32_need) --model->fp32_refs[v];
    }
    fp32_need.clear();
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    graph_exec = nullptr;
    graph = nullptr;
    for (auto& c : convs) {
      cudnnDestroyTensorDescriptor(c.x); cudnnDestroyTensorDescriptor(c.y);
      cudnnDestroyFilterDescriptor(c.w); cudnnDestroyConvolutionDescriptor(c.c);
    }
    convs.clear();
    if (!plan_in_arena) {
      for (auto* b : bufs) cudaFree(b);
      for (void** p : {&workspace, &pad_scratch}) if (*p) cudaFree(*p);
      if (reduce_scratch) cudaFree(reduce_scratch);
      if (part_ws) cudaFree(part_ws);
    }
    part_ws = nullptr;
    part_size = 0;
    plan_in_arena = false;
    arena_off = 0;
    bufs.clear();
    buf_sizes.clear();
    workspace = pad_scratch = nullptr;
    reduce_scratch = nullptr;
    reduce_scratch_size = 0;
    if (staging) cudaFree(staging);
    staging = nullptr;
    if (am_idx) cudaFree(am_idx);
    if (am_prob) cudaFree(am_prob);
    am_idx = nullptr;
    am_prob = nullptr;
    workspace_size = pad_scratch_size = 0;
    steps.clear();
    for (void* a : plan_allocs) cudaFree(a);
    plan_allocs.clear();
    ovf_flag = nullptr;
    pskip = nullptr;
  }
};

Engine2::Engine2(const std::string& graph_json, const std::string& weights_bin, bool fp16) : p_(std::make_unique<Impl>()) {
  auto& P = *p_;
  P.fp16 = fp16;
  algo_cache_init(graph_json);
  CK(cudaStreamCreateWithFlags(&P.stream, cudaStreamNonBlocking));
  // cuDNN / cuBLAS handles: created by prepare() unless share() provided them

  const std::string key = graph_json + "|" + weights_bin + (fp16 ? "|h" : "|f");
  std::lock_guard<std::mutex> lk(g_model_mu);
  if (auto m = g_models[key].lock()) {
    P.model = m;
    P.vals = m->vals;
    P.idx = m->idx;
    P.nodes = m->nodes;
    P.input = m->input;
    P.outs = m->outs;
    P.out_names = m->out_names;
    return;
  }
  std::ifstream jf(graph_json);
  if (!jf) throw std::runtime_error("cannot open " + graph_json);
  json g = json::parse(jf);
  std::ifstream bf(weights_bin, std::ios::binary);
  if (!bf) throw std::runtime_error("cannot open " + weights_bin);
  std::vector<char> blob((std::istreambuf_iterator<char>(bf)), std::istreambuf_iterator<char>());

  for (auto& n : g["nodes"]) {
    Node node;
    node.op = n["op"];
    node.name = n["name"];
    node.attrs = n["attrs"];
    for (auto& i : n["inputs"]) node.in.push_back(i.get<std::string>().empty() ? -1 : P.value(i));
    for (auto& o : n["outputs"]) node.out.push_back(P.value(o));
    P.nodes.push_back(std::move(node));
  }
  std::map<int, size_t> woff;
  std::set<int> conv_layout;
  std::map<int, std::string> usage;  // weight value -> how it is consumed
  for (auto& n : P.nodes) {
    if ((n.op == "Conv" || n.op == "ConvTranspose" || n.op == "MatMul") && n.in.size() > 1) usage[n.in[1]] = n.op;
  }
  for (auto& [name, t] : g["tensors"].items()) {
    int v = P.value(name);
    Value& x = P.vals[v];
    x.shape = t["shape"].get<Shape>();
    size_t off = t["offset"].get<size_t>();
    int64_t n = numel(x.shape);
    if (off > blob.size() || static_cast<size_t>(n) * (t["dtype"] == "int64" ? 8 : 4) > blob.size() - off)
      throw std::runtime_error(weights_bin + ": tensor " + name + " lies outside the file (truncated, or not exported together with " + graph_json + ")");
    if (t["dtype"] == "int64") {
      x.is_int = x.host = true;
      x.hi.resize(n);
      std::memcpy(x.hi.data(), blob.data() + off, n * 8);
      continue;
    }
    const float* f = reinterpret_cast<const float*>(blob.data() + off);
    x.weight = true;
    if (n <= 64) { x.host = true; x.hf.assign(f, f + n); }
    auto it = usage.find(v);
    std::vector<float> tw;  // weight in the engine's layout (fp32), converted to fp16 below in fp16 mode
    if (it != usage.end() && (it->second == "Conv" || it->second == "ConvTranspose")) {
      // Conv [K, C, R, S] -> KRSC;  ConvTranspose [Cin, Cout, R, S] -> [Cin, R, S, Cout] (same permutation)
      int64_t K = x.shape[0], C = x.shape[1], R = x.shape[2], S = x.shape[3];
      tw.resize(n);
      for (int64_t k = 0; k < K; ++k)
        for (int64_t c = 0; c < C; ++c)
          for (int64_t r = 0; r < R; ++r)
            for (int64_t s = 0; s < S; ++s) tw[((k * R + r) * S + s) * C + c] = f[((k * C + c) * R + r) * S + s];
      if (!P.fp16 && it->second == "Conv") {  // releasable (restore permutes again)
        woff[v] = off;
        conv_layout.insert(v);
      }
    } else if (it != usage.end() && it->second == "MatMul" && x.shape.size() == 2) {  // [K, N] row-major
      tw.assign(f, f + n);
      if (!P.fp16) woff[v] = off;  // device copy == file layout: releasable
    }
    if (!tw.empty() && P.fp16) {
      std::vector<__half> h(n);
      for (int64_t i = 0; i < n; ++i) h[i] = __float2half_rn(tw[i]);
      x.w_half = true;
      CK(cudaMalloc(&x.wptr, n * sizeof(__half)));
      CK(cudaMemcpy(x.wptr, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    } else if (!tw.empty()) {
      CK(cudaMalloc(&x.wptr, n * sizeof(float)));
      CK(cudaMemcpy(x.wptr, tw.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    } else {
      CK(cudaMalloc(&x.wptr, std::max<int64_t>(n, 1) * sizeof(float)));
      CK(cudaMemcpy(x.wptr, f, n * sizeof(float), cudaMemcpyHostToDevice));
    }
  }
  P.input = P.value(g["inputs"][0].get<std::string>());
  for (auto& o : g["outputs"]) {
    P.out_names.push_back(o);
    P.outs.push_back(P.value(o));
  }
  auto m = std::make_shared<ModelData>();
  m->bin = weights_bin;
  m->woff = std::move(woff);
  m->conv_layout = std::move(conv_layout);
  m->vals = P.vals;
  m->idx = P.idx;
  m->nodes = P.nodes;
  m->input = P.input;
  m->outs = P.outs;
  m->out_names = P.out_names;
  P.model = m;
  g_models[key] = m;
}

Engine2::~Engine2() {
  if (!p_) return;
  auto& P = *p_;
  if (P.stream) cudaStreamSynchronize(P.stream);
  P.free_plan();  // device weights belong to the shared ModelData
  if (P.blas_ws) cudaFree(P.blas_ws);
  if (P.own_handles) {
    if (P.blas) cublasDestroy(P.blas);
    if (P.dnn) cudnnDestroy(P.dnn);
  }
  if (P.stream && P.own_stream) cudaStreamDestroy(P.stream);
}

void Engine2::share(std::shared_ptr<DeviceArena> arena, cudaStream_t stream, void* dnn, void* blas) {
  auto& P = *p_;
  if (!P.steps.empty() || P.dnn || P.blas) throw std::runtime_error("Engine2::share must be called before prepare");
  P.arena = std::move(arena);
  if (stream) {
    if (P.own_stream && P.stream) cudaStreamDestroy(P.stream);
    P.stream = stream;
    P.own_stream = false;
  }
  if (dnn && blas) {
    P.dnn = static_cast<cudnnHandle_t>(dnn);
    P.blas = static_cast<cublasHandle_t>(blas);
    P.own_handles = false;
  }
}

const std::vector<std::string>& Engine2::outputs() const { return p_->out_names; }
cudaStream_t Engine2::stream() const { return p_->stream; }
size_t Engine2::device_bytes() const {
  size_t s = p_->workspace_size + p_->pad_scratch_size;
  for (auto b : p_->buf_sizes) s += b;
  return s;
}
std::vector<int64_t> Engine2::shape(const std::string& name) const { return p_->vals.at(p_->idx.at(name)).shape; }
std::vector<ValueInfo> Engine2::node_outputs() const {
  std::vector<ValueInfo> r;
  for (auto& n : p_->nodes)
    for (int o : n.out) {
      const Value& v = p_->vals[o];
      r.push_back({v.name, v.shape, v.is_int, v.buf >= 0});
    }
  return r;
}
float* Engine2::device(const std::string& name) const {
  int v = p_->idx.at(name);
  const Value& x = p_->vals[v];
  if (x.half || x.layout != Layout::Plain) throw std::runtime_error("device(): value is not fp32 plain: " + name);
  return static_cast<float*>(p_->ptr(v));
}
std::string Engine2::mem_summary() const {
  const auto& P = *p_;
  size_t act = 0;
  for (auto b : P.buf_sizes) act += b;
  char s[256];
  std::snprintf(s, sizeof(s), "activations %.0f MB in %zu bufs, workspace %.0f MB, pad %.0f MB, reduce %.1f MB",
                act / 1048576.0, P.buf_sizes.size(), P.workspace_size / 1048576.0, P.pad_scratch_size / 1048576.0,
                P.reduce_scratch_size / 1048576.0);
  return s;
}

void Engine2::prepare(const Shape& input_shape, bool keep_all) {
  auto& P = *p_;
  if (!P.dnn) {
    CD(cudnnCreate(&P.dnn));
    CD(cudnnSetStream(P.dnn, P.stream));
  }
  if (!P.blas) {
    CB(cublasCreate(&P.blas));
    CB(cublasSetStream(P.blas, P.stream));
  }
  if (!P.arena && !P.blas_ws) {
    CK(cudaMalloc(&P.blas_ws, 32 << 20));
    CB(cublasSetWorkspace(P.blas, P.blas_ws, 32 << 20));
  }
  // one plan per engine (another shape: another engine, the model data is shared); a failed prepare() leaves the
  // plan incomplete and the engine unusable
  if (P.prepare_called) throw std::runtime_error("Engine2::prepare called twice");
  P.prepare_called = true;
  if (P.model) {  // weights another plan released: back before tuning / transposition read them in fp32
    std::lock_guard<std::mutex> lk(g_model_mu);
    for (const Node& n : P.nodes)
      for (int v : n.in)
        if (v >= 0 && P.vals[v].weight) {
          P.model->restore(v);
          P.vals[v].wptr = P.model->vals[v].wptr;
        }
  }
  P.vals.reserve(P.vals.size() + 8192);  // lowering adds values; references taken below must stay valid
  for (auto& v : P.vals)
    if (!v.weight) { v.buf = -1; v.last_use = -1; }
  for (auto& n : P.nodes)
    for (int o : n.out) {
      auto& v = P.vals[o];
      v.host = v.is_int = false; v.hi.clear(); v.hf.clear(); v.buf = -1; v.last_use = -1;
    }
  Value& in0 = P.vals[P.input];
  in0.shape = input_shape;
  in0.buf = -1;
  P.pskip_exact = true;
  if (P.pskip_max_wv > 0) {
    if (input_shape.size() != 4) throw std::runtime_error("padding skip: 4-D input expected");
    const int B = static_cast<int>(input_shape[0]), Wc = static_cast<int>(input_shape[3]);
    std::vector<int> id(2 * B);
    for (int b = 0; b < B; ++b) { id[2 * b] = Wc; id[2 * b + 1] = Wc; }
    CK(cudaMalloc(&P.pskip, id.size() * sizeof(int)));
    P.plan_allocs.push_back(P.pskip);
    CK(cudaMemcpy(P.pskip, id.data(), id.size() * sizeof(int), cudaMemcpyHostToDevice));
  }

  // ===================== 1. shape inference (+ host evaluation of shape sub-graphs) =====================
  auto norm_axis = [](int64_t a, size_t rank) { return a < 0 ? a + static_cast<int64_t>(rank) : a; };
  auto host_int = [&](int v) -> std::vector<int64_t> {
    const Value& x = P.vals[v];
    if (!x.is_int || !x.host) throw std::runtime_error("expected host int tensor: " + x.name);
    return x.hi;
  };
  auto bcast = [](const Shape& a, const Shape& b) {
    size_t r = std::max(a.size(), b.size());
    Shape o(r);
    for (size_t i = 0; i < r; ++i) {
      int64_t da = i < r - a.size() ? 1 : a[i - (r - a.size())], db = i < r - b.size() ? 1 : b[i - (r - b.size())];
      if (da != db && da != 1 && db != 1) throw std::runtime_error("broadcast mismatch");
      o[i] = std::max(da, db);
    }
    return o;
  };
  for (int ni = 0; ni < static_cast<int>(P.nodes.size()); ++ni) {
    Node& n = P.nodes[ni];
    Value& out = P.vals[n.out[0]];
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
          out.shape = {x[0], w[0], (x[2] + pads[0] + pads[2] - dl[0] * (w[2] - 1) - 1) / st[0] + 1,
                       (x[3] + pads[1] + pads[3] - dl[1] * (w[3] - 1) - 1) / st[1] + 1};
        } else {
          auto op_ = attr<Shape>(a, "output_padding", {0, 0});
          out.shape = {x[0], w[1] * g, (x[2] - 1) * st[0] - pads[0] - pads[2] + dl[0] * (w[2] - 1) + 1 + op_[0],
                       (x[3] - 1) * st[1] - pads[1] - pads[3] + dl[1] * (w[3] - 1) + 1 + op_[1]};
        }
      } else if (op == "MaxPool" || op == "AveragePool") {
        Shape x = I(0).shape;
        auto ks = attr<Shape>(a, "kernel_shape", {});
        auto st = attr<Shape>(a, "strides", {1, 1});
        std::string ap = attr<std::string>(a, "auto_pad", "NOTSET");
        if (ap == "SAME_UPPER" || ap == "SAME_LOWER") out.shape = {x[0], x[1], (x[2] + st[0] - 1) / st[0], (x[3] + st[1] - 1) / st[1]};
        else {
          auto pads = attr<Shape>(a, "pads", {0, 0, 0, 0});
          out.shape = {x[0], x[1], (x[2] + pads[0] + pads[2] - ks[0]) / st[0] + 1, (x[3] + pads[1] + pads[3] - ks[1]) / st[1] + 1};
        }
      } else if (op == "Relu" || op == "Sigmoid" || op == "Erf" || op == "Sqrt" || op == "HardSigmoid" || op == "Softmax" ||
                 op == "LayerNormalization") {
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
        out.shape = x;
        for (int i = 0; i < 4; ++i) out.shape[i] = static_cast<int64_t>(std::floor(x[i] * sc.hf.at(i)));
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
        Shape axes(starts.size());
        std::iota(axes.begin(), axes.end(), 0);
        if (n.in.size() > 3 && n.in[3] >= 0) axes = host_int(n.in[3]);
        out.shape = x.shape;
        Shape st0(x.shape.size(), 0);
        for (size_t k = 0; k < axes.size(); ++k) {
          int64_t ax = norm_axis(axes[k], x.shape.size()), d = x.shape[ax];
          int64_t s = starts[k] < 0 ? starts[k] + d : starts[k], e = ends[k] < 0 ? ends[k] + d : ends[k];
          s = std::clamp<int64_t>(s, 0, d);
          e = std::clamp<int64_t>(e, 0, d);
          out.shape[ax] = std::max<int64_t>(e - s, 0);
          st0[ax] = s;
        }
        if (x.is_int && x.host) {
          out.is_int = out.host = true;
          out.hi.assign(x.hi.begin() + st0[0], x.hi.begin() + st0[0] + out.shape[0]);
        }
        n.attrs["__start"] = st0;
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
      } else if (op == "Attention") {  // [B, T, 3 * H * D] -> [B, T, H * D]
        Shape x = I(0).shape;
        out.shape = {x[0], x[1], attr<int64_t>(a, "heads", 0) * attr<int64_t>(a, "head_dim", 0)};
        if (x.size() != 3 || x[2] != 3 * out.shape[2]) throw std::runtime_error("Attention: input shape");
      } else if (op == "MatMul") {
        Shape A = I(0).shape, B = I(1).shape;
        Shape o = A;
        o.back() = B.back();
        out.shape = o;
      } else {
        throw std::runtime_error("unsupported op");
      }
    } catch (const std::exception& e) {
      throw std::runtime_error("shape inference failed at node " + std::to_string(ni) + " " + op + ": " + e.what());
    }
  }

  // ===================== 2. lowering: LayerNorm, conv bias split, pointwise fusion =====================
  std::vector<Node> L;
  auto is_dev_node = [&](const Node& n) { const Value& o = P.vals[n.out[0]]; return !o.host && !o.is_int; };
  for (size_t i = 0; i < P.nodes.size(); ++i) {
    const Node& n = P.nodes[i];
    if (!is_dev_node(n)) continue;
    // LayerNorm: ReduceMean,Sub,Pow,ReduceMean,Add,Sqrt,Div,Mul,Add
    if (n.op == "ReduceMean" && i + 8 < P.nodes.size()) {
      static const char* pat[] = {"ReduceMean", "Sub", "Pow", "ReduceMean", "Add", "Sqrt", "Div", "Mul", "Add"};
      bool ok = true;
      for (int k = 0; k < 9 && ok; ++k) ok = P.nodes[i + k].op == pat[k];
      if (ok) {
        const Node *m0 = &P.nodes[i], *s = &P.nodes[i + 1], *pw = &P.nodes[i + 2], *m1 = &P.nodes[i + 3], *ad = &P.nodes[i + 4],
                   *sq = &P.nodes[i + 5], *dv = &P.nodes[i + 6], *mu = &P.nodes[i + 7], *ab = &P.nodes[i + 8];
        int x = m0->in[0];
        ok = s->in[0] == x && s->in[1] == m0->out[0] && pw->in[0] == s->out[0] && m1->in[0] == pw->out[0] &&
             ad->in[0] == m1->out[0] && sq->in[0] == ad->out[0] && dv->in[0] == s->out[0] && dv->in[1] == sq->out[0] &&
             mu->in[0] == dv->out[0] && ab->in[0] == mu->out[0] && P.vals[ad->in[1]].host && P.vals[mu->in[1]].weight &&
             P.vals[ab->in[1]].weight;
        if (ok) {
          Node ln;
          ln.op = "LayerNorm";
          ln.name = m0->name;
          ln.in = {x, mu->in[1], ab->in[1]};
          ln.out = {ab->out[0]};
          ln.eps = P.vals[ad->in[1]].hf.at(0);
          for (int k = 0; k < 9; ++k) ln.members.push_back(static_cast<int>(i + k));
          L.push_back(ln);
          i += 8;
          continue;
        }
      }
    }
    if (n.op == "LayerNormalization") {  // ONNX opset 17: over the last axis, scale and bias weights
      const int64_t ax = attr<int64_t>(n.attrs, "axis", -1);
      if (ax != -1 && ax != static_cast<int64_t>(P.vals[n.in[0]].shape.size()) - 1) throw std::runtime_error("LayerNormalization: axis");
      if (n.in.size() < 3 || n.in[2] < 0 || !P.vals[n.in[1]].weight || !P.vals[n.in[2]].weight)
        throw std::runtime_error("LayerNormalization: scale and bias must be weights");
      Node ln;
      ln.op = "LayerNorm";
      ln.name = n.name;
      ln.in = {n.in[0], n.in[1], n.in[2]};
      ln.out = {n.out[0]};
      ln.eps = static_cast<float>(attr<double>(n.attrs, "epsilon", 1e-5));
      ln.members.push_back(static_cast<int>(i));
      L.push_back(ln);
      continue;
    }
    if ((n.op == "Conv" || n.op == "ConvTranspose") && !(n.in.size() > 2 && n.in[2] >= 0)) {  // no bias
      Node c = n;
      c.op = n.op == "Conv" ? "ConvRaw" : "ConvTRaw";
      c.in.resize(2);
      L.push_back(c);
      continue;
    }
    if ((n.op == "Conv" || n.op == "ConvTranspose") && n.in.size() > 2 && n.in[2] >= 0) {
      Node c = n;
      c.op = n.op == "Conv" ? "ConvRaw" : "ConvTRaw";
      int raw = P.new_value(P.vals[n.out[0]].name + "@raw", P.vals[n.out[0]].shape);
      c.in.resize(2);
      c.out = {raw};
      L.push_back(c);
      // channel-bias view [1, C, 1, 1] over the same device data
      int bv = P.value(P.vals[n.in[2]].name + "@c");
      Value& b = P.vals[bv];
      const Value& src = P.vals[n.in[2]];
      b.weight = true;
      b.wptr = src.wptr;
      b.w_half = false;
      b.shape = {1, src.shape[0], 1, 1};
      Node add;
      add.op = "Add";
      add.name = n.name + "_bias";
      add.in = {raw, bv};
      add.out = n.out;
      L.push_back(add);
      continue;
    }
    L.push_back(n);
  }
  // consumers on the lowered list
  auto consumers = [&](const std::vector<Node>& list) {
    std::map<int, std::vector<int>> c;
    for (int k = 0; k < static_cast<int>(list.size()); ++k)
      for (int v : list[k].in)
        if (v >= 0) c[v].push_back(k);
    return c;
  };
  {
    auto cons = consumers(L);
    std::set<int> graph_outs(P.outs.begin(), P.outs.end());
    auto pw_ok = [&](const Node& n) {
      if (!kPointwise.count(n.op)) return false;
      for (int v : n.in) {
        const Value& x = P.vals[v];
        if (x.is_int) return false;
        if (x.host && !x.weight) return false;
      }
      return true;
    };
    std::vector<Node> F;
    size_t i = 0;
    while (i < L.size()) {
      if (!pw_ok(L[i])) { F.push_back(L[i]); ++i; continue; }
      // greedy chain: each next node consumes the current output and has the same output shape
      std::vector<size_t> grp = {i};
      Shape gshape = P.vals[L[i].out[0]].shape;
      while (grp.back() + 1 < L.size()) {
        const Node& m = L[grp.back() + 1];
        int cur = L[grp.back()].out[0];
        if (!pw_ok(m) || P.vals[m.out[0]].shape != gshape) break;
        if (std::find(m.in.begin(), m.in.end(), cur) == m.in.end()) break;
        grp.push_back(grp.back() + 1);
      }
      // longest valid prefix: every intermediate output consumed only inside the prefix (and not a graph output)
      size_t keep = 1;
      for (size_t len = grp.size(); len >= 1; --len) {
        bool ok = true;
        std::set<size_t> members(grp.begin(), grp.begin() + len);
        for (size_t k = 0; k + 1 < len && ok; ++k) {
          int v = L[grp[k]].out[0];
          if (graph_outs.count(v)) ok = false;
          for (int c : cons[v])
            if (!members.count(static_cast<size_t>(c))) ok = false;
        }
        if (ok) { keep = len; break; }
      }
      // compile the program
      Node pwn;
      pwn.op = "Pointwise";
      pwn.name = L[grp[0]].name;
      pwn.out = {L[grp[keep - 1]].out[0]};
      std::map<int, int> reg;  // value -> register
      int nreg = 0;
      bool overflow = false;
      auto operand = [&](int v) -> int {
        auto it = reg.find(v);
        if (it != reg.end()) return it->second;
        const Value& x = P.vals[v];
        k2::Instr ins{};
        if (x.host && x.hf.size() == 1) {
          ins.op = k2::CONST;
          ins.c0 = x.hf[0];
        } else {
          auto slot = std::find(pwn.prog_in.begin(), pwn.prog_in.end(), v);
          int s = static_cast<int>(slot - pwn.prog_in.begin());
          if (slot == pwn.prog_in.end()) { pwn.prog_in.push_back(v); s = static_cast<int>(pwn.prog_in.size()) - 1; }
          ins.op = k2::LOAD;
          ins.a = static_cast<uint8_t>(s);
        }
        ins.dst = static_cast<uint8_t>(nreg);
        pwn.prog.push_back(ins);
        return reg[v] = nreg++;
      };
      for (size_t k = 0; k < keep; ++k) {
        const Node& m = L[grp[k]];
        k2::Instr ins{};
        int a = operand(m.in[0]);
        int b = m.in.size() > 1 ? operand(m.in[1]) : a;
        static const std::map<std::string, k2::Op> ops = {{"Add", k2::ADD}, {"Sub", k2::SUB}, {"Mul", k2::MUL}, {"Div", k2::DIV},
                                                          {"Pow", k2::POW}, {"Relu", k2::RELU}, {"Sigmoid", k2::SIGMOID},
                                                          {"Erf", k2::ERF}, {"Sqrt", k2::SQRT}, {"HardSigmoid", k2::HSIG}};
        ins.op = ops.at(m.op);
        ins.a = static_cast<uint8_t>(a);
        ins.b = static_cast<uint8_t>(b);
        if (m.op == "HardSigmoid") { ins.c0 = attr<float>(m.attrs, "alpha", 0.2f); ins.c1 = attr<float>(m.attrs, "beta", 0.5f); }
        ins.dst = static_cast<uint8_t>(nreg);
        pwn.prog.push_back(ins);
        reg[m.out[0]] = nreg++;
        pwn.members.push_back(static_cast<int>(grp[k]));
      }
      pwn.result = reg[pwn.out[0]];
      overflow = nreg > k2::kMaxReg || pwn.prog.size() > static_cast<size_t>(k2::kMaxInstr) || pwn.prog_in.size() > static_cast<size_t>(k2::kMaxIn);
      if (overflow) throw std::runtime_error("pointwise program too large at " + pwn.name);
      F.push_back(pwn);
      i = grp[keep - 1] + 1;
    }
    L.swap(F);
  }

  // ===================== 2b. fused FP32 convolutions (src/cg.*) =====================
  // A convolution (groups 1) absorbs the pointwise program consuming its raw output (bias, activation, residual
  // adds...) and, when its input is an SE product "x * s[n, c]" used only by it, that multiplication too. Per layer
  // the fused kernel is timed against cuDNN + a separate pointwise pass; the winner is recorded in the algorithm
  // cache, so every process makes the same choice (cuDNN and cg round differently).
  if (!P.fp16 && !std::getenv("IV100_NO_CG")) {
    const bool tc_on = P.tc;
    if (tc_on && P.ext_ovf) P.ovf_flag = P.ext_ovf;
    if (tc_on && !P.ovf_flag) {
      CK(cudaMalloc(&P.ovf_flag, sizeof(int)));
      CK(cudaMemset(P.ovf_flag, 0, sizeof(int)));
      P.plan_allocs.push_back(P.ovf_flag);
    }
    auto cons = consumers(L);
    for (int k = 0; k < static_cast<int>(L.size()); ++k)
      for (int v : L[k].prog_in) cons[v].push_back(k);
    std::set<int> graph_outs(P.outs.begin(), P.outs.end());
    std::map<int, int> producer;
    for (int k = 0; k < static_cast<int>(L.size()); ++k) producer[L[k].out[0]] = k;
    auto single_consumer = [&](int v, int k) {
      std::set<int> c(cons[v].begin(), cons[v].end());
      return c.size() == 1 && *c.begin() == k && !graph_outs.count(v);
    };
    std::vector<int> drop(L.size(), 0);   // absorbed nodes
    std::map<int, Node> place_at;          // list index -> fused node to emit there (instead of the original)
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    auto time_ms = [&](const std::function<void()>& fn) {
      if (!ev0) { CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1)); }
      fn();
      CK(cudaEventRecord(ev0, P.stream));
      for (int r = 0; r < 5; ++r) fn();
      CK(cudaEventRecord(ev1, P.stream));
      CK(cudaEventSynchronize(ev1));
      float t = 0;
      CK(cudaEventElapsedTime(&t, ev0, ev1));
      return t / 5.0;
    };
    // classifier: MatMul [K, N >= 4096] -> bias Add -> graph-output Softmax replaced by ClsArgmax (tensor-core GEMM
    // whose epilogue reduces each row to (max, argmax, sum exp) per column slice + an ordered merge): the
    // [rows, N] logits are never written
    if (tc_on && P.fused_argmax && !std::getenv("IV100_NO_CLSAM")) {
      for (int k = 0; k < static_cast<int>(L.size()); ++k) {
        const Node& mm = L[k];
        if (mm.op != "MatMul" || mm.in.size() < 2 || drop[k]) continue;
        const Value& B = P.vals[mm.in[1]];
        if (!B.weight || B.shape.size() != 2 || B.shape[1] < 4096 || B.shape[0] % 32) continue;
        // measured: cheaper than cuBLAS + bias pass + softmax-argmax only for many rows (6x1280: 0.68 vs 0.97 ms,
        // 6x2048: 0.93 vs 1.50 ms; 1x1280 / 6x320: slower), so only from 768 rows (batch x sequence) on
        if (numel(P.vals[mm.in[0]].shape) / B.shape[0] < 768) continue;
        int R = mm.out[0];
        if (cons[R].empty() || !single_consumer(R, cons[R][0])) continue;
        int qi = cons[R][0];
        const Node& Q = L[qi];
        if (Q.op != "Pointwise" || Q.prog.size() != 3 || Q.prog_in.size() != 2 || Q.prog[2].op != k2::ADD || Q.result != Q.prog[2].dst) continue;
        int bias = Q.prog_in[0] == R ? Q.prog_in[1] : Q.prog_in[0];
        if (!P.vals[bias].weight || numel(P.vals[bias].shape) != B.shape[1]) continue;
        std::set<int> cq(cons[Q.out[0]].begin(), cons[Q.out[0]].end());
        if (cq.size() != 1 || graph_outs.count(Q.out[0])) continue;
        int si = *cq.begin();
        if (L[si].op != "Softmax" || !graph_outs.count(L[si].out[0])) continue;
        Node f;
        f.op = "ClsArgmax";
        f.name = mm.name;
        f.in = {mm.in[0], mm.in[1], bias};
        f.out = L[si].out;
        drop[k] = drop[qi] = drop[si] = 1;
        place_at[si] = f;
      }
    }
    // DB head: ConvTranspose 64->64 (k2 s2) -> bias + ReLU -> ConvTranspose 64->1 (k2 s2) -> bias + Sigmoid as one
    // kernel (k2::db_head); the 64-channel map at twice the resolution is never written
    if (!std::getenv("IV100_NO_DBHEAD")) {
      // Q = act(raw + bias): the bias a weight of ch values (bias = its value) or, for one channel, a CONST (cbias)
      auto bias_act = [&](const Node& Q, int raw, k2::Op act, int64_t ch, int& bias, float& cbias) {
        if (Q.op != "Pointwise" || Q.prog.size() != 4 || Q.prog_in.empty() || Q.prog_in.size() > 2) return false;
        const k2::Instr &l0 = Q.prog[0], &l1 = Q.prog[1], &ad = Q.prog[2], &ac = Q.prog[3];
        if (l0.op != k2::LOAD || ad.op != k2::ADD || ac.op != act) return false;
        if (!((ad.a == l0.dst && ad.b == l1.dst) || (ad.a == l1.dst && ad.b == l0.dst)) || ac.a != ad.dst || Q.result != ac.dst) return false;
        if (l1.op == k2::CONST && Q.prog_in.size() == 1 && ch == 1) {
          if (Q.prog_in[0] != raw) return false;
          bias = -1;
          cbias = l1.c0;
          return true;
        }
        if (l1.op != k2::LOAD || Q.prog_in.size() != 2) return false;
        int s = Q.prog_in[0] == raw ? 0 : Q.prog_in[1] == raw ? 1 : -1;
        if (s < 0) return false;
        bias = Q.prog_in[1 - s];
        if (!P.vals[bias].weight || P.vals[bias].w_half || numel(P.vals[bias].shape) != ch) return false;
        if (ch == 1) {
          if (P.vals[bias].hf.size() != 1) return false;
          cbias = P.vals[bias].hf[0];
          bias = -1;
        }
        return true;
      };
      auto convt_k2s2 = [&](const Node& c, int64_t cout) {
        if (c.op != "ConvTRaw" || c.in.size() < 2) return false;
        const Shape &x = P.vals[c.in[0]].shape, &w = P.vals[c.in[1]].shape;
        auto pads = attr<Shape>(c.attrs, "pads", {0, 0, 0, 0});
        auto sd = attr<Shape>(c.attrs, "strides", {1, 1});
        auto dl = attr<Shape>(c.attrs, "dilations", {1, 1});
        auto opd = attr<Shape>(c.attrs, "output_padding", {0, 0});
        bool zero = true;
        for (auto p : pads) zero &= p == 0;
        for (auto p : opd) zero &= p == 0;
        return zero && x.size() == 4 && x[1] == 64 && w.size() == 4 && w[0] == 64 && w[1] == cout && w[2] == 2 && w[3] == 2 &&
               sd[0] == 2 && sd[1] == 2 && dl[0] == 1 && dl[1] == 1 && attr<int64_t>(c.attrs, "group", 1) == 1 &&
               P.vals[c.in[1]].weight && !P.vals[c.in[1]].w_half;
      };
      for (int k = 0; k < static_cast<int>(L.size()); ++k) {
        if (drop[k] || !convt_k2s2(L[k], 64)) continue;
        int R1 = L[k].out[0];
        if (cons[R1].empty() || !single_consumer(R1, cons[R1][0])) continue;
        int q1 = cons[R1][0], b0 = -1;
        float unused = 0.f, b2 = 0.f;
        if (!bias_act(L[q1], R1, k2::RELU, 64, b0, unused) || b0 < 0) continue;
        int Mv = L[q1].out[0];
        if (cons[Mv].empty() || !single_consumer(Mv, cons[Mv][0])) continue;
        int k2i = cons[Mv][0];
        if (drop[k2i] || !convt_k2s2(L[k2i], 1) || L[k2i].in[0] != Mv) continue;
        int R2 = L[k2i].out[0];
        if (cons[R2].empty() || !single_consumer(R2, cons[R2][0])) continue;
        int q2 = cons[R2][0], bv = -1;
        if (!bias_act(L[q2], R2, k2::SIGMOID, 1, bv, b2)) continue;
        const Shape x = P.vals[L[k].in[0]].shape, y = P.vals[L[q2].out[0]].shape;
        if (y != Shape{x[0], 1, 4 * x[2], 4 * x[3]}) continue;
        Node f;
        f.op = "DbHead";
        f.name = L[k].name;
        f.in = {L[k].in[0], L[k].in[1], b0, L[k2i].in[1]};
        f.eps = b2;  // convT2's bias
        f.out = L[q2].out;
        drop[k] = drop[q1] = drop[k2i] = drop[q2] = 1;
        place_at[q2] = f;
      }
    }
    for (int k = 0; k < static_cast<int>(L.size()); ++k) {
      Node& c = L[k];
      if (c.op != "ConvRaw" || drop[k]) continue;
      const Shape x = P.vals[c.in[0]].shape, w = P.vals[c.in[1]].shape, y = P.vals[c.out[0]].shape;
      auto pads = attr<Shape>(c.attrs, "pads", {0, 0, 0, 0});
      auto sd = attr<Shape>(c.attrs, "strides", {1, 1});
      auto dl = attr<Shape>(c.attrs, "dilations", {1, 1});
      int g = static_cast<int>(attr<int64_t>(c.attrs, "group", 1));
      bool is_dw = g == x[1] && w[0] == x[1] && w[1] == 1 && x[1] % 4 == 0 && dl[0] == 1 && dl[1] == 1;
      if ((g != 1 && !is_dw) || y[1] % 4) continue;
      cg::Params prm = conv_params(x, w, y, c.attrs);
      int loader = is_dw ? 0 : cg::pick_loader(prm);
      if (loader < 0) continue;
      // epilogue: the single pointwise consumer of the raw output
      int R = c.out[0], q = -1;
      cg::Epilogue epi = cg::Epilogue::identity();
      std::vector<int> epi_in = {-1};
      if (single_consumer(R, cons[R].empty() ? -1 : cons[R][0])) {
        int cand = cons[R][0];
        const Node& Q = L[cand];
        if (Q.op == "Pointwise" && P.vals[Q.out[0]].shape == y && Q.prog_in.size() <= static_cast<size_t>(cg::kMaxSlots)) {
          cg::Epilogue e;
          e.nslot = static_cast<int>(Q.prog_in.size());
          bool ok = true;
          for (int s = 0; s < e.nslot && ok; ++s) {
            int v = Q.prog_in[s];
            const Value& xv = P.vals[v];
            if (v == R) { e.mode[s] = cg::ACC; continue; }
            Shape b(4, 1);
            for (size_t d = 0; d < xv.shape.size() && d < 4; ++d) b[4 - xv.shape.size() + d] = xv.shape[d];
            if (xv.shape.size() > 4) ok = false;
            else if (xv.shape == y) e.mode[s] = cg::FULL;
            else if (numel(xv.shape) == 1) e.mode[s] = cg::SCALAR;
            else if (b[2] == 1 && b[3] == 1 && b[1] == y[1] && b[0] == 1) e.mode[s] = cg::CHAN;
            else if (b[2] == 1 && b[3] == 1 && b[1] == y[1] && b[0] == y[0]) e.mode[s] = cg::NC;
            else ok = false;
          }
          if (ok) {
            e.ninstr = static_cast<int>(Q.prog.size());
            for (int j = 0; j < e.ninstr; ++j) e.ins[j] = Q.prog[j];
            e.result = static_cast<uint8_t>(Q.result);
            epi = e;
            epi_in = Q.prog_in;
            for (auto& v : epi_in) if (v == R) v = -1;
            q = cand;
          }
        }
      }
      // prologue: input produced by "X * S[n, c]" used only here
      int X = c.in[0], S = -1, pnode = -1;
      if (!is_dw && producer.count(X) && single_consumer(X, k)) {
        const Node& Pm = L[producer[X]];
        if (Pm.op == "Pointwise" && Pm.prog.size() == 3 && Pm.prog_in.size() == 2 && Pm.prog[2].op == k2::MUL &&
            Pm.prog[0].op == k2::LOAD && Pm.prog[1].op == k2::LOAD && Pm.result == Pm.prog[2].dst) {
          for (int s = 0; s < 2; ++s) {
            int a = Pm.prog_in[s], b = Pm.prog_in[1 - s];
            const Shape &sa = P.vals[a].shape, &sb = P.vals[b].shape;
            if (sa == x && sb.size() == 4 && sb[0] == x[0] && sb[1] == x[1] && sb[2] == 1 && sb[3] == 1 && !P.vals[b].weight) {
              S = b;
              X = a;
              pnode = producer[c.in[0]];
              break;
            }
          }
        }
      }
      bool pro = S >= 0;
      if (std::getenv("IV100_TRACE_CG") && producer.count(c.in[0])) {
        const Node& Pm = L[producer[c.in[0]]];
        std::set<int> cs(cons[c.in[0]].begin(), cons[c.in[0]].end());
        std::fprintf(stderr, "pro? %s <- %s (%s, %zu instr, %zu in, consumers %zu): %d\n", c.name.c_str(), Pm.name.c_str(), Pm.op.c_str(),
                     Pm.prog.size(), Pm.prog_in.size(), cs.size(), pro ? 1 : 0);
      }
      // choose: cg with the epilogue fused / cg + separate pointwise pass / cuDNN + pointwise pass (an epilogue heavy
      // in arithmetic, e.g. erf-GELU, costs more inside the compute-bound GEMM than in a memory-bound pass).
      // Cached per configuration: algo = cfg * 2 + unfused, or -1 for cuDNN.
      std::ostringstream key;
      // cg8: tc2 rewrite with k32 configurations (cg7 entries were tuned without them)
      // cg7: the epilogue's instruction list is part of the key (layers of one shape with a bias-only and a GELU
      // epilogue used to share an entry), and entries are re-timed with the current tc2 kernels.
      Shape kx = x, ky = y;  // set_tune_width: keys of the full-width engine (same kernel choices, so same results)
      if (P.tune_w > 0 && x[3] > 1) {
        const int64_t iw = input_shape[3];
        if ((x[3] * P.tune_w) % iw || (y[3] * P.tune_w) % iw) throw std::runtime_error("tune width: widths not proportional at " + c.name);
        kx[3] = x[3] * P.tune_w / iw;
        ky[3] = y[3] * P.tune_w / iw;
      }
      key << "cg8_" << conv_key("fwd", false, kx, w, ky, pads, sd, dl, g) << "_e" << (q >= 0 ? epi.nslot : 0);
      for (int s = 0; q >= 0 && s < epi.nslot; ++s) key << int(epi.mode[s]);
      if (q >= 0) {
        key << "_o";
        for (int j = 0; j < epi.ninstr; ++j) key << std::hex << int(epi.ins[j].op) << std::dec;
      }
      key << "_p" << (pro ? 1 : 0);
      // the fused kernels put their row tiles (32 rows or more) along gridDim.y, at most 65535 blocks: a larger
      // convolution stays on cuDNN
      if (!is_dw && !cg::fits_grid(prm.M, 32)) continue;
      const bool use_tc = tc_on;
      const int tl = cg::tc_pick_loader(prm);
      if (use_tc) key << "_tc";
      AlgoChoice ch{0, 0};
      if (is_dw) {
        // transposed weights [kh][kw][C] for float4 channel loads
        int64_t C = w[0], KH = w[2], KW = w[3];
        std::vector<float> hw(C * KH * KW), tw(C * KH * KW);
        CK(cudaMemcpy(hw.data(), P.vals[c.in[1]].wptr, hw.size() * 4, cudaMemcpyDeviceToHost));
        for (int64_t ch2 = 0; ch2 < C; ++ch2)
          for (int64_t a = 0; a < KH * KW; ++a) tw[a * C + ch2] = hw[ch2 * KH * KW + a];
        void* dwt = nullptr;
        CK(cudaMalloc(&dwt, tw.size() * 4));
        CK(cudaMemcpy(dwt, tw.data(), tw.size() * 4, cudaMemcpyHostToDevice));
        P.plan_allocs.push_back(dwt);
        int tv = P.new_value(P.vals[c.in[1]].name + "@dwt" + std::to_string(P.vals.size()), {KH, KW, C});
        P.vals[tv].weight = true;
        P.vals[tv].wptr = dwt;
        Node f;
        f.op = "ConvFused";
        f.name = c.name;
        f.attrs = c.attrs;
        f.in = {c.in[0], tv};
        f.out = q >= 0 ? L[q].out : c.out;
        f.prog_in = epi_in;
        f.epi = epi;
        f.cfg = 0;
        f.dw = true;
        f.members = {k};
        drop[k] = 1;
        place_at[q >= 0 ? q : k] = f;
        if (q >= 0) drop[q] = 1;
        continue;
      }
      ch = algo_choice(key.str(), [&] {
        size_t xb = numel(x) * 4, yb = numel(y) * 4;
        void *tx = nullptr, *ty = nullptr, *ts = nullptr;
        CK(cudaMalloc(&tx, xb));
        CK(cudaMalloc(&ty, yb));
        CK(cudaMalloc(&ts, std::max<size_t>(x[0] * x[1] * 4, 256)));
        CK(cudaMemsetAsync(tx, 0, xb, P.stream));
        CK(cudaMemsetAsync(ts, 0, x[0] * x[1] * 4, P.stream));
        cg::Params tp = prm;
        tp.x = static_cast<float*>(tx); tp.y = static_cast<float*>(ty); tp.w = static_cast<float*>(P.vals[c.in[1]].wptr);
        tp.xs = static_cast<float*>(ts);
        double best = 1e30;
        int best_cfg = -1;
        for (int ci = 0; ci < cg::kNumConfigs; ++ci) {
          const cg::Config& cf = cg::kConfigs[ci];
          CUfunction f = cg::kernel(cf, static_cast<cg::Loader>(loader), pro, cg::Epilogue::identity());
          double t = time_ms([&] { cg::launch(f, cf, tp, P.stream); });
          if (t < best) { best = t; best_cfg = ci; }
        }
        double bw = 650e6;  // bytes per ms
        double pw_ms = 0, fused = best;
        if (q >= 0) {
          int full = 0;
          for (int s = 0; s < epi.nslot; ++s) full += epi.mode[s] == cg::FULL;
          pw_ms = 0.004 + (2.0 + full) * yb / bw;
          void* te = nullptr;
          CK(cudaMalloc(&te, yb));
          CK(cudaMemsetAsync(te, 0, yb, P.stream));
          cg::Params tq = tp;
          for (int s = 0; s < epi.nslot; ++s)
            if (epi.mode[s] != cg::ACC) { tq.in[s] = static_cast<float*>(te); tq.ld[s] = prm.N; }
          cg::set_constants(tq, epi);
          const cg::Config& cf = cg::kConfigs[best_cfg];
          CUfunction f = cg::kernel(cf, static_cast<cg::Loader>(loader), pro, epi);
          fused = time_ms([&] { cg::launch(f, cf, tq, P.stream); });
          cudaFree(te);
        }
        double alt = 1e30;
        if (!pro) {  // cuDNN on the (pre-padded if asymmetric) input + pointwise pass estimate
          bool sym = pads[0] == pads[2] && pads[1] == pads[3];
          Shape xin = sym ? x : Shape{x[0], x[1], x[2] + pads[0] + pads[2], x[3] + pads[1] + pads[3]};
          void* txp = tx;
          if (!sym) CK(cudaMalloc(&txp, numel(xin) * 4));
          cudnnTensorDescriptor_t xd, yd;
          cudnnFilterDescriptor_t wd;
          cudnnConvolutionDescriptor_t cdsc;
          CD(cudnnCreateTensorDescriptor(&xd)); CD(cudnnCreateTensorDescriptor(&yd));
          CD(cudnnCreateFilterDescriptor(&wd)); CD(cudnnCreateConvolutionDescriptor(&cdsc));
          CD(cudnnSetTensor4dDescriptor(xd, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, xin[0], xin[1], xin[2], xin[3]));
          CD(cudnnSetFilter4dDescriptor(wd, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC, w[0], w[1], w[2], w[3]));
          CD(cudnnSetConvolution2dDescriptor(cdsc, sym ? pads[0] : 0, sym ? pads[1] : 0, sd[0], sd[1], dl[0], dl[1], CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
          CD(cudnnSetTensor4dDescriptor(yd, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, y[0], y[1], y[2], y[3]));
          void* fws = nullptr;
          AlgoChoice ac = algo_choice(conv_key("fwd", false, xin, w, y, sym ? pads : Shape{0, 0, 0, 0}, sd, dl, g), [&] {
            int got = 0;
            cudnnConvolutionFwdAlgoPerf_t perf[16];
            CK(cudaMalloc(&fws, kFindWsBytes));
            CD(cudnnFindConvolutionForwardAlgorithmEx(P.dnn, xd, txp, wd, tp.w, cdsc, yd, ty, 16, &got, perf, fws, kFindWsBytes));
            for (int qq = 0; qq < got; ++qq)
              if (perf[qq].status == CUDNN_STATUS_SUCCESS && perf[qq].determinism == CUDNN_DETERMINISTIC)
                return AlgoChoice{static_cast<int>(perf[qq].algo), perf[qq].memory};
            throw std::runtime_error("no deterministic cuDNN forward algorithm for " + c.name);
          });
          if (!fws && ac.ws) CK(cudaMalloc(&fws, ac.ws));
          float one = 1.f, zero = 0.f;
          double tc = time_ms([&] {
            CD(cudnnConvolutionForward(P.dnn, &one, xd, txp, wd, tp.w, cdsc, static_cast<cudnnConvolutionFwdAlgo_t>(ac.algo), fws, ac.ws, &zero, yd, ty));
          });
          alt = tc + pw_ms + (sym ? 0.0 : 0.004 + (xb + numel(xin) * 4.0) / bw);
          if (fws) cudaFree(fws);
          if (txp != tx) cudaFree(txp);
          cudnnDestroyTensorDescriptor(xd); cudnnDestroyTensorDescriptor(yd); cudnnDestroyFilterDescriptor(wd); cudnnDestroyConvolutionDescriptor(cdsc);
        }
        cudaFree(tx); cudaFree(ty); cudaFree(ts);
        double unfused = q >= 0 ? best + pw_ms : 1e30;
        double tbest = 1e30, tfused = 1e30, tunfused = 1e30;
        int tcfg = -1;
        if (use_tc && tl >= 0) {
          auto sp = P.split_weights(c.in[1], prm.N, prm.K);
          void *tx2 = nullptr, *ty2 = nullptr, *ts2 = nullptr, *te2 = nullptr;
          size_t xb2 = numel(x) * 4, yb2 = numel(y) * 4;
          CK(cudaMalloc(&tx2, xb2)); CK(cudaMalloc(&ty2, yb2)); CK(cudaMalloc(&te2, yb2));
          CK(cudaMalloc(&ts2, std::max<size_t>(x[0] * x[1] * 4, 256)));
          CK(cudaMemsetAsync(tx2, 0, xb2, P.stream)); CK(cudaMemsetAsync(te2, 0, yb2, P.stream));
          CK(cudaMemsetAsync(ts2, 0, x[0] * x[1] * 4, P.stream));
          cg::Params tq = prm;
          tq.x = static_cast<float*>(tx2); tq.y = static_cast<float*>(ty2); tq.xs = static_cast<float*>(ts2);
          tq.wh = sp.hi; tq.Kp = sp.kp; tq.wun = sp.un;
          for (int ci = 0; ci < cg::kNumTc2Configs; ++ci) {
            const cg::Tc2Config& cf = cg::kTc2Configs[ci];
            CUfunction f = cg::tc2_kernel(cf, static_cast<cg::Loader>(tl), pro, cg::Epilogue::identity());
            double t = time_ms([&] { cg::tc2_launch(f, cf, tq, P.stream); });
            if (t < tbest) { tbest = t; tcfg = ci; }
          }
          tfused = tbest;
          if (q >= 0) {
            for (int s2 = 0; s2 < epi.nslot; ++s2)
              if (epi.mode[s2] != cg::ACC) { tq.in[s2] = static_cast<float*>(te2); tq.ld[s2] = prm.N; }
            cg::set_constants(tq, epi);
            const cg::Tc2Config& cf = cg::kTc2Configs[tcfg];
            CUfunction f = cg::tc2_kernel(cf, static_cast<cg::Loader>(tl), pro, epi);
            tfused = time_ms([&] { cg::tc2_launch(f, cf, tq, P.stream); });
            tunfused = tbest + pw_ms;
          }
          cudaFree(tx2); cudaFree(ty2); cudaFree(ts2); cudaFree(te2);
        }
        if (std::getenv("IV100_TRACE_CG"))
          std::fprintf(stderr, "cg %s: fused %.3f, cg+pw %.3f, tc %.3f, tc+pw %.3f, cudnn+pw %.3f ms (cfg %d / tc %d)\n", key.str().c_str(), fused, unfused,
                       tfused, tunfused, alt, best_cfg, tcfg);
        double opt[5] = {fused, unfused, tfused, tunfused, alt};
        int win = static_cast<int>(std::min_element(opt, opt + 5) - opt);
        if (win == 4) return AlgoChoice{-1, 0};
        if (win >= 2) return AlgoChoice{1000 + tcfg * 2 + (win == 3 ? 1 : 0), 0};
        return AlgoChoice{best_cfg * 2 + (win == 1 ? 1 : 0), 0};
      });
      if (ch.algo < 0) continue;
      if (ch.algo & 1) {  // cg without the epilogue: the pointwise node stays
        q = -1;
        epi = cg::Epilogue::identity();
        epi_in = {-1};
      }
      int tcfg_pick = (ch.algo % 1000) / 2;
      if (ch.algo >= 1000 && !std::getenv("IV100_NO_REPICK")) {
        // cg8 entries were timed before the late-store configurations existed: re-pick the tile configuration among
        // all tc2 configurations, timed with this layer's actual epilogue (none when unfused). The tile configuration
        // does not change results; the cg / tc / cuDNN and fused / unfused decisions stay as cached.
        AlgoChoice rc = algo_choice("tc2cfg2_" + key.str(), [&] {
          auto sp = P.split_weights(c.in[1], prm.N, prm.K);
          void *tx2 = nullptr, *ty2 = nullptr, *ts2 = nullptr, *te2 = nullptr;
          const size_t xb2 = numel(x) * 4, yb2 = numel(y) * 4;
          CK(cudaMalloc(&tx2, xb2)); CK(cudaMalloc(&ty2, yb2)); CK(cudaMalloc(&te2, yb2));
          CK(cudaMalloc(&ts2, std::max<size_t>(x[0] * x[1] * 4, 256)));
          CK(cudaMemsetAsync(tx2, 0, xb2, P.stream)); CK(cudaMemsetAsync(te2, 0, yb2, P.stream));
          CK(cudaMemsetAsync(ts2, 0, x[0] * x[1] * 4, P.stream));
          cg::Params tq = prm;
          tq.x = static_cast<float*>(tx2); tq.y = static_cast<float*>(ty2); tq.xs = static_cast<float*>(ts2);
          tq.wh = sp.hi; tq.Kp = sp.kp; tq.wun = sp.un;
          for (int s2 = 0; s2 < epi.nslot; ++s2)
            if (epi.mode[s2] != cg::ACC) { tq.in[s2] = static_cast<float*>(te2); tq.ld[s2] = prm.N; }
          cg::set_constants(tq, epi);
          double best = 1e30;
          int bc = tcfg_pick;
          for (int ci = 0; ci < cg::kNumTc2Configs; ++ci) {
            const cg::Tc2Config& cf = cg::kTc2Configs[ci];
            CUfunction f = cg::tc2_kernel(cf, static_cast<cg::Loader>(tl), pro, epi);
            double t = time_ms([&] { cg::tc2_launch(f, cf, tq, P.stream); });
            if (t < best) { best = t; bc = ci; }
          }
          cudaFree(tx2); cudaFree(ty2); cudaFree(ts2); cudaFree(te2);
          return AlgoChoice{bc, 0};
        });
        tcfg_pick = rc.algo;
      }
      int ks_pick = 1;
      if (ch.algo >= 1000 && P.split_k) {
        // split-K for few output tiles and long K (faces: 7x7 / 14x14 maps): tile configuration and split factor timed
        // together, the reduction kernel included. The factor sets the summation order, so it is part of the result.
        AlgoChoice sk = algo_choice("tc2sk1_" + key.str(), [&] {
          auto sp = P.split_weights(c.in[1], prm.N, prm.K);
          void *tx2 = nullptr, *ty2 = nullptr, *ts2 = nullptr, *te2 = nullptr, *tp2 = nullptr;
          const size_t xb2 = numel(x) * 4, yb2 = numel(y) * 4;
          auto split_ok = [&](const cg::Tc2Config& cf, int ks) {  // few tiles, at most 8 blocks per SM, no empty range
            const long long tiles = static_cast<long long>((prm.M + cf.bm - 1) / cf.bm) * ((prm.N + cf.bn - 1) / cf.bn);
            return ks == 1 || (ks <= (prm.K + cf.bk - 1) / cf.bk && tiles * ks <= 8 * 80 && tiles < 2 * 80);
          };
          int max_ks = 1;
          for (int ci = 0; ci < cg::kNumTc2Configs; ++ci)
            for (int ks : kSplits)
              if (split_ok(cg::kTc2Configs[ci], ks)) max_ks = std::max(max_ks, ks);
          CK(cudaMalloc(&tx2, xb2)); CK(cudaMalloc(&ty2, yb2)); CK(cudaMalloc(&te2, yb2));
          if (max_ks > 1) CK(cudaMalloc(&tp2, yb2 * max_ks));
          CK(cudaMalloc(&ts2, std::max<size_t>(x[0] * x[1] * 4, 256)));
          CK(cudaMemsetAsync(tx2, 0, xb2, P.stream)); CK(cudaMemsetAsync(te2, 0, yb2, P.stream));
          CK(cudaMemsetAsync(ts2, 0, x[0] * x[1] * 4, P.stream));
          cg::Params tq = prm;
          tq.x = static_cast<float*>(tx2); tq.y = static_cast<float*>(ty2); tq.xs = static_cast<float*>(ts2);
          tq.wh = sp.hi; tq.Kp = sp.kp; tq.wun = sp.un; tq.part = static_cast<float*>(tp2);
          for (int s2 = 0; s2 < epi.nslot; ++s2)
            if (epi.mode[s2] != cg::ACC) { tq.in[s2] = static_cast<float*>(te2); tq.ld[s2] = prm.N; }
          cg::set_constants(tq, epi);
          double best = 1e30;
          int bc = tcfg_pick * 64 + 1;
          for (int ci = 0; ci < cg::kNumTc2Configs; ++ci)
            for (int ks : kSplits) {
              cg::Tc2Config cf = cg::kTc2Configs[ci];
              if (!split_ok(cf, ks)) continue;
              cf.ks = ks;
              double t;
              if (ks == 1) {
                CUfunction f = cg::tc2_kernel(cf, static_cast<cg::Loader>(tl), pro, epi);
                t = time_ms([&] { cg::tc2_launch(f, cf, tq, P.stream); });
              } else {
                CUfunction f = cg::tc2_kernel(cf, static_cast<cg::Loader>(tl), pro, cg::Epilogue::identity());
                CUfunction fr = cg::tc2r_kernel(ks, epi, false);
                t = time_ms([&] { cg::tc2_launch(f, cf, tq, P.stream); cg::tc2r_launch(fr, tq, P.stream); });
              }
              if (t < best) { best = t; bc = ci * 64 + ks; }
            }
          cudaFree(tx2); cudaFree(ty2); cudaFree(ts2); cudaFree(te2); if (tp2) cudaFree(tp2);
          return AlgoChoice{bc, 0};
        });
        tcfg_pick = sk.algo / 64;
        ks_pick = sk.algo % 64;
      }
      Node f;
      f.op = "ConvFused";
      f.name = c.name;
      f.attrs = c.attrs;
      f.in = {X, c.in[1]};
      if (pro) f.in.push_back(S);
      f.out = q >= 0 ? L[q].out : c.out;
      f.prog_in = epi_in;
      f.epi = epi;
      f.tc = ch.algo >= 1000;
      f.cfg = f.tc ? tcfg_pick : (ch.algo % 1000) / 2;
      f.ks = f.tc ? ks_pick : 1;
      if (f.tc) f.loader = tl;
      if (!f.tc) f.loader = loader;
      f.pro = pro;
      f.members = {k};
      drop[k] = 1;
      if (pnode >= 0) drop[pnode] = 1;
      place_at[q >= 0 ? q : k] = f;
      if (q >= 0) drop[q] = 1;
    }
    if (ev0) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); }
    // SE products Y = X * S[n, c] used only by fused GEMM convolutions (as their input or as a FULL epilogue slot,
    // e.g. the residual of an inverted-residual block): computed on the fly there (prologue / FULLS slot) instead
    // of being written - the same single float multiplication
    // Measured a net loss on the V100 (the prologue makes the tensor-core convolutions 28-33% slower, more than the
    // saved pass), so off unless IV100_SEFUSE is set.
    for (int pm = 0; pm < static_cast<int>(L.size()) && std::getenv("IV100_SEFUSE"); ++pm) {
      const Node& Pm = L[pm];
      if (drop[pm] || Pm.op != "Pointwise" || Pm.prog.size() != 3 || Pm.prog_in.size() != 2 || Pm.prog[2].op != k2::MUL ||
          Pm.prog[0].op != k2::LOAD || Pm.prog[1].op != k2::LOAD || Pm.result != Pm.prog[2].dst)
        continue;
      const int Y = Pm.out[0];
      const Shape& ys = P.vals[Y].shape;
      int X = -1, S = -1;
      for (int s2 = 0; s2 < 2; ++s2) {
        int a = Pm.prog_in[s2], b = Pm.prog_in[1 - s2];
        const Shape &sa = P.vals[a].shape, &sb = P.vals[b].shape;
        if (sa == ys && ys.size() == 4 && sb.size() == 4 && sb[0] == ys[0] && sb[1] == ys[1] && sb[2] == 1 && sb[3] == 1 && !P.vals[b].weight) {
          X = a;
          S = b;
          break;
        }
      }
      if (X < 0 || graph_outs.count(Y)) continue;
      bool ok = true;
      for (int c : cons[Y]) ok &= drop[c] != 0;  // every consumer was absorbed into a fused node
      std::vector<Node*> users;
      for (auto& [key, f] : place_at) {
        bool uses = false;
        for (size_t i2 = 0; i2 < f.in.size(); ++i2)
          if (f.in[i2] == Y) {
            if (f.op == "ConvFused" && i2 == 0 && !f.pro && !f.dw) uses = true;
            else ok = false;
          }
        for (size_t s2 = 0; s2 < f.prog_in.size(); ++s2)
          if (f.prog_in[s2] == Y) {
            if (f.op == "ConvFused" && !f.dw && f.epi.mode[s2] == cg::FULL) uses = true;
            else ok = false;
          }
        if (uses) users.push_back(&f);
      }
      if (!ok || users.empty()) continue;
      for (Node* f : users) {
        if (f->in[0] == Y) {
          f->in[0] = X;
          f->pro = true;
          f->in.insert(f->in.begin() + 2, S);
        }
        for (size_t s2 = 0; s2 < f->prog_in.size(); ++s2)
          if (f->prog_in[s2] == Y) {
            f->prog_in[s2] = X;
            f->epi.mode[s2] = cg::FULLS;
            f->prog_in2.resize(f->prog_in.size(), -1);
            f->prog_in2[s2] = S;
            f->in.push_back(S);
          }
      }
      drop[pm] = 1;
    }
    std::vector<Node> F;
    for (int k = 0; k < static_cast<int>(L.size()); ++k) {
      if (auto it = place_at.find(k); it != place_at.end()) F.push_back(it->second);
      else if (!drop[k]) F.push_back(L[k]);
    }
    L.swap(F);

    // FPN top-down adds "lateral conv output + nearest 2x upsample of the coarser level": the conv's epilogue reads
    // the coarse map at (oh / 2, ow / 2) (cg::UP2) and adds it as the last instruction, so the upsampled map is never
    // written. Same operations in the same order. The fused node takes the add's place (all inputs exist there).
    if (!std::getenv("IV100_NO_UPADD")) {
      auto cu = consumers(L);
      for (int k = 0; k < static_cast<int>(L.size()); ++k)
        for (int v : L[k].prog_in) if (v >= 0) cu[v].push_back(k);
      std::map<int, int> pr;
      for (int k = 0; k < static_cast<int>(L.size()); ++k) pr[L[k].out[0]] = k;
      auto only = [&](int v, int k) {
        std::set<int> c(cu[v].begin(), cu[v].end());
        return c.size() == 1 && *c.begin() == k && !graph_outs.count(v);
      };
      std::vector<int> drop2(L.size(), 0);
      std::map<int, Node> at2;
      for (int a = 0; a < static_cast<int>(L.size()); ++a) {
        const Node& A = L[a];
        if (A.op != "Pointwise" || A.prog.size() != 3 || A.prog_in.size() != 2) continue;
        const k2::Instr &l0 = A.prog[0], &l1 = A.prog[1], &ad = A.prog[2];
        if (l0.op != k2::LOAD || l1.op != k2::LOAD || ad.op != k2::ADD || A.result != ad.dst) continue;
        if (!((ad.a == l0.dst && ad.b == l1.dst) || (ad.a == l1.dst && ad.b == l0.dst))) continue;
        for (int s = 0; s < 2; ++s) {
          int yv = A.prog_in[s], rv = A.prog_in[1 - s];
          if (!pr.count(yv) || !pr.count(rv)) continue;
          int fi = pr[yv], ri = pr[rv];
          const Node &f = L[fi], &R = L[ri];
          if (f.op != "ConvFused" || f.dw || drop2[fi] || R.op != "Resize" || drop2[ri]) continue;
          if (!only(yv, a) || !only(rv, a)) continue;
          if (f.epi.nslot >= cg::kMaxSlots || f.epi.ninstr + 2 > k2::kMaxInstr) continue;
          if (R.in.size() < 3 || R.in[2] < 0) continue;
          const std::vector<float>& sc = P.vals[R.in[2]].hf;
          if (sc.size() != 4 || sc[0] != 1.f || sc[1] != 1.f || sc[2] != 2.f || sc[3] != 2.f) continue;
          const Shape xr = P.vals[R.in[0]].shape, y = P.vals[yv].shape;
          if (xr.size() != 4 || y != Shape{xr[0], xr[1], 2 * xr[2], 2 * xr[3]}) continue;
          Node g = f;
          int slot = g.epi.nslot++;
          g.epi.mode[slot] = cg::UP2;
          g.prog_in.push_back(R.in[0]);
          int r = 0;
          for (int j = 0; j < g.epi.ninstr; ++j) r = std::max<int>(r, g.epi.ins[j].dst);
          g.epi.ins[g.epi.ninstr++] = {k2::LOAD, static_cast<uint8_t>(r + 1), static_cast<uint8_t>(slot), 0, 0.f, 0.f};
          g.epi.ins[g.epi.ninstr++] = {k2::ADD, static_cast<uint8_t>(r + 2), g.epi.result, static_cast<uint8_t>(r + 1), 0.f, 0.f};
          g.epi.result = static_cast<uint8_t>(r + 2);
          g.out = A.out;
          drop2[fi] = drop2[ri] = drop2[a] = 1;
          at2[a] = g;
          break;
        }
      }
      std::vector<Node> G;
      for (int k = 0; k < static_cast<int>(L.size()); ++k) {
        if (auto it = at2.find(k); it != at2.end()) G.push_back(it->second);
        else if (!drop2[k]) G.push_back(L[k]);
      }
      L.swap(G);
    }
    // Linear layers (set_gemm_tc): MatMul(activation [.., K], weight [K, N]) -> GemmFused, the tc2 GEMM (kGemm loader:
    // the activation is the row-major [M, K] A operand) with the single pointwise consumer as epilogue: bias (CHAN),
    // GELU, residual add (FULL), constant factors (SCALAR). Tile configuration tuned per shape (results do not
    // depend on it).
    if (tc_on && P.gemm_tc && !std::getenv("IV100_NO_GEMM")) {
      const int gprec = P.gemm_prec;
      const cg::Tc2Config* tbl = gprec ? cg::kTc2PConfigs : cg::kTc2Configs;
      const int ntbl = gprec ? cg::kNumTc2PConfigs : cg::kNumTc2Configs;
      std::map<int, std::vector<int>> uses;
      for (int k = 0; k < static_cast<int>(L.size()); ++k) {
        for (int v : L[k].in) if (v >= 0) uses[v].push_back(k);
        for (int v : L[k].prog_in) if (v >= 0) uses[v].push_back(k);
      }
      std::set<int> gouts(P.outs.begin(), P.outs.end());
      std::vector<int> drop3(L.size(), 0);
      std::map<int, Node> at3;
      for (int k = 0; k < static_cast<int>(L.size()); ++k) {
        const Node& mm = L[k];
        if (mm.op != "MatMul" || mm.in.size() < 2 || drop3[k]) continue;
        const Value &A = P.vals[mm.in[0]], &B = P.vals[mm.in[1]];
        if (A.weight || !B.weight || B.w_half || B.shape.size() != 2 || A.shape.empty() || A.shape.back() != B.shape[0]) continue;
        const int K = static_cast<int>(B.shape[0]), N = static_cast<int>(B.shape[1]);
        if (K % 8 || N % 4) continue;
        const int M = static_cast<int>(numel(A.shape) / K);
        const int R = mm.out[0];
        const Shape y = P.vals[R].shape;
        cg::Epilogue epi = cg::Epilogue::identity();
        std::vector<int> epi_in = {-1};
        int q = -1;
        std::set<int> ur(uses[R].begin(), uses[R].end());
        if (ur.size() == 1 && !gouts.count(R)) {
          const Node& Q = L[*ur.begin()];
          if (Q.op == "Pointwise" && P.vals[Q.out[0]].shape == y && Q.prog_in.size() <= static_cast<size_t>(cg::kMaxSlots)) {
            cg::Epilogue e;
            e.nslot = static_cast<int>(Q.prog_in.size());
            bool ok = true;
            for (int s = 0; s < e.nslot && ok; ++s) {
              const int v = Q.prog_in[s];
              const Value& xv = P.vals[v];
              if (v == R) e.mode[s] = cg::ACC;
              else if (xv.shape == y) e.mode[s] = cg::FULL;
              else if (numel(xv.shape) == 1) e.mode[s] = cg::SCALAR;
              else if (numel(xv.shape) == N && xv.shape.back() == N) e.mode[s] = cg::CHAN;
              else ok = false;
            }
            if (ok) {
              e.ninstr = static_cast<int>(Q.prog.size());
              for (int j = 0; j < e.ninstr; ++j) e.ins[j] = Q.prog[j];
              e.result = static_cast<uint8_t>(Q.result);
              epi = e;
              epi_in = Q.prog_in;
              for (auto& v : epi_in) if (v == R) v = -1;
              q = *ur.begin();
            }
          }
        }
        std::ostringstream key;
        if (P.split_k) key << "gemmsk1_" << gprec << "_";  // (configuration, split factor) pairs: algo = cfg * 64 + ks
        if (gprec) key << "gemmp" << gprec << "_" << M << "_" << N << "_" << K;  // reduced-precision tier
        else key << "gemm3_" << M << "_" << N << "_" << K;  // 3: late-store configurations
        AlgoChoice ch = algo_choice(key.str(), [&] {
          auto sp = P.split_weights(mm.in[1], N, K, true, gprec & 1);
          cg::Params tq;
          tq.M = M; tq.N = N; tq.K = K; tq.C = K; tq.ldo = N;
          void *tx = nullptr, *ty = nullptr;
          CK(cudaMalloc(&tx, static_cast<size_t>(M) * K * 4));
          CK(cudaMalloc(&ty, static_cast<size_t>(M) * N * 4));
          CK(cudaMemsetAsync(tx, 0, static_cast<size_t>(M) * K * 4, P.stream));
          tq.x = static_cast<float*>(tx); tq.y = static_cast<float*>(ty);
          tq.wh = sp.hi; tq.Kp = sp.kp; tq.wun = sp.un;
          void* tp = nullptr;
          constexpr int kMaxSplit = kSplits[sizeof(kSplits) / sizeof(kSplits[0]) - 1];
          if (P.split_k) CK(cudaMalloc(&tp, static_cast<size_t>(M) * N * 4 * kMaxSplit));
          tq.part = static_cast<float*>(tp);
          cudaEvent_t e0, e1;
          CK(cudaEventCreate(&e0));
          CK(cudaEventCreate(&e1));
          double best = 1e30;
          int bc = 0;
          for (int ci = 0; ci < ntbl; ++ci)
            for (int ks : kSplits) {
              cg::Tc2Config cf = tbl[ci];
              cf.prec = gprec;
              const long long tiles = static_cast<long long>((M + cf.bm - 1) / cf.bm) * ((N + cf.bn - 1) / cf.bn);
              if (ks > 1 && (!P.split_k || ks > (K + cf.bk - 1) / cf.bk || tiles * ks > 8 * 80 || tiles >= 2 * 80)) continue;
              cf.ks = ks;
              CUfunction fk = cg::tc2_kernel(cf, cg::kGemm, false, cg::Epilogue::identity());
              CUfunction fr = ks > 1 ? cg::tc2r_kernel(ks, cg::Epilogue::identity(), false) : nullptr;
              auto go = [&] { cg::tc2_launch(fk, cf, tq, P.stream); if (fr) cg::tc2r_launch(fr, tq, P.stream); };
              go();
              CK(cudaEventRecord(e0, P.stream));
              for (int r = 0; r < 5; ++r) go();
              CK(cudaEventRecord(e1, P.stream));
              CK(cudaEventSynchronize(e1));
              float t = 0;
              CK(cudaEventElapsedTime(&t, e0, e1));
              if (t < best) { best = t; bc = P.split_k ? ci * 64 + ks : ci; }
            }
          cudaEventDestroy(e0);
          cudaEventDestroy(e1);
          cudaFree(tx);
          cudaFree(ty);
          if (tp) cudaFree(tp);
          return AlgoChoice{bc, 0};
        });
        Node f;
        f.op = "GemmFused";
        f.name = mm.name;
        f.in = {mm.in[0], mm.in[1]};
        f.out = q >= 0 ? L[q].out : mm.out;
        f.prog_in = epi_in;
        f.epi = epi;
        f.tc = true;
        f.cfg = P.split_k ? ch.algo / 64 : ch.algo;
        f.ks = P.split_k ? ch.algo % 64 : 1;
        f.prec = gprec;
        f.loader = cg::kGemm;
        f.members = {k};
        drop3[k] = 1;
        if (q >= 0) drop3[q] = 1;
        at3[q >= 0 ? q : k] = f;
      }
      std::vector<Node> G;
      for (int k = 0; k < static_cast<int>(L.size()); ++k) {
        if (auto it = at3.find(k); it != at3.end()) G.push_back(it->second);
        else if (!drop3[k]) G.push_back(L[k]);
      }
      L.swap(G);
    }
    // Pre-split activations: a tensor-core GEMM (1x1 convolution) whose input is used only by it and produced by
    // another tensor-core convolution gets that input as [hi4 | lo4] fp16 units written by the producer's epilogue
    // (cg::kGemmSplit / split_out): the split is done once instead of once per column block, with the same values
    // and the same fp16 range check. After tuning, so both kernels are known to be tc2.
    if (tc_on && !keep_all && !std::getenv("IV100_NO_PRESPLIT")) {
      std::map<int, std::vector<int>> uses;
      for (int k = 0; k < static_cast<int>(L.size()); ++k) {
        for (int v : L[k].in) if (v >= 0) uses[v].push_back(k);
        for (int v : L[k].prog_in) if (v >= 0) uses[v].push_back(k);
      }
      std::map<int, int> prod;
      for (int k = 0; k < static_cast<int>(L.size()); ++k) prod[L[k].out[0]] = k;
      std::set<int> gouts(P.outs.begin(), P.outs.end());
      for (int k = 0; k < static_cast<int>(L.size()); ++k) {
        Node& c = L[k];
        if ((c.op != "ConvFused" && c.op != "GemmFused") || !c.tc || c.dw || c.pro || c.loader != cg::kGemm || c.ks > 1) continue;
        const int v = c.in[0];
        std::set<int> u(uses[v].begin(), uses[v].end());
        if (u.size() != 1 || gouts.count(v) || !prod.count(v)) continue;
        Node& pn = L[prod[v]];
        const bool ln = pn.op == "LayerNorm" && c.op == "GemmFused" && !P.fp16 && P.vals[v].shape.back() % 4 == 0;
        // Pack the entire QKV -> attention -> projection chain or none of it. Each intermediate
        // must be private to its consumer so no other node can observe the changed layout.
        const bool attn = pn.op == "Attention" && c.prec == cg::kPackedGemm && P.tc &&
                          attr<int64_t>(pn.attrs, "head_dim", 0) == 72 &&
                          !std::getenv("IV100_NO_FUSED_ATTN") && !std::getenv("IV100_ATTN_CUBLAS");
        if (attn) {
          const int qkv = pn.in[0];
          if (uses[qkv].size() != 1 || gouts.count(qkv) || !prod.count(qkv)) continue;
          Node& q = L[prod[qkv]];
          if (q.op != "GemmFused" || q.prec != cg::kPackedGemm || q.ks > 1 || q.out.size() != 1) continue;
          q.split_out = true;
        }
        if (!ln && !attn && (pn.op != c.op || !pn.tc || pn.dw || pn.out.size() != 1 || pn.ks > 1)) continue;
        if (c.op == "ConvFused" && P.vals[v].shape.size() != 4) continue;
        pn.split_out = true;
        c.loader = cg::kGemmSplit;
        // the best tile configuration changes without the per-block split: re-pick it for this loader (results do
        // not depend on the configuration)
        const Shape xs = P.vals[v].shape, ws = P.vals[c.in[1]].shape;
        const bool gm = c.op == "GemmFused";  // weights [K, N]
        const int K = static_cast<int>(gm ? ws[0] : xs[1]), N = static_cast<int>(gm ? ws[1] : ws[0]);
        const int M = static_cast<int>(gm ? numel(xs) / K : xs[0] * xs[2] * xs[3]);
        if (gm && c.prec == cg::kPackedGemm && M == 729) {
          // Only the four repeated linears in a SigLIP block. The pooling head and other
          // shapes retain their own tuning. Do not reuse an isolated timing for concurrent work.
          if (K == 1152 && N == 3456) c.clip_tile = P.parallel_gemm ? &cg::kClipWide : &cg::kClipQuery;
          if (K == 1152 && N == 1152) c.clip_tile = P.parallel_gemm ? &cg::kClipParallel : &cg::kClipReduce;
          if (K == 1152 && N == 4304) c.clip_tile = P.parallel_gemm ? &cg::kClipParallel : &cg::kClipExpand;
          if (K == 4304 && N == 1152) c.clip_tile = P.parallel_gemm ? &cg::kClipNarrow : &cg::kClipReduce;
          if (c.clip_tile) continue;
        }
        std::ostringstream key;
        // tc2ps4: tc2ps entries predate the late-store configurations
        if (gm && c.prec) key << "gemmpsp" << c.prec << "_" << M << "_" << N << "_" << K;
        else key << (gm ? "gemmps3_" : "tc2ps4_") << M << "_" << N << "_" << K;
        const cg::Tc2Config* tbl = c.prec ? cg::kTc2PConfigs : cg::kTc2Configs;
        const int ntbl = c.prec ? cg::kNumTc2PConfigs : cg::kNumTc2Configs;
        AlgoChoice ch = algo_choice(key.str(), [&] {
          auto sp = P.split_weights(c.in[1], N, K, gm, c.prec & 1);
          cg::Params tq;
          tq.M = M; tq.N = N; tq.K = K; tq.C = K; tq.ldo = N;
          void *tx = nullptr, *ty = nullptr;
          CK(cudaMalloc(&tx, static_cast<size_t>(M) * K * 4));
          CK(cudaMalloc(&ty, static_cast<size_t>(M) * N * 4));
          CK(cudaMemsetAsync(tx, 0, static_cast<size_t>(M) * K * 4, P.stream));
          tq.x = static_cast<float*>(tx); tq.y = static_cast<float*>(ty);
          tq.wh = sp.hi; tq.Kp = sp.kp; tq.wun = sp.un;
          cudaEvent_t e0, e1;
          CK(cudaEventCreate(&e0));
          CK(cudaEventCreate(&e1));
          double best = 1e30;
          int bc = c.cfg;
          for (int ci = 0; ci < ntbl; ++ci) {
            cg::Tc2Config cf = tbl[ci];
            cf.prec = c.prec;
            CUfunction fk = cg::tc2_kernel(cf, cg::kGemmSplit, false, cg::Epilogue::identity());
            cg::tc2_launch(fk, cf, tq, P.stream);
            CK(cudaEventRecord(e0, P.stream));
            for (int r = 0; r < 5; ++r) cg::tc2_launch(fk, cf, tq, P.stream);
            CK(cudaEventRecord(e1, P.stream));
            CK(cudaEventSynchronize(e1));
            float t = 0;
            CK(cudaEventElapsedTime(&t, e0, e1));
            if (t < best) { best = t; bc = ci; }
          }
          cudaEventDestroy(e0);
          cudaEventDestroy(e1);
          cudaFree(tx);
          cudaFree(ty);
          return AlgoChoice{bc, 0};
        });
        c.cfg = ch.algo;
      }
    }
  }

  // ===================== 3. layouts / dtypes, conversions =====================
  std::vector<Node> M;
  std::map<std::pair<int, int>, int> converted;  // (value, layout) -> converted value
  auto need = [&](int v, Layout want) -> int {
    Value& x = P.vals[v];
    if (x.weight || x.layout == want || x.shape.size() != 4) return v;
    auto key = std::make_pair(v, static_cast<int>(want));
    auto it = converted.find(key);
    if (it != converted.end()) return it->second;
    int c = P.new_value(x.name + (want == Layout::NHWC ? "@nhwc" : "@nchw"), x.shape);
    P.vals[c].layout = want;
    P.vals[c].half = P.vals[v].half;
    Node cv;
    cv.op = "Convert";
    cv.name = x.name;
    cv.in = {v};
    cv.out = {c};
    cv.to = want;
    M.push_back(cv);
    return converted[key] = c;
  };
  in0.layout = input_shape.size() == 4 ? Layout::NHWC : Layout::Plain;
  in0.half = P.fp16;
  for (Node n : L) {
    Value& out = P.vals[n.out[0]];
    out.half = P.fp16;
    out.layout = Layout::Plain;
    const std::string& op = n.op;
    if (op == "ConvRaw" || op == "ConvTRaw" || op == "MaxPool" || op == "AveragePool" || op == "Resize") {
      n.in[0] = need(n.in[0], Layout::NHWC);
      out.layout = Layout::NHWC;
    } else if (op == "ClsArgmax") {
      n.in[0] = need(n.in[0], Layout::Plain);
      out.half = false;
    } else if (op == "DbHead") {  // [N, 1, 4H, 4W]: NCHW == NHWC for one channel
      n.in[0] = need(n.in[0], Layout::NHWC);
      out.half = false;
    } else if (op == "ConvFused") {
      n.in[0] = need(n.in[0], Layout::NHWC);
      for (size_t s = 0; s < n.prog_in.size(); ++s)
        if (n.epi.mode[s] == cg::FULL || n.epi.mode[s] == cg::FULLS || n.epi.mode[s] == cg::UP2) n.prog_in[s] = need(n.prog_in[s], Layout::NHWC);
      out.layout = Layout::NHWC;
      out.half = false;
    } else if (op == "GemmFused") {  // row-major activations
      n.in[0] = need(n.in[0], Layout::Plain);
      for (size_t s = 0; s < n.prog_in.size(); ++s)
        if (n.epi.mode[s] == cg::FULL) n.prog_in[s] = need(n.prog_in[s], Layout::Plain);
      out.half = false;
    } else if (op == "ReduceMean") {
      auto axes = attr<Shape>(n.attrs, "axes", {});
      bool hw = P.vals[n.in[0]].shape.size() == 4 && axes.size() == 2 && norm_axis(axes[0], 4) == 2 && norm_axis(axes[1], 4) == 3;
      if (hw) { n.in[0] = need(n.in[0], Layout::NHWC); out.layout = Layout::NHWC; }
      else n.in[0] = need(n.in[0], Layout::Plain);
      out.half = P.vals[n.in[0]].half;
    } else if (op == "Concat") {
      int64_t ax = norm_axis(attr<int64_t>(n.attrs, "axis", 0), out.shape.size());
      Layout l = (out.shape.size() == 4 && ax == 1) ? Layout::NHWC : Layout::Plain;
      for (auto& v : n.in) v = need(v, l);
      out.layout = l;
      out.half = P.vals[n.in[0]].half;
    } else if (op == "Pointwise") {
      bool any_nhwc = false, any_f32 = false;
      for (int v : n.prog_in) {
        const Value& x = P.vals[v];
        if (x.weight) continue;
        any_nhwc |= x.layout == Layout::NHWC && x.shape.size() == 4 && out.shape.size() == 4;
        any_f32 |= !x.half;
      }
      out.layout = any_nhwc ? Layout::NHWC : Layout::Plain;
      out.half = P.fp16 && !any_f32;
    } else if (op == "MatMul") {
      n.in[0] = need(n.in[0], Layout::Plain);
      if (!P.vals[n.in[1]].weight) n.in[1] = need(n.in[1], Layout::Plain);
      bool classifier = P.vals[n.in[1]].weight && P.vals[n.in[1]].shape.back() >= 4096;
      out.half = P.fp16 && !classifier && P.vals[n.in[0]].half;
    } else {  // LayerNorm, Softmax, Transpose, Slice, Reshape, Squeeze, Unsqueeze
      if (!n.in.empty() && n.in[0] >= 0) n.in[0] = need(n.in[0], Layout::Plain);
      out.half = P.vals[n.in[0]].half;
    }
    M.push_back(n);
  }
  L.swap(M);
  P.L = L;

  // ===================== 3b. concat elimination =====================
  // An input of an NHWC channel concat produced by a ConvFused / MaxPool / Resize step and used by nothing else is
  // written by that step straight into its channel slice of the concat buffer (pixel stride = concat channels).
  if (!keep_all && !std::getenv("IV100_NO_CONCAT_ELIM")) {
    std::map<int, int> nuse, prod;
    std::set<int> gout(P.outs.begin(), P.outs.end());
    for (int k = 0; k < static_cast<int>(L.size()); ++k) {
      for (int v : L[k].in) if (v >= 0) nuse[v]++;
      for (int v : L[k].prog_in) if (v >= 0) nuse[v]++;
      for (int o : L[k].out) prod[o] = k;
    }
    for (int k = 0; k < static_cast<int>(L.size()); ++k) {
      const Node& n = L[k];
      if (n.op != "Concat") continue;
      const Value& out = P.vals[n.out[0]];
      if (out.layout != Layout::NHWC || out.shape.size() != 4 || out.half || out.shape[1] % 4) continue;
      if (norm_axis(attr<int64_t>(n.attrs, "axis", 0), 4) != 1) continue;
      int64_t c0 = 0;
      for (int v : n.in) {
        Value& x = P.vals[v];
        bool ok = prod.count(v) && nuse[v] == 1 && !gout.count(v) && x.layout == Layout::NHWC && !x.half && x.view_of < 0 &&
                  x.shape.size() == 4 && x.shape[1] % 4 == 0 && c0 % 4 == 0 && x.shape[0] == out.shape[0] && x.shape[2] == out.shape[2] &&
                  x.shape[3] == out.shape[3];
        if (ok) {
          const Node& pn = L[prod[v]];
          ok = pn.out.size() == 1 && (pn.op == "ConvFused" || pn.op == "MaxPool" || pn.op == "Resize");
        }
        if (ok) { x.view_of = n.out[0]; x.view_c0 = c0; }
        c0 += x.shape[1];
      }
    }
  }

  // ===================== 4. liveness + buffers =====================
  auto aliasing = [](const std::string& op) { return op == "Reshape" || op == "Squeeze" || op == "Unsqueeze"; };
  for (int k = 0; k < static_cast<int>(L.size()); ++k) {
    for (int v : L[k].in) if (v >= 0) P.vals[v].last_use = k;
    for (int v : L[k].prog_in) if (v >= 0) P.vals[v].last_use = k;
  }
  for (int o : P.outs) P.vals[o].last_use = static_cast<int>(L.size());
  std::vector<int> refcnt, free_list;
  auto bytes_of = [&](int v) { const Value& x = P.vals[v]; return std::max<int64_t>(numel(x.shape), 1) * (x.half ? 2 : 4); };
  auto alloc = [&](size_t bytes) {
    int best = -1;
    for (size_t k = 0; k < free_list.size(); ++k) {
      int b = free_list[k];
      if (P.buf_sizes[b] >= bytes && (best < 0 || P.buf_sizes[b] < P.buf_sizes[free_list[best]])) best = static_cast<int>(k);
    }
    if (best >= 0) { int b = free_list[best]; free_list.erase(free_list.begin() + best); refcnt[b] = 0; return b; }
    P.buf_sizes.push_back((bytes + 255) / 256 * 256);
    refcnt.push_back(0);
    return static_cast<int>(P.buf_sizes.size()) - 1;
  };
  in0.buf = alloc(bytes_of(P.input));
  refcnt[in0.buf] = 1;
  std::set<int> graph_out_set(P.outs.begin(), P.outs.end());
  auto fused_softmax = [&](const Node& n) {
    return (P.fused_argmax && n.op == "Softmax" && graph_out_set.count(n.out[0])) || n.op == "ClsArgmax";
  };
  for (int k = 0; k < static_cast<int>(L.size()); ++k) {
    Node& n = L[k];
    if (fused_softmax(n)) {  // output not materialized
      std::set<int> seen;
      for (int v : n.in) {
        if (v < 0 || !seen.insert(v).second) continue;
        Value& x = P.vals[v];
        if (!keep_all && x.buf >= 0 && x.last_use == k && --refcnt[x.buf] == 0) free_list.push_back(x.buf);
      }
      continue;
    }
    for (int o : n.out) {
      Value& v = P.vals[o];
      if (n.op == "Concat" && v.buf >= 0) continue;  // placed by its first in-place producer
      if (v.view_of >= 0) {  // the concat buffer, allocated by the first producer writing into it
        Value& c = P.vals[v.view_of];
        if (c.buf < 0) {
          c.buf = alloc(bytes_of(v.view_of));
          refcnt[c.buf]++;
        }
        v.buf = c.buf;
      } else if (aliasing(n.op) && P.vals[n.in[0]].buf >= 0 && P.vals[n.in[0]].half == v.half) v.buf = P.vals[n.in[0]].buf;
      else v.buf = alloc(bytes_of(o));
      refcnt[v.buf]++;
      if (v.last_use < 0) v.last_use = k;
    }
    if (keep_all) continue;
    std::set<int> seen;
    std::vector<int> ins = n.in;
    ins.insert(ins.end(), n.prog_in.begin(), n.prog_in.end());
    ins.insert(ins.end(), n.out.begin(), n.out.end());
    for (int v : ins) {
      if (v < 0 || !seen.insert(v).second) continue;
      Value& x = P.vals[v];
      if (x.buf >= 0 && x.last_use == k && --refcnt[x.buf] == 0) free_list.push_back(x.buf);
    }
  }
  P.bufs.resize(P.buf_sizes.size());
  auto place = [&](size_t bytes) {  // next 256-byte aligned arena offset
    size_t o = P.arena_off;
    P.arena_off += (bytes + 255) & ~size_t{255};
    return o;
  };
  if (P.arena) {
    std::vector<size_t> offs(P.bufs.size());
    for (size_t b = 0; b < P.bufs.size(); ++b) offs[b] = place(P.buf_sizes[b]);
    P.arena->ensure(P.arena_off);
    for (size_t b = 0; b < P.bufs.size(); ++b) P.bufs[b] = P.arena->base() + offs[b];
    P.plan_in_arena = true;
  } else {
    for (size_t b = 0; b < P.bufs.size(); ++b) CK(cudaMalloc(&P.bufs[b], P.buf_sizes[b]));
  }
  // P.staging (host-input uploads) is allocated by the first run() that needs it

  // fp32 weights a step reads directly (everything but the split operand of tensor-core GEMMs / convolutions):
  // restore released copies and count this plan as their user
  {
    std::set<int> need;
    for (const Node& n : L) {
      const bool split_w = n.op == "GemmFused" || (n.op == "ConvFused" && n.tc);
      for (size_t k = 0; k < n.in.size(); ++k)
        if (n.in[k] >= 0 && P.vals[n.in[k]].weight && !(split_w && k == 1)) need.insert(n.in[k]);
      for (int v : n.prog_in)
        if (v >= 0 && P.vals[v].weight) need.insert(v);
    }
    std::lock_guard<std::mutex> lk(g_model_mu);
    for (int v : need)
      if (P.model && P.model->released.count(v)) {
        P.model->restore(v);
        P.vals[v].wptr = P.model->vals[v].wptr;
      }
    if (P.model) {
      for (int v : need) ++P.model->fp32_refs[v];
      P.fp32_need = need;
    }
  }

  // ===================== 5. steps =====================
  struct Scratch {  // device memory freed on every way out of prepare()
    void* p = nullptr;
    ~Scratch() { if (p) cudaFree(p); }
  };
  Scratch find_ws;  // FindEx scratch, allocated only when a convolution is not in the algorithm cache yet
  size_t ws_need = 0;
  Impl* pp = &P;
  cudaStream_t st = P.stream;
  P.step_names.assign(1, "input");
  {  // input: staging fp32 NCHW -> NHWC fp16 (or plain fp16)
    Shape s = input_shape;
    int inv = P.input;
    bool h = in0.half;
    if (s.size() == 4) {
      P.steps.push_back([pp, inv, s, h, st] {
        k2::nchw_f32_to_nhwc(pp->staging, pp->ptr(inv), h, static_cast<int>(s[0]), static_cast<int>(s[1]), static_cast<int>(s[2]), static_cast<int>(s[3]), st);
      });
    } else throw std::runtime_error("engine2 expects a 4-D input");
  }
  auto copy_desc = [&](const Shape& shape, const Shape& ss, const Shape& ds) {
    k2::Copy c;
    c.ndims = static_cast<int>(shape.size());
    for (int d = 0; d < c.ndims; ++d) { c.shape[d] = shape[d]; c.ss[d] = ss[d]; c.ds[d] = ds[d]; }
    return c;
  };
  for (int k = 0; k < static_cast<int>(L.size()); ++k) {
    Node& n = L[k];
    const std::string& op = n.op;
    int o = n.out[0];
    Value& out = P.vals[o];
    std::vector<int> in = n.in;
    if (op == "ConvRaw" || op == "ConvTRaw") {
      Shape x = P.vals[in[0]].shape, w = P.vals[in[1]].shape, y = out.shape;
      if (x[3] > 1) P.pskip_exact = false;
      auto pads = attr<Shape>(n.attrs, "pads", {0, 0, 0, 0});
      auto sd = attr<Shape>(n.attrs, "strides", {1, 1});
      auto dl = attr<Shape>(n.attrs, "dilations", {1, 1});
      int g = static_cast<int>(attr<int64_t>(n.attrs, "group", 1));
      bool sym = pads[0] == pads[2] && pads[1] == pads[3];
      Shape xin = x;
      if (op == "ConvRaw" && !sym) {
        xin = {x[0], x[1], x[2] + pads[0] + pads[2], x[3] + pads[1] + pads[3]};
        P.pad_scratch_size = std::max<size_t>(P.pad_scratch_size, numel(xin) * (P.fp16 ? 2 : 4));
      }
      cudnnDataType_t dt = P.fp16 ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT;
      const int esz = P.fp16 ? 2 : 4;
      Impl::ConvDesc cd{};
      CD(cudnnCreateTensorDescriptor(&cd.x)); CD(cudnnCreateTensorDescriptor(&cd.y));
      CD(cudnnCreateFilterDescriptor(&cd.w)); CD(cudnnCreateConvolutionDescriptor(&cd.c));
      if (op == "ConvRaw") {
        CD(cudnnSetTensor4dDescriptor(cd.x, CUDNN_TENSOR_NHWC, dt, xin[0], xin[1], xin[2], xin[3]));
        CD(cudnnSetFilter4dDescriptor(cd.w, dt, CUDNN_TENSOR_NHWC, w[0], w[1], w[2], w[3]));
        CD(cudnnSetConvolution2dDescriptor(cd.c, sym ? pads[0] : 0, sym ? pads[1] : 0, sd[0], sd[1], dl[0], dl[1], CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
      } else {
        if (!sym) throw std::runtime_error("asymmetric ConvTranspose pads");
        CD(cudnnSetTensor4dDescriptor(cd.x, CUDNN_TENSOR_NHWC, dt, x[0], x[1], x[2], x[3]));
        CD(cudnnSetFilter4dDescriptor(cd.w, dt, CUDNN_TENSOR_NHWC, w[0], w[1], w[2], w[3]));
        CD(cudnnSetConvolution2dDescriptor(cd.c, pads[0], pads[1], sd[0], sd[1], dl[0], dl[1], CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
      }
      CD(cudnnSetConvolutionGroupCount(cd.c, g));
      CD(cudnnSetConvolutionMathType(cd.c, P.fp16 ? CUDNN_TENSOR_OP_MATH : CUDNN_DEFAULT_MATH));
      CD(cudnnSetTensor4dDescriptor(cd.y, CUDNN_TENSOR_NHWC, dt, y[0], y[1], y[2], y[3]));
      P.convs.push_back(cd);
      void* xbuf = P.ptr(in[0]);
      bool dw = op == "ConvRaw" && sym && g == x[1] && w[0] == x[1] && w[1] == 1 && x[1] % 2 == 0;
      if (dw) {  // hand-written depthwise kernel (cuDNN is slow for large NHWC fp16 depthwise kernels)
        int src = in[0], wv = in[1];
        int N = static_cast<int>(x[0]), C = static_cast<int>(x[1]), H = static_cast<int>(x[2]), W = static_cast<int>(x[3]);
        int OH = static_cast<int>(y[2]), OW = static_cast<int>(y[3]), kh = static_cast<int>(w[2]), kw = static_cast<int>(w[3]);
        int s0 = static_cast<int>(sd[0]), s1 = static_cast<int>(sd[1]), p0 = static_cast<int>(pads[0]), p1 = static_cast<int>(pads[1]);
        int in_rows = 7 * s0 + kh, in_cols = 15 * s1 + kw;
        if (dl[0] == 1 && dl[1] == 1 && static_cast<size_t>(in_rows) * in_cols * 16 * 4 <= 48 * 1024) {
          bool h = P.fp16;
          P.steps.push_back([pp, src, wv, o, h, N, C, H, W, OH, OW, kh, kw, s0, s1, p0, p1, st] {
            if (!k2::depthwise_nhwc(pp->ptr(src), pp->ptr(wv), pp->ptr(o), h, N, C, H, W, OH, OW, kh, kw, s0, s1, p0, p1, st))
              throw std::runtime_error("depthwise_nhwc: unsupported configuration");
          });
          goto conv_done;
        }
      }
      if (op == "ConvRaw") {
        void* xsrc = xbuf;
        Scratch tmp_pad;
        if (!sym) { CK(cudaMalloc(&tmp_pad.p, numel(xin) * esz)); xsrc = tmp_pad.p; }
        AlgoChoice ch = algo_choice(conv_key("fwd", P.fp16, xin, w, y, sym ? pads : Shape{0, 0, 0, 0}, sd, dl, g), [&] {
          int got = 0;
          cudnnConvolutionFwdAlgoPerf_t perf[16];
          if (!find_ws.p) CK(cudaMalloc(&find_ws.p, kFindWsBytes));
          CD(cudnnFindConvolutionForwardAlgorithmEx(P.dnn, cd.x, xsrc, cd.w, P.ptr(in[1]), cd.c, cd.y, P.ptr(o), 16, &got, perf, find_ws.p, kFindWsBytes));
          for (int q = 0; q < got; ++q)  // fastest first
            if (perf[q].status == CUDNN_STATUS_SUCCESS && perf[q].determinism == CUDNN_DETERMINISTIC)
              return AlgoChoice{static_cast<int>(perf[q].algo), perf[q].memory};
          throw std::runtime_error("no deterministic cuDNN forward algorithm for " + n.name);
        });
        if (tmp_pad.p) { cudaFree(tmp_pad.p); tmp_pad.p = nullptr; }
        cudnnConvolutionFwdAlgo_t algo = static_cast<cudnnConvolutionFwdAlgo_t>(ch.algo);
        size_t ws = ch.ws;
        ws_need = std::max(ws_need, ws);
        Shape xs = x, xp = xin, pd = pads;
        int src = in[0], wv = in[1];
        Shape sx = P.strides(src);
        P.steps.push_back([pp, cd, algo, ws, src, wv, o, sym, xs, xp, pd, st] {
          const void* xptr = pp->ptr(src);
          if (!sym) {  // NHWC zero-pad into scratch (single pass, borders written as zeros)
            k2::pad_nhwc(xptr, pp->pad_scratch, pp->fp16, static_cast<int>(xs[0]), static_cast<int>(xs[1]), static_cast<int>(xs[2]), static_cast<int>(xs[3]),
                         static_cast<int>(pd[0]), static_cast<int>(pd[1]), static_cast<int>(xp[2]), static_cast<int>(xp[3]), st);
            xptr = pp->pad_scratch;
          }
          float one = 1.f, zero = 0.f;
          CD(cudnnConvolutionForward(pp->dnn, &one, cd.x, xptr, cd.w, pp->ptr(wv), cd.c, algo, pp->workspace, ws, &zero, cd.y, pp->ptr(o)));
        });
      } else if (w[2] == sd[0] && w[3] == sd[1] && pads[0] == 0 && pads[1] == 0 && g == 1 && dl[0] == 1 && dl[1] == 1) {
        // kernel == stride, no padding: every output pixel reads exactly one input pixel, so the transposed conv is
        // kh*kw independent 1x1 convolutions. Each sub-position (dy, dx) is a strided batched GEMM over input rows:
        //   Y[2iy+dy, 2ix+dx, :] = X[iy, ix, :] @ Wt[:, dy, dx, :]   (weights stored [Cin][kh][kw][Cout])
        int src = in[0], wv = in[1];
        int64_t H = x[2], W = x[3], Cin = x[1], Cout = y[1], OW = y[3], KH = w[2], KW = w[3];
        cudaDataType_t t = P.fp16 ? CUDA_R_16F : CUDA_R_32F;
        cublasGemmAlgo_t ga = P.fp16 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
        int64_t esz2 = esz;
        P.steps.push_back([pp, src, wv, o, H, W, Cin, Cout, OW, KH, KW, t, ga, esz2] {
          float one = 1.f, zero = 0.f;
          for (int64_t dy = 0; dy < KH; ++dy)
            for (int64_t dx = 0; dx < KW; ++dx) {
              const char* B = static_cast<const char*>(pp->ptr(wv)) + (dy * KW + dx) * Cout * esz2;
              char* C = static_cast<char*>(pp->ptr(o)) + (dy * OW + dx) * Cout * esz2;
              CB(cublasGemmStridedBatchedEx(pp->blas, CUBLAS_OP_N, CUBLAS_OP_N, Cout, W, Cin, &one, B, t, KH * KW * Cout, 0,
                                            pp->ptr(src), t, Cin, W * Cin, &zero, C, t, KW * Cout, KH * OW * Cout, H,
                                            CUBLAS_COMPUTE_32F, ga));
            }
        });
      } else {
        AlgoChoice ch = algo_choice(conv_key("bwd", P.fp16, x, w, y, pads, sd, dl, g), [&] {
          int got = 0;
          cudnnConvolutionBwdDataAlgoPerf_t perf[16];
          if (!find_ws.p) CK(cudaMalloc(&find_ws.p, kFindWsBytes));
          CD(cudnnFindConvolutionBackwardDataAlgorithmEx(P.dnn, cd.w, P.ptr(in[1]), cd.x, xbuf, cd.c, cd.y, P.ptr(o), 16, &got, perf, find_ws.p, kFindWsBytes));
          for (int q = 0; q < got; ++q)
            if (perf[q].status == CUDNN_STATUS_SUCCESS && perf[q].determinism == CUDNN_DETERMINISTIC)
              return AlgoChoice{static_cast<int>(perf[q].algo), perf[q].memory};
          throw std::runtime_error("no deterministic cuDNN backward-data algorithm for " + n.name);
        });
        cudnnConvolutionBwdDataAlgo_t algo = static_cast<cudnnConvolutionBwdDataAlgo_t>(ch.algo);
        size_t ws = ch.ws;
        ws_need = std::max(ws_need, ws);
        int src = in[0], wv = in[1];
        P.steps.push_back([pp, cd, algo, ws, src, wv, o] {
          float one = 1.f, zero = 0.f;
          CD(cudnnConvolutionBackwardData(pp->dnn, &one, cd.w, pp->ptr(wv), cd.x, pp->ptr(src), cd.c, algo, pp->workspace, ws, &zero, cd.y, pp->ptr(o)));
        });
      }
    conv_done:;
    } else if (op == "ClsArgmax") {
      const Value& A = P.vals[in[0]];
      const int K = static_cast<int>(A.shape.back()), N = static_cast<int>(P.vals[in[1]].shape[1]);
      const int rows = static_cast<int>(numel(A.shape) / K);
      CK(cudaMalloc(&P.am_idx, rows * sizeof(int)));
      CK(cudaMalloc(&P.am_prob, rows * sizeof(float)));
      auto sp = P.split_weights(in[1], N, K, true);
      cg::Params prm;
      prm.M = rows; prm.N = N; prm.K = K; prm.C = K; prm.ldo = N;
      prm.x = static_cast<const float*>(P.ptr(in[0]));
      prm.wh = sp.hi; prm.Kp = sp.kp; prm.wun = sp.un; prm.flag = P.ovf_flag;
      prm.cbias = static_cast<const float*>(P.ptr(in[2]));
      int maxparts = 0;
      for (int ci = 0; ci < cg::kNumTc2Configs; ++ci) maxparts = std::max(maxparts, cg::tc2_argmax_parts(cg::kTc2Configs[ci], N));
      float* ws = nullptr;
      CK(cudaMalloc(&ws, static_cast<size_t>(maxparts) * rows * 3 * sizeof(float)));  // for tuning every configuration
      const size_t ws_slot = P.plan_allocs.size();
      P.plan_allocs.push_back(ws);
      prm.pmax = ws;
      prm.psum = ws + static_cast<size_t>(maxparts) * rows;
      prm.pidx = reinterpret_cast<int*>(ws + 2 * static_cast<size_t>(maxparts) * rows);
      std::ostringstream key;
      // clsam2: re-timed with the late-store configurations. The per-part sums of exp() run over WN columns, so the
      // probabilities depend on WN: only WN = 32 configurations (every earlier choice had WN = 32)
      key << "clsam2_" << rows << "_" << K << "_" << N;
      AlgoChoice ch = algo_choice(key.str(), [&] {
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        double best = 1e30;
        int bc = 0;
        cg::Params tq = prm;
        tq.flag = nullptr;  // the timing runs read whatever the plan memory holds: not an overflow of a request
        for (int ci = 0; ci < cg::kNumTc2Configs; ++ci) {
          const cg::Tc2Config& cf = cg::kTc2Configs[ci];
          if (cf.wn != 32) continue;
          CUfunction f = cg::tc2_kernel(cf, cg::kGemm, false, cg::Epilogue::identity(), true);
          cg::tc2_launch(f, cf, tq, st);
          CK(cudaEventRecord(e0, st));
          for (int r = 0; r < 5; ++r) cg::tc2_launch(f, cf, tq, st);
          CK(cudaEventRecord(e1, st));
          CK(cudaEventSynchronize(e1));
          float t = 0;
          CK(cudaEventElapsedTime(&t, e0, e1));
          if (t < best) { best = t; bc = ci; }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return AlgoChoice{bc, 0};
      });
      const cg::Tc2Config cf = cg::kTc2Configs[ch.algo];
      const int parts = cg::tc2_argmax_parts(cf, N);
      if (parts < maxparts) {  // keep only what the chosen configuration writes
        CK(cudaStreamSynchronize(st));
        cudaFree(ws);
        CK(cudaMalloc(&ws, static_cast<size_t>(parts) * rows * 3 * sizeof(float)));
        P.plan_allocs[ws_slot] = ws;
        prm.pmax = ws;
        prm.psum = ws + static_cast<size_t>(parts) * rows;
        prm.pidx = reinterpret_cast<int*>(ws + 2 * static_cast<size_t>(parts) * rows);
      }
      CUfunction f = cg::tc2_kernel(cf, cg::kGemm, false, cg::Epilogue::identity(), true);
      P.steps.push_back([pp, f, cf, prm, rows, parts, st] {
        cg::tc2_launch(f, cf, prm, st);
        k2::argmax_merge(prm.pmax, prm.psum, prm.pidx, rows, parts, pp->am_idx, pp->am_prob, st);
      });
    } else if (op == "ConvFused" && n.dw) {
      const Shape x = P.vals[in[0]].shape, w = P.vals[in[1]].shape, y = out.shape;  // w = [kh, kw, C]
      auto pads = attr<Shape>(n.attrs, "pads", {0, 0, 0, 0});
      auto sd = attr<Shape>(n.attrs, "strides", {1, 1});
      cg::DwParams dp;
      dp.x = static_cast<const float*>(P.ptr(in[0]));
      dp.w = static_cast<const float*>(P.ptr(in[1]));
      dp.y = static_cast<float*>(P.ptr(o));
      dp.N = static_cast<int>(x[0]); dp.C = static_cast<int>(x[1]); dp.H = static_cast<int>(x[2]); dp.W = static_cast<int>(x[3]);
      dp.OH = static_cast<int>(y[2]); dp.OW = static_cast<int>(y[3]); dp.ph = static_cast<int>(pads[0]); dp.pw = static_cast<int>(pads[1]);
      dp.ldo = out.view_of >= 0 ? static_cast<int>(P.vals[out.view_of].shape[1]) : dp.C;
      for (int s = 0; s < n.epi.nslot; ++s)
        if (n.epi.mode[s] != cg::ACC) {
          dp.in[s] = static_cast<const float*>(P.ptr(n.prog_in[s]));
          dp.ld[s] = dp.C;
        }
      cg::dw_set_constants(dp, n.epi);
      cg::DwConfig dc = cg::dw_config(dp.C, dp.OH, static_cast<int>(w[0]), static_cast<int>(w[1]), static_cast<int>(sd[0]), static_cast<int>(sd[1]));
      CUfunction f = cg::dw_kernel(dc, n.epi);
      P.steps.push_back([f, dc, dp, st] { cg::dw_launch(f, dc, dp, st); });
    } else if (op == "ConvFused") {
      cg::Params prm = conv_params(P.vals[in[0]].shape, P.vals[in[1]].shape, out.shape, n.attrs);
      prm.x = static_cast<const float*>(P.ptr(in[0]));
      prm.w = static_cast<const float*>(P.ptr(in[1]));
      prm.y = static_cast<float*>(P.ptr(o));
      if (out.view_of >= 0) prm.ldo = static_cast<int>(P.vals[out.view_of].shape[1]);
      if (n.pro) prm.xs = static_cast<const float*>(P.ptr(in[2]));
      for (int s = 0; s < n.epi.nslot; ++s)
        if (n.epi.mode[s] != cg::ACC) {
          prm.in[s] = static_cast<const float*>(P.ptr(n.prog_in[s]));
          prm.ld[s] = prm.N;
          if (n.epi.mode[s] == cg::FULLS) prm.in2[s] = static_cast<const float*>(P.ptr(n.prog_in2.at(s)));
        }
      cg::set_constants(prm, n.epi);
      if (n.tc) {
        auto sp = P.split_weights(in[1], prm.N, prm.K);
        prm.wh = sp.hi; prm.Kp = sp.kp; prm.wun = sp.un; prm.flag = P.ovf_flag;
        const cg::Tc2Config cf = tc2_config(n);
        if (n.ks > 1) {  // split-K: raw partial sums, then reduction + epilogue
          P.part_size = std::max<size_t>(P.part_size, static_cast<size_t>(n.ks) * prm.M * prm.N * sizeof(float));
          CUfunction f = cg::tc2_kernel(cf, static_cast<cg::Loader>(n.loader), n.pro, cg::Epilogue::identity());
          CUfunction fr = cg::tc2r_kernel(n.ks, n.epi, n.split_out);
          P.steps.push_back([f, fr, cf, prm, pp, st] {
            cg::Params q = prm;
            q.part = pp->part_ws;
            cg::tc2_launch(f, cf, q, st);
            cg::tc2r_launch(fr, q, st);
          });
        } else {
          CUfunction f = cg::tc2_kernel(cf, static_cast<cg::Loader>(n.loader), n.pro, n.epi, false, n.split_out);
          P.steps.push_back([f, cf, prm, st] { cg::tc2_launch(f, cf, prm, st); });
        }
      } else {
        const cg::Config cf = cg::kConfigs[n.cfg];
        CUfunction f = cg::kernel(cf, static_cast<cg::Loader>(n.loader), n.pro, n.epi);
        P.steps.push_back([f, cf, prm, st] { cg::launch(f, cf, prm, st); });
      }
    } else if (op == "GemmFused") {
      const Value &A = P.vals[in[0]], &W = P.vals[in[1]];
      cg::Params prm;
      prm.K = prm.C = static_cast<int>(W.shape[0]);
      prm.N = prm.ldo = static_cast<int>(W.shape[1]);
      prm.M = static_cast<int>(numel(A.shape) / prm.K);
      prm.x = static_cast<const float*>(P.ptr(in[0]));
      prm.y = static_cast<float*>(P.ptr(o));
      for (int s = 0; s < n.epi.nslot; ++s)
        if (n.epi.mode[s] != cg::ACC) {
          prm.in[s] = static_cast<const float*>(P.ptr(n.prog_in[s]));
          prm.ld[s] = prm.N;
        }
      cg::set_constants(prm, n.epi);
      auto sp = P.split_weights(in[1], prm.N, prm.K, true, n.prec & 1);
      prm.wh = sp.hi; prm.Kp = sp.kp; prm.wun = sp.un; prm.flag = P.ovf_flag;
      const cg::Tc2Config cf = tc2_config(n);
      if (n.ks > 1) {
        P.part_size = std::max<size_t>(P.part_size, static_cast<size_t>(n.ks) * prm.M * prm.N * sizeof(float));
        CUfunction f = cg::tc2_kernel(cf, static_cast<cg::Loader>(n.loader), false, cg::Epilogue::identity());
        CUfunction fr = cg::tc2r_kernel(n.ks, n.epi, n.split_out);
        P.steps.push_back([f, fr, cf, prm, pp, st] {
          cg::Params q = prm;
          q.part = pp->part_ws;
          cg::tc2_launch(f, cf, q, st);
          cg::tc2r_launch(fr, q, st);
        });
      } else {
        CUfunction f = cg::tc2_kernel(cf, static_cast<cg::Loader>(n.loader), false, n.epi, false, n.split_out);
        P.steps.push_back([f, cf, prm, st] { cg::tc2_launch(f, cf, prm, st); });
      }
    } else if (op == "Pointwise") {
      k2::Pointwise pw;
      size_t r = out.shape.size();
      std::vector<int> perm(r);
      std::iota(perm.begin(), perm.end(), 0);
      if (out.layout == Layout::NHWC && r == 4) perm = {0, 2, 3, 1};
      pw.ndims = static_cast<int>(r);
      Shape ost = P.strides(o);
      for (size_t d = 0; d < r; ++d) { pw.shape[d] = out.shape[perm[d]]; pw.ostride[d] = ost[perm[d]]; }
      pw.nin = static_cast<int>(n.prog_in.size());
      for (int s = 0; s < pw.nin; ++s) {
        int v = n.prog_in[s];
        const Value& x = P.vals[v];
        Shape xs = P.strides(v), logical(r, 0);
        size_t offd = r - x.shape.size();
        for (size_t d = 0; d < x.shape.size(); ++d) logical[offd + d] = (x.shape[d] == 1 && out.shape[offd + d] != 1) ? 0 : xs[d];
        for (size_t d = 0; d < r; ++d) pw.istride[s][d] = logical[perm[d]];
        pw.in[s] = P.ptr(v);
        pw.in_half[s] = x.weight ? x.w_half : x.half;
      }
      pw.out = P.ptr(o);
      pw.out_half = out.half;
      // fast path classification: output contiguous in iteration order; each input FULL/CHAN/NC/SCALAR
      {
        Shape it(pw.shape, pw.shape + r), cont = contiguous(it);
        bool ocont = true;
        for (size_t d = 0; d < r; ++d) ocont &= (it[d] == 1 || pw.ostride[d] == cont[d]);
        int64_t total = numel(it);
        int64_t inner = it.back(), plane = total / std::max<int64_t>(it[0], 1);
        bool fast = ocont && total < (1LL << 31) && r >= 1;
        for (int s = 0; s < pw.nin && fast; ++s) {
          const int64_t* is = pw.istride[s];
          bool full = true, zero = true;
          for (size_t d = 0; d < r; ++d) { full &= (it[d] == 1 || is[d] == cont[d]); zero &= (it[d] == 1 || is[d] == 0); }
          bool chan = is[r - 1] == 1 || inner == 1;
          for (size_t d = 0; d + 1 < r; ++d) chan &= (it[d] == 1 || is[d] == 0);
          bool nc = r >= 2 && (is[r - 1] == 1 || inner == 1) && (it[0] == 1 || is[0] == inner);
          for (size_t d = 1; d + 1 < r; ++d) nc &= (it[d] == 1 || is[d] == 0);
          if (full) pw.mode[s] = k2::FULL;
          else if (zero) pw.mode[s] = k2::SCALAR;
          else if (chan) pw.mode[s] = k2::CHAN;
          else if (nc) pw.mode[s] = k2::NC;
          else fast = false;
        }
        pw.fast = fast;
        pw.inner = static_cast<int>(inner);
        pw.plane = plane;
      }
      pw.ninstr = static_cast<int>(n.prog.size());
      for (int j = 0; j < pw.ninstr; ++j) pw.ins[j] = n.prog[j];
      pw.result = static_cast<uint8_t>(n.result);
      if (pw.fast) {
        CUfunction f = jit::pointwise_kernel(pw);
        P.steps.push_back([f, pw, st] { jit::launch_pointwise(f, pw, st); });
      } else {
        P.steps.push_back([pw, st] { k2::pointwise(pw, st); });
      }
    } else if (op == "LayerNorm" && n.split_out) {  // feeding a pre-split GEMM
      const Value& x = P.vals[in[0]];
      int64_t cols = x.shape.back(), rows = numel(x.shape) / cols;
      float eps = n.eps;
      int src = in[0], gv = in[1], bv = in[2];
      P.steps.push_back([pp, src, gv, bv, o, rows, cols, eps, st] {
        k2::layernorm_split(static_cast<const float*>(pp->ptr(src)), pp->ptr(o), rows, static_cast<int>(cols), eps, static_cast<float*>(pp->ptr(gv)),
                            static_cast<float*>(pp->ptr(bv)), pp->ovf_flag, st, pp->gemm_prec == cg::kPackedGemm);
      });
    } else if (op == "LayerNorm") {
      const Value& x = P.vals[in[0]];
      int64_t cols = x.shape.back(), rows = numel(x.shape) / cols;
      bool half = x.half;
      float eps = n.eps;
      int src = in[0], gv = in[1], bv = in[2];
      P.steps.push_back([pp, src, gv, bv, o, rows, cols, half, eps, st] {
        k2::layernorm(pp->ptr(src), pp->ptr(o), half, rows, static_cast<int>(cols), eps, static_cast<float*>(pp->ptr(gv)), static_cast<float*>(pp->ptr(bv)), st);
      });
    } else if (op == "Softmax" && fused_softmax(n)) {
      const Value& x = P.vals[in[0]];
      int64_t cols = x.shape.back(), rows = numel(x.shape) / cols;
      CK(cudaMalloc(&P.am_idx, rows * sizeof(int)));
      CK(cudaMalloc(&P.am_prob, rows * sizeof(float)));
      bool half = x.half;
      int src = in[0];
      P.steps.push_back([pp, src, rows, cols, half, st] { k2::softmax_argmax(pp->ptr(src), half, rows, cols, pp->am_idx, pp->am_prob, st); });
    } else if (op == "Softmax") {
      const Value& x = P.vals[in[0]];
      int64_t ax = attr<int64_t>(n.attrs, "axis", 1);
      if (ax < 0) ax += x.shape.size();
      int64_t inner = 1, outer = 1;
      for (size_t d = 0; d < x.shape.size(); ++d) (static_cast<int64_t>(d) >= ax ? inner : outer) *= x.shape[d];
      bool half = x.half;
      if (half != out.half) throw std::runtime_error("softmax dtype");
      int src = in[0];
      P.steps.push_back([pp, src, o, outer, inner, half, st] { k2::softmax_last(pp->ptr(src), pp->ptr(o), half, outer, inner, st); });
    } else if (op == "ReduceMean") {
      const Value& x = P.vals[in[0]];
      int src = in[0];
      if (out.layout == Layout::NHWC && P.pskip_max_wv > 0) {
        // padding skip: the mean over each image's virtual full width, in the order of the full-width reduction
        if (x.half) throw std::runtime_error("padding skip: fp32 only");
        const int N = static_cast<int>(x.shape[0]), C = static_cast<int>(x.shape[1]), H = static_cast<int>(x.shape[2]);
        const int wc = static_cast<int>(x.shape[3]), iw = static_cast<int>(input_shape[3]);
        if (iw % wc || P.pskip_max_wv % (iw / wc)) throw std::runtime_error("padding skip: stride of " + n.name);
        const int stw = iw / wc;
        const int max_chunks = static_cast<int>((static_cast<int64_t>(H) * (P.pskip_max_wv / stw) + 255) / 256);
        P.reduce_scratch_size = std::max<size_t>(P.reduce_scratch_size, static_cast<size_t>(N) * C * max_chunks * sizeof(float));
        P.steps.push_back([pp, src, o, N, H, wc, C, stw, max_chunks, st] {
          k2::reduce_mean_hw_nhwc_map(static_cast<const float*>(pp->ptr(src)), static_cast<float*>(pp->ptr(o)), pp->reduce_scratch, N, H, wc, C, stw,
                                      pp->pskip, max_chunks, st);
        });
      } else if (out.layout == Layout::NHWC) {
        int N = static_cast<int>(x.shape[0]), C = static_cast<int>(x.shape[1]);
        int64_t HW = x.shape[2] * x.shape[3];
        P.reduce_scratch_size = std::max<size_t>(P.reduce_scratch_size, k2::reduce_hw_scratch_floats(N, HW, C) * sizeof(float));
        bool h = x.half;
        P.steps.push_back([pp, src, o, h, N, HW, C, st] {
          k2::reduce_mean_hw_nhwc(pp->ptr(src), pp->ptr(o), h, pp->reduce_scratch, N, HW, C, st);
        });
      } else {
        auto axes = attr<Shape>(n.attrs, "axes", {});
        if (axes.empty()) throw std::runtime_error("ReduceMean without an axes attribute: " + n.name);
        int64_t first = norm_axis(*std::min_element(axes.begin(), axes.end()), x.shape.size());
        int64_t inner = 1, outer = 1;
        for (size_t d = 0; d < x.shape.size(); ++d) (static_cast<int64_t>(d) >= first ? inner : outer) *= x.shape[d];
        bool half = x.half;
        P.steps.push_back([pp, src, o, outer, inner, half, st] { k2::reduce_mean_trailing(pp->ptr(src), pp->ptr(o), half, outer, inner, st); });
      }
    } else if (op == "MaxPool" || op == "AveragePool") {
      Shape x = P.vals[in[0]].shape, y = out.shape;
      auto ks = attr<Shape>(n.attrs, "kernel_shape", {});
      auto sd = attr<Shape>(n.attrs, "strides", {1, 1});
      std::string ap = attr<std::string>(n.attrs, "auto_pad", "NOTSET");
      int ph = 0, pw = 0;
      if (ap == "SAME_UPPER" || ap == "SAME_LOWER") {
        int64_t th = std::max<int64_t>((y[2] - 1) * sd[0] + ks[0] - x[2], 0), tw = std::max<int64_t>((y[3] - 1) * sd[1] + ks[1] - x[3], 0);
        ph = static_cast<int>(ap == "SAME_UPPER" ? th / 2 : th - th / 2);
        pw = static_cast<int>(ap == "SAME_UPPER" ? tw / 2 : tw - tw / 2);
      } else {
        auto pads = attr<Shape>(n.attrs, "pads", {0, 0, 0, 0});
        ph = static_cast<int>(pads[0]);
        pw = static_cast<int>(pads[1]);
      }
      bool is_max = op == "MaxPool", cp = attr<int64_t>(n.attrs, "count_include_pad", 0) != 0;
      int src = in[0];
      bool h = out.half;
      int ldo = out.view_of >= 0 ? static_cast<int>(P.vals[out.view_of].shape[1]) : 0;
      P.steps.push_back([pp, src, o, h, x, y, ks, sd, ph, pw, is_max, cp, ldo, st] {
        k2::pool2d_nhwc(is_max, pp->ptr(src), pp->ptr(o), h, static_cast<int>(x[0]), static_cast<int>(x[1]), static_cast<int>(x[2]), static_cast<int>(x[3]),
                        static_cast<int>(y[2]), static_cast<int>(y[3]), static_cast<int>(ks[0]), static_cast<int>(ks[1]), static_cast<int>(sd[0]),
                        static_cast<int>(sd[1]), ph, pw, cp, st, ldo);
      });
    } else if (op == "Resize") {
      Shape x = P.vals[in[0]].shape, y = out.shape;
      float sh = P.vals[in[2]].hf.at(2), sw = P.vals[in[2]].hf.at(3);
      int src = in[0];
      bool h = out.half;
      int ldo = out.view_of >= 0 ? static_cast<int>(P.vals[out.view_of].shape[1]) : 0;
      P.steps.push_back([pp, src, o, h, x, y, sh, sw, ldo, st] {
        k2::resize_nearest_nhwc(pp->ptr(src), pp->ptr(o), h, static_cast<int>(x[0]), static_cast<int>(x[1]), static_cast<int>(x[2]), static_cast<int>(x[3]),
                                static_cast<int>(y[2]), static_cast<int>(y[3]), sh, sw, st, ldo);
      });
    } else if (op == "DbHead") {
      const Shape x = P.vals[in[0]].shape;
      int src = in[0], w0 = in[1], b0 = in[2], w2 = in[3];
      float b2 = n.eps;
      int N_ = static_cast<int>(x[0]), H_ = static_cast<int>(x[2]), W_ = static_cast<int>(x[3]);
      P.steps.push_back([pp, src, w0, b0, w2, b2, o, N_, H_, W_, st] {
        k2::db_head(static_cast<const float*>(pp->ptr(src)), static_cast<const float*>(pp->ptr(w0)), static_cast<const float*>(pp->ptr(b0)),
                    static_cast<const float*>(pp->ptr(w2)), b2, static_cast<float*>(pp->ptr(o)), N_, H_, W_, st);
      });
    } else if (op == "Concat") {
      int64_t ax = norm_axis(attr<int64_t>(n.attrs, "axis", 0), out.shape.size());
      Shape ost = P.strides(o);
      int64_t offset = 0;
      bool half = out.half;
      for (int src : in) {
        const Value& x = P.vals[src];
        if (x.view_of == o) {  // already written in place by its producer
          offset += x.shape[ax];
          continue;
        }
        if (out.layout == Layout::NHWC && ax == 1) {  // channel slice of an NHWC tensor
          int64_t rows = numel(x.shape) / x.shape[1];
          int cin = static_cast<int>(x.shape[1]), cout = static_cast<int>(out.shape[1]), c0 = static_cast<int>(offset);
          P.steps.push_back([pp, src, o, rows, cin, cout, c0, half, st] { k2::concat_channels(pp->ptr(src), pp->ptr(o), rows, cin, cout, c0, half, st); });
        } else {
          k2::Copy c = copy_desc(x.shape, P.strides(src), ost);
          int64_t off = offset * ost[ax];
          P.steps.push_back([pp, src, o, c, off, half, st] { k2::strided_copy(pp->ptr(src), pp->ptr(o), c, 0, off, half, st); });
        }
        offset += x.shape[ax];
      }
    } else if (op == "Convert" || op == "Transpose" || op == "Slice") {
      const Value& x = P.vals[in[0]];
      Shape xs = P.strides(in[0]), sa(out.shape.size());
      int64_t off = 0;
      if (op == "Convert") sa = xs;
      else if (op == "Transpose") {
        auto perm = attr<Shape>(n.attrs, "perm", {});
        for (size_t d = 0; d < perm.size(); ++d) sa[d] = xs[perm[d]];
      } else {
        auto st0 = n.attrs["__start"].get<Shape>();
        for (size_t d = 0; d < x.shape.size(); ++d) off += st0[d] * xs[d];
        sa = xs;
      }
      k2::Copy c = copy_desc(out.shape, sa, P.strides(o));
      bool half = out.half;
      int src = in[0];
      P.steps.push_back([pp, src, o, c, off, half, st] { k2::strided_copy(pp->ptr(src), pp->ptr(o), c, off, 0, half, st); });
    } else if (op == "Reshape" || op == "Squeeze" || op == "Unsqueeze") {
      if (out.buf != P.vals[in[0]].buf) {
        int64_t bytes = numel(out.shape) * (out.half ? 2 : 4);
        int src = in[0];
        P.steps.push_back([pp, src, o, bytes, st] { CK(cudaMemcpyAsync(pp->ptr(o), pp->ptr(src), bytes, cudaMemcpyDeviceToDevice, st)); });
      }
    } else if (op == "Attention") {
      // Self-attention straight on the qkv activation [B, T, 3 * H * D] (q | k | v, each head-major): per image two
      // strided-batched FP32 GEMMs over the heads (no transposes: heads are column offsets, rows are T) around an
      // in-place softmax. S = (q * qs)(k * ks)^T computed as qs * ks * (q k^T). Output [B, T, H * D].
      const Value& X = P.vals[in[0]];
      const int64_t B = X.shape[0], T = X.shape[1];
      const int H = static_cast<int>(attr<int64_t>(n.attrs, "heads", 0)), D = static_cast<int>(attr<int64_t>(n.attrs, "head_dim", 0));
      const float alpha = static_cast<float>(attr<double>(n.attrs, "q_scale", 1.0) * attr<double>(n.attrs, "k_scale", 1.0));
      if (X.half) throw std::runtime_error("Attention: fp32 only");
      if (P.tc && k2::attention_tc_supported(D) && !std::getenv("IV100_NO_FUSED_ATTN") && !std::getenv("IV100_ATTN_CUBLAS")) {
        // Packed attention consumes QKV directly. The high-precision path prepares scaled K and transposed V.
        const int Ti = static_cast<int>(T), kp = (D + 15) / 16 * 16, tp = (Ti + 15) / 16 * 16;
        const bool packed = n.split_out;
        const size_t kbytes = packed ? 0 : static_cast<size_t>(H) * Ti * kp * 4;
        const size_t vbytes = packed ? 0 : static_cast<size_t>(H) * D * tp * 4;
        const char* sp = std::getenv("IV100_ATTN_SPLIT");
        const int splits = sp ? std::max(1, std::atoi(sp)) : 0;  // 0: automatic
        ws_need = std::max(ws_need, kbytes + vbytes + k2::attention_tc_workspace(splits, Ti, H, D));
        const int src = in[0];
        P.steps.push_back([pp, src, o, B, Ti, H, D, kp, tp, scale = alpha, kbytes, vbytes, splits, st, packed] {
          char* ws = static_cast<char*>(pp->workspace);
          const int64_t stride = static_cast<int64_t>(Ti) * H * D / (packed ? 2 : 1);  // in float-sized units
          for (int64_t b = 0; b < B; ++b) {
            const float* q = static_cast<const float*>(pp->ptr(src)) + b * 3 * stride;
            float* dst = static_cast<float*>(pp->ptr(o)) + b * stride;
            if (packed) {
              k2::attention_packed(q, dst, ws, splits, Ti, H, scale, pp->ovf_flag, st);
            } else {
              k2::attn_split_k(q, ws, Ti, H, D, kp, scale, pp->ovf_flag, st);
              k2::attn_split_vt(q, ws + kbytes, Ti, H, D, tp, pp->ovf_flag, st);
              k2::attention_tc(q, ws, ws + kbytes, dst, ws + kbytes + vbytes, splits, Ti, H, D, kp, tp, st);
            }
          }
        });
        goto attention_done;
      }
      if (P.tc && D % 4 == 0 && !std::getenv("IV100_ATTN_CUBLAS")) {
        // two batched tc2 GEMMs over the heads: S = Q (K * qs * ks)^T (A = Q straight from qkv, row stride 3 H D),
        // softmax written in place as the pre-split A operand of O = P V (B = V^T split), O at column h * D of out
        const int Ti = static_cast<int>(T), kp = (D + 15) / 16 * 16, tp = (Ti + 15) / 16 * 16, ld3 = 3 * H * D;
        const float scale = static_cast<float>(attr<double>(n.attrs, "q_scale", 1.0) * attr<double>(n.attrs, "k_scale", 1.0));
        const size_t kbytes = static_cast<size_t>(H) * Ti * kp * 4, sbytes = static_cast<size_t>(H) * Ti * tp * 4,
                     vbytes = static_cast<size_t>(H) * D * tp * 4;
        ws_need = std::max(ws_need, kbytes + sbytes + vbytes);
        auto tune = [&](const std::string& key, cg::Loader l, cg::Params tq, size_t xb, size_t wb, size_t yb, bool bk16) {
          return algo_choice(key, [&] {
            void *tx = nullptr, *tw = nullptr, *ty = nullptr;
            CK(cudaMalloc(&tx, xb)); CK(cudaMalloc(&tw, wb)); CK(cudaMalloc(&ty, yb));
            CK(cudaMemsetAsync(tx, 0, xb, P.stream)); CK(cudaMemsetAsync(tw, 0, wb, P.stream));
            tq.x = static_cast<float*>(tx); tq.wh = tw; tq.y = static_cast<float*>(ty);
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            double best = 1e30;
            int bc = -1;
            for (int ci = 0; ci < cg::kNumTc2Configs; ++ci) {
              const cg::Tc2Config& cf = cg::kTc2Configs[ci];
              if (bk16 && cf.bk != 16) continue;
              CUfunction fk = cg::tc2_kernel(cf, l, false, cg::Epilogue::identity());
              cg::tc2_launch(fk, cf, tq, P.stream);
              CK(cudaEventRecord(e0, P.stream));
              for (int r = 0; r < 5; ++r) cg::tc2_launch(fk, cf, tq, P.stream);
              CK(cudaEventRecord(e1, P.stream));
              CK(cudaEventSynchronize(e1));
              float t = 0;
              CK(cudaEventElapsedTime(&t, e0, e1));
              if (t < best) { best = t; bc = ci; }
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaFree(tx); cudaFree(tw); cudaFree(ty);
            return AlgoChoice{bc, 0};
          }).algo;
        };
        cg::Params ps;  // S = Q K^T per head
        ps.M = Ti; ps.N = Ti; ps.K = D; ps.C = D; ps.Kp = kp; ps.lda = ld3; ps.ldo = tp; ps.batch = H;
        ps.bsx = D; ps.bsw = static_cast<long long>(Ti) * kp * 2; ps.bsy = static_cast<long long>(Ti) * tp;
        cg::Params po;  // O = P V per head
        po.M = Ti; po.N = D; po.K = tp; po.C = tp; po.Kp = tp; po.lda = tp; po.ldo = H * D; po.batch = H;
        po.bsx = static_cast<long long>(Ti) * tp; po.bsw = static_cast<long long>(D) * tp * 2; po.bsy = D;
        std::ostringstream k1, k2s;
        k1 << "attnS1_" << Ti << "_" << H << "_" << D;
        k2s << "attnPV2_" << Ti << "_" << H << "_" << D;
        const int c1 = tune(k1.str(), cg::kGemm, ps, static_cast<size_t>(Ti) * ld3 * 4, kbytes, sbytes, true);
        // V^T rows hold tp k values: a 32-wide k tile would read past the row unless 32 | tp
        const int c2 = tune(k2s.str(), cg::kGemmSplit, po, sbytes, vbytes, static_cast<size_t>(Ti) * H * D * 4, tp % 32 != 0);
        const cg::Tc2Config cf1 = cg::kTc2Configs[c1], cf2 = cg::kTc2Configs[c2];
        CUfunction f1 = cg::tc2_kernel(cf1, cg::kGemm, false, cg::Epilogue::identity());
        CUfunction f2 = cg::tc2_kernel(cf2, cg::kGemmSplit, false, cg::Epilogue::identity());
        const int src = in[0];
        P.steps.push_back([pp, src, o, B, Ti, H, D, kp, tp, ld3, scale, ps, po, f1, f2, cf1, cf2, kbytes, sbytes, st]() mutable {
          char* ws = static_cast<char*>(pp->workspace);
          void* ks = ws;
          float* S = reinterpret_cast<float*>(ws + kbytes);
          void* vt = ws + kbytes + sbytes;
          for (int64_t b = 0; b < B; ++b) {
            const float* q = static_cast<const float*>(pp->ptr(src)) + b * Ti * ld3;
            k2::attn_split_k(q, ks, Ti, H, D, kp, scale, pp->ovf_flag, st);
            k2::attn_split_vt(q, vt, Ti, H, D, tp, pp->ovf_flag, st);
            ps.x = q; ps.wh = ks; ps.y = S; ps.flag = pp->ovf_flag;
            cg::tc2_launch(f1, cf1, ps, st);
            k2::softmax_split(S, static_cast<int64_t>(H) * Ti, Ti, tp, st);
            po.x = S; po.wh = vt; po.y = static_cast<float*>(pp->ptr(o)) + b * Ti * H * D; po.flag = pp->ovf_flag;
            cg::tc2_launch(f2, cf2, po, st);
          }
        });
        goto attention_done;
      }
      {
      const size_t sbytes = static_cast<size_t>(H) * T * T * sizeof(float);
      ws_need = std::max(ws_need, sbytes);
      const int src = in[0];
      P.steps.push_back([pp, src, o, B, T, H, D, alpha, st] {
        const float one = 1.f, zero = 0.f;
        float* S = static_cast<float*>(pp->workspace);
        const int ld = 3 * H * D, Ti = static_cast<int>(T);
        for (int64_t b = 0; b < B; ++b) {
          const float* q = static_cast<const float*>(pp->ptr(src)) + b * T * ld;
          float* y = static_cast<float*>(pp->ptr(o)) + b * T * H * D;
          // column-major view: S^T (Tk x Tq) = K Q^T
          CB(cublasGemmStridedBatchedEx(pp->blas, CUBLAS_OP_T, CUBLAS_OP_N, Ti, Ti, D, &alpha, q + H * D, CUDA_R_32F, ld, D, q, CUDA_R_32F, ld,
                                        D, &zero, S, CUDA_R_32F, Ti, static_cast<long long>(T) * T, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
          k2::softmax_last(S, S, false, static_cast<int64_t>(H) * T, T, st);
          // O^T (D x Tq) = V^T P^T, written at column offset h * D of y (ld H * D)
          CB(cublasGemmStridedBatchedEx(pp->blas, CUBLAS_OP_N, CUBLAS_OP_N, D, Ti, Ti, &one, q + 2 * H * D, CUDA_R_32F, ld, D, S, CUDA_R_32F,
                                        Ti, static_cast<long long>(T) * T, &zero, y, CUDA_R_32F, H * D, D, H, CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT));
        }
      });
      }
    attention_done:;
    } else if (op == "MatMul") {
      const Value &A = P.vals[in[0]], &B = P.vals[in[1]];
      int64_t K = A.shape.back(), N = B.shape.back(), M = A.shape[A.shape.size() - 2];
      cudaDataType_t ct = out.half ? CUDA_R_16F : CUDA_R_32F;
      cudaDataType_t at = (A.weight ? A.w_half : A.half) ? CUDA_R_16F : CUDA_R_32F;  // a constant A (e.g. a folded query)
      cudaDataType_t bt = (B.weight ? B.w_half : B.half) ? CUDA_R_16F : CUDA_R_32F;
      cublasGemmAlgo_t ga = (at == CUDA_R_16F) ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
      int a = in[0], b = in[1];
      if (B.weight && B.shape.size() == 2) {
        int64_t rows = numel(A.shape) / K;
        P.steps.push_back([pp, a, b, o, rows, K, N, ct, at, bt, ga] {
          float one = 1.f, zero = 0.f;
          CB(cublasGemmEx(pp->blas, CUBLAS_OP_N, CUBLAS_OP_N, N, rows, K, &one, pp->ptr(b), bt, N, pp->ptr(a), at, K,
                          &zero, pp->ptr(o), ct, N, CUBLAS_COMPUTE_32F, ga));
        });
      } else {
        int64_t batch = numel(A.shape) / (M * K);
        P.steps.push_back([pp, a, b, o, batch, M, K, N, ct, at, bt, ga] {
          float one = 1.f, zero = 0.f;
          CB(cublasGemmStridedBatchedEx(pp->blas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, pp->ptr(b), bt, N, K * N, pp->ptr(a),
                                        at, K, M * K, &zero, pp->ptr(o), ct, N, M * N, batch, CUBLAS_COMPUTE_32F, ga));
        });
      }
    } else {
      throw std::runtime_error("engine2: no kernel for " + op);
    }
    {
      std::ostringstream nm;
      nm << op << " " << n.name << " ";
      for (auto d : out.shape) nm << d << "x";
      nm << (out.layout == Layout::NHWC ? " nhwc" : "") << (out.half ? " f16" : " f32");
      if (op == "Pointwise") nm << " [" << n.members.size() << " ops]";
      if (op == "GemmFused") {
        const cg::Tc2Config c = tc2_config(n);
        nm << " [tc " << c.bm << "x" << c.bn << " w" << c.wm << "x" << c.wn << " k" << c.bk << (c.late ? "L" : "") << " b" << c.minb;
        if (c.prec) nm << " p" << c.prec;
        if (c.ks > 1) nm << " s" << c.ks;
        nm << " l" << n.loader << " epi" << n.epi.ninstr << (n.split_out ? " so" : "") << "]";
      }
      if (op == "ConvFused" && n.dw) nm << " [dw epi" << n.epi.ninstr << "]";
      else if (op == "ConvFused" && n.tc) nm << " [tc " << cg::kTc2Configs[n.cfg].bm << "x" << cg::kTc2Configs[n.cfg].bn << (n.ks > 1 ? " s" + std::to_string(n.ks) : std::string()) << " l" << n.loader
                                            << (n.pro ? " pro" : "") << " epi" << n.epi.ninstr << "]";
      else if (op == "ConvFused") nm << " [" << cg::kConfigs[n.cfg].bm << "x" << cg::kConfigs[n.cfg].bn << " l" << n.loader << (n.pro ? " pro" : "")
                               << " epi" << n.epi.ninstr << "]";
      if (op == "ConvFused" && n.dw) {
        const Shape& w = P.vals[n.in[1]].shape;
        nm << " k" << w[0] << "x" << w[1] << " s" << attr<Shape>(n.attrs, "strides", {1, 1})[0];
      } else if (op == "ConvRaw" || op == "ConvTRaw" || op == "ConvFused") {
        const Shape& w = P.vals[n.in[1]].shape;
        nm << " k" << w[2] << "x" << w[3] << " cin" << P.vals[n.in[0]].shape[1] << " g" << attr<int64_t>(n.attrs, "group", 1)
           << " s" << attr<Shape>(n.attrs, "strides", {1, 1})[0];
      }
      while (P.step_names.size() < P.steps.size()) P.step_names.push_back(nm.str());
    }
  }
  P.workspace_size = ws_need;
  if (P.arena) {
    constexpr size_t kBlasWs = 32 << 20;
    size_t o_ws = place(ws_need), o_pad = place(P.pad_scratch_size), o_red = place(P.reduce_scratch_size), o_blas = place(kBlasWs);
    const size_t o_part = place(P.part_size);
    P.arena->ensure(P.arena_off);
    char* base = P.arena->base();
    if (ws_need) P.workspace = base + o_ws;
    if (P.pad_scratch_size) P.pad_scratch = base + o_pad;
    if (P.reduce_scratch_size) P.reduce_scratch = reinterpret_cast<float*>(base + o_red);
    if (P.part_size) P.part_ws = reinterpret_cast<float*>(base + o_part);
    P.blas_ws_arena = base + o_blas;
    P.blas_ws_arena_size = kBlasWs;
    CB(cublasSetWorkspace(P.blas, P.blas_ws_arena, kBlasWs));
  } else {
    if (ws_need) CK(cudaMalloc(&P.workspace, ws_need));
    if (P.pad_scratch_size) CK(cudaMalloc(&P.pad_scratch, P.pad_scratch_size));
    if (P.reduce_scratch_size) CK(cudaMalloc(&P.reduce_scratch, P.reduce_scratch_size));
    if (P.part_size) CK(cudaMalloc(&P.part_ws, P.part_size));
  }
  P.planned = true;
}

void Engine2::run(const float* host_input, bool sync) {
  auto& P = *p_;
  P.check_planned();
  int64_t n = numel(P.vals[P.input].shape);
  if (!P.staging) CK(cudaMalloc(&P.staging, n * sizeof(float)));
  CK(cudaMemcpyAsync(P.staging, host_input, n * sizeof(float), cudaMemcpyHostToDevice, P.stream));
  P.steps[0]();  // staging fp32 NCHW -> engine input layout (outside the graph)
  run_device(sync);
}

void Engine2::run_device(bool sync) {
  auto& P = *p_;
  P.check_planned();
  if (!P.graph_exec) {  // the graph covers every step after the input conversion
    // a shared cuBLAS handle points at whichever engine set it last: captured cuBLAS kernels must use this engine's
    // own workspace slice
    if (P.blas_ws_arena) CB(cublasSetWorkspace(P.blas, P.blas_ws_arena, P.blas_ws_arena_size));
    CK(cudaStreamBeginCapture(P.stream, cudaStreamCaptureModeThreadLocal));
    try {
      for (size_t s = 1; s < P.steps.size(); ++s) P.steps[s]();
    } catch (...) {  // the stream (shared with other engines) must not stay in capture mode
      cudaGraph_t g = nullptr;
      cudaStreamEndCapture(P.stream, &g);
      if (g) cudaGraphDestroy(g);
      throw;
    }
    CK(cudaStreamEndCapture(P.stream, &P.graph));
    if (cudaError_t e = cudaGraphInstantiate(&P.graph_exec, P.graph, 0); e != cudaSuccess) {
      cudaGraphDestroy(P.graph);
      P.graph = nullptr;
      P.graph_exec = nullptr;
      CK(e);
    }
  }
  CK(cudaGraphLaunch(P.graph_exec, P.stream));
  if (sync) CK(cudaStreamSynchronize(P.stream));
}

void Engine2::run_device_input(const float* dev_nchw, bool sync) {
  auto& P = *p_;
  P.check_planned();
  const Shape& s = P.vals[P.input].shape;
  k2::nchw_f32_to_nhwc(dev_nchw, P.ptr(P.input), P.vals[P.input].half, static_cast<int>(s[0]), static_cast<int>(s[1]), static_cast<int>(s[2]),
                       static_cast<int>(s[3]), P.stream);
  run_device(sync);
}

bool Engine2::take_overflow() {
  auto& P = *p_;
  if (!P.ovf_flag) return false;
  int f = 0;
  CK(cudaMemcpyAsync(&f, P.ovf_flag, sizeof(int), cudaMemcpyDeviceToHost, P.stream));
  CK(cudaStreamSynchronize(P.stream));
  if (f) CK(cudaMemsetAsync(P.ovf_flag, 0, sizeof(int), P.stream));
  return f != 0;
}

void Engine2::set_fused_argmax(bool on) { p_->fused_argmax = on; }
void Engine2::set_subgraph(const std::string& input, const std::string& output) {
  auto& P = *p_;
  if (!P.steps.empty()) throw std::runtime_error("Engine2::set_subgraph must be called before prepare");
  if (!output.empty()) {
    P.outs = {P.idx.at(output)};
    P.out_names = {output};
  }
  if (!input.empty()) P.input = P.idx.at(input);
  // keep the nodes the outputs depend on, stopping at the input
  std::set<int> need(P.outs.begin(), P.outs.end());
  std::vector<Node> keep;
  for (int i = static_cast<int>(P.nodes.size()) - 1; i >= 0; --i) {
    const Node& nd = P.nodes[i];
    bool used = false, makes_input = false;
    for (int o : nd.out) { used |= need.count(o) > 0; makes_input |= o == P.input; }
    if (!used || makes_input) continue;
    keep.push_back(nd);
    for (int v : nd.in)
      if (v >= 0 && !P.vals[v].weight) need.insert(v);
  }
  std::reverse(keep.begin(), keep.end());
  P.nodes.swap(keep);
}
void Engine2::set_padding_skip(int max_wv) { p_->pskip_max_wv = max_wv; }
int* Engine2::padskip_params() const { return p_->pskip; }
bool Engine2::padskip_exact() const { return p_->pskip_exact; }
void Engine2::set_tune_width(int w) { p_->tune_w = w; }
void Engine2::set_split_k(bool on) { p_->split_k = on; }
void Engine2::set_gemm_tc(bool on, bool parallel) {
  p_->gemm_tc = on;
  p_->parallel_gemm = parallel;
}
void Engine2::set_gemm_prec(int prec) {
  if (prec < 0 || prec > 4) throw std::invalid_argument("CLIP GEMM precision must be 0..4");
  p_->gemm_prec = prec == 4 ? cg::kPackedGemm : prec;
}
size_t Engine2::release_split_weights() {
  auto& P = *p_;
  if (!P.model) return 0;
  size_t freed = 0;
  std::lock_guard<std::mutex> lk(g_model_mu);
  ModelData& m = *P.model;
  std::lock_guard<std::mutex> lk2(m.split_mu);
  for (const Node& n : P.L) {
    if (n.op != "GemmFused" && !(n.op == "ConvFused" && n.tc)) continue;
    const int v = n.in[1];
    const auto& weights = n.prec == cg::kPackedGemm ? m.packed16 : (n.prec & 1 ? m.split16 : m.split);
    if (m.fp32_refs[v] > 0 || !m.woff.count(v) || !weights.count(v)) continue;
    if (m.vals[v].wptr) {
      cudaFree(m.vals[v].wptr);
      m.vals[v].wptr = nullptr;
      m.released.insert(v);
      freed += static_cast<size_t>(numel(m.vals[v].shape)) * 4;
    }
    P.vals[v].wptr = nullptr;
  }
  return freed;
}
void Engine2::set_tc(bool on) { p_->tc = on; }
void Engine2::set_overflow_flag(int* dev_flag) { p_->ext_ovf = dev_flag; }
const int* Engine2::argmax_idx() const { return p_->am_idx; }
const float* Engine2::argmax_prob() const { return p_->am_prob; }
void* Engine2::input_ptr() const {
  p_->check_planned();
  return p_->ptr(p_->input);
}
bool Engine2::input_half() const { return p_->vals[p_->input].half; }
const void* Engine2::raw(const std::string& name, bool* half, bool* nhwc) const {
  int v = p_->idx.at(name);
  const Value& x = p_->vals[v];
  if (half) *half = x.half;
  if (nhwc) *nhwc = x.layout == Layout::NHWC && x.shape.size() == 4;
  return p_->ptr(v);
}

std::string Engine2::profile(const float* host_input, int iters) {
  auto& P = *p_;
  CK(cudaMemcpy(P.staging, host_input, numel(P.vals[P.input].shape) * sizeof(float), cudaMemcpyHostToDevice));
  std::vector<double> t(P.steps.size(), 0.0);
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int it = 0; it < iters + 1; ++it)
    for (size_t s = 0; s < P.steps.size(); ++s) {
      CK(cudaEventRecord(a, P.stream));
      P.steps[s]();
      CK(cudaEventRecord(b, P.stream));
      CK(cudaEventSynchronize(b));
      float ms;
      CK(cudaEventElapsedTime(&ms, a, b));
      if (it) t[s] += ms / iters;
    }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  std::map<std::string, std::pair<double, int>> by_op;
  double total = 0;
  for (size_t s = 0; s < t.size(); ++s) {
    std::string op = P.step_names[s].substr(0, P.step_names[s].find(' '));
    by_op[op].first += t[s];
    by_op[op].second++;
    total += t[s];
  }
  std::vector<size_t> order(t.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return t[x] > t[y]; });
  std::ostringstream o;
  const char nl = '\n';
  o << "total " << total << " ms over " << t.size() << " steps (serialized)" << nl;
  for (auto& [op, v] : by_op) o << "  " << op << ": " << v.first << " ms (" << v.second << ")" << nl;
  o << " slowest:" << nl;
  for (size_t k = 0; k < std::min<size_t>(15, order.size()); ++k) o << "  " << t[order[k]] << " ms  " << P.step_names[order[k]] << nl;
  if (std::getenv("IV100_PROFILE_ALL")) {
    o << " all steps:" << nl;
    for (size_t k = 0; k < t.size(); ++k) o << "  " << k << "	" << t[k] << "	" << P.step_names[k] << nl;
  }
  return o.str();
}

std::vector<int64_t> Engine2::fetch(const std::string& name, std::vector<float>& out) const {
  auto& P = *p_;
  int v = P.idx.at(name);
  const Value& x = P.vals[v];
  int64_t n = numel(x.shape);
  std::vector<float> raw(n);
  if (x.half) {
    std::vector<__half> h(n);
    CK(cudaMemcpy(h.data(), P.ptr(v), n * 2, cudaMemcpyDeviceToHost));
    for (int64_t i = 0; i < n; ++i) raw[i] = __half2float(h[i]);
  } else {
    CK(cudaMemcpy(raw.data(), P.ptr(v), n * 4, cudaMemcpyDeviceToHost));
  }
  if (x.layout == Layout::NHWC && x.shape.size() == 4) {
    int64_t N = x.shape[0], C = x.shape[1], H = x.shape[2], W = x.shape[3];
    out.resize(n);
    for (int64_t a = 0; a < N; ++a)
      for (int64_t c = 0; c < C; ++c)
        for (int64_t h = 0; h < H; ++h)
          for (int64_t w = 0; w < W; ++w) out[((a * C + c) * H + h) * W + w] = raw[((a * H + h) * W + w) * C + c];
  } else out.swap(raw);
  return x.shape;
}

}  // namespace iv100
