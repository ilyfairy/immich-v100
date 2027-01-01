#include "jit.h"

#include <nvrtc.h>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace jit {
namespace {

#define NV(x) do { nvrtcResult r_ = (x); if (r_ != NVRTC_SUCCESS) throw std::runtime_error(std::string("NVRTC ") + #x + ": " + nvrtcGetErrorString(r_)); } while (0)
#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); throw std::runtime_error(std::string("CUDA driver ") + #x + ": " + (m_ ? m_ : "?")); } } while (0)

std::mutex g_mu;
std::map<std::string, CUfunction> g_cache;
std::string g_disk;  // on-disk cubin cache directory ("" = off)

const char* const kOptions[] = {"--gpu-architecture=sm_70", "--std=c++17"};

// What a cached cubin was compiled from: the compiler (NVRTC version, options) in front of the source.
std::string cache_id(const std::string& src) {
  int major = 0, minor = 0;
  nvrtcVersion(&major, &minor);
  std::string id = "// NVRTC " + std::to_string(major) + "." + std::to_string(minor);
  for (const char* o : kOptions) id += std::string(" ") + o;
  return id + "\n" + src;
}
uint64_t fnv1a64(const char* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<unsigned char>(p[i])) * 1099511628211ull;
  return h;
}
// cache file: <dir>/<fnv1a64(id)>.bin = [u64 id size][id][u64 cubin size][u64 fnv1a64(cubin)][cubin]. The stored id
// is compared, so a hash collision only costs a recompile. The cubin is checked against its checksum before it goes
// to the driver: a truncated or damaged file is compiled again (the driver must never see one - loading a
// damaged module can hang).
std::string disk_path(const std::string& id) {
  char name[32];
  std::snprintf(name, sizeof(name), "%016llx.bin", static_cast<unsigned long long>(fnv1a64(id.data(), id.size())));
  return g_disk + "/" + name;
}
bool disk_load(const std::string& id, std::vector<char>& cubin) {
  if (g_disk.empty()) return false;
  std::ifstream f(disk_path(id), std::ios::binary);
  uint64_t n = 0, m = 0, sum = 0;
  if (!f || !f.read(reinterpret_cast<char*>(&n), sizeof(n)) || n != id.size()) return false;
  std::string stored(n, '\0');
  if (!f.read(stored.data(), static_cast<std::streamsize>(n)) || stored != id) return false;
  if (!f.read(reinterpret_cast<char*>(&m), sizeof(m)) || !m || m > (uint64_t{1} << 30)) return false;
  if (!f.read(reinterpret_cast<char*>(&sum), sizeof(sum))) return false;
  cubin.resize(m);
  if (!f.read(cubin.data(), static_cast<std::streamsize>(m)) || f.peek() != std::ifstream::traits_type::eof()) return false;
  return fnv1a64(cubin.data(), cubin.size()) == sum;
}
void disk_store(const std::string& id, const std::vector<char>& cubin) {
  if (g_disk.empty()) return;
  // written under a per-process name, then renamed: other processes never see a partial file
#ifdef _WIN32
  const int pid = _getpid();
#else
  const auto pid = getpid();
#endif
  const std::string path = disk_path(id), tmp = path + "." + std::to_string(pid) + ".tmp";
  bool ok = false;
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    const uint64_t n = id.size(), m = cubin.size(), sum = fnv1a64(cubin.data(), cubin.size());
    f.write(reinterpret_cast<const char*>(&n), sizeof(n));
    f.write(id.data(), static_cast<std::streamsize>(n));
    f.write(reinterpret_cast<const char*>(&m), sizeof(m));
    f.write(reinterpret_cast<const char*>(&sum), sizeof(sum));
    f.write(cubin.data(), static_cast<std::streamsize>(m));
    f.flush();
    ok = f.good();
  }
  std::error_code ec;
  if (ok) std::filesystem::rename(tmp, path, ec);
  if (!ok || ec) std::filesystem::remove(tmp, ec);
}

std::vector<char> compile(const std::string& src) {
  nvrtcProgram prog;
  NV(nvrtcCreateProgram(&prog, src.c_str(), "k.cu", 0, nullptr, nullptr));
  // CUDA headers for NVRTC (cuda_fp16.h): IV100_CUDA_INCLUDE, else the toolkit the library was built with
  const char* inc = std::getenv("IV100_CUDA_INCLUDE");
  if (!inc) inc = IV100_CUDA_INCLUDE_DIR;
  const char* opts[] = {kOptions[0], kOptions[1], "-I", inc};
  nvrtcResult r = nvrtcCompileProgram(prog, 4, opts);
  if (r != NVRTC_SUCCESS) {
    size_t n = 0;
    nvrtcGetProgramLogSize(prog, &n);
    std::string log(n, '\0');
    nvrtcGetProgramLog(prog, log.data());
    nvrtcDestroyProgram(&prog);
    throw std::runtime_error("NVRTC compile failed:\n" + log + "\n" + src);
  }
  size_t n = 0;
  NV(nvrtcGetCUBINSize(prog, &n));
  std::vector<char> cubin(n);
  NV(nvrtcGetCUBIN(prog, cubin.data()));
  nvrtcDestroyProgram(&prog);
  return cubin;
}

// fp32 programs over a channel-innermost space with 4 | inner: every thread handles 4 consecutive elements (same
// row, channels c..c+3) with 16-byte loads / stores; the program text per element is unchanged
bool vec4(const k2::Pointwise& p) {
  int64_t n = 1;
  for (int d = 0; d < p.ndims; ++d) n *= p.shape[d];
  if (p.out_half || p.inner % 4 || n % 4) return false;
  for (int k = 0; k < p.nin; ++k)
    if (p.in_half[k]) return false;
  return true;
}

std::string expr(const k2::Instr& x) {
  std::string a = "r" + std::to_string(x.a), b = "r" + std::to_string(x.b);
  std::ostringstream e;
  e.precision(9);
  switch (x.op) {
    case k2::LOAD: e << "x" << int(x.a); break;
    case k2::CONST: e << std::scientific << x.c0 << "f"; break;
    case k2::ADD: e << a << " + " << b; break;
    case k2::SUB: e << a << " - " << b; break;
    case k2::MUL: e << a << " * " << b; break;
    case k2::DIV: e << a << " / " << b; break;
    case k2::POW: e << "(" << b << " == 2.f ? " << a << " * " << a << " : powf(" << a << ", " << b << "))"; break;
    case k2::RELU: e << "fmaxf(" << a << ", 0.f)"; break;
    case k2::SIGMOID: e << "1.f / (1.f + __expf(-" << a << "))"; break;
    case k2::ERF: e << "erff(" << a << ")"; break;
    case k2::SQRT: e << "sqrtf(" << a << ")"; break;
    default: e << std::scientific << "fminf(fmaxf(" << x.c0 << "f * " << a << " + " << x.c1 << "f, 0.f), 1.f)"; break;
  }
  return e.str();
}

std::string source(const k2::Pointwise& p) {
  std::ostringstream s;
  const bool v4 = vec4(p);
  s << "#include <cuda_fp16.h>\nextern \"C\" __global__ void pw(";
  for (int k = 0; k < p.nin; ++k) s << "const " << (p.in_half[k] ? "__half" : "float") << "* __restrict__ i" << k << ", ";
  s << (p.out_half ? "__half" : "float") << "* __restrict__ out, int n, int inner, long long plane) {\n";
  auto index = [&](int k) -> std::string {
    switch (p.mode[k]) {
      case k2::FULL: return "i";
      case k2::CHAN: return "c";
      case k2::NC: return "(long long)(i / plane) * inner + c";
      default: return "0";
    }
  };
  if (v4) {
    s << "  for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < (n >> 2); q += gridDim.x * blockDim.x) {\n"
      << "    const int i = q << 2; const int c = i % inner; (void)c; (void)plane;\n";
    for (int k = 0; k < p.nin; ++k) {
      if (p.mode[k] == k2::FULL || p.mode[k] == k2::CHAN || p.mode[k] == k2::NC)
        s << "    const float4 X" << k << " = *reinterpret_cast<const float4*>(i" << k << " + " << index(k) << ");\n";
      else
        s << "    const float t" << k << " = i" << k << "[0]; const float4 X" << k << " = make_float4(t" << k << ", t" << k << ", t" << k << ", t" << k << ");\n";
    }
    s << "    float4 R;\n";
    for (const char* comp : {"x", "y", "z", "w"}) {
      s << "    {\n";
      for (int k = 0; k < p.nin; ++k) s << "      const float x" << k << " = X" << k << "." << comp << ";\n";
      for (int j = 0; j < p.ninstr; ++j) s << "      const float r" << int(p.ins[j].dst) << " = " << expr(p.ins[j]) << ";\n";
      s << "      R." << comp << " = r" << int(p.result) << ";\n    }\n";
    }
    s << "    *reinterpret_cast<float4*>(out + i) = R;\n  }\n}\n";
    return s.str();
  }
  s << "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {\n"
    << "    int c = i % inner; (void)c; (void)plane;\n";
  for (int k = 0; k < p.nin; ++k)
    s << "    float x" << k << " = " << (p.in_half[k] ? "__half2float(i" : "(i") << k << "[" << index(k) << "]);\n";
  for (int j = 0; j < p.ninstr; ++j) s << "    float r" << int(p.ins[j].dst) << " = " << expr(p.ins[j]) << ";\n";
  s << "    out[i] = " << (p.out_half ? "__float2half_rn(r" : "(r") << int(p.result) << ");\n  }\n}\n";
  return s.str();
}

}  // namespace

void set_cache_dir(const std::string& dir) {
  std::lock_guard<std::mutex> lk(g_mu);
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  g_disk = ec ? std::string() : dir;
}

CUfunction kernel(const std::string& src, const char* entry) {
  const std::string key = src + '\x01' + entry;
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_cache.find(key);
  if (it != g_cache.end()) return it->second;
  if (const char* d = std::getenv("IV100_JIT_DUMP")) {  // debug: write every requested source
    char name[64];
    std::snprintf(name, sizeof(name), "/%s_%zu.cu", entry, g_cache.size());
    std::ofstream(std::string(d) + name) << src;
  }
  const std::string id = cache_id(src);
  std::vector<char> cubin;
  CUmodule mod;
  // a cache file that is missing, fails its checks (disk_load) or does not load is compiled again and replaced
  if (!disk_load(id, cubin) || cuModuleLoadData(&mod, cubin.data()) != CUDA_SUCCESS) {
    cubin = compile(src);
    disk_store(id, cubin);
    CU(cuModuleLoadData(&mod, cubin.data()));
  }
  CUfunction f;
  CU(cuModuleGetFunction(&f, mod, entry));
  g_cache[key] = f;
  return f;
}

CUfunction pointwise_kernel(const k2::Pointwise& p) {
  if (!p.fast) throw std::runtime_error("jit: only fast-path programs");
  return kernel(source(p), "pw");
}

void launch_pointwise(CUfunction f, const k2::Pointwise& p, cudaStream_t s) {
  int64_t n64 = 1;
  for (int d = 0; d < p.ndims; ++d) n64 *= p.shape[d];
  int n = static_cast<int>(n64);
  if (!n) return;
  void* ptrs[k2::kMaxIn + 1];
  void* args[k2::kMaxIn + 4];
  int k = 0;
  for (; k < p.nin; ++k) { ptrs[k] = const_cast<void*>(p.in[k]); args[k] = &ptrs[k]; }
  ptrs[k] = p.out;
  args[k] = &ptrs[k];
  int inner = p.inner;
  long long plane = p.plane;
  args[k + 1] = &n;
  args[k + 2] = &inner;
  args[k + 3] = &plane;
  const int64_t work = vec4(p) ? n64 / 4 : n64;
  unsigned threads = 256, blocks = static_cast<unsigned>(std::min<int64_t>((work + threads - 1) / threads, 65535LL * 8));
  CU(cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, s, args, nullptr));
}

}  // namespace jit
