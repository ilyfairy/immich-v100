// Minimal .npy reader/writer (little-endian, C order): float32, float16 and int64.
#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace npy {

struct Array {
  std::string dtype;  // "<f4", "<f2" or "<i8"
  std::vector<int64_t> shape;
  std::vector<char> data;
  int64_t size() const {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
};

inline Array load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[6];
  f.read(magic, 6);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("not npy: " + path);
  uint8_t ver[2];
  f.read(reinterpret_cast<char*>(ver), 2);
  uint32_t hlen = 0;
  if (ver[0] == 1) {
    uint16_t h;
    f.read(reinterpret_cast<char*>(&h), 2);
    hlen = h;
  } else {
    f.read(reinterpret_cast<char*>(&hlen), 4);
  }
  std::string header(hlen, ' ');
  f.read(header.data(), hlen);
  if (!f) throw std::runtime_error("truncated npy header: " + path);
  Array a;
  auto d = header.find("'descr':");
  auto q1 = d == std::string::npos ? d : header.find('\'', d + 8), q2 = q1 == std::string::npos ? q1 : header.find('\'', q1 + 1);
  auto s = header.find("'shape':");
  auto p1 = s == std::string::npos ? s : header.find('(', s), p2 = p1 == std::string::npos ? p1 : header.find(')', p1);
  if (q2 == std::string::npos || p2 == std::string::npos) throw std::runtime_error("unexpected npy header: " + path);
  a.dtype = header.substr(q1 + 1, q2 - q1 - 1);
  if (header.find("'fortran_order': True") != std::string::npos) throw std::runtime_error("fortran order unsupported");
  std::stringstream ss(header.substr(p1 + 1, p2 - p1 - 1));
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.find_first_not_of(" ") == std::string::npos) continue;
    a.shape.push_back(std::stoll(tok));
  }
  size_t elem = a.dtype == "<f4" ? 4 : a.dtype == "<i8" ? 8 : a.dtype == "<f2" ? 2 : 0;
  if (!elem) throw std::runtime_error("unsupported dtype " + a.dtype);
  a.data.resize(static_cast<size_t>(a.size()) * elem);
  f.read(a.data.data(), a.data.size());
  if (!f) throw std::runtime_error("truncated npy data: " + path);
  return a;
}

inline void save(const std::string& path, const std::string& dtype, const std::vector<int64_t>& shape, const void* data,
                 size_t bytes) {
  std::string sh = "(";
  for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 ? "," : i + 1 < shape.size() ? ", " : "");
  sh += ")";
  std::string header = "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': " + sh + ", }";
  size_t total = 10 + header.size() + 1;
  header += std::string((64 - total % 64) % 64, ' ') + "\n";
  std::ofstream f(path, std::ios::binary);
  f.write("\x93NUMPY\x01\x00", 8);
  uint16_t hl = static_cast<uint16_t>(header.size());
  f.write(reinterpret_cast<const char*>(&hl), 2);
  f.write(header.data(), header.size());
  f.write(static_cast<const char*>(data), bytes);
  if (!f.flush()) throw std::runtime_error("cannot write " + path);
}

}  // namespace npy
