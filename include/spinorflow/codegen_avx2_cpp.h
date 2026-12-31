#pragma once

// =============================================================================
// SpinorFlow v3 :: Pure C++20 Zero-Python AVX2 + FMA + AVX-VNNI Codegen
//                  (`codegen_avx2_cpp.h`)
//
//   Architecture-agnostic C++20 lowering from ANY SpinorFlow v3
//   (FusionGraphIR, GeneralFusionPlan) into a standalone, zero-warning
//   (`-Wall -Wextra -Wpedantic -Werror`), `-fno-exceptions -fno-rtti`-clean,
//   zero-spill (<= 16 live YMMs) C++20 AVX2+FMA+AVX-VNNI header with an
//   `extern "C"` C ABI boundary.
//
//   Supports:
//     - Mixed-precision table-driven LUT dequantizers (`NF3_G16_U8`, `NF3_G16`,
//       `NF4_G32`, `ROW_I8`, `VEC_I8`, `FP16`, `FP32`)
//     - General `HEX_STENCIL_R1` & `HEX_STENCIL_R2` (2-bridge / collinear r=2)
//     - `S2_LLG_STEP` + `COUPLED_FIXED_POINT_LOOP` (`ExactXAXB`) +
//       `MULTI_ANCHOR_SKIP` + `YUKAWA_ATTN_2D` + `GLOBAL_POOL_SE` +
//       `VARIATIONAL_HUBER_PHI4` + `AUX_DISCARD_HEAD` auto-DCE (+0 B deployed)
//     - Standard residual/conv/GPool networks (`B128` e.g. `KataHex-128k`)
//     - ZERO Python, ZERO PyTorch, ZERO exceptions, ZERO RTTI!
// =============================================================================

#include "fusion_ir.h"
#include "codegen_llglab_cpu.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace spinor_turbo {

namespace detail_avx2_cpp {

inline std::string SanitizeIdent(const std::string& raw) noexcept {
  std::string out;
  out.reserve(raw.size() + 2u);
  for (char ch : raw) {
    const unsigned char u = static_cast<unsigned char>(ch);
    out.push_back((std::isalnum(u) || ch == '_') ? ch : '_');
  }
  if (out.empty()) return "spinor_v3";
  if (std::isdigit(static_cast<unsigned char>(out[0]))) out.insert(out.begin(), 'm');
  return out;
}

inline std::string F32Lit(double v) noexcept {
  if (!std::isfinite(v) || v == 0.0) return "0.0f";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9g", v);
  std::string s(buf);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  s += "f";
  return s;
}

inline int AttrInt(const FusionOpNode& op, const char* key, int def_val) noexcept {
  auto it = op.attrs.find(key);
  if (it == op.attrs.end() || it->second.empty()) return def_val;
  return std::atoi(it->second.c_str());
}

inline double AttrDouble(const FusionOpNode& op, const char* key, double def_val) noexcept {
  auto it = op.attrs.find(key);
  if (it == op.attrs.end() || it->second.empty()) return def_val;
  return std::atof(it->second.c_str());
}

inline std::string AttrStr(const FusionOpNode& op, const char* key, const char* def_val = "") noexcept {
  auto it = op.attrs.find(key);
  if (it == op.attrs.end()) return std::string(def_val);
  return it->second;
}

inline std::vector<double> ParseCsvDoubles(const std::string& csv) noexcept {
  std::vector<double> out;
  size_t pos = 0u;
  while (pos < csv.size()) {
    size_t comma = csv.find(',', pos);
    if (comma == std::string::npos) comma = csv.size();
    std::string tok = csv.substr(pos, comma - pos);
    if (!tok.empty()) out.push_back(std::atof(tok.c_str()));
    pos = comma + 1u;
  }
  return out;
}

inline void EmitCommonPrimitives(std::ostringstream& os) {
  os << R"(static inline void SetErrBuf(char* buf, size_t cap, const char* msg) noexcept {
  if (!buf || cap == 0u) return;
  size_t i = 0u;
  while (msg && msg[i] && i + 1u < cap) { buf[i] = msg[i]; ++i; }
  buf[i] = '\0';
}

[[maybe_unused]] static inline bool ReadFileBytesNoexcept(
    const char* path, std::vector<uint8_t>& out, char* err_buf, size_t err_cap) noexcept {
  if (!path || !*path) { SetErrBuf(err_buf, err_cap, "spinor_v3_avx2: empty weight path"); return false; }
  FILE* f = std::fopen(path, "rb");
  if (!f) { SetErrBuf(err_buf, err_cap, "spinor_v3_avx2: cannot open weight file"); return false; }
  if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); SetErrBuf(err_buf, err_cap, "spinor_v3_avx2: fseek failed"); return false; }
  const long sz = std::ftell(f);
  if (sz < 0) { std::fclose(f); SetErrBuf(err_buf, err_cap, "spinor_v3_avx2: ftell failed"); return false; }
  std::rewind(f);
  out.resize(static_cast<size_t>(sz));
  if (sz > 0 && std::fread(out.data(), 1u, static_cast<size_t>(sz), f) != static_cast<size_t>(sz)) {
    std::fclose(f);
    SetErrBuf(err_buf, err_cap, "spinor_v3_avx2: short file read");
    return false;
  }
  std::fclose(f);
  return true;
}

static inline float* Alloc64(size_t n_floats) noexcept {
  const size_t bytes = ((std::max<size_t>(1u, n_floats) * sizeof(float) + 63u) & ~size_t(63u));
#if defined(_MSC_VER)
  void* p = _aligned_malloc(bytes, 64u);
#else
  void* p = std::aligned_alloc(64u, bytes);
#endif
  if (!p) return nullptr;
  std::memset(p, 0, bytes);
  return static_cast<float*>(p);
}

static inline void Free64(void* p) noexcept {
  if (!p) return;
#if defined(_MSC_VER)
  _aligned_free(p);
#else
  std::free(p);
#endif
}

[[maybe_unused]] static inline float Fp16BitsToF32(uint16_t h) noexcept {
  const uint32_t s = uint32_t(h & 0x8000u) << 16;
  const uint32_t e = (h >> 10) & 0x1Fu;
  const uint32_t m = h & 0x3FFu;
  uint32_t f = 0u;
  if (e == 0u) {
    if (m == 0u) f = s;
    else { float v = std::ldexp(float(m), -24); return s ? -v : v; }
  } else if (e == 31u) {
    f = s | 0x7F800000u | (m << 13);
  } else {
    f = s | ((e + 112u) << 23) | (m << 13);
  }
  float out = 0.0f; std::memcpy(&out, &f, 4u); return out;
}

[[maybe_unused]] static inline double Softplus64(double x) noexcept { return (x > 20.0) ? x : std::log1p(std::exp(x)); }
[[maybe_unused]] static inline double Sigmoid64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

// Table-driven dequantizers for NF3_G16 (3-bit LSB bitstream, FP16 or U8 subscale),
// NF4_G32 (4-bit lo/hi nibbles, FP16 scale), ROW_I8, VEC_I8, FP16, FP32.
// Uses ceiling group counts (matching QuantPackedBytes) and bounds-safe tail decoding.
[[maybe_unused]] static inline void DequantNf4Group(const uint16_t* sc_f16, const uint8_t* nib_pk, size_t n,
                                                    size_t g, const float* lut16, float* dst) noexcept {
  const size_t ng = (n + g - 1u) / g;
  for (size_t gi = 0u; gi < ng; ++gi) {
    const float s = Fp16BitsToF32(sc_f16[gi]);
    const size_t base = gi * g;
    const size_t lim = std::min(g, n - base);
    for (size_t j = 0u; j < lim; j += 2u) {
      const uint8_t b = nib_pk[(base + j) >> 1];
      dst[base + j + 0u] = lut16[b & 0x0Fu] * s;
      if (j + 1u < lim) dst[base + j + 1u] = lut16[b >> 4] * s;
    }
  }
}

[[maybe_unused]] static inline void DequantNf3Group(const uint16_t* sc_f16, const uint8_t* bit_pk, size_t n,
                                                    size_t g, const float* lut8, float* dst) noexcept {
  const size_t ng = (n + g - 1u) / g;
  const size_t nb = (3u * n + 7u) / 8u;
  for (size_t gi = 0u; gi < ng; ++gi) {
    const float s = Fp16BitsToF32(sc_f16[gi]);
    const size_t base = gi * g;
    const size_t lim = std::min(g, n - base);
    for (size_t j = 0u; j < lim; ++j) {
      const size_t bit_pos = (base + j) * 3u;
      const size_t byte_i = bit_pos >> 3;
      const unsigned sh = unsigned(bit_pos & 7u);
      uint32_t w = uint32_t(bit_pk[byte_i]);
      if (sh > 5u && (byte_i + 1u) < nb) w |= uint32_t(bit_pk[byte_i + 1u]) << 8;
      const unsigned q = (w >> sh) & 7u;
      dst[base + j] = lut8[q] * s;
    }
  }
}

[[maybe_unused]] static inline void DequantNf3GroupU8(uint16_t macro_sc_f16, const uint8_t* sub_u8, const uint8_t* bit_pk,
                                                      size_t n, size_t g, const float* lut8, float* dst) noexcept {
  const double s_macro = double(Fp16BitsToF32(macro_sc_f16));
  const size_t ng = (n + g - 1u) / g;
  const size_t nb = (3u * n + 7u) / 8u;
  for (size_t gi = 0u; gi < ng; ++gi) {
    const size_t base = gi * g;
    const size_t lim = std::min(g, n - base);
    if (sub_u8[gi] == 0u) {
      for (size_t j = 0u; j < lim; ++j) dst[base + j] = 0.0f;
      continue;
    }
    const double s = s_macro * (double(sub_u8[gi]) / 255.0);
    for (size_t j = 0u; j < lim; ++j) {
      const size_t bit_pos = (base + j) * 3u;
      const size_t byte_i = bit_pos >> 3;
      const unsigned sh = unsigned(bit_pos & 7u);
      uint32_t w = uint32_t(bit_pk[byte_i]);
      if (sh > 5u && (byte_i + 1u) < nb) w |= uint32_t(bit_pk[byte_i + 1u]) << 8;
      const unsigned q = (w >> sh) & 7u;
      dst[base + j] = float(double(lut8[q]) * s);
    }
  }
}
)";
  os << R"(
static constexpr float kLog2E    = 1.44269504088896340736f;
static constexpr float kInvSqrt2 = 0.70710678118654752440f;

[[maybe_unused]] static inline __m256 Exp2Poly256(__m256 f) noexcept {
  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(9.57003888e-3f), f, _mm256_set1_ps(5.59176803e-2f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.40247443e-1f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.93121850e-1f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.99999285e-1f));
  return p;
}

[[maybe_unused]] static inline __m256 Exp256(__m256 x) noexcept {
  x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(80.0f)), _mm256_set1_ps(-80.0f));
  const __m256 t = _mm256_mul_ps(x, _mm256_set1_ps(kLog2E));
  const __m256 magic = _mm256_set1_ps(12582912.0f + 127.0f);
  const __m256 z = _mm256_add_ps(t, magic);
  const __m256 f = _mm256_sub_ps(t, _mm256_sub_ps(z, magic));
  const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(z), 23));
  return _mm256_mul_ps(Exp2Poly256(f), pow2n);
}

[[maybe_unused]] static inline __m256 RcpNr256(__m256 d) noexcept {
  const __m256 r = _mm256_rcp_ps(d);
  return _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));
}

[[maybe_unused]] static inline __m256 RsqrtNr256(__m256 v) noexcept {
  const __m256 r = _mm256_rsqrt_ps(v);
  const __m256 hv = _mm256_mul_ps(_mm256_set1_ps(0.5f), v);
  return _mm256_mul_ps(r, _mm256_fnmadd_ps(hv, _mm256_mul_ps(r, r), _mm256_set1_ps(1.5f)));
}

[[maybe_unused]] static inline void SiluPair256(__m256 xa, __m256 xb, __m256& oa, __m256& ob) noexcept {
  const __m256 sign = _mm256_set1_ps(-0.0f);
  const __m256 hi = _mm256_set1_ps(80.0f), lo = _mm256_set1_ps(-80.0f);
  const __m256 l2e = _mm256_set1_ps(kLog2E);
  const __m256 magic = _mm256_set1_ps(12582912.0f + 127.0f);
  const __m256 nxa = _mm256_max_ps(_mm256_min_ps(_mm256_xor_ps(xa, sign), hi), lo);
  const __m256 nxb = _mm256_max_ps(_mm256_min_ps(_mm256_xor_ps(xb, sign), hi), lo);
  const __m256 ta = _mm256_mul_ps(nxa, l2e), tb = _mm256_mul_ps(nxb, l2e);
  const __m256 za = _mm256_add_ps(ta, magic), zb = _mm256_add_ps(tb, magic);
  const __m256 fa = _mm256_sub_ps(ta, _mm256_sub_ps(za, magic));
  const __m256 fb = _mm256_sub_ps(tb, _mm256_sub_ps(zb, magic));
  const __m256 c4 = _mm256_set1_ps(9.57003888e-3f), c3 = _mm256_set1_ps(5.59176803e-2f);
  const __m256 c2 = _mm256_set1_ps(2.40247443e-1f), c1 = _mm256_set1_ps(6.93121850e-1f);
  const __m256 c0 = _mm256_set1_ps(9.99999285e-1f);
  __m256 pa = _mm256_fmadd_ps(c4, fa, c3), pb = _mm256_fmadd_ps(c4, fb, c3);
  pa = _mm256_fmadd_ps(pa, fa, c2);        pb = _mm256_fmadd_ps(pb, fb, c2);
  pa = _mm256_fmadd_ps(pa, fa, c1);        pb = _mm256_fmadd_ps(pb, fb, c1);
  pa = _mm256_fmadd_ps(pa, fa, c0);        pb = _mm256_fmadd_ps(pb, fb, c0);
  const __m256 p2a = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(za), 23));
  const __m256 p2b = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zb), 23));
  const __m256 v1 = _mm256_set1_ps(1.0f), v2 = _mm256_set1_ps(2.0f);
  const __m256 da = _mm256_fmadd_ps(pa, p2a, v1), db = _mm256_fmadd_ps(pb, p2b, v1);
  __m256 ra = _mm256_rcp_ps(da), rb = _mm256_rcp_ps(db);
  ra = _mm256_mul_ps(ra, _mm256_fnmadd_ps(da, ra, v2));
  rb = _mm256_mul_ps(rb, _mm256_fnmadd_ps(db, rb, v2));
  oa = _mm256_mul_ps(xa, ra);
  ob = _mm256_mul_ps(xb, rb);
}

[[maybe_unused]] static inline float HSum256(__m256 v) noexcept {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_add_ps(a, _mm_movehl_ps(a, a));
  a = _mm_add_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}

[[maybe_unused]] static inline float HMax256(__m256 v) noexcept {
  __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_max_ps(a, _mm_movehl_ps(a, a));
  a = _mm_max_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}

// Linear 3-row/2-row panel packer eliminating 1x4 tails for all out >= 2.
[[maybe_unused]] static inline void PackMat32(const float* src, int out, int in, std::vector<float>& dst) noexcept {
  dst.resize(size_t(out) * size_t(in));
  float* d = dst.data();
  int o = 0;
  for (; o + 3 <= out && (out - o != 4); o += 3) {
    const float* s0 = src + size_t(o + 0) * size_t(in);
    const float* s1 = src + size_t(o + 1) * size_t(in);
    const float* s2 = src + size_t(o + 2) * size_t(in);
    for (int k = 0; k < in; ++k) { *d++ = s0[k]; *d++ = s1[k]; *d++ = s2[k]; }
  }
  for (; o + 2 <= out; o += 2) {
    const float* s0 = src + size_t(o + 0) * size_t(in);
    const float* s1 = src + size_t(o + 1) * size_t(in);
    for (int k = 0; k < in; ++k) { *d++ = s0[k]; *d++ = s1[k]; }
  }
  if (o < out) std::memcpy(d, src + size_t(o) * size_t(in), sizeof(float) * size_t(in));
}

// Zero-spill 3x4 / 2x4 (32-col) linear-packed L1-K-blocked AVX2+FMA GEMM microkernel.
// Peak live YMMs = 12 accum + 3 weight broadcasts + 1 X load = 16 YMMs (0 spills!).
// Directly honors autotuned `kL1KBlk` for L1d activation residency!
template <bool Accum, bool HasBias, bool HasSrc, bool HasScale>
static inline void GemmPacked32Core(const float* __restrict Wp, int out, int in,
                                    const float* __restrict X, int Nw32, int Xs,
                                    float* __restrict Y, int Ys,
                                    const float* __restrict bias = nullptr,
                                    const float* __restrict Src = nullptr,
                                    const float* __restrict scale = nullptr) noexcept {
  const int k_blk = (kL1KBlk > 0) ? kL1KBlk : in;
  for (int c = 0; c < Nw32; c += 32) {
    const float* wp = Wp;
    int o = 0;
    for (; o + 3 <= out && (out - o != 4); o += 3) {
      float* y0 = Y + size_t(o + 0) * size_t(Ys) + c;
      float* y1 = Y + size_t(o + 1) * size_t(Ys) + c;
      float* y2 = Y + size_t(o + 2) * size_t(Ys) + c;
      __m256 a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
      if constexpr (Accum && !HasScale) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);
        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16); a13 = _mm256_load_ps(y1 + 24);
        a20 = _mm256_load_ps(y2 + 0); a21 = _mm256_load_ps(y2 + 8); a22 = _mm256_load_ps(y2 + 16); a23 = _mm256_load_ps(y2 + 24);
      } else if constexpr (HasBias) {
        a00 = _mm256_set1_ps(bias[o + 0]); a01 = a00; a02 = a00; a03 = a00;
        a10 = _mm256_set1_ps(bias[o + 1]); a11 = a10; a12 = a10; a13 = a10;
        a20 = _mm256_set1_ps(bias[o + 2]); a21 = a20; a22 = a20; a23 = a20;
      } else if constexpr (HasSrc) {
        const float* s0 = Src + size_t(o + 0) * size_t(Ys) + c;
        const float* s1 = Src + size_t(o + 1) * size_t(Ys) + c;
        const float* s2 = Src + size_t(o + 2) * size_t(Ys) + c;
        a00 = _mm256_load_ps(s0 + 0); a01 = _mm256_load_ps(s0 + 8); a02 = _mm256_load_ps(s0 + 16); a03 = _mm256_load_ps(s0 + 24);
        a10 = _mm256_load_ps(s1 + 0); a11 = _mm256_load_ps(s1 + 8); a12 = _mm256_load_ps(s1 + 16); a13 = _mm256_load_ps(s1 + 24);
        a20 = _mm256_load_ps(s2 + 0); a21 = _mm256_load_ps(s2 + 8); a22 = _mm256_load_ps(s2 + 16); a23 = _mm256_load_ps(s2 + 24);
      } else {
        a00 = a01 = a02 = a03 = _mm256_setzero_ps();
        a10 = a11 = a12 = a13 = _mm256_setzero_ps();
        a20 = a21 = a22 = a23 = _mm256_setzero_ps();
      }
      for (int k0 = 0; k0 < in; k0 += k_blk) {
        const int k1 = std::min(in, k0 + k_blk);
        for (int k = k0; k < k1; ++k) {
          const float* xk = X + size_t(k) * size_t(Xs) + c;
          const __m256 v0 = _mm256_broadcast_ss(wp + 0);
          const __m256 v1 = _mm256_broadcast_ss(wp + 1);
          const __m256 v2 = _mm256_broadcast_ss(wp + 2);
          wp += 3;
          __m256 x = _mm256_load_ps(xk + 0);
          a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
          x = _mm256_load_ps(xk + 8);
          a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
          x = _mm256_load_ps(xk + 16);
          a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
          x = _mm256_load_ps(xk + 24);
          a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
        }
      }
      if constexpr (HasScale) {
        const __m256 sc0 = _mm256_set1_ps(scale[o + 0]);
        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(sc0, a00, _mm256_load_ps(y0 + 0)));
        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(sc0, a01, _mm256_load_ps(y0 + 8)));
        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(sc0, a02, _mm256_load_ps(y0 + 16)));
        _mm256_store_ps(y0 + 24, _mm256_fmadd_ps(sc0, a03, _mm256_load_ps(y0 + 24)));
        const __m256 sc1 = _mm256_set1_ps(scale[o + 1]);
        _mm256_store_ps(y1 + 0,  _mm256_fmadd_ps(sc1, a10, _mm256_load_ps(y1 + 0)));
        _mm256_store_ps(y1 + 8,  _mm256_fmadd_ps(sc1, a11, _mm256_load_ps(y1 + 8)));
        _mm256_store_ps(y1 + 16, _mm256_fmadd_ps(sc1, a12, _mm256_load_ps(y1 + 16)));
        _mm256_store_ps(y1 + 24, _mm256_fmadd_ps(sc1, a13, _mm256_load_ps(y1 + 24)));
        const __m256 sc2 = _mm256_set1_ps(scale[o + 2]);
        _mm256_store_ps(y2 + 0,  _mm256_fmadd_ps(sc2, a20, _mm256_load_ps(y2 + 0)));
        _mm256_store_ps(y2 + 8,  _mm256_fmadd_ps(sc2, a21, _mm256_load_ps(y2 + 8)));
        _mm256_store_ps(y2 + 16, _mm256_fmadd_ps(sc2, a22, _mm256_load_ps(y2 + 16)));
        _mm256_store_ps(y2 + 24, _mm256_fmadd_ps(sc2, a23, _mm256_load_ps(y2 + 24)));
      } else {
        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
        _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
        _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22); _mm256_store_ps(y2 + 24, a23);
      }
    }
    for (; o + 2 <= out; o += 2) {
      float* y0 = Y + size_t(o + 0) * size_t(Ys) + c;
      float* y1 = Y + size_t(o + 1) * size_t(Ys) + c;
      __m256 a00, a01, a02, a03, a10, a11, a12, a13;
      if constexpr (Accum && !HasScale) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);
        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16); a13 = _mm256_load_ps(y1 + 24);
      } else if constexpr (HasBias) {
        a00 = _mm256_set1_ps(bias[o + 0]); a01 = a00; a02 = a00; a03 = a00;
        a10 = _mm256_set1_ps(bias[o + 1]); a11 = a10; a12 = a10; a13 = a10;
      } else if constexpr (HasSrc) {
        const float* s0 = Src + size_t(o + 0) * size_t(Ys) + c;
        const float* s1 = Src + size_t(o + 1) * size_t(Ys) + c;
        a00 = _mm256_load_ps(s0 + 0); a01 = _mm256_load_ps(s0 + 8); a02 = _mm256_load_ps(s0 + 16); a03 = _mm256_load_ps(s0 + 24);
        a10 = _mm256_load_ps(s1 + 0); a11 = _mm256_load_ps(s1 + 8); a12 = _mm256_load_ps(s1 + 16); a13 = _mm256_load_ps(s1 + 24);
      } else {
        a00 = a01 = a02 = a03 = a10 = a11 = a12 = a13 = _mm256_setzero_ps();
      }
      for (int k0 = 0; k0 < in; k0 += k_blk) {
        const int k1 = std::min(in, k0 + k_blk);
        for (int k = k0; k < k1; ++k) {
          const float* xk = X + size_t(k) * size_t(Xs) + c;
          const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);
          const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);
          const __m256 v0 = _mm256_broadcast_ss(wp + 0), v1 = _mm256_broadcast_ss(wp + 1);
          wp += 2;
          a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
          a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
        }
      }
      if constexpr (HasScale) {
        const __m256 sc0 = _mm256_set1_ps(scale[o + 0]);
        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(sc0, a00, _mm256_load_ps(y0 + 0)));
        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(sc0, a01, _mm256_load_ps(y0 + 8)));
        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(sc0, a02, _mm256_load_ps(y0 + 16)));
        _mm256_store_ps(y0 + 24, _mm256_fmadd_ps(sc0, a03, _mm256_load_ps(y0 + 24)));
        const __m256 sc1 = _mm256_set1_ps(scale[o + 1]);
        _mm256_store_ps(y1 + 0,  _mm256_fmadd_ps(sc1, a10, _mm256_load_ps(y1 + 0)));
        _mm256_store_ps(y1 + 8,  _mm256_fmadd_ps(sc1, a11, _mm256_load_ps(y1 + 8)));
        _mm256_store_ps(y1 + 16, _mm256_fmadd_ps(sc1, a12, _mm256_load_ps(y1 + 16)));
        _mm256_store_ps(y1 + 24, _mm256_fmadd_ps(sc1, a13, _mm256_load_ps(y1 + 24)));
      } else {
        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
        _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);
      }
    }
    for (; o < out; ++o) {
      float* y0 = Y + size_t(o) * size_t(Ys) + c;
      __m256 a00, a01, a02, a03;
      if constexpr (Accum && !HasScale) {
        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);
      } else if constexpr (HasBias) {
        a00 = _mm256_set1_ps(bias[o]); a01 = a00; a02 = a00; a03 = a00;
      } else if constexpr (HasSrc) {
        const float* s0 = Src + size_t(o) * size_t(Ys) + c;
        a00 = _mm256_load_ps(s0 + 0); a01 = _mm256_load_ps(s0 + 8); a02 = _mm256_load_ps(s0 + 16); a03 = _mm256_load_ps(s0 + 24);
      } else {
        a00 = a01 = a02 = a03 = _mm256_setzero_ps();
      }
      for (int k0 = 0; k0 < in; k0 += k_blk) {
        const int k1 = std::min(in, k0 + k_blk);
        for (int k = k0; k < k1; ++k) {
          const float* xk = X + size_t(k) * size_t(Xs) + c;
          const __m256 v0 = _mm256_broadcast_ss(wp++);
          a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);
          a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);
          a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);
          a03 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 24), a03);
        }
      }
      if constexpr (HasScale) {
        const __m256 sc0 = _mm256_set1_ps(scale[o]);
        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(sc0, a00, _mm256_load_ps(y0 + 0)));
        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(sc0, a01, _mm256_load_ps(y0 + 8)));
        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(sc0, a02, _mm256_load_ps(y0 + 16)));
        _mm256_store_ps(y0 + 24, _mm256_fmadd_ps(sc0, a03, _mm256_load_ps(y0 + 24)));
      } else {
        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);
      }
    }
  }
}

// AVX-VNNI / AVX512-VNNI (vpdpbusd) W8A24 & W8A8 microkernels for planner-certified vnni_eligible_ops.
)";
  os << R"(#if defined(__AVXVNNI__) || defined(__AVX512VNNI__) || (defined(_MSC_VER) && defined(__AVX512F__))
#define SPINOR_V3_HAS_VNNI 1
#else
#define SPINOR_V3_HAS_VNNI 0
#endif

struct VnniMatI8 {
  int out = 0, in = 0, in_pad4 = 0;
  std::vector<int8_t>  q;
  std::vector<float>   sc;
  std::vector<int32_t> csum;

  void BuildFromRowI8(const int8_t* qp, const float* row_sc, int O, int I) noexcept {
    out = O; in = I; in_pad4 = (I + 3) & ~3;
    q.assign(size_t(O) * size_t(in_pad4), 0);
    sc.assign(row_sc, row_sc + O);
    csum.assign(size_t(O), 0);
    for (int o = 0; o < O; ++o) {
      int32_t s = 0;
      for (int k = 0; k < I; ++k) {
        const int8_t v = qp[size_t(o) * size_t(I) + size_t(k)];
        q[size_t(o) * size_t(in_pad4) + size_t(k)] = v;
        s += int32_t(v);
      }
      csum[size_t(o)] = s;
    }
  }
};

// Exact 24-bit centered W8A24 VNNI GEMM for channel-major X[in, Xs] -> Y[out, Ys].
// Zero heap allocations on hot path when kpad <= 256.
[[maybe_unused]] static inline void GemmVnniW8A24Cm(
    const VnniMatI8& W, const float* __restrict X, int N, int Xs,
    float* __restrict Y, int Ys, const float* __restrict bias = nullptr) noexcept {
  const int out = W.out, in = W.in, kpad = W.in_pad4;
  alignas(32) uint8_t s_b2[256], s_b1[256], s_b0[256];
  std::vector<uint8_t> h_b2, h_b1, h_b0;
  uint8_t *b2 = s_b2, *b1 = s_b1, *b0 = s_b0;
  if (kpad > 256) {
    h_b2.assign(size_t(kpad), 128u);
    h_b1.assign(size_t(kpad), 128u);
    h_b0.assign(size_t(kpad), 128u);
    b2 = h_b2.data(); b1 = h_b1.data(); b0 = h_b0.data();
  } else {
    std::memset(b2, 128, size_t(kpad));
    std::memset(b1, 128, size_t(kpad));
    std::memset(b0, 128, size_t(kpad));
  }
  for (int i = 0; i < N; ++i) {
    float amax = 0.0f;
    for (int k = 0; k < in; ++k) amax = std::max(amax, std::fabs(X[size_t(k) * size_t(Xs) + size_t(i)]));
    const float sx = (amax > 1e-12f) ? (amax / 8323071.0f) : 0.0f;
    const float inv_sx = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
    for (int k = 0; k < in; ++k) {
      const int32_t q = (sx > 0.0f)
          ? static_cast<int32_t>(std::lrintf(std::clamp(X[size_t(k) * size_t(Xs) + size_t(i)] * inv_sx, -8323071.0f, 8323071.0f)))
          : 0;
      const int32_t v0 = ((q + 128) & 255) - 128;
      const int32_t q1 = (q - v0) >> 8;
      const int32_t v1 = ((q1 + 128) & 255) - 128;
      const int32_t v2 = (q1 - v1) >> 8;
      b2[k] = uint8_t(v2 + 128);
      b1[k] = uint8_t(v1 + 128);
      b0[k] = uint8_t(v0 + 128);
    }
    for (int o = 0; o < out; ++o) {
      const int8_t* wo = W.q.data() + size_t(o) * size_t(kpad);
      int32_t d2 = 0, d1 = 0, d0 = 0;
#if SPINOR_V3_HAS_VNNI
      __m256i a2 = _mm256_setzero_si256(), a1 = a2, a0 = a2;
      int k = 0;
      for (; k + 32 <= kpad; k += 32) {
        const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wo + k));
        a2 = _mm256_dpbusd_epi32(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + k)), wv);
        a1 = _mm256_dpbusd_epi32(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + k)), wv);
        a0 = _mm256_dpbusd_epi32(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + k)), wv);
      }
      auto hsum_i32 = [](__m256i v) noexcept -> int32_t {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s);
      };
      d2 = hsum_i32(a2); d1 = hsum_i32(a1); d0 = hsum_i32(a0);
      for (; k < kpad; ++k) {
        d2 += int32_t(b2[k]) * int32_t(wo[k]);
        d1 += int32_t(b1[k]) * int32_t(wo[k]);
        d0 += int32_t(b0[k]) * int32_t(wo[k]);
      }
#else
      for (int k = 0; k < kpad; ++k) {
        d2 += int32_t(b2[k]) * int32_t(wo[k]);
        d1 += int32_t(b1[k]) * int32_t(wo[k]);
        d0 += int32_t(b0[k]) * int32_t(wo[k]);
      }
#endif
      const int32_t c128 = 128 * W.csum[size_t(o)];
      const float val = (float(d2 - c128) * 65536.0f + float(d1 - c128) * 256.0f + float(d0 - c128)) * (W.sc[size_t(o)] * sx);
      Y[size_t(o) * size_t(Ys) + size_t(i)] = bias ? (val + bias[o]) : val;
    }
  }
}

[[maybe_unused]] static inline void GemmVnniW8A8(
    const int8_t* __restrict W_i8, const float* __restrict W_sc,
    const int32_t* __restrict W_csum, int out, int in_pad4,
    const uint8_t* __restrict X_u8, const float* __restrict X_sc,
    int N, int Ys, float* __restrict Y, bool accum = false) noexcept {
#if SPINOR_V3_HAS_VNNI
  for (int i = 0; i < N; ++i) {
    const uint8_t* xi = X_u8 + size_t(i) * size_t(in_pad4);
    const float xsc = X_sc[i];
    for (int o = 0; o < out; ++o) {
      const int8_t* wo = W_i8 + size_t(o) * size_t(in_pad4);
      __m256i acc = _mm256_setzero_si256();
      int k = 0;
      for (; k + 32 <= in_pad4; k += 32) {
        acc = _mm256_dpbusd_epi32(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xi + k)),
                                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wo + k)));
      }
      __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
      s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
      s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
      int32_t dot = _mm_cvtsi128_si32(s128);
      for (; k < in_pad4; ++k) dot += int32_t(xi[k]) * int32_t(wo[k]);
      const float val = float(dot - 128 * W_csum[o]) * (W_sc[o] * xsc);
      float& dst = Y[size_t(o) * size_t(Ys) + size_t(i)];
      dst = accum ? (dst + val) : val;
    }
  }
#else
  for (int i = 0; i < N; ++i) {
    const uint8_t* xi = X_u8 + size_t(i) * size_t(in_pad4);
    const float xsc = X_sc[i];
    for (int o = 0; o < out; ++o) {
      const int8_t* wo = W_i8 + size_t(o) * size_t(in_pad4);
      int32_t dot = 0;
      for (int k = 0; k < in_pad4; ++k) dot += int32_t(xi[k]) * int32_t(wo[k]);
      const float val = float(dot - 128 * W_csum[o]) * (W_sc[o] * xsc);
      float& dst = Y[size_t(o) * size_t(Ys) + size_t(i)];
      dst = accum ? (dst + val) : val;
    }
  }
#endif
}

template <bool ApplySilu>
static inline void RmsNormAvx2(const float* __restrict X, const float* __restrict g,
                               int Ch, int Nw32, int Np, float* __restrict Y) noexcept {
  const __m256 inv_ch = _mm256_set1_ps(1.0f / float(Ch));
  const __m256 eps = _mm256_set1_ps(1e-6f);
  for (int c = 0; c < Nw32; c += 32) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int ch = 0; ch < Ch; ++ch) {
      const float* xp = X + size_t(ch) * size_t(Np) + c;
      __m256 v = _mm256_load_ps(xp + 0);  s0 = _mm256_fmadd_ps(v, v, s0);
      v = _mm256_load_ps(xp + 8);         s1 = _mm256_fmadd_ps(v, v, s1);
      v = _mm256_load_ps(xp + 16);        s2 = _mm256_fmadd_ps(v, v, s2);
      v = _mm256_load_ps(xp + 24);        s3 = _mm256_fmadd_ps(v, v, s3);
    }
    const __m256 i0 = RsqrtNr256(_mm256_fmadd_ps(s0, inv_ch, eps));
    const __m256 i1 = RsqrtNr256(_mm256_fmadd_ps(s1, inv_ch, eps));
    const __m256 i2 = RsqrtNr256(_mm256_fmadd_ps(s2, inv_ch, eps));
    const __m256 i3 = RsqrtNr256(_mm256_fmadd_ps(s3, inv_ch, eps));
    if constexpr (ApplySilu) {
      alignas(32) float iv[32];
      _mm256_store_ps(iv + 0, i0); _mm256_store_ps(iv + 8, i1);
      _mm256_store_ps(iv + 16, i2); _mm256_store_ps(iv + 24, i3);
      for (int ch = 0; ch < Ch; ++ch) {
        const float* xp = X + size_t(ch) * size_t(Np) + c;
        float* yp = Y + size_t(ch) * size_t(Np) + c;
        const __m256 gv = _mm256_set1_ps(g[ch]);
        __m256 o0, o1;
        SiluPair256(_mm256_mul_ps(_mm256_load_ps(xp + 0),  _mm256_mul_ps(_mm256_load_ps(iv + 0),  gv)),
                    _mm256_mul_ps(_mm256_load_ps(xp + 8),  _mm256_mul_ps(_mm256_load_ps(iv + 8),  gv)), o0, o1);
        _mm256_store_ps(yp + 0, o0); _mm256_store_ps(yp + 8, o1);
        SiluPair256(_mm256_mul_ps(_mm256_load_ps(xp + 16), _mm256_mul_ps(_mm256_load_ps(iv + 16), gv)),
                    _mm256_mul_ps(_mm256_load_ps(xp + 24), _mm256_mul_ps(_mm256_load_ps(iv + 24), gv)), o0, o1);
        _mm256_store_ps(yp + 16, o0); _mm256_store_ps(yp + 24, o1);
      }
    } else {
      for (int ch = 0; ch < Ch; ++ch) {
        const float* xp = X + size_t(ch) * size_t(Np) + c;
        float* yp = Y + size_t(ch) * size_t(Np) + c;
        const __m256 gv = _mm256_set1_ps(g[ch]);
        _mm256_store_ps(yp + 0,  _mm256_mul_ps(_mm256_load_ps(xp + 0),  _mm256_mul_ps(i0, gv)));
        _mm256_store_ps(yp + 8,  _mm256_mul_ps(_mm256_load_ps(xp + 8),  _mm256_mul_ps(i1, gv)));
        _mm256_store_ps(yp + 16, _mm256_mul_ps(_mm256_load_ps(xp + 16), _mm256_mul_ps(i2, gv)));
        _mm256_store_ps(yp + 24, _mm256_mul_ps(_mm256_load_ps(xp + 24), _mm256_mul_ps(i3, gv)));
      }
    }
  }
}

[[maybe_unused]] static inline void SiluInplaceAvx2(float* __restrict X, int Ch, int Nw32, int Np) noexcept {
  for (int ch = 0; ch < Ch; ++ch) {
    float* xp = X + size_t(ch) * size_t(Np);
    for (int i = 0; i < Nw32; i += 16) {
      __m256 o0, o1;
      SiluPair256(_mm256_load_ps(xp + i), _mm256_load_ps(xp + i + 8), o0, o1);
      _mm256_store_ps(xp + i, o0); _mm256_store_ps(xp + i + 8, o1);
    }
  }
}

template <bool WithMax>
[[maybe_unused]] static inline void GlobalPoolAvx2(const float* __restrict H, int Ch, int N, int Np, float* __restrict out) noexcept {
  const float inv_n = 1.0f / float(N);
  const int n8 = N & ~7;
  for (int ch = 0; ch < Ch; ++ch) {
    const float* hp = H + size_t(ch) * size_t(Np);
    __m256 sv = _mm256_setzero_ps(), mv = _mm256_set1_ps(-1e30f);
    for (int i = 0; i < n8; i += 8) {
      const __m256 v = _mm256_load_ps(hp + i);
      sv = _mm256_add_ps(sv, v);
      if constexpr (WithMax) mv = _mm256_max_ps(mv, v);
    }
    float s = HSum256(sv), mx = WithMax ? HMax256(mv) : 0.0f;
    for (int i = n8; i < N; ++i) {
      const float x = hp[i]; s += x;
      if constexpr (WithMax) { if (x > mx) mx = x; }
    }
    const float mu = s * inv_n;
    const __m256 muv = _mm256_set1_ps(mu);
    __m256 vv = _mm256_setzero_ps();
    for (int i = 0; i < n8; i += 8) {
      const __m256 d = _mm256_sub_ps(_mm256_load_ps(hp + i), muv);
      vv = _mm256_fmadd_ps(d, d, vv);
    }
    float vs = HSum256(vv);
    for (int i = n8; i < N; ++i) { const float d = hp[i] - mu; vs += d * d; }
    out[ch] = mu;
    out[Ch + ch] = std::sqrt(vs * inv_n + 1e-6f);
    if constexpr (WithMax) out[2 * Ch + ch] = mx;
  }
}

[[maybe_unused]] static inline float DotAvx2(const float* __restrict a, const float* __restrict b, int n) noexcept {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
  }
  for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  float acc = HSum256(_mm256_add_ps(s0, s1));
  for (; i < n; ++i) acc += a[i] * b[i];
  return acc;
}

template <bool ApplySilu>
[[maybe_unused]] static inline void MatVecBiasAvx2(const float* __restrict W, const float* __restrict bias,
                                                   int out, int in, const float* __restrict x, float* __restrict y) noexcept {
  for (int o = 0; o < out; ++o) {
    const float v = DotAvx2(W + size_t(o) * size_t(in), x, in) + (bias ? bias[o] : 0.0f);
    if constexpr (ApplySilu) y[o] = v / (1.0f + std::exp(-v));
    else                     y[o] = v;
  }
}

// Table-driven general hexagonal im2col for ANY tap table (r=1 7-tap, r=2 19-tap, or 6-tap 2-bridge!).
template <int kTaps>
[[maybe_unused]] static inline void HexIm2ColGenericAvx2(const float* __restrict X, int Ch, int R, int C,
                                                         int Nw32, int Np, const int dr[kTaps], const int dc[kTaps],
                                                         float* __restrict Col) noexcept {
  const int N = R * C;
  for (int tap = 0; tap < kTaps; ++tap) {
    const int d_r = dr[tap], d_c = dc[tap];
    for (int ch = 0; ch < Ch; ++ch) {
      const float* xp = X + size_t(ch) * size_t(Np);
      float* dst = Col + size_t(tap * Ch + ch) * size_t(Np);
      if (d_r == 0 && d_c == 0) {
        std::memcpy(dst, xp, sizeof(float) * size_t(Nw32));
        continue;
      }
      for (int r = 0; r < R; ++r) {
        const int sr = r + d_r;
        float* out_r = dst + size_t(r * C);
        if (sr < 0 || sr >= R) {
          std::memset(out_r, 0, sizeof(float) * size_t(C));
          continue;
        }
        const float* in_r = xp + size_t(sr * C);
        for (int c = 0; c < C; ++c) {
          const int sc = c + d_c;
          out_r[c] = (sc >= 0 && sc < C) ? in_r[sc] : 0.0f;
        }
      }
      for (int sq = N; sq < Nw32; ++sq) dst[sq] = 0.0f;
    }
  }
}

// Table-driven general depthwise hex stencil (r=1 or r=2 2-bridge) with explicit orbit/sign maps.
template <int kTaps, int kOrbits>
[[maybe_unused]] static inline void HexDepthwiseOrbitAvx2(const float* __restrict X, const float* __restrict W_orb,
                                                          int Ch, int R, int C, int Nw32, int Np,
                                                          const int dr[kTaps], const int dc[kTaps],
                                                          const int orb[kTaps], const float sgn[kTaps],
                                                          float* __restrict Y, bool accum = false) noexcept {
  const int N = R * C;
  for (int ch = 0; ch < Ch; ++ch) {
    const float* xp = X + size_t(ch) * size_t(Np);
    const float* wc = W_orb + size_t(ch) * size_t(kOrbits);
    float* yp = Y + size_t(ch) * size_t(Np);
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < C; ++c) {
        float acc = accum ? yp[r * C + c] : 0.0f;
        for (int t = 0; t < kTaps; ++t) {
          const int sr = r + dr[t], sc = c + dc[t];
          if (sr >= 0 && sr < R && sc >= 0 && sc < C) {
            acc += (xp[sr * C + sc] * sgn[t]) * wc[orb[t]];
          }
        }
        yp[r * C + c] = acc;
      }
    }
    for (int sq = N; sq < Nw32; ++sq) yp[sq] = 0.0f;
  }
}

// General MULTI_ANCHOR_SKIP primitive: dst = dst + gate * anchor (or (1-a)*dst + a*anchor).
[[maybe_unused]] static inline void MultiAnchorSkipAvx2(float* __restrict dst, const float* __restrict anc,
                                                        const float* __restrict gate, int Ch, int Nw32, int Np,
                                                        bool lerp_mode) noexcept {
  for (int ch = 0; ch < Ch; ++ch) {
    float* dp = dst + size_t(ch) * size_t(Np);
    const float* ap = anc + size_t(ch) * size_t(Np);
    const __m256 gv = _mm256_set1_ps(gate[ch]);
    if (lerp_mode) {
      for (int c = 0; c < Nw32; c += 32) {
        for (int off = 0; off < 32; off += 8) {
          const __m256 xv = _mm256_load_ps(dp + c + off);
          const __m256 av = _mm256_load_ps(ap + c + off);
          _mm256_store_ps(dp + c + off, _mm256_fmadd_ps(gv, _mm256_sub_ps(av, xv), xv));
        }
      }
    } else {
      for (int c = 0; c < Nw32; c += 32) {
        for (int off = 0; off < 32; off += 8) {
          const __m256 xv = _mm256_load_ps(dp + c + off);
          const __m256 av = _mm256_load_ps(ap + c + off);
          _mm256_store_ps(dp + c + off, _mm256_fmadd_ps(gv, av, xv));
        }
      }
    }
  }
}

)";
}

inline void EmitB128Engine(std::ostringstream& os,
                           const FusionGraphIR& gir,
                           const std::vector<WeightTensorDesc>& live_weights,
                           const std::unordered_map<std::string, size_t>& w_idx_map) {
  const WeightTensorDesc& stem_w = live_weights[w_idx_map.at("stem_W")];
  const int n_taps = 7;
  const int C = stem_w.rows;
  const int C_in = stem_w.cols / n_taps;
  const int C_pol = live_weights[w_idx_map.at("rd_W_ps")].rows;
  const int C_val = live_weights[w_idx_map.at("rd_W_v1")].rows;

  std::vector<int> blk_ids;
  int gpool_mask = 0;
  int C_mid = 32;
  int C_gp = 0;
  for (const auto& op : gir.ops) {
    if (op.op == FusionOpKind::kAuxDiscardHead) continue;
    if (op.stage_idx >= 0) {
      if (std::find(blk_ids.begin(), blk_ids.end(), op.stage_idx) == blk_ids.end()) {
        blk_ids.push_back(op.stage_idx);
      }
      const std::string p = "b" + std::to_string(op.stage_idx) + "_";
      if (w_idx_map.count(p + "W_in")) C_mid = live_weights[w_idx_map.at(p + "W_in")].rows;
      if (w_idx_map.count(p + "W_cg")) {
        gpool_mask |= (1 << op.stage_idx);
        C_gp = live_weights[w_idx_map.at(p + "W_cg")].rows;
      }
    }
  }
  std::sort(blk_ids.begin(), blk_ids.end());
  const int n_blocks = static_cast<int>(blk_ids.size());

  os << "static constexpr int kTrunkC      = " << C << ";\n"
     << "static constexpr int kInCh        = " << C_in << ";\n"
     << "static constexpr int kHexTaps     = " << n_taps << ";\n"
     << "static constexpr int kNumBlocks   = " << n_blocks << ";\n"
     << "static constexpr int kMidC        = " << C_mid << ";\n"
     << "static constexpr int kGpoolC      = " << C_gp << ";\n"
     << "static constexpr int kGpoolMask   = " << gpool_mask << ";\n"
     << "static constexpr int kPolC        = " << C_pol << ";\n"
     << "static constexpr int kValC        = " << C_val << ";\n"
     << "static constexpr int kTapDR[7]    = { 0, -1, -1, 0, 1, 1, 0 };\n"
     << "static constexpr int kTapDC[7]    = { 0, 0, 1, 1, 0, -1, -1 };\n\n"
     << "struct WeightBank {\n"
     << "  int n_payload_bytes = 0;\n"
     << "  int n_disk_bytes = 0;\n"
     << "  std::vector<std::vector<float>> raw;\n"
     << "  std::vector<float> stem_W32;\n"
     << "  struct BlockPacked {\n"
     << "    bool has_gp = false;\n"
     << "    const float *g0 = nullptr, *g1 = nullptr, *g2 = nullptr, *g3 = nullptr, *ls = nullptr;\n"
     << "    const float *W_g2m = nullptr, *b_g2m = nullptr;\n"
     << "    std::vector<float> W_in32, W_c1_32, W_cg32, W_c2_32, W_out_s32;\n"
     << "  };\n"
     << "  std::vector<BlockPacked> blocks;\n"
     << "  std::vector<float> rd_W_ps32;\n"
     << "  const float *stem_b = nullptr;\n"
     << "  const float *rd_gf = nullptr, *rd_W_pg = nullptr, *rd_b_pg = nullptr;\n"
     << "  const float *rd_W_pg2 = nullptr, *rd_b_ps = nullptr, *rd_w_pol = nullptr;\n"
     << "  const float *rd_W_v1 = nullptr, *rd_b_v1 = nullptr, *rd_w_val = nullptr, *rd_w_mar = nullptr;\n"
     << "  float rd_b_pol = 0.0f, rd_b_val = 0.0f, rd_b_mar = 0.0f;\n\n"
     << "  bool LoadB128(const char* path, char* err_buf = nullptr, size_t err_cap = 0u) noexcept {\n"
     << "    std::vector<uint8_t> buf;\n"
     << "    if (!ReadFileBytesNoexcept(path, buf, err_buf, err_cap)) return false;\n"
     << "    if (buf.size() < 64u || std::memcmp(buf.data(), \"B128\\0\\0\\0\\0\", 8u) != 0) {\n"
     << "      SetErrBuf(err_buf, err_cap, \"spinor_v3_avx2: bad B128 magic\"); return false;\n"
     << "    }\n"
     << "    n_disk_bytes = int(buf.size());\n"
     << "    uint32_t ver = 0u, arch = 0u, quant = 0u, nf4_g = 0u, n_tens = 0u;\n"
     << "    std::memcpy(&ver, buf.data() + 8u, 4u);\n"
     << "    std::memcpy(&arch, buf.data() + 12u, 4u);\n"
     << "    std::memcpy(&quant, buf.data() + 16u, 4u);\n"
     << "    std::memcpy(&nf4_g, buf.data() + 20u, 4u);\n"
     << "    std::memcpy(&n_tens, buf.data() + 24u, 4u);\n"
     << "    if (ver != 1u || int(n_tens) != " << live_weights.size() << ") {\n"
     << "      SetErrBuf(err_buf, err_cap, \"spinor_v3_avx2: B128 header tensor count mismatch\"); return false;\n"
     << "    }\n"
     << "    (void)arch; (void)quant;\n"
     << "    size_t off = 64u;\n"
     << "    n_payload_bytes = 0;\n"
     << "    raw.resize(" << live_weights.size() << "u);\n"
     << "    auto read_t = [&](size_t idx, size_t expect_n) noexcept -> bool {\n"
     << "      if (off + 12u > buf.size()) { SetErrBuf(err_buf, err_cap, \"spinor_v3_avx2: truncated B128 tensor header\"); return false; }\n"
     << "      uint32_t kind = 0u, rows = 0u, cols = 0u;\n"
     << "      std::memcpy(&kind, buf.data() + off, 4u); off += 4u;\n"
     << "      std::memcpy(&rows, buf.data() + off, 4u); off += 4u;\n"
     << "      std::memcpy(&cols, buf.data() + off, 4u); off += 4u;\n"
     << "      const size_t n = size_t(rows) * size_t(cols);\n"
     << "      if (n != expect_n) { SetErrBuf(err_buf, err_cap, \"spinor_v3_avx2: B128 tensor size mismatch\"); return false; }\n"
     << "      raw[idx].resize(n);\n"
     << "      if (kind == 0u) {\n"
     << "        if (off + n * 4u > buf.size()) return false;\n"
     << "        std::memcpy(raw[idx].data(), buf.data() + off, n * 4u); off += n * 4u; n_payload_bytes += int(n * 4u);\n"
     << "      } else if (kind == 2u) {\n"
     << "        if (off + n * 2u > buf.size()) return false;\n"
     << "        const uint16_t* hp = reinterpret_cast<const uint16_t*>(buf.data() + off);\n"
     << "        for (size_t i = 0u; i < n; ++i) raw[idx][i] = Fp16BitsToF32(hp[i]);\n"
     << "        off += n * 2u; n_payload_bytes += int(n * 2u);\n"
     << "      } else if (kind == 1u) {\n"
     << "        if (off + size_t(rows) * 2u + n > buf.size()) return false;\n"
     << "        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += size_t(rows) * 2u;\n"
     << "        const int8_t* qp = reinterpret_cast<const int8_t*>(buf.data() + off); off += n;\n"
     << "        for (uint32_t r = 0u; r < rows; ++r) {\n"
     << "          const float s = Fp16BitsToF32(sh[r]);\n"
     << "          for (uint32_t c = 0u; c < cols; ++c) raw[idx][size_t(r) * cols + c] = float(qp[size_t(r) * cols + c]) * s;\n"
     << "        }\n"
     << "        n_payload_bytes += int(size_t(rows) * 2u + n);\n"
     << "      } else if (kind == 3u) {\n"
     << "        const size_t g = nf4_g ? size_t(nf4_g) : 32u;\n"
     << "        const size_t ng = (n + g - 1u) / g, nb = (n + 1u) / 2u;\n"
     << "        if (off + ng * 2u + nb > buf.size()) return false;\n"
     << "        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += ng * 2u;\n"
     << "        const uint8_t* pk = buf.data() + off; off += nb;\n"
     << "        DequantNf4Group(sh, pk, n, g, kLut_nf4_g32, raw[idx].data());\n"
     << "        n_payload_bytes += int(ng * 2u + nb);\n"
     << "      } else if (kind == 4u) {\n"
     << "        const size_t g = 16u, ng = (n + g - 1u) / g, nb = (3u * n + 7u) / 8u;\n"
     << "        if (off + ng * 2u + nb > buf.size()) return false;\n"
     << "        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += ng * 2u;\n"
     << "        const uint8_t* pk = buf.data() + off; off += nb;\n"
     << "        DequantNf3Group(sh, pk, n, g, kLut_nf3_g16, raw[idx].data());\n"
     << "        n_payload_bytes += int(ng * 2u + nb);\n"
     << "      } else {\n"
     << "        SetErrBuf(err_buf, err_cap, \"spinor_v3_avx2: unknown B128 tensor kind\"); return false;\n"
     << "      }\n"
     << "      return true;\n"
     << "    };\n";

  for (size_t idx = 0u; idx < live_weights.size(); ++idx) {
    const auto& w = live_weights[idx];
    const size_t nel = size_t(w.rows) * size_t(w.cols);
    os << "    if (!read_t(" << idx << "u, " << nel << "u)) return false;  // "
       << w.name << " [" << w.rows << "x" << w.cols << "] " << QuantFormatName(w.quant) << "\n";
  }

  os << "    if (off != buf.size()) { SetErrBuf(err_buf, err_cap, \"spinor_v3_avx2: trailing bytes in B128\"); return false; }\n"
     << "    PackMat32(raw[" << w_idx_map.at("stem_W") << "].data(), kTrunkC, kHexTaps * kInCh, stem_W32);\n"
     << "    stem_b = raw[" << w_idx_map.at("stem_b") << "].data();\n"
     << "    blocks.resize(kNumBlocks);\n";

  for (size_t bi = 0u; bi < blk_ids.size(); ++bi) {
    const int b = blk_ids[bi];
    const std::string p = "b" + std::to_string(b) + "_";
    const bool has_gp = (((gpool_mask >> b) & 1) != 0);
    os << "    { auto& bk = blocks[" << bi << "]; bk.has_gp = " << (has_gp ? "true" : "false") << ";\n"
       << "      bk.g0 = raw[" << w_idx_map.at(p + "g0") << "].data(); bk.g1 = raw[" << w_idx_map.at(p + "g1") << "].data();\n"
       << "      bk.g2 = raw[" << w_idx_map.at(p + "g2") << "].data(); bk.g3 = raw[" << w_idx_map.at(p + "g3") << "].data();\n"
       << "      bk.ls = raw[" << w_idx_map.at(p + "ls") << "].data();\n"
       << "      PackMat32(raw[" << w_idx_map.at(p + "W_in") << "].data(), kMidC, kTrunkC, bk.W_in32);\n"
       << "      PackMat32(raw[" << w_idx_map.at(p + "W_c1") << "].data(), kMidC, kHexTaps * kMidC, bk.W_c1_32);\n"
       << "      PackMat32(raw[" << w_idx_map.at(p + "W_c2") << "].data(), kMidC, kHexTaps * kMidC, bk.W_c2_32);\n";
    if (has_gp) {
      os << "      PackMat32(raw[" << w_idx_map.at(p + "W_cg") << "].data(), kGpoolC, kMidC, bk.W_cg32);\n"
         << "      bk.W_g2m = raw[" << w_idx_map.at(p + "W_g2m") << "].data(); bk.b_g2m = raw[" << w_idx_map.at(p + "b_g2m") << "].data();\n";
    }
    os << "      std::vector<float> wo_s(size_t(kTrunkC) * size_t(kMidC));\n"
       << "      const float* wo = raw[" << w_idx_map.at(p + "W_out") << "].data();\n"
       << "      for (int o = 0; o < kTrunkC; ++o) for (int k = 0; k < kMidC; ++k) wo_s[size_t(o)*kMidC + k] = wo[size_t(o)*kMidC + k] * bk.ls[o];\n"
       << "      PackMat32(wo_s.data(), kTrunkC, kMidC, bk.W_out_s32);\n"
       << "    }\n";
  }

  os << "    rd_gf    = raw[" << w_idx_map.at("rd_gf") << "].data();\n"
     << "    rd_W_pg  = raw[" << w_idx_map.at("rd_W_pg") << "].data();\n"
     << "    rd_b_pg  = raw[" << w_idx_map.at("rd_b_pg") << "].data();\n"
     << "    rd_W_pg2 = raw[" << w_idx_map.at("rd_W_pg2") << "].data();\n"
     << "    PackMat32(raw[" << w_idx_map.at("rd_W_ps") << "].data(), kPolC, kTrunkC, rd_W_ps32);\n"
     << "    rd_b_ps  = raw[" << w_idx_map.at("rd_b_ps") << "].data();\n"
     << "    rd_w_pol = raw[" << w_idx_map.at("rd_w_pol") << "].data();\n"
     << "    rd_b_pol = raw[" << w_idx_map.at("rd_b_pol") << "][0];\n"
     << "    rd_W_v1  = raw[" << w_idx_map.at("rd_W_v1") << "].data();\n"
     << "    rd_b_v1  = raw[" << w_idx_map.at("rd_b_v1") << "].data();\n"
     << "    rd_w_val = raw[" << w_idx_map.at("rd_w_val") << "].data();\n"
     << "    rd_b_val = raw[" << w_idx_map.at("rd_b_val") << "][0];\n"
     << "    rd_w_mar = raw[" << w_idx_map.at("rd_w_mar") << "].data();\n"
     << "    rd_b_mar = raw[" << w_idx_map.at("rd_b_mar") << "][0];\n"
     << "    return true;\n"
     << "  }\n\n"
     << "  bool LoadB128(const std::string& path, char* err_buf = nullptr, size_t err_cap = 0u) noexcept {\n"
     << "    return LoadB128(path.c_str(), err_buf, err_cap);\n"
     << "  }\n"
     << "};\n\n";

  os << R"(class CompiledEvaluator {
 public:
  CompiledEvaluator(const WeightBank& wb, int R = kBoardR, int C = kBoardC) noexcept
      : wb_(wb), R_(R), C_(C), N_(R * C), Nw32_((R * C + 31) & ~31),
        Np_((((R * C + 31) & ~31) & 16) ? ((R * C + 31) & ~31) : (((R * C + 31) & ~31) + 16)) {
    x_in_ = Alloc64(size_t(kInCh) * size_t(Np_));
    x_    = Alloc64(size_t(kTrunkC) * size_t(Np_));
    ba_   = Alloc64(size_t(kTrunkC) * size_t(Np_));
    km_   = Alloc64(size_t(kMidC) * size_t(Np_));
    ku_   = Alloc64(size_t(kMidC) * size_t(Np_));
    ka_   = Alloc64(size_t(kMidC) * size_t(Np_));
    kcg_  = Alloc64(size_t(std::max(1, kGpoolC)) * size_t(Np_));
    ps_   = Alloc64(size_t(kPolC) * size_t(Np_));
    col_  = Alloc64(size_t(kHexTaps * std::max(kInCh, kMidC)) * size_t(Np_));
    valid_ = (x_in_ && x_ && ba_ && km_ && ku_ && ka_ && kcg_ && ps_ && col_);
    border_.assign(size_t(4) * size_t(Np_), 0.0f);
    for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {
      const int sq = r * C_ + c;
      border_[size_t(0) * size_t(Np_) + size_t(sq)] = (r == 0) ? 1.0f : 0.0f;
      border_[size_t(1) * size_t(Np_) + size_t(sq)] = (r == R_ - 1) ? 1.0f : 0.0f;
      border_[size_t(2) * size_t(Np_) + size_t(sq)] = (c == 0) ? 1.0f : 0.0f;
      border_[size_t(3) * size_t(Np_) + size_t(sq)] = (c == C_ - 1) ? 1.0f : 0.0f;
    }
  }
  ~CompiledEvaluator() noexcept {
    Free64(x_in_); Free64(x_); Free64(ba_); Free64(km_);
    Free64(ku_); Free64(ka_); Free64(kcg_); Free64(ps_); Free64(col_);
  }
  CompiledEvaluator(const CompiledEvaluator&) = delete;
  CompiledEvaluator& operator=(const CompiledEvaluator&) = delete;

  bool IsValid() const noexcept { return valid_; }

  void Eval(const uint8_t* ct, float* logits_out, float* val_out, float* mar_out = nullptr) noexcept {
    if (!valid_) return;
    float* p0 = x_in_; float* p1 = x_in_ + Np_; float* p2 = x_in_ + 2 * Np_; float* p3 = x_in_ + 3 * Np_;
    for (int sq = 0; sq < N_; ++sq) {
      const uint8_t v = ct[sq];
      p0[sq] = (v == 0) ? 1.0f : 0.0f; p1[sq] = (v == 1) ? 1.0f : 0.0f; p2[sq] = (v == 2) ? 1.0f : 0.0f; p3[sq] = 1.0f;
    }
    for (int sq = N_; sq < Nw32_; ++sq) { p0[sq] = p1[sq] = p2[sq] = p3[sq] = 0.0f; }
    std::memcpy(x_in_ + 4 * Np_, border_.data(), sizeof(float) * 4u * size_t(Np_));
    // Stem: HEX_STENCIL_R1 + MIXED_QUANT_MATMUL (fused bias)
    HexIm2ColGenericAvx2<kHexTaps>(x_in_, kInCh, R_, C_, Nw32_, Np_, kTapDR, kTapDC, col_);
    GemmPacked32Core<false, true, false, false>(wb_.stem_W32.data(), kTrunkC, kHexTaps * kInCh, col_, Nw32_, Np_, x_, Np_, wb_.stem_b);
    // Trunk: Fused nested-bottleneck + global-pool blocks
    for (int b = 0; b < kNumBlocks; ++b) {
      const auto& bk = wb_.blocks[size_t(b)];
      RmsNormAvx2<true>(x_, bk.g0, kTrunkC, Nw32_, Np_, ba_);
      GemmPacked32Core<false, false, false, false>(bk.W_in32.data(), kMidC, kTrunkC, ba_, Nw32_, Np_, km_, Np_);
      RmsNormAvx2<true>(km_, bk.g1, kMidC, Nw32_, Np_, ka_);
      HexIm2ColGenericAvx2<kHexTaps>(ka_, kMidC, R_, C_, Nw32_, Np_, kTapDR, kTapDC, col_);
      if (bk.has_gp) {
        GemmPacked32Core<false, false, false, false>(bk.W_cg32.data(), kGpoolC, kMidC, ka_, Nw32_, Np_, kcg_, Np_);
        alignas(64) float gp[3 * kGpoolC + 1];
        alignas(64) float gb[kMidC];
        GlobalPoolAvx2<true>(kcg_, kGpoolC, N_, Np_, gp);
        MatVecBiasAvx2<false>(bk.W_g2m, bk.b_g2m, kMidC, 3 * kGpoolC, gp, gb);
        GemmPacked32Core<false, true, false, false>(bk.W_c1_32.data(), kMidC, kHexTaps * kMidC, col_, Nw32_, Np_, ku_, Np_, gb);
      } else {
        GemmPacked32Core<false, false, false, false>(bk.W_c1_32.data(), kMidC, kHexTaps * kMidC, col_, Nw32_, Np_, ku_, Np_);
      }
      RmsNormAvx2<true>(ku_, bk.g2, kMidC, Nw32_, Np_, ka_);
      HexIm2ColGenericAvx2<kHexTaps>(ka_, kMidC, R_, C_, Nw32_, Np_, kTapDR, kTapDC, col_);
      GemmPacked32Core<false, false, true, false>(bk.W_c2_32.data(), kMidC, kHexTaps * kMidC, col_, Nw32_, Np_, ku_, Np_, nullptr, km_);
      RmsNormAvx2<true>(ku_, bk.g3, kMidC, Nw32_, Np_, ka_);
      GemmPacked32Core<true, false, false, false>(bk.W_out_s32.data(), kTrunkC, kMidC, ka_, Nw32_, Np_, x_, Np_);
    }
    // Readout: RMS_NORM + GLOBAL_POOL + Policy/Value/Margin
    RmsNormAvx2<false>(x_, wb_.rd_gf, kTrunkC, Nw32_, Np_, ba_);
    alignas(64) float gp[3 * kTrunkC];
    GlobalPoolAvx2<true>(ba_, kTrunkC, N_, Np_, gp);
    alignas(64) float pg[kPolC], pol_b[kPolC];
    MatVecBiasAvx2<true>(wb_.rd_W_pg, wb_.rd_b_pg, kPolC, 3 * kTrunkC, gp, pg);
    MatVecBiasAvx2<false>(wb_.rd_W_pg2, wb_.rd_b_ps, kPolC, kPolC, pg, pol_b);
    GemmPacked32Core<false, true, false, false>(wb_.rd_W_ps32.data(), kPolC, kTrunkC, ba_, Nw32_, Np_, ps_, Np_, pol_b);
    SiluInplaceAvx2(ps_, kPolC, Nw32_, Np_);
    alignas(64) float lg_pad[256];
    const __m256 bpol = _mm256_set1_ps(wb_.rd_b_pol);
    for (int c = 0; c < Nw32_; c += 32) {
      __m256 a0 = bpol, a1 = bpol, a2 = bpol, a3 = bpol;
      for (int ch = 0; ch < kPolC; ++ch) {
        const float* pp = ps_ + size_t(ch) * size_t(Np_) + c;
        const __m256 w = _mm256_broadcast_ss(wb_.rd_w_pol + ch);
        a0 = _mm256_fmadd_ps(w, _mm256_load_ps(pp + 0), a0);
        a1 = _mm256_fmadd_ps(w, _mm256_load_ps(pp + 8), a1);
        a2 = _mm256_fmadd_ps(w, _mm256_load_ps(pp + 16), a2);
        a3 = _mm256_fmadd_ps(w, _mm256_load_ps(pp + 24), a3);
      }
      _mm256_store_ps(lg_pad + c + 0, a0); _mm256_store_ps(lg_pad + c + 8, a1);
      _mm256_store_ps(lg_pad + c + 16, a2); _mm256_store_ps(lg_pad + c + 24, a3);
    }
    if (logits_out) std::memcpy(logits_out, lg_pad, sizeof(float) * size_t(N_));
    alignas(64) float vh[kValC];
    MatVecBiasAvx2<true>(wb_.rd_W_v1, wb_.rd_b_v1, kValC, 3 * kTrunkC, gp, vh);
    if (val_out) *val_out = std::tanh(DotAvx2(wb_.rd_w_val, vh, kValC) + wb_.rd_b_val);
    if (mar_out) *mar_out = std::tanh(DotAvx2(wb_.rd_w_mar, vh, kValC) + wb_.rd_b_mar);
  }

 private:
  const WeightBank& wb_;
  int R_, C_, N_, Nw32_, Np_;
  float *x_in_, *x_, *ba_, *km_, *ku_, *ka_, *kcg_, *ps_, *col_;
  bool valid_ = false;
  std::vector<float> border_;
};
)";
}

inline void EmitPdecSpinorEngine(std::ostringstream& os,
                                 const FusionGraphIR& gir,
                                 const std::vector<WeightTensorDesc>& live_weights,
                                 const std::unordered_map<std::string, size_t>& w_idx_map) {
  auto find_op = [&](FusionOpKind k) -> const FusionOpNode* {
    for (const auto& op : gir.ops) {
      if (op.op == k) return &op;
    }
    return nullptr;
  };
  const FusionOpNode* pde_op  = find_op(FusionOpKind::kS2LlgStep);
  const FusionOpNode* att_op  = find_op(FusionOpKind::kYukawaAttn2D);
  const FusionOpNode* se_op   = find_op(FusionOpKind::kGlobalPoolSe);
  const FusionOpNode* phi_op  = find_op(FusionOpKind::kVariationalHuberPhi4);
  const FusionOpNode* rd_op   = find_op(FusionOpKind::kReadoutHead);
  const FusionOpNode* loop_op = find_op(FusionOpKind::kCoupledFixedPointLoop);
  const FusionOpNode* r2_op   = find_op(FusionOpKind::kHexStencilR2);
  const FusionOpNode* sk_op   = find_op(FusionOpKind::kMultiAnchorSkip);

  const int Hs     = pde_op ? AttrInt(*pde_op, "Hs", 12) : 12;
  const int P      = Hs / 2;
  const int D      = 3 * Hs;
  const int M_on   = pde_op ? AttrInt(*pde_op, "M_on", live_weights[w_idx_map.at("on_Wpp")].rows) : 48;
  const int K_pde  = pde_op ? AttrInt(*pde_op, "K_cold", 24) : 24;
  const int Kw_pde = pde_op ? AttrInt(*pde_op, "K_warm", 4) : 4;
  const double dt_pde = pde_op ? AttrDouble(*pde_op, "dt", 0.18) : 0.18;

  const int De_h = live_weights[w_idx_map.at("st_Wpp")].rows;
  const int Do_h = live_weights[w_idx_map.at("st_Wmp")].rows;
  const int De = 2 * De_h, Do = 2 * Do_h, Dtot = De + Do;
  const int C_pp = 3 * De_h + 2 * Do_h;

  const int Hp  = att_op ? AttrInt(*att_op, "Hp", live_weights[w_idx_map.at("s0_att_yk_b")].cols) : 2;
  const int dh  = att_op ? AttrInt(*att_op, "dh", live_weights[w_idx_map.at("s0_att_Wq")].rows / std::max(1, Hp)) : 4;
  const int dve = att_op ? AttrInt(*att_op, "dve", live_weights[w_idx_map.at("s0_att_Wve")].rows / std::max(1, Hp)) : 16;

  const int se_r    = se_op ? AttrInt(*se_op, "se_r", live_weights[w_idx_map.at("s0_se_W1pp")].rows) : 32;
  const int se_pm_r = se_op ? AttrInt(*se_op, "se_pm_r", live_weights[w_idx_map.at("s0_se_W1pm")].rows) : 16;

  const int Me  = phi_op ? AttrInt(*phi_op, "Me", live_weights[w_idx_map.at("s0_cb_Wge")].rows) : 160;
  const int Mo  = phi_op ? AttrInt(*phi_op, "Mo", live_weights[w_idx_map.at("s0_cb_Wgo")].rows) : 48;
  const int Moo = phi_op ? AttrInt(*phi_op, "Moo", live_weights[w_idx_map.at("s0_oo_W1")].rows) : 32;
  const double huber_a = phi_op ? AttrDouble(*phi_op, "huber_a", 0.05) : 0.05;
  const double ls2_cap = phi_op ? AttrDouble(*phi_op, "ls2_cap", 0.85) : 0.85;

  const int pr    = rd_op ? AttrInt(*rd_op, "pr", live_weights[w_idx_map.at("p_U")].rows) : 32;
  const int Z     = 2 * De + Do + 3;
  const int Z_val = 2 * De;

  const int n_stages = loop_op ? AttrInt(*loop_op, "n_stages", 2) : 2;
  const int K_2a     = loop_op ? AttrInt(*loop_op, "k_2a", 4) : 4;
  const int K_2b     = loop_op ? AttrInt(*loop_op, "k_2b", 4) : 4;
  const int Kw_2a    = loop_op ? AttrInt(*loop_op, "kw_2a", 1) : 1;
  const int Kw_2b    = loop_op ? AttrInt(*loop_op, "kw_2b", 1) : 1;

  const bool has_r2 = (r2_op != nullptr) || (w_idx_map.count("s0_dw2_pp") > 0u);
  const int r2_taps = has_r2 ? (r2_op ? AttrInt(*r2_op, "r2_taps", live_weights[w_idx_map.at("s0_dw2_pp")].cols) : 2) : 0;

  const bool has_u_skip = (sk_op != nullptr) || (w_idx_map.count("s1_skip_u_gate") > 0u);
  const bool has_u_skip_blend = has_u_skip && (w_idx_map.count("s1_skip_u_gate") > 0u) &&
                                (w_idx_map.count("s1_skip_u_scale") > 0u);
  const int u_skip_rank = (sk_op != nullptr) ? AttrInt(*sk_op, "u_skip_rank", 0) : 0;
  const int pool_ch = (gir.state_channels_total > 0) ? gir.state_channels_total : (D + n_stages * Dtot);

  const int f_pp = 6 * P + 3, f_pm = 6 * P + 2, f_mp = 6 * P + 1, f_mm = 6 * P + 1;
  const int in_pw_e = De_h + Do, in_pw_o = Do_h + De;

  // Detect default NF3 mode & LUT symbols from live weights
  bool nf3_default_u8 = false;
  for (const auto& w : live_weights) {
    if (w.quant == QuantFormat::kNf3G16U8) { nf3_default_u8 = true; break; }
  }
  const std::string nf4_lut_sym = "kLut_nf4_g32";
  const std::string nf3_lut_sym = nf3_default_u8 ? "kLut_nf3_g16_u8" : "kLut_nf3_g16";

  // Yukawa crystal axes
  std::vector<double> yk_axes;
  if (att_op) yk_axes = ParseCsvDoubles(AttrStr(*att_op, "yukawa_axes_deg"));
  if (static_cast<int>(yk_axes.size()) < Hp) {
    yk_axes.clear();
    if (Hp == 3) yk_axes = {150.0, 60.0, 30.0};
    else {
      static constexpr double kBase[4] = {150.0, 60.0, 150.0, 30.0};
      for (int h = 0; h < Hp; ++h) yk_axes.push_back(kBase[h & 3]);
    }
  }

  os << "static constexpr int kHs = " << Hs << ", kP = " << P << ", kD = " << D << ", kMOn = " << M_on << ";\n"
     << "static constexpr int kDeH = " << De_h << ", kDoH = " << Do_h << ", kDe = " << De << ", kDo = " << Do << ", kDtot = " << Dtot << ";\n"
     << "static constexpr int kCpp = " << C_pp << ", kSeR = " << se_r << ", kSePmR = " << se_pm_r << ";\n"
     << "static constexpr int kHp = " << Hp << ", kDh = " << dh << ", kDve = " << dve << ";\n"
     << "static constexpr int kMe = " << Me << ", kMo = " << Mo << ", kMoo = " << Moo << ";\n"
     << "static constexpr int kPr = " << pr << ", kZ = " << Z << ", kZVal = " << Z_val << ";\n"
     << "static constexpr int kFpp = " << f_pp << ", kFpm = " << f_pm << ", kFmp = " << f_mp << ", kFmm = " << f_mm << ";\n"
     << "static constexpr int kInPwE = " << in_pw_e << ", kInPwO = " << in_pw_o << ";\n"
     << "static constexpr int kNumStages = " << n_stages << ";\n"
     << "static constexpr int kDefaultKPde = " << K_pde << ", kDefaultKwPde = " << Kw_pde << ";\n"
     << "static constexpr int kDefaultK2a = " << K_2a << ", kDefaultK2b = " << K_2b << ";\n"
     << "static constexpr int kDefaultKw2a = " << Kw_2a << ", kDefaultKw2b = " << Kw_2b << ";\n"
     << "static constexpr float kDtPde = " << F32Lit(dt_pde) << ";\n"
     << "static constexpr float kHuberA = " << F32Lit(huber_a) << ";\n"
     << "static constexpr float kLs2Cap = " << F32Lit(ls2_cap) << ";\n"
     << "static constexpr bool kHasR2Bridge = " << (has_r2 ? "true" : "false") << ";\n"
     << "static constexpr int kR2BridgeTaps = " << r2_taps << ";\n"
     << "static constexpr bool kHasUSkipAnchor = " << (has_u_skip ? "true" : "false") << ";\n"
     << "static constexpr bool kHasUSkipBlend = " << (has_u_skip_blend ? "true" : "false") << ";\n"
     << "static constexpr int kUSkipRank = " << u_skip_rank << ";\n"
     << "static constexpr bool kDefaultNf3U8 = " << (nf3_default_u8 ? "true" : "false") << ";\n"
     << "static constexpr int kPoolStateCh = " << pool_ch << ";\n"
     << "static constexpr int kHalfDR[6] = {0, 1, 1, 1, 2, 1};\n"
     << "static constexpr int kHalfDC[6] = {1, 0, -1, 1, -1, -2};\n"
     << "static constexpr double kLockedAxesDeg[" << Hp << "] = { ";
  for (int h = 0; h < Hp; ++h) {
    if (h) os << ", ";
    os << std::fixed << std::setprecision(1) << yk_axes[size_t(h)];
  }
  os << " };\n" << std::defaultfloat;
  if (has_r2) {
    os << "static constexpr int kR2N = 6;\n"
       << "static constexpr int kR2DR[6] = {0, 0, 2, -2, 2, -2};\n"
       << "static constexpr int kR2DC[6] = {2, -2, 0, 0, -2, 2};\n"
       << "static constexpr int kR2Orb[6] = {0, 0, 0, 0, 1, 1};\n"
       << "static constexpr float kR2Sgn[6] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};\n";
  }

  os << R"(
// Build orthonormal C2 x sigma spin irrep matrix Qir [D x D].
static inline std::vector<double> BuildSpinIrrepQ(int Hs) noexcept {
  const int P = Hs / 2, D = 3 * Hs;
  const double s2 = 0.70710678118654752440;
  std::vector<double> Q(size_t(D) * size_t(D), 0.0);
  int row = 0;
  for (int k = 0; k < P; ++k) { int a = 2*k, b = 2*k+1; Q[size_t(row)*D + 3*a + 2] = s2; Q[size_t(row)*D + 3*b + 2] = -s2; ++row; }
  for (int k = 0; k < P; ++k) { int a = 2*k, b = 2*k+1; Q[size_t(row)*D + 3*a + 2] = s2; Q[size_t(row)*D + 3*b + 2] =  s2; ++row; }
  for (int k = 0; k < P; ++k) { int a = 2*k, b = 2*k+1; Q[size_t(row)*D + 3*a + 0] = s2; Q[size_t(row)*D + 3*b + 1] =  s2; ++row; Q[size_t(row)*D + 3*a + 1] = s2; Q[size_t(row)*D + 3*b + 0] =  s2; ++row; }
  for (int k = 0; k < P; ++k) { int a = 2*k, b = 2*k+1; Q[size_t(row)*D + 3*a + 0] = s2; Q[size_t(row)*D + 3*b + 1] = -s2; ++row; Q[size_t(row)*D + 3*a + 1] = s2; Q[size_t(row)*D + 3*b + 0] = -s2; ++row; }
  return Q;
}

static inline void SplitPairW(const std::vector<float>& W, int out, int hdim, float sc,
                              std::vector<float>& Wp, std::vector<float>& Wm) noexcept {
  Wp.resize(size_t(out) * size_t(hdim)); Wm.resize(size_t(out) * size_t(hdim));
  for (int o = 0; o < out; ++o) {
    const float* r = W.data() + size_t(o) * size_t(2 * hdim);
    for (int k = 0; k < hdim; ++k) {
      Wp[size_t(o) * size_t(hdim) + k] = r[k] * sc;
      Wm[size_t(o) * size_t(hdim) + k] = r[hdim + k] * sc;
    }
  }
}

// Zero-spill 3x4 / 2x4 tile helpers for paired Even/Odd projections.
static inline void Tile3x4PackedAvx2(const float* __restrict Wp, int in,
                                     const float* __restrict X, int c, int Xs, float dst[3][32]) noexcept {
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
  __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
  __m256 a20 = a00, a21 = a00, a22 = a00, a23 = a00;
  for (int k = 0; k < in; ++k) {
    const float* xk = X + size_t(k) * size_t(Xs) + c;
    const __m256 v0 = _mm256_broadcast_ss(Wp + 0), v1 = _mm256_broadcast_ss(Wp + 1), v2 = _mm256_broadcast_ss(Wp + 2);
    Wp += 3;
    __m256 x = _mm256_load_ps(xk + 0);  a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);
    x = _mm256_load_ps(xk + 8);         a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);
    x = _mm256_load_ps(xk + 16);        a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);
    x = _mm256_load_ps(xk + 24);        a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);
  }
  _mm256_store_ps(dst[0] + 0, a00); _mm256_store_ps(dst[0] + 8, a01); _mm256_store_ps(dst[0] + 16, a02); _mm256_store_ps(dst[0] + 24, a03);
  _mm256_store_ps(dst[1] + 0, a10); _mm256_store_ps(dst[1] + 8, a11); _mm256_store_ps(dst[1] + 16, a12); _mm256_store_ps(dst[1] + 24, a13);
  _mm256_store_ps(dst[2] + 0, a20); _mm256_store_ps(dst[2] + 8, a21); _mm256_store_ps(dst[2] + 16, a22); _mm256_store_ps(dst[2] + 24, a23);
}

static inline void Tile2x4PackedAvx2(const float* __restrict Wp, int in,
                                     const float* __restrict X, int c, int Xs, float dst[2][32]) noexcept {
  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
  __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;
  for (int k = 0; k < in; ++k) {
    const float* xk = X + size_t(k) * size_t(Xs) + c;
    const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);
    const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);
    const __m256 v0 = _mm256_broadcast_ss(Wp + 0), v1 = _mm256_broadcast_ss(Wp + 1);
    Wp += 2;
    a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);
    a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);
  }
  _mm256_store_ps(dst[0] + 0, a00); _mm256_store_ps(dst[0] + 8, a01); _mm256_store_ps(dst[0] + 16, a02); _mm256_store_ps(dst[0] + 24, a03);
  _mm256_store_ps(dst[1] + 0, a10); _mm256_store_ps(dst[1] + 8, a11); _mm256_store_ps(dst[1] + 16, a12); _mm256_store_ps(dst[1] + 24, a13);
}

static inline void PairProjPacked32(const float* __restrict Wp32, const float* __restrict Wm32,
                                    int out, int hdim, const float* __restrict xp, const float* __restrict xm,
                                    int Nw32, int Np, float* __restrict a, float* __restrict b) noexcept {
  for (int c = 0; c < Nw32; c += 32) {
    const float* pp = Wp32; const float* pm = Wm32;
    int o = 0;
    for (; o + 3 <= out && (out - o != 4); o += 3) {
      alignas(64) float tp[3][32], tm[3][32];
      Tile3x4PackedAvx2(pp, hdim, xp, c, Np, tp); pp += size_t(3) * size_t(hdim);
      Tile3x4PackedAvx2(pm, hdim, xm, c, Np, tm); pm += size_t(3) * size_t(hdim);
      for (int r = 0; r < 3; ++r) {
        float* ao = a + size_t(o + r) * size_t(Np) + c; float* bo = b + size_t(o + r) * size_t(Np) + c;
        for (int v = 0; v < 32; v += 8) {
          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);
          _mm256_store_ps(ao + v, _mm256_add_ps(p, q)); _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
        }
      }
    }
    for (; o + 2 <= out; o += 2) {
      alignas(64) float tp[2][32], tm[2][32];
      Tile2x4PackedAvx2(pp, hdim, xp, c, Np, tp); pp += size_t(2) * size_t(hdim);
      Tile2x4PackedAvx2(pm, hdim, xm, c, Np, tm); pm += size_t(2) * size_t(hdim);
      for (int r = 0; r < 2; ++r) {
        float* ao = a + size_t(o + r) * size_t(Np) + c; float* bo = b + size_t(o + r) * size_t(Np) + c;
        for (int v = 0; v < 32; v += 8) {
          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);
          _mm256_store_ps(ao + v, _mm256_add_ps(p, q)); _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));
        }
      }
    }
  }
}

struct WeightBank {
  int n_payload_bytes = 0, n_disk_bytes = 0;
  float dt = kDtPde, eta_min = 0.20f, eta_max = 0.85f, ls2_cap = kLs2Cap, huber_a = kHuberA;
  int K_pde = kDefaultKPde, Kw_pde = kDefaultKwPde;
  int K_2a = kDefaultK2a, K_2b = kDefaultK2b, Kw_2a = kDefaultKw2a, Kw_2b = kDefaultKw2b;
  std::vector<std::vector<float>> raw;
  std::vector<float> Wc, Ast, bsp, hvec, om, gam;
  std::vector<float> on_Wpp32, on_Wpm32, on_Wmp32, on_Wmm32;
  std::vector<float> on_WppT32, on_WpmT32, on_WmpT32, on_WmmT32;
  std::vector<float> on_bocc, on_bdiff, on_bsgn, on_al4;
  std::vector<float> st_Wpp32, st_Wpm32, st_Wmp32, st_Wmm32, st_bpp;
  VnniMatI8 st_Wpp_v, st_Wpm_v, st_Wmp_v, st_Wmm_v;
  struct StagePacked {
    std::vector<float> alpha, g1, dw_pp, dw_pm, dw_mp, dw_mm, dr_mp_e, dr_mm_e, dr_mp_o, dr_mm_o;
    std::vector<float> dw2_pp, dw2_pm, dw2_mp, dw2_mm;
    std::vector<float> pw_pp_s32, pw_pm_s32, pw_mp_s32, pw_mm_s32;
    std::vector<float> g3, Wqkv_p32, Wqkv_m32, Woe_pp_s32, Woe_pm_s32, yk_b, yk_xi;
    std::vector<float> g2, se_W1pp, se_W2pp, se_bpp, se_W1pm, se_W2pm;
    std::vector<float> Wge_p32, Wge_m32, Wue_p32, Wue_m32, cb_ce, Wde_pp_s32, Wde_pm_s32;
    std::vector<float> Wgo_p32, Wgo_m32, Wuo_p32, Wuo_m32, cb_co, Wdo_mp_s32, Wdo_mm_s32;
    std::vector<float> Wue_p4_p32, Wue_p4_m32, Wge_p4_p32, Wge_p4_m32;
    std::vector<float> Wuo_p4_p32, Wuo_p4_m32, Wgo_p4_p32, Wgo_p4_m32;
    std::vector<float> ak_e, ak_o;
    std::vector<float> oo_W1_p32, oo_W1_m32, oo_W2_p32, oo_W2_m32, oo_Wpp_s32, oo_Wpm_s32;
    std::vector<float> skip_u_gate, skip_u_in32, skip_u_out32;
  };
  std::vector<StagePacked> stages;
  std::vector<float> skip_u_one_m_beta, skip_u_beta_scale;
  std::vector<float> gf, h_wv, h_wm, p_w, p_U, p_V;
  float h_bv = 0.0f, h_bm = 0.0f, p_b = 0.0f;

  bool LoadPdec1(const char* path, char* err_buf = nullptr, size_t err_cap = 0u) noexcept {
    std::vector<uint8_t> buf;
    if (!ReadFileBytesNoexcept(path, buf, err_buf, err_cap)) return false;
    if (buf.size() < 64u || std::memcmp(buf.data(), "PDEC1\0\0\0", 8u) != 0) {
      SetErrBuf(err_buf, err_cap, "spinor_v3_avx2: bad PDEC1 magic"); return false;
    }
    n_disk_bytes = int(buf.size());
    uint32_t ver = 0u, ncfg = 0u;
    std::memcpy(&ver, buf.data() + 8u, 4u); std::memcpy(&ncfg, buf.data() + 12u, 4u);
    if (ver != 4u || ncfg < 38u || buf.size() < 16u + size_t(ncfg) * 4u + 32u) {
      SetErrBuf(err_buf, err_cap, "spinor_v3_avx2: unsupported PDEC1 ver/ncfg"); return false;
    }
    std::vector<int32_t> iv(ncfg);
    std::memcpy(iv.data(), buf.data() + 16u, size_t(ncfg) * 4u);
    float fc[8]; std::memcpy(fc, buf.data() + 16u + size_t(ncfg) * 4u, 32u);
    K_pde = iv[1]; Kw_pde = iv[2];
    if (ncfg > 54u) { K_2a = iv[51]; K_2b = iv[52]; Kw_2a = iv[53]; Kw_2b = iv[54]; }
    const int nf4_g = (ncfg > 48u && iv[48] > 0) ? iv[48] : 32;
    const int nf3_g = (ncfg > 55u && iv[55] > 0) ? iv[55] : 16;
    const int nf3_mode = (ncfg > 56u && iv[56] > 0) ? iv[56] : (kDefaultNf3U8 ? 2 : 1);
    dt = fc[0]; eta_min = fc[1]; eta_max = fc[2];
    ls2_cap = (fc[3] > 0.0f) ? fc[3] : kLs2Cap;
    huber_a = (fc[4] > 0.0f) ? fc[4] : kHuberA;
    size_t off = 16u + size_t(ncfg) * 4u + 32u;
    n_payload_bytes = 0;
)";
  os << "    raw.resize(" << live_weights.size() << "u);\n"
     << "    auto read_t = [&](size_t idx, size_t expect_n) noexcept -> bool {\n"
     << "      if (off + 12u > buf.size()) { SetErrBuf(err_buf, err_cap, \"spinor_v3_avx2: truncated PDEC1 tensor header\"); return false; }\n"
     << "      uint32_t kind = 0u, rows = 0u, cols = 0u;\n"
     << "      std::memcpy(&kind, buf.data() + off, 4u); off += 4u;\n"
     << "      std::memcpy(&rows, buf.data() + off, 4u); off += 4u;\n"
     << "      std::memcpy(&cols, buf.data() + off, 4u); off += 4u;\n"
     << "      const size_t n = size_t(rows) * size_t(cols);\n"
     << "      if (n != expect_n) { SetErrBuf(err_buf, err_cap, \"spinor_v3_avx2: PDEC1 tensor size mismatch\"); return false; }\n"
     << "      raw[idx].resize(n);\n"
     << "      if (kind == 0u) {\n"
     << "        if (off + n * 4u > buf.size()) return false;\n"
     << "        std::memcpy(raw[idx].data(), buf.data() + off, n * 4u); off += n * 4u; n_payload_bytes += int(n * 4u);\n"
     << "      } else if (kind == 2u) {\n"
     << "        if (off + n * 2u > buf.size()) return false;\n"
     << "        const uint16_t* hp = reinterpret_cast<const uint16_t*>(buf.data() + off);\n"
     << "        for (size_t i = 0u; i < n; ++i) raw[idx][i] = Fp16BitsToF32(hp[i]);\n"
     << "        off += n * 2u; n_payload_bytes += int(n * 2u);\n"
     << "      } else if (kind == 1u) {\n"
     << "        if (off + size_t(rows) * 2u + n > buf.size()) return false;\n"
     << "        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += size_t(rows) * 2u;\n"
     << "        const int8_t* qp = reinterpret_cast<const int8_t*>(buf.data() + off); off += n;\n"
     << "        std::vector<float> rsc(rows);\n"
     << "        for (uint32_t r = 0u; r < rows; ++r) {\n"
     << "          const float s = Fp16BitsToF32(sh[r]);\n"
     << "          rsc[r] = s;\n"
     << "          for (uint32_t c = 0u; c < cols; ++c) raw[idx][size_t(r) * cols + c] = float(qp[size_t(r) * cols + c]) * s;\n"
     << "        }\n"
     << "        if (idx == " << w_idx_map.at("st_Wpp") << "u) st_Wpp_v.BuildFromRowI8(qp, rsc.data(), int(rows), int(cols));\n"
     << "        else if (idx == " << w_idx_map.at("st_Wpm") << "u) st_Wpm_v.BuildFromRowI8(qp, rsc.data(), int(rows), int(cols));\n"
     << "        else if (idx == " << w_idx_map.at("st_Wmp") << "u) st_Wmp_v.BuildFromRowI8(qp, rsc.data(), int(rows), int(cols));\n"
     << "        else if (idx == " << w_idx_map.at("st_Wmm") << "u) st_Wmm_v.BuildFromRowI8(qp, rsc.data(), int(rows), int(cols));\n"
     << "        n_payload_bytes += int(size_t(rows) * 2u + n);\n"
     << "      } else if (kind == 3u) {\n"
     << "        const size_t g = size_t(nf4_g), ng = (n + g - 1u) / g, nb = (n + 1u) / 2u;\n"
     << "        if (off + ng * 2u + nb > buf.size()) return false;\n"
     << "        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += ng * 2u;\n"
     << "        const uint8_t* pk = buf.data() + off; off += nb;\n"
     << "        DequantNf4Group(sh, pk, n, g, " << nf4_lut_sym << ", raw[idx].data());\n"
     << "        n_payload_bytes += int(ng * 2u + nb);\n"
     << "      } else if (kind == 4u) {\n"
     << "        const size_t g = size_t(nf3_g), ng = (n + g - 1u) / g, nb = (3u * n + 7u) / 8u;\n"
     << "        if (nf3_mode == 2) {\n"
     << "          if (off + 2u + ng + nb > buf.size()) return false;\n"
     << "          uint16_t sm = 0u; std::memcpy(&sm, buf.data() + off, 2u); off += 2u;\n"
     << "          const uint8_t* su = buf.data() + off; off += ng;\n"
     << "          const uint8_t* pk = buf.data() + off; off += nb;\n"
     << "          DequantNf3GroupU8(sm, su, pk, n, g, " << nf3_lut_sym << ", raw[idx].data());\n"
     << "          n_payload_bytes += int(2u + ng + nb);\n"
     << "        } else {\n"
     << "          if (off + ng * 2u + nb > buf.size()) return false;\n"
     << "          const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += ng * 2u;\n"
     << "          const uint8_t* pk = buf.data() + off; off += nb;\n"
     << "          DequantNf3Group(sh, pk, n, g, " << nf3_lut_sym << ", raw[idx].data());\n"
     << "          n_payload_bytes += int(ng * 2u + nb);\n"
     << "        }\n"
     << "      } else if (kind == 5u) {\n"
     << "        const size_t g = size_t(nf3_g), ng = (n + g - 1u) / g, nb = (3u * n + 7u) / 8u;\n"
     << "        if (off + 2u + ng + nb > buf.size()) return false;\n"
     << "        uint16_t sm = 0u; std::memcpy(&sm, buf.data() + off, 2u); off += 2u;\n"
     << "        const uint8_t* su = buf.data() + off; off += ng;\n"
     << "        const uint8_t* pk = buf.data() + off; off += nb;\n"
     << "        DequantNf3GroupU8(sm, su, pk, n, g, " << nf3_lut_sym << ", raw[idx].data());\n"
     << "        n_payload_bytes += int(2u + ng + nb);\n"
     << "      } else {\n"
     << "        SetErrBuf(err_buf, err_cap, \"spinor_v3_avx2: unknown PDEC1 tensor kind\"); return false;\n"
     << "      }\n"
     << "      return true;\n"
     << "    };\n";

  for (size_t idx = 0u; idx < live_weights.size(); ++idx) {
    const auto& w = live_weights[idx];
    const size_t nel = size_t(w.rows) * size_t(w.cols);
    os << "    if (!read_t(" << idx << "u, " << nel << "u)) return false;  // "
       << w.name << " [" << w.rows << "x" << w.cols << "] " << QuantFormatName(w.quant) << "\n";
  }
  os << "    if (off != buf.size()) { SetErrBuf(err_buf, err_cap, \"spinor_v3_avx2: trailing bytes in PDEC1\"); return false; }\n"
     << "    AssembleDerived();\n"
     << "    return true;\n"
     << "  }\n\n"
     << "  bool LoadPdec1(const std::string& path, char* err_buf = nullptr, size_t err_cap = 0u) noexcept {\n"
     << "    return LoadPdec1(path.c_str(), err_buf, err_cap);\n"
     << "  }\n\n"
     << " private:\n"
     << "  void AssembleDerived() noexcept {\n";

  os << R"(    const auto Qir = BuildSpinIrrepQ(kHs);
    std::vector<double> sg(kD, 1.0), Rs(size_t(kD) * kD, 0.0);
    for (int a = 0; a < kHs; ++a) { sg[3*a] = -1.0; sg[3*a+1] = -1.0; }
    for (int k = 0; k < kP; ++k) {
      int a = 2*k, b = 2*k+1;
      Rs[size_t(3*a+0)*kD + 3*b+1] = 1.0; Rs[size_t(3*a+1)*kD + 3*b+0] = 1.0; Rs[size_t(3*a+2)*kD + 3*b+2] = -1.0;
      Rs[size_t(3*b+0)*kD + 3*a+1] = 1.0; Rs[size_t(3*b+1)*kD + 3*a+0] = 1.0; Rs[size_t(3*b+2)*kD + 3*a+2] = -1.0;
    }
    auto qtmq = [&](const std::vector<double>& M) {
      std::vector<double> T(size_t(kD)*kD, 0.0), O(size_t(kD)*kD, 0.0);
      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) { double m = M[size_t(i)*kD+k]; if (m!=0.0) for (int j = 0; j < kD; ++j) T[size_t(i)*kD+j] += m * Qir[size_t(k)*kD+j]; }
      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) { double q = Qir[size_t(k)*kD+i]; if (q!=0.0) for (int j = 0; j < kD; ++j) O[size_t(i)*kD+j] += q * T[size_t(k)*kD+j]; }
      return O;
    };
    auto ps = [&](const std::vector<double>& M) {
      std::vector<double> T(size_t(kD)*kD, 0.0), O(size_t(kD)*kD, 0.0);
      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) { double m = M[size_t(i)*kD+k]; if (m!=0.0) for (int j = 0; j < kD; ++j) T[size_t(i)*kD+j] += m * Rs[size_t(k)*kD+j]; }
      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) { double r = Rs[size_t(i)*kD+k]; if (r!=0.0) for (int j = 0; j < kD; ++j) O[size_t(i)*kD+j] += r * T[size_t(k)*kD+j]; }
      return O;
    };
    auto unpack_sym = [&](const std::vector<float>& v, int n, int r0, int c0, std::vector<double>& M) {
      int idx = 0; for (int r = 0; r < n; ++r) for (int c = r; c < n; ++c) { double val = v[size_t(idx++)]; M[size_t(r0+r)*kD+(c0+c)] = val; M[size_t(r0+c)*kD+(c0+r)] = val; }
    };
    auto asm_c2 = [&](const std::vector<float>& e, const std::vector<float>& o) {
      std::vector<double> M(size_t(kD)*kD, 0.0); unpack_sym(e, 2*kP, 0, 0, M); unpack_sym(o, 4*kP, 2*kP, 2*kP, M); return qtmq(M);
    };
    auto asm_c2s = [&](const std::vector<float>& pp, const std::vector<float>& pm, const std::vector<float>& mp, const std::vector<float>& mm) {
      std::vector<double> M(size_t(kD)*kD, 0.0); unpack_sym(pp, kP, 0, 0, M); unpack_sym(pm, kP, kP, kP, M); unpack_sym(mp, 2*kP, 2*kP, 2*kP, M); unpack_sym(mm, 2*kP, 4*kP, 4*kP, M); return qtmq(M);
    };
    auto asm_dm = [&](const std::vector<float>& Kraw, bool sig_odd) {
      std::vector<double> M(size_t(kD)*kD, 0.0);
      for (int r = 0; r < kP; ++r) for (int c = 0; c < 2*kP; ++c) {
        double v0 = Kraw[size_t(r)*(2*kP)+c], v1 = Kraw[size_t(kP+r)*(2*kP)+c];
        int c0 = sig_odd ? (4*kP + c) : (2*kP + c), c1 = sig_odd ? (2*kP + c) : (4*kP + c);
        M[size_t(r)*kD + c0] = v0; M[size_t(c0)*kD + r] = -v0;
        M[size_t(kP+r)*kD + c1] = v1; M[size_t(c1)*kD + (kP+r)] = -v1;
      }
      return qtmq(M);
    };
)";
  os << "    auto SA = asm_c2(raw[" << w_idx_map.at("pde_SA_EE") << "], raw[" << w_idx_map.at("pde_SA_OO") << "]);\n"
     << "    auto SB = asm_c2s(raw[" << w_idx_map.at("pde_SB_pp") << "], raw[" << w_idx_map.at("pde_SB_pm") << "], raw[" << w_idx_map.at("pde_SB_mp") << "], raw[" << w_idx_map.at("pde_SB_mm") << "]);\n"
     << "    auto SC = asm_c2s(raw[" << w_idx_map.at("pde_SC_pp") << "], raw[" << w_idx_map.at("pde_SC_pm") << "], raw[" << w_idx_map.at("pde_SC_mp") << "], raw[" << w_idx_map.at("pde_SC_mm") << "]);\n"
     << "    auto SD = asm_c2(raw[" << w_idx_map.at("pde_SD_EE") << "], raw[" << w_idx_map.at("pde_SD_OO") << "]);\n"
     << "    auto AR1 = asm_dm(raw[" << w_idx_map.at("pde_dm_r1") << "], false), BB2 = asm_dm(raw[" << w_idx_map.at("pde_dm_b2") << "], true);\n"
     << "    auto addM = [](const std::vector<double>& A, const std::vector<double>& B) { std::vector<double> R(A.size()); for (size_t i=0;i<A.size();++i) R[i]=A[i]+B[i]; return R; };\n"
     << "    std::vector<double> W6[6] = { addM(SA, AR1), addM(ps(SA), AR1), SB, SC, addM(SD, BB2), addM(ps(SD), BB2) };\n"
     << "    Wc.assign(size_t(kD) * size_t(12 * kD), 0.0f);\n"
     << "    for (int p = 0; p < 6; ++p) for (int i = 0; i < kD; ++i) for (int j = 0; j < kD; ++j) {\n"
     << "      Wc[size_t(i)*(12*kD) + p*kD + j] = float(W6[p][size_t(i)*kD + j]);\n"
     << "      Wc[size_t(i)*(12*kD) + (6+p)*kD + j] = float(W6[p][size_t(j)*kD + i]);\n"
     << "    }\n"
     << "    auto Am = asm_c2(raw[" << w_idx_map.at("pde_Am_EE") << "], raw[" << w_idx_map.at("pde_Am_OO") << "]);\n"
     << "    auto Ao = ps(Am);\n"
     << "    auto Ae = asm_c2s(raw[" << w_idx_map.at("pde_Ae_pp") << "], raw[" << w_idx_map.at("pde_Ae_pm") << "], raw[" << w_idx_map.at("pde_Ae_mp") << "], raw[" << w_idx_map.at("pde_Ae_mm") << "]);\n"
     << "    Ast.resize(size_t(3 * kD) * kD);\n"
     << "    for (int i = 0; i < kD*kD; ++i) { Ast[i]=float(Am[i]); Ast[kD*kD+i]=float(Ao[i]); Ast[2*kD*kD+i]=float(Ae[i]); }\n"
     << "    bsp.assign(size_t(4) * kD, 0.0f); std::vector<double> Tv(kD, 0.0);\n"
     << "    const auto& bT = raw[" << w_idx_map.at("pde_bT") << "];\n"
     << "    for (int a = 0; a < kHs; ++a) {\n"
     << "      double x = bT[3*a], y = bT[3*a+1], z = bT[3*a+2], iv = 1.0 / std::sqrt(x*x + y*y + z*z + 1e-12);\n"
     << "      Tv[3*a]=x*iv; Tv[3*a+1]=y*iv; Tv[3*a+2]=z*iv;\n"
     << "    }\n"
     << "    for (int i = 0; i < kD; ++i) {\n"
     << "      bsp[0*kD+i]=float(Tv[i]); bsp[1*kD+i]=float(sg[i]*Tv[i]);\n"
     << "      double li = 0.0; for (int j = 0; j < kD; ++j) li += Rs[size_t(i)*kD+j] * Tv[j];\n"
     << "      bsp[2*kD+i]=float(li); bsp[3*kD+i]=float(sg[i]*li);\n"
     << "    }\n"
     << "    hvec.assign(kD, 0.0f); om.resize(kHs); gam.resize(kHs);\n"
     << "    for (int k = 0; k < kP; ++k) {\n"
     << "      hvec[3*(2*k)+2] = raw[" << w_idx_map.at("pde_hz") << "][k]; hvec[3*(2*k+1)+2] = raw[" << w_idx_map.at("pde_hz") << "][k];\n"
     << "      om[2*k] = om[2*k+1] = raw[" << w_idx_map.at("pde_om") << "][k];\n"
     << "      gam[2*k] = gam[2*k+1] = float(Softplus64(raw[" << w_idx_map.at("pde_gam") << "][k]) + 1e-4);\n"
     << "    }\n"
     << "    auto tr_pack = [](const std::vector<float>& W, int r, int c, std::vector<float>& WT32) {\n"
     << "      std::vector<float> WT(size_t(r)*c); for (int i=0;i<r;++i) for (int j=0;j<c;++j) WT[size_t(j)*r+i]=W[size_t(i)*c+j];\n"
     << "      PackMat32(WT.data(), c, r, WT32);\n"
     << "    };\n"
     << "    PackMat32(raw[" << w_idx_map.at("on_Wpp") << "].data(), kMOn, kP, on_Wpp32);   tr_pack(raw[" << w_idx_map.at("on_Wpp") << "], kMOn, kP, on_WppT32);\n"
     << "    PackMat32(raw[" << w_idx_map.at("on_Wpm") << "].data(), kMOn, kP, on_Wpm32);   tr_pack(raw[" << w_idx_map.at("on_Wpm") << "], kMOn, kP, on_WpmT32);\n"
     << "    PackMat32(raw[" << w_idx_map.at("on_Wmp") << "].data(), kMOn, 2*kP, on_Wmp32); tr_pack(raw[" << w_idx_map.at("on_Wmp") << "], kMOn, 2*kP, on_WmpT32);\n"
     << "    PackMat32(raw[" << w_idx_map.at("on_Wmm") << "].data(), kMOn, 2*kP, on_Wmm32); tr_pack(raw[" << w_idx_map.at("on_Wmm") << "], kMOn, 2*kP, on_WmmT32);\n"
     << "    on_bocc = raw[" << w_idx_map.at("on_bocc") << "]; on_bsgn = raw[" << w_idx_map.at("on_bsgn") << "];\n"
     << "    on_bdiff.resize(kMOn); on_al4.resize(kMOn);\n"
     << "    for (int m = 0; m < kMOn; ++m) { on_bdiff[m] = raw[" << w_idx_map.at("on_bemp") << "][m] - on_bocc[m]; on_al4[m] = 0.25f * raw[" << w_idx_map.at("on_al") << "][m]; }\n"
     << "    PackMat32(raw[" << w_idx_map.at("st_Wpp") << "].data(), kDeH, kFpp, st_Wpp32); st_bpp = raw[" << w_idx_map.at("st_bpp") << "];\n"
     << "    PackMat32(raw[" << w_idx_map.at("st_Wpm") << "].data(), kDeH, kFpm, st_Wpm32);\n"
     << "    PackMat32(raw[" << w_idx_map.at("st_Wmp") << "].data(), kDoH, kFmp, st_Wmp32);\n"
     << "    PackMat32(raw[" << w_idx_map.at("st_Wmm") << "].data(), kDoH, kFmm, st_Wmm32);\n"
     << "    auto scale_pack = [](const std::vector<float>& W, int out, int in, const float* ls, std::vector<float>& dst32) {\n"
     << "      std::vector<float> Ws(size_t(out)*in);\n"
     << "      for (int o = 0; o < out; ++o) for (int k = 0; k < in; ++k) Ws[size_t(o)*in+k] = W[size_t(o)*in+k] * ls[o];\n"
     << "      PackMat32(Ws.data(), out, in, dst32);\n"
     << "    };\n"
     << "    auto pack_phi4_T = [](const std::vector<float>& W_half, int hid, int out_d, const float* ls, const std::vector<float>& kap4, std::vector<float>& dst32) {\n"
     << "      std::vector<float> WT(size_t(out_d)*hid);\n"
     << "      for (int d = 0; d < out_d; ++d) for (int m = 0; m < hid; ++m) WT[size_t(d)*hid+m] = -ls[d] * W_half[size_t(m)*out_d+d] * kap4[m];\n"
     << "      PackMat32(WT.data(), out_d, hid, dst32);\n"
     << "    };\n"
     << "    stages.resize(kNumStages);\n";

  for (int st = 0; st < n_stages; ++st) {
    const std::string p = "s" + std::to_string(st) + "_";
    os << "    { auto& s = stages[" << st << "];\n"
       << "      std::vector<double> dt_c(kDtot);\n"
       << "      s.alpha.resize(kDtot);\n"
       << "      for (int c = 0; c < kDtot; ++c) {\n"
       << "        s.alpha[c] = float(double(eta_min) + double(eta_max - eta_min) * Sigmoid64(raw[" << w_idx_map.at(p + "cat_eta") << "][c]));\n"
       << "        dt_c[c] = 1.25 * Sigmoid64(raw[" << w_idx_map.at(p + "cat_dtc") << "][c]);\n"
       << "      }\n"
       << "      std::vector<float> s1(kDtot), s3(kDe), s2(kDtot);\n"
       << "      for (int c = 0; c < kDtot; ++c) s1[c] = float(dt_c[c] * std::tanh(double(raw[" << w_idx_map.at(p + "ls1") << "][c])));\n"
       << "      for (int c = 0; c < kDe; ++c)   s3[c] = float(dt_c[c] * std::tanh(double(raw[" << w_idx_map.at(p + "ls3") << "][c])));\n"
       << "      for (int c = 0; c < kDtot; ++c) s2[c] = float(double(ls2_cap) * std::tanh((dt_c[c] * double(raw[" << w_idx_map.at(p + "ls2") << "][c])) / double(ls2_cap)));\n"
       << "      s.g1 = raw[" << w_idx_map.at(p + "cat_g1") << "];\n"
       << "      s.dw_pp = raw[" << w_idx_map.at(p + "dw_pp") << "]; s.dw_pm = raw[" << w_idx_map.at(p + "dw_pm") << "];\n"
       << "      s.dw_mp = raw[" << w_idx_map.at(p + "dw_mp") << "]; s.dw_mm = raw[" << w_idx_map.at(p + "dw_mm") << "];\n"
       << "      s.dr_mp_e = raw[" << w_idx_map.at(p + "dr_mp_e") << "]; s.dr_mm_e = raw[" << w_idx_map.at(p + "dr_mm_e") << "];\n"
       << "      s.dr_mp_o = raw[" << w_idx_map.at(p + "dr_mp_o") << "]; s.dr_mm_o = raw[" << w_idx_map.at(p + "dr_mm_o") << "];\n";
    if (has_r2) {
      os << "      s.dw2_pp = raw[" << w_idx_map.at(p + "dw2_pp") << "]; s.dw2_pm = raw[" << w_idx_map.at(p + "dw2_pm") << "];\n"
         << "      s.dw2_mp = raw[" << w_idx_map.at(p + "dw2_mp") << "]; s.dw2_mm = raw[" << w_idx_map.at(p + "dw2_mm") << "];\n";
    }
    os << "      auto pw_pp = raw[" << w_idx_map.at(p + "pw_pp") << "], pw_pm = raw[" << w_idx_map.at(p + "pw_pm") << "];\n"
       << "      auto pw_mp = raw[" << w_idx_map.at(p + "pw_mp") << "], pw_mm = raw[" << w_idx_map.at(p + "pw_mm") << "];\n"
       << "      const auto& pwd = raw[" << w_idx_map.at(p + "pw_diag") << "];\n"
       << "      for (int c = 0; c < kDeH; ++c) { pw_pp[size_t(c)*kInPwE+c] += pwd[c]; pw_pm[size_t(c)*kInPwE+c] += pwd[kDeH+c]; }\n"
       << "      for (int c = 0; c < kDoH; ++c) { pw_mp[size_t(c)*kInPwO+c] += pwd[kDe+c]; pw_mm[size_t(c)*kInPwO+c] += pwd[kDe+kDoH+c]; }\n"
       << "      scale_pack(pw_pp, kDeH, kInPwE, s1.data(),             s.pw_pp_s32);\n"
       << "      scale_pack(pw_pm, kDeH, kInPwE, s1.data() + kDeH,      s.pw_pm_s32);\n"
       << "      scale_pack(pw_mp, kDoH, kInPwO, s1.data() + kDe,       s.pw_mp_s32);\n"
       << "      scale_pack(pw_mm, kDoH, kInPwO, s1.data() + kDe+kDoH,  s.pw_mm_s32);\n"
       << "      s.g3 = raw[" << w_idx_map.at(p + "cat_g3") << "]; s.yk_b = raw[" << w_idx_map.at(p + "att_yk_b") << "]; s.yk_xi = raw[" << w_idx_map.at(p + "att_yk_xi") << "];\n"
       << "      std::vector<float> qp, qm, kp, km, vp, vm, qkvp, qkvm;\n"
       << "      SplitPairW(raw[" << w_idx_map.at(p + "att_Wq") << "],  kHp*kDh,  kDeH, 1.0f / std::sqrt(float(kDh)), qp, qm);\n"
       << "      SplitPairW(raw[" << w_idx_map.at(p + "att_Wk") << "],  kHp*kDh,  kDeH, 1.0f, kp, km);\n"
       << "      SplitPairW(raw[" << w_idx_map.at(p + "att_Wve") << "], kHp*kDve, kDeH, 1.0f, vp, vm);\n"
       << "      qkvp.insert(qkvp.end(), qp.begin(), qp.end()); qkvp.insert(qkvp.end(), kp.begin(), kp.end()); qkvp.insert(qkvp.end(), vp.begin(), vp.end());\n"
       << "      qkvm.insert(qkvm.end(), qm.begin(), qm.end()); qkvm.insert(qkvm.end(), km.begin(), km.end()); qkvm.insert(qkvm.end(), vm.begin(), vm.end());\n"
       << "      PackMat32(qkvp.data(), kHp*(2*kDh+kDve), kDeH, s.Wqkv_p32);\n"
       << "      PackMat32(qkvm.data(), kHp*(2*kDh+kDve), kDeH, s.Wqkv_m32);\n"
       << "      scale_pack(raw[" << w_idx_map.at(p + "att_Woe_pp") << "], kDeH, kHp*kDve, s3.data(),        s.Woe_pp_s32);\n"
       << "      scale_pack(raw[" << w_idx_map.at(p + "att_Woe_pm") << "], kDeH, kHp*kDve, s3.data() + kDeH, s.Woe_pm_s32);\n"
       << "      s.g2 = raw[" << w_idx_map.at(p + "cat_g2") << "]; s.se_W1pp = raw[" << w_idx_map.at(p + "se_W1pp") << "]; s.se_W2pp = raw[" << w_idx_map.at(p + "se_W2pp") << "];\n"
       << "      s.se_bpp = raw[" << w_idx_map.at(p + "se_bpp") << "]; s.se_W1pm = raw[" << w_idx_map.at(p + "se_W1pm") << "]; s.se_W2pm = raw[" << w_idx_map.at(p + "se_W2pm") << "];\n"
       << "      std::vector<float> wgep, wgem, wuep, wuem, wgop, wgom, wuop, wuom;\n"
       << "      SplitPairW(raw[" << w_idx_map.at(p + "cb_Wge") << "], kMe, kDeH, 1.0f, wgep, wgem);\n"
       << "      SplitPairW(raw[" << w_idx_map.at(p + "cb_Wue") << "], kMe, kDeH, 1.0f, wuep, wuem);\n"
       << "      SplitPairW(raw[" << w_idx_map.at(p + "cb_Wgo") << "], kMo, kDeH, 1.0f, wgop, wgom);\n"
       << "      SplitPairW(raw[" << w_idx_map.at(p + "cb_Wuo") << "], kMo, kDoH, 1.0f, wuop, wuom);\n"
       << "      PackMat32(wgep.data(), kMe, kDeH, s.Wge_p32); PackMat32(wgem.data(), kMe, kDeH, s.Wge_m32);\n"
       << "      PackMat32(wuep.data(), kMe, kDeH, s.Wue_p32); PackMat32(wuem.data(), kMe, kDeH, s.Wue_m32);\n"
       << "      PackMat32(wgop.data(), kMo, kDeH, s.Wgo_p32); PackMat32(wgom.data(), kMo, kDeH, s.Wgo_m32);\n"
       << "      PackMat32(wuop.data(), kMo, kDoH, s.Wuo_p32); PackMat32(wuom.data(), kMo, kDoH, s.Wuo_m32);\n"
       << "      s.cb_ce = raw[" << w_idx_map.at(p + "cb_ce") << "]; s.cb_co = raw[" << w_idx_map.at(p + "cb_co") << "];\n"
       << "      scale_pack(raw[" << w_idx_map.at(p + "cb_Wde_pp") << "], kDeH, kMe, s2.data(),            s.Wde_pp_s32);\n"
       << "      scale_pack(raw[" << w_idx_map.at(p + "cb_Wde_pm") << "], kDeH, kMe, s2.data() + kDeH,     s.Wde_pm_s32);\n"
       << "      scale_pack(raw[" << w_idx_map.at(p + "cb_Wdo_mp") << "], kDoH, kMo, s2.data() + kDe,      s.Wdo_mp_s32);\n"
       << "      scale_pack(raw[" << w_idx_map.at(p + "cb_Wdo_mm") << "], kDoH, kMo, s2.data() + kDe+kDoH, s.Wdo_mm_s32);\n"
       << "      std::vector<float> ke4(kMe), ko4(kMo); s.ak_e.resize(kMe); s.ak_o.resize(kMo);\n"
       << "      for (int m = 0; m < kMe; ++m) { double k = Softplus64(raw[" << w_idx_map.at(p + "cb_kap_e") << "][m]); ke4[m] = float(0.25*k); s.ak_e[m] = float(double(huber_a)*k); }\n"
       << "      for (int m = 0; m < kMo; ++m) { double k = Softplus64(raw[" << w_idx_map.at(p + "cb_kap_o") << "][m]); ko4[m] = float(0.25*k); s.ak_o[m] = float(double(huber_a)*k); }\n"
       << "      pack_phi4_T(wuep, kMe, kDeH, s2.data(),            ke4, s.Wue_p4_p32);\n"
       << "      pack_phi4_T(wuem, kMe, kDeH, s2.data() + kDeH,     ke4, s.Wue_p4_m32);\n"
       << "      pack_phi4_T(wgep, kMe, kDeH, s2.data(),            ke4, s.Wge_p4_p32);\n"
       << "      pack_phi4_T(wgem, kMe, kDeH, s2.data() + kDeH,     ke4, s.Wge_p4_m32);\n"
       << "      pack_phi4_T(wuop, kMo, kDoH, s2.data() + kDe,      ko4, s.Wuo_p4_p32);\n"
       << "      pack_phi4_T(wuom, kMo, kDoH, s2.data() + kDe+kDoH, ko4, s.Wuo_p4_m32);\n"
       << "      pack_phi4_T(wgop, kMo, kDeH, s2.data(),            ko4, s.Wgo_p4_p32);\n"
       << "      pack_phi4_T(wgom, kMo, kDeH, s2.data() + kDeH,     ko4, s.Wgo_p4_m32);\n"
       << "      std::vector<float> o1p, o1m, o2p, o2m;\n"
       << "      SplitPairW(raw[" << w_idx_map.at(p + "oo_W1") << "], kMoo, kDoH, 1.0f, o1p, o1m);\n"
       << "      SplitPairW(raw[" << w_idx_map.at(p + "oo_W2") << "], kMoo, kDoH, 1.0f, o2p, o2m);\n"
       << "      PackMat32(o1p.data(), kMoo, kDoH, s.oo_W1_p32); PackMat32(o1m.data(), kMoo, kDoH, s.oo_W1_m32);\n"
       << "      PackMat32(o2p.data(), kMoo, kDoH, s.oo_W2_p32); PackMat32(o2m.data(), kMoo, kDoH, s.oo_W2_m32);\n"
       << "      scale_pack(raw[" << w_idx_map.at(p + "oo_Wpp") << "], kDeH, kMoo, s2.data(),        s.oo_Wpp_s32);\n"
       << "      scale_pack(raw[" << w_idx_map.at(p + "oo_Wpm") << "], kDeH, kMoo, s2.data() + kDeH, s.oo_Wpm_s32);\n";
    if (st == 1 && has_u_skip) {
      if (has_u_skip_blend) {
        os << "      skip_u_one_m_beta.resize(kDtot); skip_u_beta_scale.resize(kDtot);\n"
           << "      for (int c = 0; c < kDtot; ++c) {\n"
           << "        const double bu = 0.5 * Sigmoid64(raw[" << w_idx_map.at("s1_skip_u_gate") << "][c]);\n"
           << "        skip_u_one_m_beta[c] = float(1.0 - bu);\n"
           << "        skip_u_beta_scale[c] = float(bu * double(raw[" << w_idx_map.at("s1_skip_u_scale") << "][c]));\n"
           << "      }\n";
      } else if (u_skip_rank > 0) {
        os << "      PackMat32(raw[" << w_idx_map.at("s1_skip_u_in") << "].data(), kUSkipRank, kDtot, s.skip_u_in32);\n"
           << "      PackMat32(raw[" << w_idx_map.at("s1_skip_u_out") << "].data(), kDtot, kUSkipRank, s.skip_u_out32);\n";
      } else {
        os << "      s.skip_u_gate = raw[" << w_idx_map.at("s1_skip_u_gate") << "];\n";
      }
    }
    os << "    }\n";
  }

  os << "    gf = raw[" << w_idx_map.at("gf") << "]; h_wv = raw[" << w_idx_map.at("h_wv") << "]; h_bv = raw[" << w_idx_map.at("h_bv") << "][0];\n"
     << "    h_wm = raw[" << w_idx_map.at("h_wm") << "]; h_bm = raw[" << w_idx_map.at("h_bm") << "][0];\n"
     << "    p_w = raw[" << w_idx_map.at("p_w") << "]; p_U = raw[" << w_idx_map.at("p_U") << "]; p_V = raw[" << w_idx_map.at("p_V") << "]; p_b = raw[" << w_idx_map.at("p_b") << "][0];\n"
     << "  }\n"
     << "};\n\n";

  os << R"(class CompiledEvaluator {
 public:
  CompiledEvaluator(const WeightBank& wb, int R = kBoardR, int C = kBoardC) noexcept
      : wb_(wb), R_(R), C_(C), N_(R * C), Nw32_((R * C + 31) & ~31),
        Np_((((R * C + 31) & ~31) & 16) ? ((R * C + 31) & ~31) : (((R * C + 31) & ~31) + 16)) {
    S_   = Alloc64(size_t(kD) * Np_); Bf_  = Alloc64(size_t(kD) * Np_); Bb_ = Alloc64(size_t(kD) * Np_);
    xs1_ = Alloc64(size_t(12 * kD) * Np_);
    qpp_ = Alloc64(size_t(kP) * Np_); qpm_ = Alloc64(size_t(kP) * Np_);
    qmp_ = Alloc64(size_t(2*kP) * Np_); qmm_ = Alloc64(size_t(2*kP) * Np_);
    on_a_ = Alloc64(size_t(4 * kMOn) * Np_); on_b_ = Alloc64(size_t(kD) * Np_);
    fpp_ = Alloc64(size_t(kFpp) * Np_); fpm_ = Alloc64(size_t(kFpm) * Np_);
    fmp_ = Alloc64(size_t(kFmp) * Np_); fmm_ = Alloc64(size_t(kFmm) * Np_);
    u_   = Alloc64(size_t(kDtot) * Np_); XA_ = Alloc64(size_t(kDtot) * Np_); XB_ = Alloc64(size_t(kDtot) * Np_);
    anchor_2b_ = Alloc64(size_t(kDtot) * Np_);
    nx_  = Alloc64(size_t(kDtot) * Np_);
    loc_e_ = Alloc64(size_t(2 * kInPwE) * Np_); loc_o_ = Alloc64(size_t(2 * kInPwO) * Np_);
    qkv_a_ = Alloc64(size_t(kHp * (2*kDh + kDve)) * Np_); qkv_b_ = Alloc64(size_t(kHp * (2*kDh + kDve)) * Np_);
    ae_a_  = Alloc64(size_t(kHp * kDve) * Np_); ae_b_ = Alloc64(size_t(kHp * kDve) * Np_);
    cb_a_  = Alloc64(size_t(std::max(kMe, kMo) * 6) * Np_);
    oo_a_  = Alloc64(size_t(kMoo * 4) * Np_);
    skip_h_ = Alloc64(size_t(std::max(1, kUSkipRank)) * Np_);
    att_sc_ = Alloc64(size_t(std::max(256, Nw32_)));
    rd_z_   = Alloc64(size_t(kZ + kPr + kDe + std::max(256, Nw32_) * 2 + kZVal));
    valid_ = (S_ && Bf_ && Bb_ && xs1_ && qpp_ && qpm_ && qmp_ && qmm_ && on_a_ && on_b_ &&
              fpp_ && fpm_ && fmp_ && fmm_ && u_ && XA_ && XB_ && anchor_2b_ && nx_ &&
              loc_e_ && loc_o_ && qkv_a_ && qkv_b_ && ae_a_ && ae_b_ && cb_a_ && oo_a_ &&
              skip_h_ && att_sc_ && rd_z_);
    if (valid_) InitGeo();
  }
  ~CompiledEvaluator() noexcept {
    Free64(S_); Free64(Bf_); Free64(Bb_); Free64(xs1_);
    Free64(qpp_); Free64(qpm_); Free64(qmp_); Free64(qmm_);
    Free64(on_a_); Free64(on_b_); Free64(fpp_); Free64(fpm_); Free64(fmp_); Free64(fmm_);
    Free64(u_); Free64(XA_); Free64(XB_); Free64(anchor_2b_); Free64(nx_);
    Free64(loc_e_); Free64(loc_o_); Free64(qkv_a_); Free64(qkv_b_);
    Free64(ae_a_); Free64(ae_b_); Free64(cb_a_); Free64(oo_a_); Free64(skip_h_);
    Free64(att_sc_); Free64(rd_z_);
  }
  CompiledEvaluator(const CompiledEvaluator&) = delete;
  CompiledEvaluator& operator=(const CompiledEvaluator&) = delete;

  bool IsValid() const noexcept { return valid_; }
  int StateFloats() const noexcept { return kPoolStateCh * N_; }

  void MapStateToOpponentFrame(const float* src, float* dst) const noexcept {
    for (int k = 0; k < kP; ++k) {
      const int a = 2*k, b = 2*k+1;
      for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {
        const int d_sq = r * C_ + c, s_sq = c * R_ + r;
        dst[size_t(3*a+0)*N_ + d_sq] =  src[size_t(3*b+1)*N_ + s_sq];
        dst[size_t(3*a+1)*N_ + d_sq] =  src[size_t(3*b+0)*N_ + s_sq];
        dst[size_t(3*a+2)*N_ + d_sq] = -src[size_t(3*b+2)*N_ + s_sq];
        dst[size_t(3*b+0)*N_ + d_sq] =  src[size_t(3*a+1)*N_ + s_sq];
        dst[size_t(3*b+1)*N_ + d_sq] =  src[size_t(3*a+0)*N_ + s_sq];
        dst[size_t(3*b+2)*N_ + d_sq] = -src[size_t(3*a+2)*N_ + s_sq];
      }
    }
    for (int ch = kD; ch < kPoolStateCh; ++ch) {
      const int loc = (ch - kD) % kDtot;
      const bool neg = (loc >= kDeH && loc < kDe) || (loc >= kDe + kDoH);
      const float* sc = src + size_t(ch) * N_; float* dc = dst + size_t(ch) * N_;
      for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {
        const float v = sc[c * R_ + r]; dc[r * C_ + c] = neg ? -v : v;
      }
    }
  }

  void Run(const uint8_t* ct, const float* init_state, int kp, int kc_a, int kc_b,
           float* logits_out, float* val_out, float* mar_out, float* out_state = nullptr) noexcept {
    if (!valid_) return;
    if (init_state) {
      for (int d = 0; d < kD; ++d) {
        std::memcpy(S_ + size_t(d)*Np_, init_state + size_t(d)*N_, sizeof(float)*N_);
        for (int sq = N_; sq < Nw32_; ++sq) S_[size_t(d)*Np_ + sq] = 0.0f;
      }
    } else {
      std::memset(S_, 0, sizeof(float) * size_t(kD) * Np_);
      for (int a = 0; a < kHs; ++a) {
        const float alt = (a & 1) ? -1.0f : 1.0f;
        float* sz = S_ + size_t(3*a + 2) * Np_;
        for (int sq = 0; sq < N_; ++sq) sz[sq] = (ct[sq] == 0) ? 1.0f : ((ct[sq] == 1) ? -1.0f : alt);
      }
    }
    for (int t = 0; t < kp; ++t) { ComputeField(ct); CayleyStep(); }
    ComputeField(ct);
    ComputeStem(ct);
    [[maybe_unused]] auto blend_anchor_2b = [&](const float* xa) noexcept {
      for (int c = 0; c < kDtot; ++c) {
        const __m256 v1 = _mm256_set1_ps(wb_.skip_u_one_m_beta[c]);
        const __m256 v2 = _mm256_set1_ps(wb_.skip_u_beta_scale[c]);
        const float* pa = xa + size_t(c) * Np_;
        const float* pu = u_ + size_t(c) * Np_;
        float* pd = anchor_2b_ + size_t(c) * Np_;
        for (int v = 0; v < Nw32_; v += 8)
          _mm256_store_ps(pd + v, _mm256_fmadd_ps(v2, _mm256_load_ps(pu + v), _mm256_mul_ps(v1, _mm256_load_ps(pa + v))));
      }
    };
    if (init_state) {
      for (int c = 0; c < kDtot; ++c) {
        std::memcpy(XA_ + size_t(c)*Np_, init_state + size_t(kD + c)*N_, sizeof(float)*N_);
        std::memcpy(XB_ + size_t(c)*Np_, init_state + size_t(kD + kDtot + c)*N_, sizeof(float)*N_);
        for (int sq = N_; sq < Nw32_; ++sq) { XA_[size_t(c)*Np_+sq] = 0.0f; XB_[size_t(c)*Np_+sq] = 0.0f; }
      }
      if constexpr (kHasUSkipBlend) {
        if (kc_a > 0) { for (int t = 0; t < kc_a; ++t) RunCatcherTick(0, XA_, u_, nullptr); }
        else { std::memcpy(XA_, u_, sizeof(float) * size_t(kDtot) * Np_); }
        blend_anchor_2b(XA_);
        for (int t = 0; t < kc_b; ++t) RunCatcherTick(1, XB_, anchor_2b_, nullptr);
      } else {
        if (kc_a > 0) {
          for (int t = 0; t < kc_a; ++t) RunCatcherTick(0, XA_, u_, nullptr);
          for (int t = 0; t < kc_b; ++t) RunCatcherTick(1, XB_, XA_, kHasUSkipAnchor ? u_ : nullptr);
        } else {
          for (int t = 0; t < kc_b; ++t) RunCatcherTick(1, XB_, u_, kHasUSkipAnchor ? u_ : nullptr);
        }
      }
    } else {
      std::memcpy(XA_, u_, sizeof(float) * size_t(kDtot) * Np_);
      for (int t = 0; t < kc_a; ++t) RunCatcherTick(0, XA_, u_, nullptr);
      if constexpr (kHasUSkipBlend) {
        blend_anchor_2b(XA_);
        std::memcpy(XB_, anchor_2b_, sizeof(float) * size_t(kDtot) * Np_);
        for (int t = 0; t < kc_b; ++t) RunCatcherTick(1, XB_, anchor_2b_, nullptr);
      } else {
        std::memcpy(XB_, XA_, sizeof(float) * size_t(kDtot) * Np_);
        for (int t = 0; t < kc_b; ++t) RunCatcherTick(1, XB_, XA_, kHasUSkipAnchor ? u_ : nullptr);
      }
    }
    if (out_state) {
      for (int d = 0; d < kD; ++d) std::memcpy(out_state + size_t(d)*N_, S_ + size_t(d)*Np_, sizeof(float)*N_);
      for (int c = 0; c < kDtot; ++c) std::memcpy(out_state + size_t(kD + c)*N_, XA_ + size_t(c)*Np_, sizeof(float)*N_);
      for (int c = 0; c < kDtot; ++c) std::memcpy(out_state + size_t(kD + kDtot + c)*N_, XB_ + size_t(c)*Np_, sizeof(float)*N_);
      if constexpr (kPoolStateCh >= kD + 3 * kDtot) {
        for (int c = 0; c < kDtot; ++c) std::memcpy(out_state + size_t(kD + 2*kDtot + c)*N_, u_ + size_t(c)*Np_, sizeof(float)*N_);
      }
    }
    RunReadout(ct, logits_out, val_out, mar_out);
  }

  void Eval(const uint8_t* ct, float* logits_out, float* val_out, float* mar_out = nullptr) noexcept {
    Run(ct, nullptr, wb_.K_pde, wb_.K_2a, wb_.K_2b, logits_out, val_out, mar_out, nullptr);
  }
)";
  os << R"(
 private:
  void InitGeo() noexcept {
    const int PR = R_ + 4, PC = C_ + 4;
    std::vector<float> bgrid(size_t(kD) * PR * PC, 0.0f);
    for (int pr = 0; pr < PR; ++pr) for (int pc = 0; pc < PC; ++pc) {
      int rr = pr - 2, cc = pc - 2, kind = -1;
      if (cc >= 0 && cc < C_ && rr < 0) kind = 0;
      else if (cc >= 0 && cc < C_ && rr >= R_) kind = 1;
      else if (rr >= 0 && rr < R_ && cc < 0) kind = 2;
      else if (rr >= 0 && rr < R_ && cc >= C_) kind = 3;
      if (kind >= 0) for (int d = 0; d < kD; ++d) bgrid[(size_t(d)*PR + pr)*PC + pc] = wb_.bsp[size_t(kind)*kD + d];
    }
    std::memset(Bb_, 0, sizeof(float) * size_t(kD) * Np_);
    for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {
      const int sq = r * C_ + c;
      float xloc[12 * kD];
      for (int h = 0; h < 6; ++h) {
        const int p1 = (r + 2 + kHalfDR[h]) * PC + (c + 2 + kHalfDC[h]);
        const int p2 = (r + 2 - kHalfDR[h]) * PC + (c + 2 - kHalfDC[h]);
        for (int d = 0; d < kD; ++d) {
          xloc[h*kD + d] = bgrid[size_t(d)*PR*PC + p1];
          xloc[(6+h)*kD + d] = bgrid[size_t(d)*PR*PC + p2];
        }
      }
      for (int i = 0; i < kD; ++i) Bb_[size_t(i)*Np_ + sq] = DotAvx2(wb_.Wc.data() + size_t(i)*(12*kD), xloc, 12*kD);
    }
    edge_pp_.assign(Np_, 0.0f); edge_pm_.assign(Np_, 0.0f); edge_mp_.assign(Np_, 0.0f); edge_mm_.assign(Np_, 0.0f);
    for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {
      const int sq = r * C_ + c;
      const float etb = (r==0||r==R_-1)?1.0f:0.0f, elr = (c==0||c==C_-1)?1.0f:0.0f;
      const float otb = float(r==0)-float(r==R_-1), olr = float(c==0)-float(c==C_-1);
      edge_pp_[sq] = etb + elr; edge_pm_[sq] = etb - elr; edge_mp_[sq] = otb + olr; edge_mm_[sq] = otb - olr;
    }
    yk_ba_.resize(kNumStages); yk_bb_.resize(kNumStages);
    for (int st = 0; st < kNumStages; ++st) {
      yk_ba_[st].assign(size_t(kHp) * N_ * N_, 0.0f); yk_bb_[st].assign(size_t(kHp) * N_ * N_, 0.0f);
      for (int h = 0; h < kHp; ++h) {
        const double bh = wb_.stages[st].yk_b[h], xi = Softplus64(wb_.stages[st].yk_xi[h]) + 0.25;
        const double tha = kLockedAxesDeg[h] * (3.14159265358979323846 / 180.0);
        const double thb = (60.0 - kLockedAxesDeg[h]) * (3.14159265358979323846 / 180.0);
        const double c2a = std::cos(2.0*tha), s2a = std::sin(2.0*tha), c2b = std::cos(2.0*thb), s2b = std::sin(2.0*thb);
        for (int i = 0; i < N_; ++i) {
          const int ri = i / C_, ci = i % C_;
          for (int j = 0; j < N_; ++j) {
            const double dr = double(ri - j / C_), dc = double(ci - j % C_);
            const double x = dc + 0.5 * dr, y = 0.8660254037844386 * dr;
            const double r2 = x*x + y*y, rr = std::sqrt(r2);
            const double env = bh * std::exp(-rr / xi);
            const double c2 = (rr > 1e-9) ? ((x*x - y*y) / r2) : 0.0;
            const double s2 = (rr > 1e-9) ? ((2.0*x*y) / r2) : 0.0;
            yk_ba_[st][(size_t(h)*N_ + i)*N_ + j] = float(env * (c2*c2a + s2*s2a));
            yk_bb_[st][(size_t(h)*N_ + i)*N_ + j] = float(env * (c2*c2b + s2*s2b));
          }
        }
      }
    }
    PackMat32(wb_.Wc.data(), kD, 12 * kD, Wc32_);
  }
)";
  os << R"(
  void ComputeField(const uint8_t* ct) noexcept {
    for (int h = 0; h < 6; ++h) {
      const int dr = kHalfDR[h], dc = kHalfDC[h];
      for (int d = 0; d < kD; ++d) {
        const float* sd = S_ + size_t(d)*Np_;
        float* d1 = xs1_ + size_t(h*kD + d)*Np_;
        float* d2 = xs1_ + size_t((6+h)*kD + d)*Np_;
        for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {
          int r1 = r + dr, c1 = c + dc, r2 = r - dr, c2 = c - dc;
          d1[r*C_+c] = (r1>=0&&r1<R_&&c1>=0&&c1<C_) ? sd[r1*C_+c1] : 0.0f;
          d2[r*C_+c] = (r2>=0&&r2<R_&&c2>=0&&c2<C_) ? sd[r2*C_+c2] : 0.0f;
        }
        for (int sq = N_; sq < Nw32_; ++sq) { d1[sq] = 0.0f; d2[sq] = 0.0f; }
      }
    }
    GemmPacked32Core<false, false, true, false>(Wc32_.data(), kD, 12*kD, xs1_, Nw32_, Np_, Bf_, Np_, nullptr, Bb_);
    for (int sq = 0; sq < N_; ++sq) {
      const int t = int(ct[sq]);
      const float* A = wb_.Ast.data() + size_t(t)*kD*kD;
      const float hs_s = (t == 0) ? 1.0f : ((t == 1) ? -1.0f : 0.0f);
      float sloc[kD]; for (int j = 0; j < kD; ++j) sloc[j] = S_[size_t(j)*Np_ + sq];
      for (int i = 0; i < kD; ++i) Bf_[size_t(i)*Np_ + sq] += DotAvx2(A + size_t(i)*kD, sloc, kD) + wb_.hvec[i] * hs_s;
    }
    for (int k = 0; k < kP; ++k) {
      const int a = 2*k, b = 2*k+1;
      const float *sxa = S_+size_t(3*a)*Np_, *sya = sxa+Np_, *sza = sya+Np_;
      const float *sxb = S_+size_t(3*b)*Np_, *syb = sxb+Np_, *szb = syb+Np_;
      float *pp = qpp_+size_t(k)*Np_, *pm = qpm_+size_t(k)*Np_;
      float *mp0 = qmp_+size_t(2*k)*Np_, *mp1 = mp0+Np_, *mm0 = qmm_+size_t(2*k)*Np_, *mm1 = mm0+Np_;
      for (int sq = 0; sq < N_; ++sq) {
        pp[sq]  = kInvSqrt2 * (sza[sq] - szb[sq]); pm[sq]  = kInvSqrt2 * (sza[sq] + szb[sq]);
        mp0[sq] = kInvSqrt2 * (sxa[sq] + syb[sq]); mp1[sq] = kInvSqrt2 * (sya[sq] + sxb[sq]);
        mm0[sq] = kInvSqrt2 * (sxa[sq] - syb[sq]); mm1[sq] = kInvSqrt2 * (sya[sq] - sxb[sq]);
      }
      for (int sq = N_; sq < Nw32_; ++sq) pp[sq]=pm[sq]=mp0[sq]=mp1[sq]=mm0[sq]=mm1[sq]=0.0f;
    }
    float *x0 = on_a_, *x1 = x0 + size_t(kMOn)*Np_, *x2 = x1 + size_t(kMOn)*Np_, *x3 = x2 + size_t(kMOn)*Np_;
    GemmPacked32Core<false, false, false, false>(wb_.on_Wpp32.data(), kMOn, kP,   qpp_, Nw32_, Np_, x0, Np_);
    GemmPacked32Core<false, false, false, false>(wb_.on_Wpm32.data(), kMOn, kP,   qpm_, Nw32_, Np_, x1, Np_);
    GemmPacked32Core<false, false, false, false>(wb_.on_Wmp32.data(), kMOn, 2*kP, qmp_, Nw32_, Np_, x2, Np_);
    GemmPacked32Core<false, false, false, false>(wb_.on_Wmm32.data(), kMOn, 2*kP, qmm_, Nw32_, Np_, x3, Np_);
    for (int m = 0; m < kMOn; ++m) {
      const float bo = wb_.on_bocc[m], bd = wb_.on_bdiff[m], bs = wb_.on_bsgn[m], al4 = wb_.on_al4[m];
      float *p0 = x0+size_t(m)*Np_, *p1 = x1+size_t(m)*Np_, *p2 = x2+size_t(m)*Np_, *p3 = x3+size_t(m)*Np_;
      for (int sq = 0; sq < N_; ++sq) {
        const float ie = (ct[sq]==2)?1.0f:0.0f, sg = (ct[sq]==0)?1.0f:((ct[sq]==1)?-1.0f:0.0f);
        const float v0 = p0[sq] + bo + bd * ie, v1 = p1[sq] + bs * sg, v2 = p2[sq], v3 = p3[sq];
        const float g0 = al4 * std::tanh(v0+v1+v2+v3), g1 = al4 * std::tanh(v0+v1-v2-v3);
        const float g2 = al4 * std::tanh(v0-v1+v2-v3), g3 = al4 * std::tanh(v0-v1-v2+v3);
        p0[sq] = (g0+g1)+(g2+g3); p1[sq] = (g0+g1)-(g2+g3); p2[sq] = (g0-g1)+(g2-g3); p3[sq] = (g0-g1)-(g2-g3);
      }
      for (int sq = N_; sq < Nw32_; ++sq) p0[sq]=p1[sq]=p2[sq]=p3[sq]=0.0f;
    }
    float *bpp = on_b_, *bpm = bpp + size_t(kP)*Np_, *bmp = bpm + size_t(kP)*Np_, *bmm = bmp + size_t(2*kP)*Np_;
    GemmPacked32Core<false, false, false, false>(wb_.on_WppT32.data(), kP,   kMOn, x0, Nw32_, Np_, bpp, Np_);
    GemmPacked32Core<false, false, false, false>(wb_.on_WpmT32.data(), kP,   kMOn, x1, Nw32_, Np_, bpm, Np_);
    GemmPacked32Core<false, false, false, false>(wb_.on_WmpT32.data(), 2*kP, kMOn, x2, Nw32_, Np_, bmp, Np_);
    GemmPacked32Core<false, false, false, false>(wb_.on_WmmT32.data(), 2*kP, kMOn, x3, Nw32_, Np_, bmm, Np_);
    for (int k = 0; k < kP; ++k) {
      const int a = 2*k, b = 2*k+1;
      for (int sq = 0; sq < N_; ++sq) {
        Bf_[size_t(3*a+0)*Np_+sq] += kInvSqrt2 * (bmp[size_t(2*k)*Np_+sq]   + bmm[size_t(2*k)*Np_+sq]);
        Bf_[size_t(3*a+1)*Np_+sq] += kInvSqrt2 * (bmp[size_t(2*k+1)*Np_+sq] + bmm[size_t(2*k+1)*Np_+sq]);
        Bf_[size_t(3*a+2)*Np_+sq] += kInvSqrt2 * (bpm[size_t(k)*Np_+sq]     + bpp[size_t(k)*Np_+sq]);
        Bf_[size_t(3*b+0)*Np_+sq] += kInvSqrt2 * (bmp[size_t(2*k+1)*Np_+sq] - bmm[size_t(2*k+1)*Np_+sq]);
        Bf_[size_t(3*b+1)*Np_+sq] += kInvSqrt2 * (bmp[size_t(2*k)*Np_+sq]   - bmm[size_t(2*k)*Np_+sq]);
        Bf_[size_t(3*b+2)*Np_+sq] += kInvSqrt2 * (bpm[size_t(k)*Np_+sq]     - bpp[size_t(k)*Np_+sq]);
      }
    }
  }

  void CayleyStep() noexcept {
    for (int a = 0; a < kHs; ++a) {
      const float wa = wb_.dt * wb_.om[a], ga = wb_.dt * wb_.gam[a];
      float *sx = S_+size_t(3*a)*Np_, *sy = sx+Np_, *sz = sy+Np_;
      const float *bx = Bf_+size_t(3*a)*Np_, *by = bx+Np_, *bz = by+Np_;
      for (int sq = 0; sq < N_; ++sq) {
        const float s0=sx[sq], s1=sy[sq], s2=sz[sq], b0=bx[sq], b1=by[sq], b2=bz[sq];
        const float ox = wa*b0 + ga*(s1*b2 - s2*b1), oy = wa*b1 + ga*(s2*b0 - s0*b2), oz = wa*b2 + ga*(s0*b1 - s1*b0);
        const float on2 = ox*ox + oy*oy + oz*oz, inv = 1.0f / (1.0f + 0.25f*on2), k1 = 1.0f - 0.25f*on2;
        const float os = 0.5f * (ox*s0 + oy*s1 + oz*s2);
        sx[sq] = (k1*s0 + (oy*s2 - oz*s1) + os*ox) * inv;
        sy[sq] = (k1*s1 + (oz*s0 - ox*s2) + os*oy) * inv;
        sz[sq] = (k1*s2 + (ox*s1 - oy*s0) + os*oz) * inv;
      }
    }
  }
)";
  os << R"(
  void ComputeStem(const uint8_t* ct) noexcept {
    for (int k = 0; k < kP; ++k) {
      const int a = 2*k, b = 2*k+1;
      for (int sq = 0; sq < N_; ++sq) {
        const float sax=S_[size_t(3*a)*Np_+sq], say=S_[size_t(3*a+1)*Np_+sq], saz=S_[size_t(3*a+2)*Np_+sq];
        const float sbx=S_[size_t(3*b)*Np_+sq], sby=S_[size_t(3*b+1)*Np_+sq], sbz=S_[size_t(3*b+2)*Np_+sq];
        const float bax=Bf_[size_t(3*a)*Np_+sq], bay=Bf_[size_t(3*a+1)*Np_+sq], baz=Bf_[size_t(3*a+2)*Np_+sq];
        const float bbx=Bf_[size_t(3*b)*Np_+sq], bby=Bf_[size_t(3*b+1)*Np_+sq], bbz=Bf_[size_t(3*b+2)*Np_+sq];
        const float tqax=say*baz-saz*bay, tqay=saz*bax-sax*baz, tqaz=sax*bay-say*bax;
        const float tqbx=sby*bbz-sbz*bby, tqby=sbz*bbx-sbx*bbz, tqbz=sbx*bby-sby*bbx;
        const float sba=sax*bax+say*bay+saz*baz, sbb=sbx*bbx+sby*bby+sbz*bbz;
        const float q1a=sax*sax-say*say, q1b=sbx*sbx-sby*sby, q2a=2.0f*sax*say, q2b=2.0f*sbx*sby;
        const float tn2a=tqax*tqax+tqay*tqay+tqaz*tqaz, tn2b=tqbx*tqbx+tqby*tqby+tqbz*tqbz;
        fpp_[size_t(0*kP+k)*Np_+sq]=kInvSqrt2*(saz-sbz); fpp_[size_t(1*kP+k)*Np_+sq]=kInvSqrt2*(baz-bbz);
        fpp_[size_t(2*kP+k)*Np_+sq]=kInvSqrt2*(sba+sbb); fpp_[size_t(3*kP+k)*Np_+sq]=kInvSqrt2*(q1a-q1b);
        fpp_[size_t(4*kP+k)*Np_+sq]=kInvSqrt2*(q2a+q2b); fpp_[size_t(5*kP+k)*Np_+sq]=kInvSqrt2*(tn2a+tn2b);
        fpm_[size_t(0*kP+k)*Np_+sq]=kInvSqrt2*(saz+sbz); fpm_[size_t(1*kP+k)*Np_+sq]=kInvSqrt2*(baz+bbz);
        fpm_[size_t(2*kP+k)*Np_+sq]=kInvSqrt2*(sba-sbb); fpm_[size_t(3*kP+k)*Np_+sq]=kInvSqrt2*(q1a+q1b);
        fpm_[size_t(4*kP+k)*Np_+sq]=kInvSqrt2*(q2a-q2b); fpm_[size_t(5*kP+k)*Np_+sq]=kInvSqrt2*(tn2a-tn2b);
        fmp_[size_t(0*kP+k)*Np_+sq]=kInvSqrt2*(sax+sby); fmp_[size_t(1*kP+k)*Np_+sq]=kInvSqrt2*(say+sbx);
        fmp_[size_t(2*kP+k)*Np_+sq]=kInvSqrt2*(bax+bby); fmp_[size_t(3*kP+k)*Np_+sq]=kInvSqrt2*(bay+bbx);
        fmp_[size_t(4*kP+k)*Np_+sq]=kInvSqrt2*(tqax+tqby); fmp_[size_t(5*kP+k)*Np_+sq]=kInvSqrt2*(tqay+tqbx);
        fmm_[size_t(0*kP+k)*Np_+sq]=kInvSqrt2*(sax-sby); fmm_[size_t(1*kP+k)*Np_+sq]=kInvSqrt2*(say-sbx);
        fmm_[size_t(2*kP+k)*Np_+sq]=kInvSqrt2*(bax-bby); fmm_[size_t(3*kP+k)*Np_+sq]=kInvSqrt2*(bay-bbx);
        fmm_[size_t(4*kP+k)*Np_+sq]=kInvSqrt2*(tqax-tqby); fmm_[size_t(5*kP+k)*Np_+sq]=kInvSqrt2*(tqay-tqbx);
      }
    }
    for (int sq = 0; sq < N_; ++sq) {
      const float ie = (ct[sq]==2)?1.0f:0.0f, sg = (ct[sq]==0)?1.0f:((ct[sq]==1)?-1.0f:0.0f);
      fpp_[size_t(6*kP+0)*Np_+sq] = 1.0f - ie; fpp_[size_t(6*kP+1)*Np_+sq] = ie; fpp_[size_t(6*kP+2)*Np_+sq] = edge_pp_[sq];
      fpm_[size_t(6*kP+0)*Np_+sq] = sg;        fpm_[size_t(6*kP+1)*Np_+sq] = edge_pm_[sq];
      fmp_[size_t(6*kP+0)*Np_+sq] = edge_mp_[sq]; fmm_[size_t(6*kP+0)*Np_+sq] = edge_mm_[sq];
    }
    for (int c = 0; c < kFpp; ++c) for (int sq = N_; sq < Nw32_; ++sq) fpp_[size_t(c)*Np_+sq] = 0.0f;
    for (int c = 0; c < kFpm; ++c) for (int sq = N_; sq < Nw32_; ++sq) fpm_[size_t(c)*Np_+sq] = 0.0f;
    for (int c = 0; c < kFmp; ++c) for (int sq = N_; sq < Nw32_; ++sq) fmp_[size_t(c)*Np_+sq] = 0.0f;
    for (int c = 0; c < kFmm; ++c) for (int sq = N_; sq < Nw32_; ++sq) fmm_[size_t(c)*Np_+sq] = 0.0f;
    if constexpr (kEnableVnni && ((kVnniMask & 1ULL) != 0ULL) && (SPINOR_V3_HAS_VNNI != 0)) {
      if (wb_.st_Wpp_v.out == kDeH && wb_.st_Wpm_v.out == kDeH && wb_.st_Wmp_v.out == kDoH && wb_.st_Wmm_v.out == kDoH) {
        GemmVnniW8A24Cm(wb_.st_Wpp_v, fpp_, N_, Np_, u_, Np_, wb_.st_bpp.data());
        GemmVnniW8A24Cm(wb_.st_Wpm_v, fpm_, N_, Np_, u_ + size_t(kDeH)*Np_, Np_);
        GemmVnniW8A24Cm(wb_.st_Wmp_v, fmp_, N_, Np_, u_ + size_t(kDe)*Np_, Np_);
        GemmVnniW8A24Cm(wb_.st_Wmm_v, fmm_, N_, Np_, u_ + size_t(kDe+kDoH)*Np_, Np_);
        for (int c = 0; c < kDtot; ++c) for (int sq = N_; sq < Nw32_; ++sq) u_[size_t(c)*Np_+sq] = 0.0f;
        return;
      }
    }
    GemmPacked32Core<false, true,  false, false>(wb_.st_Wpp32.data(), kDeH, kFpp, fpp_, Nw32_, Np_, u_, Np_, wb_.st_bpp.data());
    GemmPacked32Core<false, false, false, false>(wb_.st_Wpm32.data(), kDeH, kFpm, fpm_, Nw32_, Np_, u_ + size_t(kDeH)*Np_, Np_);
    GemmPacked32Core<false, false, false, false>(wb_.st_Wmp32.data(), kDoH, kFmp, fmp_, Nw32_, Np_, u_ + size_t(kDe)*Np_, Np_);
    GemmPacked32Core<false, false, false, false>(wb_.st_Wmm32.data(), kDoH, kFmm, fmm_, Nw32_, Np_, u_ + size_t(kDe+kDoH)*Np_, Np_);
  }
)";
  os << R"(
  void RunCatcherTick(int st_idx, float* Xc, const float* anchor, const float* extra_u_anchor) noexcept {
    (void)extra_u_anchor;
    const auto& st = wb_.stages[size_t(st_idx)];
    MultiAnchorSkipAvx2(Xc, anchor, st.alpha.data(), kDtot, Nw32_, Np_, true);
    RmsNormAvx2<false>(Xc, st.g1.data(), kDtot, Nw32_, Np_, nx_);
    float *loc_pp = loc_e_, *loc_pm = loc_e_ + size_t(kInPwE)*Np_;
    float *loc_mp = loc_o_, *loc_mm = loc_o_ + size_t(kInPwO)*Np_;
    auto eval_stencil = [&](const float* src, int nch, const float* dw, const float* drmp, const float* drmm,
                            float* ys, float* ymp, float* ymm) noexcept {
      for (int ch = 0; ch < nch; ++ch) {
        const float* x = src + size_t(ch)*Np_;
        const float *kd = dw + size_t(ch)*5, *kmp = drmp + size_t(ch)*3, *kmm = drmm + size_t(ch)*3;
        float *os = ys + size_t(ch)*Np_, *omp = ymp + size_t(ch)*Np_, *omm = ymm + size_t(ch)*Np_;
        for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {
          auto at = [&](int rr, int cc) noexcept -> float { return (rr>=0&&rr<R_&&cc>=0&&cc<C_) ? x[rr*C_+cc] : 0.0f; };
          float S6[6], D6[6];
          for (int h = 0; h < 6; ++h) {
            float a = at(r+kHalfDR[h], c+kHalfDC[h]), b = at(r-kHalfDR[h], c-kHalfDC[h]);
            S6[h] = a + b; D6[h] = a - b;
          }
          const int sq = r*C_+c;
          os[sq]  = kd[0]*x[sq] + kd[1]*(S6[0]+S6[1]) + kd[2]*S6[2] + kd[3]*S6[3] + kd[4]*(S6[4]+S6[5]);
          omp[sq] = kmp[0]*(D6[0]+D6[1]) + kmp[1]*D6[3] + kmp[2]*(D6[4]-D6[5]);
          omm[sq] = kmm[0]*(D6[0]-D6[1]) + kmm[1]*D6[2] + kmm[2]*(D6[4]+D6[5]);
        }
        for (int sq = N_; sq < Nw32_; ++sq) os[sq] = omp[sq] = omm[sq] = 0.0f;
      }
    };
    eval_stencil(nx_,                    kDeH, st.dw_pp.data(), st.dr_mp_e.data(),            st.dr_mm_e.data(),            loc_pp, loc_mp+size_t(kDoH)*Np_,      loc_mm+size_t(kDoH+kDeH)*Np_);
    eval_stencil(nx_+size_t(kDeH)*Np_,   kDeH, st.dw_pm.data(), st.dr_mp_e.data()+kDeH*3,     st.dr_mm_e.data()+kDeH*3,     loc_pm, loc_mm+size_t(kDoH)*Np_,      loc_mp+size_t(kDoH+kDeH)*Np_);
    eval_stencil(nx_+size_t(kDe)*Np_,    kDoH, st.dw_mp.data(), st.dr_mp_o.data(),            st.dr_mm_o.data(),            loc_mp, loc_pp+size_t(kDeH)*Np_,      loc_pm+size_t(kDeH+kDoH)*Np_);
    eval_stencil(nx_+size_t(kDe+kDoH)*Np_,kDoH,st.dw_mm.data(), st.dr_mp_o.data()+kDoH*3,     st.dr_mm_o.data()+kDoH*3,     loc_mm, loc_pm+size_t(kDeH)*Np_,      loc_pp+size_t(kDeH+kDoH)*Np_);
)";
  if (has_r2) {
    os << "    HexDepthwiseOrbitAvx2<kR2N, kR2BridgeTaps>(nx_,                    st.dw2_pp.data(), kDeH, R_, C_, Nw32_, Np_, kR2DR, kR2DC, kR2Orb, kR2Sgn, loc_pp, true);\n"
       << "    HexDepthwiseOrbitAvx2<kR2N, kR2BridgeTaps>(nx_+size_t(kDeH)*Np_,   st.dw2_pm.data(), kDeH, R_, C_, Nw32_, Np_, kR2DR, kR2DC, kR2Orb, kR2Sgn, loc_pm, true);\n"
       << "    HexDepthwiseOrbitAvx2<kR2N, kR2BridgeTaps>(nx_+size_t(kDe)*Np_,    st.dw2_mp.data(), kDoH, R_, C_, Nw32_, Np_, kR2DR, kR2DC, kR2Orb, kR2Sgn, loc_mp, true);\n"
       << "    HexDepthwiseOrbitAvx2<kR2N, kR2BridgeTaps>(nx_+size_t(kDe+kDoH)*Np_,st.dw2_mm.data(),kDoH, R_, C_, Nw32_, Np_, kR2DR, kR2DC, kR2Orb, kR2Sgn, loc_mm, true);\n";
  }
  os << R"(    GemmPacked32Core<true, false, false, false>(st.pw_pp_s32.data(), kDeH, kInPwE, loc_pp, Nw32_, Np_, Xc, Np_);
    GemmPacked32Core<true, false, false, false>(st.pw_pm_s32.data(), kDeH, kInPwE, loc_pm, Nw32_, Np_, Xc + size_t(kDeH)*Np_, Np_);
    GemmPacked32Core<true, false, false, false>(st.pw_mp_s32.data(), kDoH, kInPwO, loc_mp, Nw32_, Np_, Xc + size_t(kDe)*Np_, Np_);
    GemmPacked32Core<true, false, false, false>(st.pw_mm_s32.data(), kDoH, kInPwO, loc_mm, Nw32_, Np_, Xc + size_t(kDe+kDoH)*Np_, Np_);
    for (int sq = 0; sq < N_; ++sq) {
      float s2 = 0.0f; for (int c = 0; c < kDtot; ++c) { float v = Xc[size_t(c)*Np_+sq]; s2 += v*v; }
      const float inv = 1.0f / std::sqrt(s2 * (1.0f / float(kDtot)) + 1e-6f);
      for (int c = 0; c < kDe; ++c) nx_[size_t(c)*Np_+sq] = Xc[size_t(c)*Np_+sq] * inv * st.g3[c];
    }
    for (int c = 0; c < kDe; ++c) for (int sq = N_; sq < Nw32_; ++sq) nx_[size_t(c)*Np_+sq] = 0.0f;
    PairProjPacked32(st.Wqkv_p32.data(), st.Wqkv_m32.data(), kHp*(2*kDh+kDve), kDeH, nx_, nx_+size_t(kDeH)*Np_, Nw32_, Np_, qkv_a_, qkv_b_);
    auto run_attn = [&](const float* qkv, const float* bias_h, float* ae_out) noexcept {
      const float* Q = qkv; const float* K = qkv + size_t(kHp*kDh)*Np_; const float* V = qkv + size_t(2*kHp*kDh)*Np_;
      for (int h = 0; h < kHp; ++h) {
        const float* bh = bias_h + size_t(h)*N_*N_;
        for (int i = 0; i < N_; ++i) {
          float mx = -1e30f;
          for (int j = 0; j < N_; ++j) {
            float s = bh[size_t(i)*N_ + j];
            for (int d = 0; d < kDh; ++d) s += Q[size_t(h*kDh+d)*Np_+i] * K[size_t(h*kDh+d)*Np_+j];
            att_sc_[j] = s; if (s > mx) mx = s;
          }
          float es = 0.0f;
          for (int j = 0; j < N_; ++j) { att_sc_[j] = std::exp(att_sc_[j] - mx); es += att_sc_[j]; }
          const float iv = 1.0f / es;
          for (int j = 0; j < N_; ++j) att_sc_[j] *= iv;
          for (int d = 0; d < kDve; ++d) {
            ae_out[size_t(h*kDve+d)*Np_ + i] = DotAvx2(att_sc_, V + size_t(h*kDve+d)*Np_, N_);
          }
        }
        for (int d = 0; d < kDve; ++d) for (int sq = N_; sq < Nw32_; ++sq) ae_out[size_t(h*kDve+d)*Np_+sq] = 0.0f;
      }
    };
    run_attn(qkv_a_, yk_ba_[size_t(st_idx)].data(), ae_a_);
    run_attn(qkv_b_, yk_bb_[size_t(st_idx)].data(), ae_b_);
    for (int c = 0; c < kHp*kDve; ++c) {
      float *pa = ae_a_ + size_t(c)*Np_, *pb = ae_b_ + size_t(c)*Np_;
      for (int sq = 0; sq < Nw32_; sq += 8) {
        __m256 a = _mm256_load_ps(pa+sq), b = _mm256_load_ps(pb+sq);
        _mm256_store_ps(pa+sq, _mm256_add_ps(a, b)); _mm256_store_ps(pb+sq, _mm256_sub_ps(a, b));
      }
    }
    GemmPacked32Core<true, false, false, false>(st.Woe_pp_s32.data(), kDeH, kHp*kDve, ae_a_, Nw32_, Np_, Xc, Np_);
    GemmPacked32Core<true, false, false, false>(st.Woe_pm_s32.data(), kDeH, kHp*kDve, ae_b_, Nw32_, Np_, Xc + size_t(kDeH)*Np_, Np_);
)";
  os << R"(    RmsNormAvx2<false>(Xc, st.g2.data(), kDtot, Nw32_, Np_, nx_);
    alignas(64) float ctx_pp[kCpp], ctx_pm[kDeH], se_h[kSeR], se_pp[kCpp], se_pm_h[kSePmR], se_pm[kDeH];
    const float invN = 1.0f / float(N_);
    for (int c = 0; c < kDeH; ++c) {
      float mp = 0, mm = 0, rp = 0, rm = 0;
      const float *ep = nx_+size_t(c)*Np_, *em = nx_+size_t(kDeH+c)*Np_;
      for (int sq = 0; sq < N_; ++sq) { mp+=ep[sq]; mm+=em[sq]; rp+=ep[sq]*ep[sq]; rm+=em[sq]*em[sq]; }
      ctx_pp[c] = mp*invN; ctx_pp[kDeH+c] = std::sqrt(rp*invN+1e-6f); ctx_pp[2*kDeH+c] = std::sqrt(rm*invN+1e-6f);
      ctx_pm[c] = mm*invN;
    }
    for (int c = 0; c < kDoH; ++c) {
      float rp = 0, rm = 0;
      const float *op = nx_+size_t(kDe+c)*Np_, *om = nx_+size_t(kDe+kDoH+c)*Np_;
      for (int sq = 0; sq < N_; ++sq) { rp+=op[sq]*op[sq]; rm+=om[sq]*om[sq]; }
      ctx_pp[3*kDeH+c] = std::sqrt(rp*invN+1e-6f); ctx_pp[3*kDeH+kDoH+c] = std::sqrt(rm*invN+1e-6f);
    }
    MatVecBiasAvx2<false>(st.se_W1pp.data(), nullptr,          kSeR,   kCpp,   ctx_pp, se_h);
    MatVecBiasAvx2<false>(st.se_W2pp.data(), st.se_bpp.data(), kCpp,   kSeR,   se_h,   se_pp);
    MatVecBiasAvx2<false>(st.se_W1pm.data(), nullptr,          kSePmR, kDeH,   ctx_pm, se_pm_h);
    MatVecBiasAvx2<false>(st.se_W2pm.data(), nullptr,          kDeH,   kSePmR, se_pm_h,se_pm);
    for (int c = 0; c < kDeH; ++c) {
      const __m256 sp = _mm256_set1_ps(1.0f+se_pp[c]), sm = _mm256_set1_ps(1.0f+se_pp[kDeH+c]);
      const __m256 bp = _mm256_set1_ps(se_pp[2*kDeH+c]), bm = _mm256_set1_ps(se_pm[c]);
      float *ep = nx_+size_t(c)*Np_, *em = nx_+size_t(kDeH+c)*Np_;
      for (int v = 0; v < Nw32_; v += 8) {
        _mm256_store_ps(ep+v, _mm256_fmadd_ps(_mm256_load_ps(ep+v), sp, bp));
        _mm256_store_ps(em+v, _mm256_fmadd_ps(_mm256_load_ps(em+v), sm, bm));
      }
    }
    for (int c = 0; c < kDoH; ++c) {
      const __m256 sp = _mm256_set1_ps(1.0f+se_pp[3*kDeH+c]), sm = _mm256_set1_ps(1.0f+se_pp[3*kDeH+kDoH+c]);
      float *op = nx_+size_t(kDe+c)*Np_, *om = nx_+size_t(kDe+kDoH+c)*Np_;
      for (int v = 0; v < Nw32_; v += 8) {
        _mm256_store_ps(op+v, _mm256_mul_ps(_mm256_load_ps(op+v), sp));
        _mm256_store_ps(om+v, _mm256_mul_ps(_mm256_load_ps(om+v), sm));
      }
    }
    const float *eps = nx_, *ems = nx_+size_t(kDeH)*Np_, *ops = nx_+size_t(kDe)*Np_, *oms = nx_+size_t(kDe+kDoH)*Np_;
    auto eval_phi4 = [&](int hid, const float* Wgp, const float* Wgm, int hg, const float* xgp, const float* xgm,
                         const float* Wup, const float* Wum, int hu, const float* xup, const float* xum,
                         const float* coef, const float* ak,
                         const float* Wdp, const float* Wdm, const float* Wup4p, const float* Wup4m,
                         const float* Wgp4p, const float* Wgp4m, int dy, int dyb,
                         float* Yp, float* Ym, float* Ybp, float* Ybm) noexcept {
      float *ga = cb_a_, *gb = ga + size_t(hid)*Np_, *ua = gb + size_t(hid)*Np_, *ub = ua + size_t(hid)*Np_;
      float *hp = ub + size_t(hid)*Np_, *hm = hp + size_t(hid)*Np_;
      PairProjPacked32(Wgp, Wgm, hid, hg, xgp, xgm, Nw32_, Np_, ga, gb);
      PairProjPacked32(Wup, Wum, hid, hu, xup, xum, Nw32_, Np_, ua, ub);
      const __m256 v1 = _mm256_set1_ps(1.0f);
      for (int m = 0; m < hid; ++m) {
        const __m256 c1 = _mm256_set1_ps(coef[2*m+0]), c2 = _mm256_set1_ps(coef[2*m+1]), vak = _mm256_set1_ps(ak[m]);
        float *pga = ga+size_t(m)*Np_, *pgb = gb+size_t(m)*Np_, *pua = ua+size_t(m)*Np_, *pub = ub+size_t(m)*Np_;
        float *php = hp+size_t(m)*Np_, *phm = hm+size_t(m)*Np_;
        for (int v = 0; v < Nw32_; v += 8) {
          const __m256 g0 = _mm256_load_ps(pga+v), g1 = _mm256_load_ps(pgb+v);
          const __m256 u0 = _mm256_load_ps(pua+v), u1 = _mm256_load_ps(pub+v);
          const __m256 g02 = _mm256_mul_ps(g0, g0), g12 = _mm256_mul_ps(g1, g1);
          const __m256 u02 = _mm256_mul_ps(u0, u0), u12 = _mm256_mul_ps(u1, u1);
          const __m256 h0 = _mm256_mul_ps(_mm256_fmadd_ps(c2, g02, _mm256_mul_ps(c1, g0)), u0);
          const __m256 h1 = _mm256_mul_ps(_mm256_fmadd_ps(c2, g12, _mm256_mul_ps(c1, g1)), u1);
          const __m256 w0 = RsqrtNr256(_mm256_fmadd_ps(vak, _mm256_mul_ps(g02, u02), v1));
          const __m256 w1 = RsqrtNr256(_mm256_fmadd_ps(vak, _mm256_mul_ps(g12, u12), v1));
          const __m256 eu0 = _mm256_mul_ps(_mm256_mul_ps(w0, g02), u0), eu1 = _mm256_mul_ps(_mm256_mul_ps(w1, g12), u1);
          const __m256 eg0 = _mm256_mul_ps(_mm256_mul_ps(w0, u02), g0), eg1 = _mm256_mul_ps(_mm256_mul_ps(w1, u12), g1);
          _mm256_store_ps(php+v, _mm256_add_ps(h0, h1));   _mm256_store_ps(phm+v, _mm256_sub_ps(h0, h1));
          _mm256_store_ps(pua+v, _mm256_add_ps(eu0, eu1)); _mm256_store_ps(pub+v, _mm256_sub_ps(eu0, eu1));
          _mm256_store_ps(pga+v, _mm256_add_ps(eg0, eg1)); _mm256_store_ps(pgb+v, _mm256_sub_ps(eg0, eg1));
        }
      }
      GemmPacked32Core<true, false, false, false>(Wdp,   dy,  hid, hp, Nw32_, Np_, Yp,  Np_);
      GemmPacked32Core<true, false, false, false>(Wdm,   dy,  hid, hm, Nw32_, Np_, Ym,  Np_);
      GemmPacked32Core<true, false, false, false>(Wup4p, dy,  hid, ua, Nw32_, Np_, Yp,  Np_);
      GemmPacked32Core<true, false, false, false>(Wup4m, dy,  hid, ub, Nw32_, Np_, Ym,  Np_);
      GemmPacked32Core<true, false, false, false>(Wgp4p, dyb, hid, ga, Nw32_, Np_, Ybp, Np_);
      GemmPacked32Core<true, false, false, false>(Wgp4m, dyb, hid, gb, Nw32_, Np_, Ybm, Np_);
    };
    eval_phi4(kMe, st.Wge_p32.data(), st.Wge_m32.data(), kDeH, eps, ems, st.Wue_p32.data(), st.Wue_m32.data(), kDeH, eps, ems,
              st.cb_ce.data(), st.ak_e.data(), st.Wde_pp_s32.data(), st.Wde_pm_s32.data(),
              st.Wue_p4_p32.data(), st.Wue_p4_m32.data(), st.Wge_p4_p32.data(), st.Wge_p4_m32.data(),
              kDeH, kDeH, Xc, Xc+size_t(kDeH)*Np_, Xc, Xc+size_t(kDeH)*Np_);
    eval_phi4(kMo, st.Wgo_p32.data(), st.Wgo_m32.data(), kDeH, eps, ems, st.Wuo_p32.data(), st.Wuo_m32.data(), kDoH, ops, oms,
              st.cb_co.data(), st.ak_o.data(), st.Wdo_mp_s32.data(), st.Wdo_mm_s32.data(),
              st.Wuo_p4_p32.data(), st.Wuo_p4_m32.data(), st.Wgo_p4_p32.data(), st.Wgo_p4_m32.data(),
              kDoH, kDeH, Xc+size_t(kDe)*Np_, Xc+size_t(kDe+kDoH)*Np_, Xc, Xc+size_t(kDeH)*Np_);
    float *p1a = oo_a_, *p1b = p1a + size_t(kMoo)*Np_, *p2a = p1b + size_t(kMoo)*Np_, *p2b = p2a + size_t(kMoo)*Np_;
    PairProjPacked32(st.oo_W1_p32.data(), st.oo_W1_m32.data(), kMoo, kDoH, ops, oms, Nw32_, Np_, p1a, p1b);
    PairProjPacked32(st.oo_W2_p32.data(), st.oo_W2_m32.data(), kMoo, kDoH, ops, oms, Nw32_, Np_, p2a, p2b);
    for (int m = 0; m < kMoo; ++m) {
      float *a1 = p1a+size_t(m)*Np_, *b1 = p1b+size_t(m)*Np_, *a2 = p2a+size_t(m)*Np_, *b2 = p2b+size_t(m)*Np_;
      for (int v = 0; v < Nw32_; v += 8) {
        const __m256 oa = _mm256_mul_ps(_mm256_load_ps(a1+v), _mm256_load_ps(a2+v));
        const __m256 ob = _mm256_mul_ps(_mm256_load_ps(b1+v), _mm256_load_ps(b2+v));
        _mm256_store_ps(a1+v, _mm256_add_ps(oa, ob)); _mm256_store_ps(b1+v, _mm256_sub_ps(oa, ob));
      }
    }
    GemmPacked32Core<true, false, false, false>(st.oo_Wpp_s32.data(), kDeH, kMoo, p1a, Nw32_, Np_, Xc, Np_);
    GemmPacked32Core<true, false, false, false>(st.oo_Wpm_s32.data(), kDeH, kMoo, p1b, Nw32_, Np_, Xc+size_t(kDeH)*Np_, Np_);
)";
  if (has_u_skip && !has_u_skip_blend) {
    os << "    if (extra_u_anchor) {\n";
    if (u_skip_rank > 0) {
      os << "      GemmPacked32Core<false, false, false, false>(st.skip_u_in32.data(), kUSkipRank, kDtot, extra_u_anchor, Nw32_, Np_, skip_h_, Np_);\n"
         << "      GemmPacked32Core<true,  false, false, false>(st.skip_u_out32.data(), kDtot, kUSkipRank, skip_h_, Nw32_, Np_, Xc, Np_);\n";
    } else {
      os << "      MultiAnchorSkipAvx2(Xc, extra_u_anchor, st.skip_u_gate.data(), kDtot, Nw32_, Np_, false);\n";
    }
    os << "    }\n";
  }
  os << R"(  }

  void RunReadout(const uint8_t* ct, float* logits, float* val_out, float* mar_out) noexcept {
    RmsNormAvx2<false>(XB_, wb_.gf.data(), kDtot, Nw32_, Np_, nx_);
    const int n_buf = std::max(256, Nw32_);
    float* z    = rd_z_;
    float* vz   = z + kZ;
    float* weff = vz + kPr;
    float* lg   = weff + kDe;
    float* pp   = lg + n_buf;
    float* zv   = pp + n_buf;
    const float invN = 1.0f / float(N_);
    for (int c = 0; c < kDe; ++c) {
      float mu = 0, r2 = 0; const float* xc = nx_+size_t(c)*Np_;
      for (int sq = 0; sq < N_; ++sq) { mu += xc[sq]; r2 += xc[sq]*xc[sq]; }
      z[c] = mu * invN; z[kDe+c] = std::sqrt(r2 * invN + 1e-6f);
    }
    for (int c = 0; c < kDo; ++c) {
      float r2 = 0; const float* xc = nx_+size_t(kDe+c)*Np_;
      for (int sq = 0; sq < N_; ++sq) r2 += xc[sq]*xc[sq];
      z[2*kDe+c] = std::sqrt(r2 * invN + 1e-6f);
    }
    int cnt[3] = {0, 0, 0}; for (int sq = 0; sq < N_; ++sq) ++cnt[ct[sq]];
    for (int q = 0; q < 3; ++q) z[2*kDe+kDo+q] = float(cnt[q]) * invN;
    MatVecBiasAvx2<false>(wb_.p_V.data(), nullptr, kPr, kZ, z, vz);
    for (int c = 0; c < kDe; ++c) {
      float w = wb_.p_w[c]; for (int r = 0; r < kPr; ++r) w += vz[r] * wb_.p_U[size_t(r)*kDe+c];
      weff[c] = w;
    }
    for (int sq = 0; sq < N_; ++sq) {
      float a = wb_.p_b; for (int c = 0; c < kDe; ++c) a += weff[c] * nx_[size_t(c)*Np_+sq];
      lg[sq] = a;
    }
    if (logits) std::memcpy(logits, lg, sizeof(float) * size_t(N_));
    const bool any_emp = (cnt[2] > 0);
    float mx = -1e30f;
    for (int sq = 0; sq < N_; ++sq) if (!any_emp || ct[sq] == 2) mx = std::max(mx, lg[sq]);
    float ps = 0.0f;
    for (int sq = 0; sq < N_; ++sq) { pp[sq] = (!any_emp || ct[sq] == 2) ? std::exp(lg[sq] - mx) : 0.0f; ps += pp[sq]; }
    const float ip = 1.0f / std::max(ps, 1e-12f);
    for (int sq = 0; sq < N_; ++sq) pp[sq] *= ip;
    for (int c = 0; c < kDe; ++c) { zv[c] = z[c]; zv[kDe+c] = DotAvx2(pp, nx_+size_t(c)*Np_, N_); }
    if (val_out) *val_out = std::tanh(DotAvx2(wb_.h_wv.data(), zv, kZVal) + wb_.h_bv);
    if (mar_out) *mar_out = std::tanh(DotAvx2(wb_.h_wm.data(), zv, kZVal) + wb_.h_bm);
  }

  const WeightBank& wb_;
  int R_, C_, N_, Nw32_, Np_;
  float *S_, *Bf_, *Bb_, *xs1_, *qpp_, *qpm_, *qmp_, *qmm_, *on_a_, *on_b_;
  float *fpp_, *fpm_, *fmp_, *fmm_, *u_, *XA_, *XB_, *anchor_2b_, *nx_;
  float *loc_e_, *loc_o_, *qkv_a_, *qkv_b_, *ae_a_, *ae_b_, *cb_a_, *oo_a_, *skip_h_, *att_sc_, *rd_z_;
  bool valid_ = false;
  std::vector<float> Wc32_, edge_pp_, edge_pm_, edge_mp_, edge_mm_;
  std::vector<std::vector<float>> yk_ba_, yk_bb_;
};
)";
}

}  // namespace detail_avx2_cpp

// =============================================================================
// Emit Complete Standalone -fno-exceptions -fno-rtti C++20 AVX2/FMA/VNNI Header
// + `extern "C"` C ABI Wrapper from ANY (FusionGraphIR, GeneralFusionPlan)
// =============================================================================
inline std::string EmitAvx2HeaderFromFusionPlan(
    const FusionGraphIR& gir,
    const GeneralFusionPlan& plan,
    const std::string& tag_in = "") {
  const std::string tag = detail_avx2_cpp::SanitizeIdent(tag_in.empty() ? gir.model_name : tag_in);
  const std::string ns  = "avx2_v3_" + tag;
  if (gir.format_tag == "llglab_v2") {
    return detail_llglab_cpu::EmitLlgLabCpuHeader(gir, plan, tag, ns);
  }

  // Build live weight manifest (auto-DCE all aux weights)
  std::unordered_set<std::string> dce_w(plan.dce_removed_weights.begin(), plan.dce_removed_weights.end());
  std::vector<WeightTensorDesc> live_weights;
  std::unordered_map<std::string, size_t> w_idx_map;
  for (auto w : gir.weights) {
    if (w.is_aux_only || dce_w.count(w.name) > 0u) continue;
    w.FinalizeBytes();
    w_idx_map[w.name] = live_weights.size();
    live_weights.push_back(std::move(w));
  }

  bool has_llg = false, has_coupled = false;
  for (const auto& op : gir.ops) {
    if (op.op == FusionOpKind::kAuxDiscardHead) continue;
    if (op.op == FusionOpKind::kS2LlgStep) has_llg = true;
    if (op.op == FusionOpKind::kCoupledFixedPointLoop) has_coupled = true;
  }
  const bool is_pdec_spinor = (has_llg && has_coupled);
  const bool enable_vnni = (plan.cpu_isa.find("vnni") != std::string::npos);

  std::ostringstream os;
  os << "#pragma once\n"
     << "// =============================================================================\n"
     << "// SpinorFlow v3 :: Pure C++20 Zero-Python AVX2/FMA/VNNI Header (-fno-exceptions -fno-rtti)\n"
     << "//   Namespace    : spinor_turbo::" << ns << "\n"
     << "//   Model / Fmt  : " << gir.model_name << " (" << gir.format_tag << ")\n"
     << "//   Board        : " << gir.board_r << "x" << gir.board_c << " (N=" << gir.board_n << ") | ISA=" << plan.cpu_isa
     << " | tile_c=" << plan.cpu_tile_c << " l1_k_blk=" << plan.cpu_l1_k_blk << "\n"
     << "//   Autotune     : tile=(" << plan.tile_m << "," << plan.tile_n << "," << plan.tile_k
     << ") swizzle=" << plan.smem_swizzle << " cmem_split=" << plan.cmem_split_bytes
     << " vnni_mask=0x" << std::hex << plan.vnni_mask << std::dec
     << " eval=" << plan.autotune_evaluated << " (" << std::fixed << std::setprecision(0)
     << plan.autotune_schedules_per_sec << " sched/s)" << std::defaultfloat << "\n"
     << "//   Footprint    : " << live_weights.size() << " tensors, " << plan.deployed_params
     << " params, " << plan.deployed_payload_bytes << " B payload\n"
     << "//   DCE Pruned   : " << plan.dce_removed_ops.size() << " dead op(s), "
     << plan.dce_saved_bytes << " B aux eliminated (+0 B deployed)\n"
     << "//   VNNI Ops     : " << plan.vnni_eligible_ops.size() << " eligible | Peak YMMs="
     << plan.peak_avx2_ymms << " <= 16 (0 spills) | C ABI: extern \"C\" spinor_v3_" << tag << "_*\n"
     << "// =============================================================================\n"
     << "#include <immintrin.h>\n"
     << "#if defined(_MSC_VER)\n"
     << "#include <malloc.h>\n"
     << "#endif\n"
     << "#include <algorithm>\n"
     << "#include <cmath>\n"
     << "#include <cstddef>\n"
     << "#include <cstdint>\n"
     << "#include <cstdio>\n"
     << "#include <cstdlib>\n"
     << "#include <cstring>\n"
     << "#include <new>\n"
     << "#include <string>\n"
     << "#include <vector>\n\n"
     << "namespace spinor_turbo {\n"
     << "namespace " << ns << " {\n\n"
     << "static constexpr int      kBoardR              = " << gir.board_r << ";\n"
     << "static constexpr int      kBoardC              = " << gir.board_c << ";\n"
     << "static constexpr int      kBoardN              = " << gir.board_n << ";\n"
     << "static constexpr int      kTileC               = " << plan.cpu_tile_c << ";\n"
     << "static constexpr int      kL1KBlk              = " << plan.cpu_l1_k_blk << ";\n"
     << "static constexpr int      kTileM               = " << plan.tile_m << ";\n"
     << "static constexpr int      kTileN               = " << plan.tile_n << ";\n"
     << "static constexpr int      kTileK               = " << plan.tile_k << ";\n"
     << "static constexpr int      kSmemSwizzle         = " << plan.smem_swizzle << ";\n"
     << "static constexpr size_t   kCmemSplitBytes      = " << plan.cmem_split_bytes << "u;\n"
     << "static constexpr uint64_t kVnniMask            = " << plan.vnni_mask << "ULL;\n"
     << "static constexpr int      kPeakYmms            = " << plan.peak_avx2_ymms << ";\n"
     << "static constexpr bool     kEnableVnni          = " << (enable_vnni ? "true" : "false") << ";\n"
     << "static constexpr int      kVnniEligibleOps     = " << plan.vnni_eligible_ops.size() << ";\n"
     << "static constexpr int      kDeployedTensors     = " << live_weights.size() << ";\n"
     << "static constexpr int      kDeployedParams      = " << plan.deployed_params << ";\n"
     << "static constexpr int      kDeployedBytes       = " << plan.deployed_payload_bytes << ";\n"
     << "static constexpr int      kDceRemovedOps       = " << plan.dce_removed_ops.size() << ";\n"
     << "static constexpr int      kDceSavedBytes       = " << plan.dce_saved_bytes << ";\n"
     << "static_assert(kPeakYmms <= 16, \"AVX2 peak live YMM count must be <= 16 for zero spills\");\n\n";

  // Emit table-driven quantization LUTs directly from FusionGraphIR
  std::unordered_set<std::string> emitted_luts;
  for (const auto& q : gir.quant_luts) {
    if (q.lut.empty()) continue;
    const std::string cid = detail_avx2_cpp::SanitizeIdent(q.lut_id);
    os << "[[maybe_unused]] static constexpr float kLut_" << cid << "[" << q.lut.size() << "] = { ";
    for (size_t i = 0u; i < q.lut.size(); ++i) {
      if (i) os << ", ";
      os << detail_avx2_cpp::F32Lit(double(q.lut[i]));
    }
    os << " };\n";
    emitted_luts.insert(cid);
  }
  if (!emitted_luts.count("nf4_g32")) {
    os << "[[maybe_unused]] static constexpr float kLut_nf4_g32[16] = { ";
    for (size_t i = 0u; i < kSpinorNf4Lut.size(); ++i) {
      if (i) os << ", ";
      os << detail_avx2_cpp::F32Lit(double(kSpinorNf4Lut[i]));
    }
    os << " };\n";
  }
  if (!emitted_luts.count("nf3_g16")) {
    os << "[[maybe_unused]] static constexpr float kLut_nf3_g16[8] = { ";
    for (size_t i = 0u; i < kSpinorNf3Lut.size(); ++i) {
      if (i) os << ", ";
      os << detail_avx2_cpp::F32Lit(double(kSpinorNf3Lut[i]));
    }
    os << " };\n";
  }
  if (!emitted_luts.count("nf3_g16_u8")) {
    os << "[[maybe_unused]] static constexpr float kLut_nf3_g16_u8[8] = { ";
    for (size_t i = 0u; i < kSpinorNf3Lut.size(); ++i) {
      if (i) os << ", ";
      os << detail_avx2_cpp::F32Lit(double(kSpinorNf3Lut[i]));
    }
    os << " };\n";
  }
  os << "\n";

  detail_avx2_cpp::EmitCommonPrimitives(os);

  if (is_pdec_spinor) {
    detail_avx2_cpp::EmitPdecSpinorEngine(os, gir, live_weights, w_idx_map);
  } else {
    detail_avx2_cpp::EmitB128Engine(os, gir, live_weights, w_idx_map);
  }

  os << "\n}  // namespace " << ns << "\n"
     << "}  // namespace spinor_turbo\n\n"
     << "// =============================================================================\n"
     << "// C ABI Boundary (`extern \"C\"`, -fno-exceptions -fno-rtti clean, FFI-ready)\n"
     << "// =============================================================================\n"
     << "extern \"C\" {\n\n"
     << "inline void* spinor_v3_" << tag << "_weight_bank_create() noexcept {\n"
     << "  return new (std::nothrow) spinor_turbo::" << ns << "::WeightBank();\n"
     << "}\n\n"
     << "inline int spinor_v3_" << tag << "_weight_bank_load(void* wb, const char* path, char* err_buf, size_t err_cap) noexcept {\n"
     << "  if (!wb) return -1;\n"
     << "  auto* p = static_cast<spinor_turbo::" << ns << "::WeightBank*>(wb);\n"
     << "  return p->" << (is_pdec_spinor ? "LoadPdec1" : "LoadB128") << "(path, err_buf, err_cap) ? 0 : -2;\n"
     << "}\n\n"
     << "inline int spinor_v3_" << tag << "_weight_bank_payload_bytes(const void* wb) noexcept {\n"
     << "  return wb ? static_cast<const spinor_turbo::" << ns << "::WeightBank*>(wb)->n_payload_bytes : 0;\n"
     << "}\n\n"
     << "inline int spinor_v3_" << tag << "_weight_bank_disk_bytes(const void* wb) noexcept {\n"
     << "  return wb ? static_cast<const spinor_turbo::" << ns << "::WeightBank*>(wb)->n_disk_bytes : 0;\n"
     << "}\n\n"
     << "inline void spinor_v3_" << tag << "_weight_bank_destroy(void* wb) noexcept {\n"
     << "  delete static_cast<spinor_turbo::" << ns << "::WeightBank*>(wb);\n"
     << "}\n\n"
     << "inline void* spinor_v3_" << tag << "_eval_create(const void* wb, int R, int C) noexcept {\n"
     << "  if (!wb) return nullptr;\n"
     << "  const auto* p = static_cast<const spinor_turbo::" << ns << "::WeightBank*>(wb);\n"
     << "  auto* ev = new (std::nothrow) spinor_turbo::" << ns << "::CompiledEvaluator(*p, R > 0 ? R : spinor_turbo::" << ns << "::kBoardR, C > 0 ? C : spinor_turbo::" << ns << "::kBoardC);\n"
     << "  if (ev && !ev->IsValid()) { delete ev; return nullptr; }\n"
     << "  return ev;\n"
     << "}\n\n"
     << "inline void spinor_v3_" << tag << "_eval_destroy(void* ev) noexcept {\n"
     << "  delete static_cast<spinor_turbo::" << ns << "::CompiledEvaluator*>(ev);\n"
     << "}\n\n"
     << "inline void spinor_v3_" << tag << "_eval_cold(void* ev, const uint8_t* ct, float* logits_out, float* val_out, float* mar_out) noexcept {\n"
     << "  if (!ev) return;\n"
     << "  static_cast<spinor_turbo::" << ns << "::CompiledEvaluator*>(ev)->Eval(ct, logits_out, val_out, mar_out);\n"
     << "}\n";

  if (is_pdec_spinor) {
    os << "\ninline int spinor_v3_" << tag << "_state_floats(const void* ev) noexcept {\n"
       << "  return ev ? static_cast<const spinor_turbo::" << ns << "::CompiledEvaluator*>(ev)->StateFloats() : 0;\n"
       << "}\n\n"
       << "inline void spinor_v3_" << tag << "_map_state_opp(const void* ev, const float* src, float* dst) noexcept {\n"
       << "  if (!ev || !src || !dst) return;\n"
       << "  static_cast<const spinor_turbo::" << ns << "::CompiledEvaluator*>(ev)->MapStateToOpponentFrame(src, dst);\n"
       << "}\n\n"
       << "inline void spinor_v3_" << tag << "_eval_run(void* ev, const uint8_t* ct, const float* init_state,\n"
       << "                                         int kp, int kc_a, int kc_b,\n"
       << "                                         float* logits_out, float* val_out, float* mar_out, float* out_state) noexcept {\n"
       << "  if (!ev) return;\n"
       << "  static_cast<spinor_turbo::" << ns << "::CompiledEvaluator*>(ev)->Run(ct, init_state, kp, kc_a, kc_b, logits_out, val_out, mar_out, out_state);\n"
       << "}\n";
  }

  os << "\n}  // extern \"C\"\n";
  return os.str();
}

}  // namespace spinor_turbo
