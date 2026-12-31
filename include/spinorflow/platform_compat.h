#pragma once

// =============================================================================
// SpinorFlow v3 :: Cross-Platform Compiler & Hardware Compatibility Layer
//                  (`platform_compat.h`)
//
//   Unifies Windows (MSVC 2022+ / clang-cl) and Linux/macOS (GCC / Clang)
//   plus NVCC device/host compilation, with zero exceptions and zero RTTI.
// =============================================================================

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

// Portable restrict qualifier
#if !defined(SPINOR_RESTRICT)
#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#define SPINOR_RESTRICT __restrict
#else
#define SPINOR_RESTRICT __restrict__
#endif
#endif

// Portable x86 SIMD capability detection
// Note: MSVC enables FMA3 under /arch:AVX2 and /arch:AVX512 without defining __FMA__.
#if !defined(__CUDA_ARCH__)
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define SPINOR_HAS_AVX2 1
#else
#define SPINOR_HAS_AVX2 0
#endif

#if defined(__AVX512F__)
#define SPINOR_HAS_AVX512 1
#else
#define SPINOR_HAS_AVX512 0
#endif

#if defined(__AVXVNNI__) || defined(__AVX512VNNI__) || (defined(_MSC_VER) && defined(__AVX512F__))
#define SPINOR_HAS_VNNI 1
#else
#define SPINOR_HAS_VNNI 0
#endif

#if defined(__BMI2__) || (defined(_MSC_VER) && defined(__AVX2__))
#define SPINOR_HAS_BMI2 1
#else
#define SPINOR_HAS_BMI2 0
#endif
#else
#define SPINOR_HAS_AVX2   0
#define SPINOR_HAS_AVX512 0
#define SPINOR_HAS_VNNI   0
#define SPINOR_HAS_BMI2   0
#endif

namespace spinor_turbo {

inline void* SpinorAlignedAlloc(size_t alignment, size_t bytes) noexcept {
  const size_t align = (alignment < sizeof(void*)) ? sizeof(void*) : alignment;
  const size_t sz = ((std::max<size_t>(1u, bytes) + align - 1u) & ~(align - 1u));
#if defined(_MSC_VER)
  void* p = _aligned_malloc(sz, align);
#else
  void* p = std::aligned_alloc(align, sz);
#endif
  if (p) std::memset(p, 0, sz);
  return p;
}

inline void SpinorAlignedFree(void* p) noexcept {
  if (!p) return;
#if defined(_MSC_VER)
  _aligned_free(p);
#else
  std::free(p);
#endif
}

inline std::string SpinorTempDir() noexcept {
  const char* candidates[] = {
      std::getenv("TEST_TMPDIR"),
      std::getenv("TMPDIR"),
      std::getenv("TEMP"),
      std::getenv("TMP"),
  };
  for (const char* td : candidates) {
    if (td && *td) {
      std::string p(td);
      while (!p.empty() && (p.back() == '/' || p.back() == '\\')) p.pop_back();
      if (!p.empty()) return p;
    }
  }
  return ".";
}

inline std::string SpinorJoinPath(const std::string& dir, const std::string& fname) noexcept {
  if (dir.empty()) return fname;
  const char last = dir.back();
  if (last == '/' || last == '\\') return dir + fname;
#if defined(_WIN32)
  return dir + "\\" + fname;
#else
  return dir + "/" + fname;
#endif
}

}  // namespace spinor_turbo
