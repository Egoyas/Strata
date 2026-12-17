#pragma once
#include "strata_hip.h"

// Host-CXX pass of the gfx906/gfx803 compat build: <cuda_fp16.h> is included by test sources compiled as plain
// CXX, where ROCm's amd_hip_fp16.h exposes the arithmetic but not the bitcast helpers.  The device pass
// (__HIPCC__) keeps HIP's own definitions.
#if !defined(__HIPCC__)
static inline unsigned short __half_as_ushort(__half h) { return __builtin_bit_cast(unsigned short, h); }
static inline __half __ushort_as_half(unsigned short u) { return __builtin_bit_cast(__half, u); }
static inline short __half_as_short(__half h) { return (short) __builtin_bit_cast(unsigned short, h); }
static inline __half __short_as_half(short u) { return __builtin_bit_cast(__half, (unsigned short) u); }
#endif
