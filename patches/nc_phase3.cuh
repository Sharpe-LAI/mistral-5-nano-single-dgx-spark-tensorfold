// GB10 decode: one scale per 32 values, one 16x8 output tile per CTA.
// Compiled with the pinned TensorFold headers in the phase 3 image only.
#pragma once
#include "nc_experts_common.cuh"
#include "common/block_scale_mma.cuh"
#include <cuda_fp8.h>

#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM121_ALL)
#error "Phase 3 needs architecture-specific sm_121a instructions"
#endif

// Pack once per input row, before fan-out to the output tiles. Four lanes
// cover one K32 group. Scratch holds all codes followed by all scale bytes.
extern "C" __global__ void nc_p3_pack(const __nv_bfloat16* x, uint8_t* dst,
                                     uint32_t rows, uint32_t K) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (K / 8)) return;
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x) + i);
  const auto* src = reinterpret_cast<const __nv_bfloat16*>(&raw);
  float v[8], peak = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[j] = __bfloat162float(src[j]);
    peak = fmaxf(peak, fabsf(v[j]));
  }
  const unsigned mask = __activemask();
  peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 1, 4));
  peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 2, 4));
  const uint32_t e = max(1u, uint32_t(nc_amax_to_e8m0(peak)));
  if ((i & 3u) == 0) dst[rows * K + i / 4] = uint8_t(e);
  const float inv = __uint_as_float((254u - e) << 23);
  uint32_t q[2] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 pair = make_float2(v[2*j] * inv, v[2*j+1] * inv);
    q[j/2] |= uint32_t(__nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3)) << (16 * (j & 1));
  }
  reinterpret_cast<uint2*>(dst)[i] = make_uint2(q[0], q[1]);
}

// Expand four low-nibble-first E2M1 values into the MMA operand's bits 5:2.
__device__ __forceinline__ uint32_t nc_p3_fp4(uint32_t q) {
  return ((q & 15u) | ((q & 240u) << 4) | ((q & 3840u) << 8) | ((q & 61440u) << 12)) << 2;
}

// mode 0 = GDP, 1 = routed W1, 2 = routed W2. W1 gathers original input
// rows from the route plan. Both expert outputs stay in sorted pair order.
extern "C" __global__ void __launch_bounds__(128) nc_p3_mma(
    const uint8_t* x, const uint8_t* w, const uint8_t* scales,
    const ExpertPtrs* table, const uint32_t* slots, const uint32_t* nslots,
    const uint32_t* pairs, __nv_bfloat16* out, XpArgs p, uint32_t mode) {
  uint32_t first = 0, count = p.rows;
  if (mode) {
    if (blockIdx.y >= nslots[0]) return;
    const uint32_t* slot = slots + 3 * blockIdx.y;
    const ExpertPtrs expert = table[slot[0]];
    first = slot[1];
    count = slot[2];
    w = mode == 1 ? expert.w1p : expert.w2p;
    scales = mode == 1 ? expert.w1s : expert.w2s;
  }
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const uint32_t g = lane / 4, t = lane % 4, groups = p.K / 32;
  const uint32_t col = blockIdx.x * 8 + g;
  const uint8_t* xs = x + p.rows * p.K * (mode == 2 ? p.topk : 1);
  uint32_t row[2] = {};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t r = g + 8*h;
    if (r < count) row[h] = mode == 1 ? pairs[first+r] / p.topk : first+r;
  }
  float d[4] = {};
  for (uint32_t k = warp; k < groups; k += 4) {
    uint32_t a[4] = {}, b[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (g + 8*h < count) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(x) + (row[h]*groups+k)*4+t);
        a[h] = v.x;
        a[h+2] = v.y;
      }
    }
    const uint32_t sa = g + 8*(t&1) < count ? xs[row[t&1]*groups+k] : 127;
    const uint32_t offset = col*groups+k;
    const uint32_t sb = scales[offset];
    // Both fragments use the same permutation of the 32 K positions.
    if (mode) {
      const uint32_t q = __ldg(reinterpret_cast<const uint32_t*>(w) + offset*4+t);
      b[0] = nc_p3_fp4(q);
      b[1] = nc_p3_fp4(q >> 16);
      tf_common::mma_mx_e2m1(d, a, b, sa, sb);
    } else {
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(w) + offset*4+t);
      b[0] = v.x;
      b[1] = v.y;
      tf_common::mma_mx_e4m3(d, a, b, sa, sb);
    }
  }
  __shared__ float partial[4][128];
#pragma unroll
  for (int j = 0; j < 4; ++j) partial[warp][j*32+lane] = d[j];
  __syncthreads();
  const uint32_t i = threadIdx.x, j = i / 32;
  const uint32_t r = g + (j / 2) * 8;
  if (r >= count) return;
  const float sum = (partial[0][i] + partial[1][i]) + (partial[2][i] + partial[3][i]);
  out[(first+r)*p.N + blockIdx.x*8 + 2*t + (j&1)] =
      __float2bfloat16(mode == 1 ? nc_clamped_relu2(sum, p.clamp_scale) : sum);
}
