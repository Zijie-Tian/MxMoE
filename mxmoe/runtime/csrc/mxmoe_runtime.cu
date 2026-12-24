#include "cta_gemm.cuh"
#include "quantize.cuh"
#include "tile_scheduler.cuh"

#undef MAX
#undef OFFSET

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <tuple>
#include <vector>

namespace mxmoe_rt {

// ---------------------------------------------------------------------------
// Supported Precision Schemes & Activation Quantization Tags
// ---------------------------------------------------------------------------

enum SchemeId : int32_t {
  SCHEME_FP16            = 0,  // w16a16
  SCHEME_W8A16_G_1_ASYM  = 1,  // w8a16_g-1_asym
  SCHEME_W4A16_G_1_ASYM  = 2,  // w4a16_g-1_asym
  SCHEME_W4A16_G128_ASYM = 3,  // w4a16_g128_asym
  SCHEME_W2A16_G128_ASYM = 4,  // w2a16_g128_asym
  SCHEME_W8A8_G_1_SYM    = 5,  // w8a8_g-1_sym
  SCHEME_W4A4_G_1_SYM    = 6,  // w4a4_g-1_sym
  SCHEME_W4A4_G128_SYM   = 7,  // w4a4_g128_sym
  SCHEME_W8A16_G128_ASYM = 8,  // w8a16_g128_asym
  SCHEME_W2A4_G128_SYM   = 9,  // w2a4_g128_sym (2-bit signed weight + 4-bit act on SM80 INT4 MMA)
};

enum ActQTag : int32_t {
  ACT_FP16        = 0,
  ACT_INT8_PERTOK = 1,
  ACT_INT4_PERTOK = 2,
  ACT_INT4_G128   = 3,
};

__host__ __device__ __forceinline__ int32_t scheme_to_act_qtag(int32_t scheme) {
  switch (scheme) {
    case SCHEME_W8A8_G_1_SYM:
      return ACT_INT8_PERTOK;
    case SCHEME_W4A4_G_1_SYM:
      return ACT_INT4_PERTOK;
    case SCHEME_W4A4_G128_SYM:
    case SCHEME_W2A4_G128_SYM:
      return ACT_INT4_G128;
    default:
      return ACT_FP16;
  }
}

__device__ __forceinline__ uint16_t pack_s8x2_be(int q0, int q1) {
  return static_cast<uint16_t>(((static_cast<uint32_t>(q0) & 0xFFu) << 8) |
                               (static_cast<uint32_t>(q1) & 0xFFu));
}

__device__ __forceinline__ uint16_t pack_s4x4_be(int q0, int q1, int q2, int q3) {
  return static_cast<uint16_t>(((static_cast<uint32_t>(q0) & 0xFu) << 12) |
                               ((static_cast<uint32_t>(q1) & 0xFu) << 8) |
                               ((static_cast<uint32_t>(q2) & 0xFu) << 4) |
                               (static_cast<uint32_t>(q3) & 0xFu));
}

__device__ __forceinline__ half u16_as_half(uint16_t v) {
  return __ushort_as_half(v);
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

// Match FP16 SwiGLU intermediate: half(SiLU(float(g))) * up -> half -> float
__device__ __forceinline__ half eval_swiglu_fp16(half g_h, half u_h) {
  const float g = __half2float(g_h);
  const half sg = __float2half_rn(g / (1.0f + expf(-g)));
  return __hmul(sg, u_h);
}

// ---------------------------------------------------------------------------
// Module A: GPU Weight Packing Kernels (WxA16 PackDim::MN & WxAx PackDim::K)
// ---------------------------------------------------------------------------

template <int QBITS>
__global__ void pack_wxa16_weight_kernel(
    const int32_t* __restrict__ q_int,  // [N, K], values in [0, 2^QBITS - 1]
    half* __restrict__ packed_out,      // [N / PACK_NUM, K]
    int N,
    int K) {
  constexpr int PACK_NUM = 16 / QBITS;
  constexpr int FRAG_M   = 16;
  constexpr int FRAG_N   = 8;
  constexpr int GROUP_N  = PACK_NUM * FRAG_N;

  // Each thread handles one (j_blk, i_blk, trav_j, trav_i_pair) work unit:
  //   trav_j in [0, 8), trav_i_pair in [0, 4) -> 32 threads per (j_blk, i_blk) tile!
  const int tile_id = blockIdx.x;
  const int num_i_blks = K / FRAG_M;
  const int j_blk = (tile_id / num_i_blks) * GROUP_N;
  const int i_blk = (tile_id % num_i_blks) * FRAG_M;
  if (j_blk >= N || i_blk >= K) return;

  const int lane = threadIdx.x;  // 0..31
  const int trav_j = lane / 4;    // 0..7
  const int trav_i = (lane % 4) * 2;  // 0, 2, 4, 6

  int intermediate_perm[4 * PACK_NUM];
  if constexpr (QBITS == 8) {
    constexpr int dequant_proj[4]{1, 0, 3, 2};
    constexpr int desired_perm[8]{0, 2, 4, 6, 1, 3, 5, 7};
    compose_perm_indices<8, 4>(dequant_proj, desired_perm, intermediate_perm);
  } else if constexpr (QBITS == 4) {
    constexpr int dequant_proj[8]{3, 7, 2, 6, 1, 5, 0, 4};
    constexpr int desired_perm[16]{0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
    compose_perm_indices<16, 8>(dequant_proj, desired_perm, intermediate_perm);
  } else {
    constexpr int dequant_proj[16]{7, 15, 6, 14, 5, 13, 4, 12, 3, 11, 2, 10, 1, 9, 0, 8};
    constexpr int desired_perm[32]{0, 8,  16, 24, 1, 9,  17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
                                   4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31};
    compose_perm_indices<32, 16>(dequant_proj, desired_perm, intermediate_perm);
  }

  int buff_val[4 * PACK_NUM];
  int perm_val[4 * PACK_NUM];

  int cnt = 0;
#pragma unroll
  for (int ii = 0; ii < FRAG_M; ii += 8) {
#pragma unroll
    for (int trav_ii = 0; trav_ii < 2; ++trav_ii) {
#pragma unroll
      for (int frag_id = 0; frag_id < PACK_NUM; ++frag_id) {
        const int row_n = j_blk + frag_id * FRAG_N + trav_j;
        const int col_k = i_blk + ii + trav_i + trav_ii;
        buff_val[cnt++] = q_int[static_cast<int64_t>(row_n) * K + col_k];
      }
    }
  }

#pragma unroll
  for (int x = 0; x < 4 * PACK_NUM; ++x) {
    perm_val[x] = buff_val[intermediate_perm[x]];
  }

  // Now pack along frag_id for each of the 4 k-positions (ii in {0,8}, trav_ii in {0,1})
  const int out_j = (j_blk / PACK_NUM) + trav_j;
  int base = 0;
#pragma unroll
  for (int ii = 0; ii < FRAG_M; ii += 8) {
#pragma unroll
    for (int trav_ii = 0; trav_ii < 2; ++trav_ii) {
      uint16_t pack_w = 0;
#pragma unroll
      for (int frag_id = 0; frag_id < PACK_NUM; ++frag_id) {
        pack_w = static_cast<uint16_t>((pack_w << QBITS) |
                                       (static_cast<uint32_t>(perm_val[base + frag_id]) & ((1u << QBITS) - 1u)));
      }
      base += PACK_NUM;
      const int col_k = i_blk + ii + trav_i + trav_ii;
      packed_out[static_cast<int64_t>(out_j) * K + col_k] = u16_as_half(pack_w);
    }
  }
}

template <int QBITS>
__global__ void pack_wxax_weight_kernel(
    const int32_t* __restrict__ q_int,  // [N, K], signed integers
    half* __restrict__ packed_out,      // [N, K / PACK_NUM]
    int N,
    int K) {
  constexpr int PACK_NUM = 16 / QBITS;
  const int packed_k = K / PACK_NUM;
  const int64_t total = static_cast<int64_t>(N) * packed_k;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int64_t src_base = idx * PACK_NUM;
  uint16_t word = 0;
  if constexpr (QBITS == 8) {
    word = pack_s8x2_be(q_int[src_base], q_int[src_base + 1]);
  } else {
    word = pack_s4x4_be(q_int[src_base], q_int[src_base + 1], q_int[src_base + 2], q_int[src_base + 3]);
  }
  packed_out[idx] = u16_as_half(word);
}

// Pack 2-bit signed weights [-2, 1] [N, K] into [N / 2, K / 4] FP16 words (0.25 B/weight):
// Within each 16-row block [16*blk .. 16*blk+15], row (16*blk + r) occupies bits [1:0] of each
// 4-bit nibble and row (16*blk + r + 8) occupies bits [3:2] of each 4-bit nibble, matching
// SM80 `ldmatrix.m8n8.x2` -> 4-op register sign-extension -> `mma.sync.m16n8k64.s4`!
__global__ void pack_w2a4_weight_kernel(
    const int32_t* __restrict__ q_int,  // [N, K], signed integers in [-2, 1]
    half* __restrict__ packed_out,      // [N / 2, K / 4]
    int N,
    int K) {
  const int comp_rows = N / 2;
  const int packed_k  = K / 4;
  const int64_t total = static_cast<int64_t>(comp_rows) * packed_k;
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int comp_r = static_cast<int>(idx / packed_k);
  const int k_quad = static_cast<int>(idx % packed_k);
  const int blk16  = comp_r >> 3;
  const int r      = comp_r & 7;
  const int row_ev = (blk16 << 4) + r;
  const int row_od = row_ev + 8;
  const int k_base = k_quad << 2;

  const int32_t* p_ev = q_int + static_cast<int64_t>(row_ev) * K + k_base;
  const int32_t* p_od = q_int + static_cast<int64_t>(row_od) * K + k_base;

  const int c0 = static_cast<int>(((static_cast<uint32_t>(p_od[0]) & 0x3u) << 2) | (static_cast<uint32_t>(p_ev[0]) & 0x3u));
  const int c1 = static_cast<int>(((static_cast<uint32_t>(p_od[1]) & 0x3u) << 2) | (static_cast<uint32_t>(p_ev[1]) & 0x3u));
  const int c2 = static_cast<int>(((static_cast<uint32_t>(p_od[2]) & 0x3u) << 2) | (static_cast<uint32_t>(p_ev[2]) & 0x3u));
  const int c3 = static_cast<int>(((static_cast<uint32_t>(p_od[3]) & 0x3u) << 2) | (static_cast<uint32_t>(p_ev[3]) & 0x3u));

  packed_out[idx] = u16_as_half(pack_s4x4_be(c0, c1, c2, c3));
}

__device__ __forceinline__ void unpack_w2x2_to_s4x2(uint32_t packed, uint32_t& out_even, uint32_t& out_odd) {
  const uint32_t u0 = packed & 0x33333333u;
  const uint32_t s0 = u0 & 0x22222222u;
  out_even = u0 | (s0 << 1) | (s0 << 2);

  const uint32_t u1 = (packed >> 2) & 0x33333333u;
  const uint32_t s1 = u1 & 0x22222222u;
  out_odd = u1 | (s1 << 1) | (s1 << 2);
}

// Permute scale (+ zp_min for asym) from [N, n_group] -> [n_group, N] (sym) or [n_group, N, 2] (asym)
__global__ void pack_scale_zp_kernel(
    const float* __restrict__ scale,   // [N, n_group]
    const float* __restrict__ zp_min,  // [N, n_group] (ignored if sym)
    half* __restrict__ out,            // [n_group, N] or [n_group, N, 2]
    int N,
    int n_group,
    bool sym) {
  const int total = N * n_group;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int n = idx / n_group;
  const int g = idx % n_group;
  const half s_h = __float2half_rn(scale[idx]);
  if (sym) {
    out[g * N + n] = s_h;
  } else {
    const int dst = (g * N + n) * 2;
    out[dst]     = s_h;
    out[dst + 1] = __float2half_rn(zp_min[idx]);
  }
}

std::tuple<torch::Tensor, torch::Tensor> pack_int_weight_cuda(
    const torch::Tensor& q_int,
    const torch::Tensor& scale,
    const torch::Tensor& zp_min,
    int64_t scheme) {
  TORCH_CHECK(q_int.is_cuda() && q_int.dtype() == torch::kInt32 && q_int.dim() == 2,
              "q_int must be 2D CUDA int32 [N, K]");
  TORCH_CHECK(scale.is_cuda() && scale.dtype() == torch::kFloat32 && scale.dim() == 2,
              "scale must be 2D CUDA float32 [N, n_group]");
  c10::cuda::CUDAGuard device_guard(q_int.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int N = static_cast<int>(q_int.size(0));
  const int K = static_cast<int>(q_int.size(1));
  TORCH_CHECK(N % 128 == 0 && K % 128 == 0, "MxMoE requires N and K to be multiples of 128");

  auto q_contig = q_int.contiguous();
  auto s_contig = scale.contiguous();
  const int n_group = static_cast<int>(s_contig.size(1));
  auto opts_f16 = torch::TensorOptions().dtype(torch::kFloat16).device(q_int.device());

  torch::Tensor packed_b;
  torch::Tensor scale_zp_b;

  if (scheme == SCHEME_FP16) {
    TORCH_CHECK(false, "Use FP16 tensor directly for SCHEME_FP16");
  } else if (scheme == SCHEME_W8A16_G_1_ASYM || scheme == SCHEME_W8A16_G128_ASYM) {
    TORCH_CHECK(zp_min.is_cuda() && zp_min.dtype() == torch::kFloat32);
    auto z_contig = zp_min.contiguous();
    packed_b = torch::empty({N / 2, K}, opts_f16);
    scale_zp_b = torch::empty({n_group * N * 2}, opts_f16);
    const int num_tiles = (N / 16) * (K / 16);
    pack_wxa16_weight_kernel<8><<<num_tiles, 32, 0, stream>>>(
        q_contig.data_ptr<int32_t>(), reinterpret_cast<half*>(packed_b.data_ptr<at::Half>()), N, K);
    pack_scale_zp_kernel<<<(N * n_group + 255) / 256, 256, 0, stream>>>(
        s_contig.data_ptr<float>(), z_contig.data_ptr<float>(),
        reinterpret_cast<half*>(scale_zp_b.data_ptr<at::Half>()), N, n_group, false);
  } else if (scheme == SCHEME_W4A16_G_1_ASYM || scheme == SCHEME_W4A16_G128_ASYM) {
    TORCH_CHECK(zp_min.is_cuda() && zp_min.dtype() == torch::kFloat32);
    auto z_contig = zp_min.contiguous();
    packed_b = torch::empty({N / 4, K}, opts_f16);
    scale_zp_b = torch::empty({n_group * N * 2}, opts_f16);
    const int num_tiles = (N / 32) * (K / 16);
    pack_wxa16_weight_kernel<4><<<num_tiles, 32, 0, stream>>>(
        q_contig.data_ptr<int32_t>(), reinterpret_cast<half*>(packed_b.data_ptr<at::Half>()), N, K);
    pack_scale_zp_kernel<<<(N * n_group + 255) / 256, 256, 0, stream>>>(
        s_contig.data_ptr<float>(), z_contig.data_ptr<float>(),
        reinterpret_cast<half*>(scale_zp_b.data_ptr<at::Half>()), N, n_group, false);
  } else if (scheme == SCHEME_W2A16_G128_ASYM) {
    TORCH_CHECK(zp_min.is_cuda() && zp_min.dtype() == torch::kFloat32);
    auto z_contig = zp_min.contiguous();
    packed_b = torch::empty({N / 8, K}, opts_f16);
    scale_zp_b = torch::empty({n_group * N * 2}, opts_f16);
    const int num_tiles = (N / 64) * (K / 16);
    pack_wxa16_weight_kernel<2><<<num_tiles, 32, 0, stream>>>(
        q_contig.data_ptr<int32_t>(), reinterpret_cast<half*>(packed_b.data_ptr<at::Half>()), N, K);
    pack_scale_zp_kernel<<<(N * n_group + 255) / 256, 256, 0, stream>>>(
        s_contig.data_ptr<float>(), z_contig.data_ptr<float>(),
        reinterpret_cast<half*>(scale_zp_b.data_ptr<at::Half>()), N, n_group, false);
  } else if (scheme == SCHEME_W8A8_G_1_SYM) {
    packed_b = torch::empty({N, K / 2}, opts_f16);
    scale_zp_b = torch::empty({n_group * N}, opts_f16);
    const int64_t total = static_cast<int64_t>(N) * (K / 2);
    pack_wxax_weight_kernel<8><<<(total + 255) / 256, 256, 0, stream>>>(
        q_contig.data_ptr<int32_t>(), reinterpret_cast<half*>(packed_b.data_ptr<at::Half>()), N, K);
    pack_scale_zp_kernel<<<(N * n_group + 255) / 256, 256, 0, stream>>>(
        s_contig.data_ptr<float>(), nullptr,
        reinterpret_cast<half*>(scale_zp_b.data_ptr<at::Half>()), N, n_group, true);
  } else if (scheme == SCHEME_W4A4_G_1_SYM || scheme == SCHEME_W4A4_G128_SYM) {
    packed_b = torch::empty({N, K / 4}, opts_f16);
    scale_zp_b = torch::empty({n_group * N}, opts_f16);
    const int64_t total = static_cast<int64_t>(N) * (K / 4);
    pack_wxax_weight_kernel<4><<<(total + 255) / 256, 256, 0, stream>>>(
        q_contig.data_ptr<int32_t>(), reinterpret_cast<half*>(packed_b.data_ptr<at::Half>()), N, K);
    pack_scale_zp_kernel<<<(N * n_group + 255) / 256, 256, 0, stream>>>(
        s_contig.data_ptr<float>(), nullptr,
        reinterpret_cast<half*>(scale_zp_b.data_ptr<at::Half>()), N, n_group, true);
  } else if (scheme == SCHEME_W2A4_G128_SYM) {
    packed_b = torch::empty({N / 2, K / 4}, opts_f16);
    scale_zp_b = torch::empty({n_group * N}, opts_f16);
    const int64_t total = static_cast<int64_t>(N / 2) * (K / 4);
    pack_w2a4_weight_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        q_contig.data_ptr<int32_t>(), reinterpret_cast<half*>(packed_b.data_ptr<at::Half>()), N, K);
    pack_scale_zp_kernel<<<(N * n_group + 255) / 256, 256, 0, stream>>>(
        s_contig.data_ptr<float>(), nullptr,
        reinterpret_cast<half*>(scale_zp_b.data_ptr<at::Half>()), N, n_group, true);
  } else {
    TORCH_CHECK(false, "Unsupported MxMoE scheme id: ", scheme);
  }

  return std::make_tuple(packed_b, scale_zp_b);
}

// Host reference packer directly calling upstream quantize.cuh functions (for unit-test bit parity check!)
std::tuple<torch::Tensor, torch::Tensor> pack_int_weight_host_ref(
    const torch::Tensor& q_int_cpu,
    const torch::Tensor& scale_cpu,
    const torch::Tensor& zp_min_cpu,
    int64_t scheme) {
  TORCH_CHECK(!q_int_cpu.is_cuda() && q_int_cpu.dtype() == torch::kInt32);
  const int N = static_cast<int>(q_int_cpu.size(0));
  const int K = static_cast<int>(q_int_cpu.size(1));
  const int n_group = static_cast<int>(scale_cpu.size(1));
  const int real_gsize = K / n_group;

  auto q_c = q_int_cpu.contiguous();
  auto s_c = scale_cpu.to(torch::kFloat16).contiguous();
  thrust::host_vector<int> h_w(q_c.data_ptr<int32_t>(), q_c.data_ptr<int32_t>() + N * K);

  bool sym = (scheme == SCHEME_W8A8_G_1_SYM || scheme == SCHEME_W4A4_G_1_SYM ||
              scheme == SCHEME_W4A4_G128_SYM || scheme == SCHEME_W2A4_G128_SYM);
  int wbits = 16;
  if (scheme == SCHEME_W8A16_G_1_ASYM || scheme == SCHEME_W8A16_G128_ASYM || scheme == SCHEME_W8A8_G_1_SYM) wbits = 8;
  else if (scheme == SCHEME_W2A16_G128_ASYM || scheme == SCHEME_W2A4_G128_SYM) wbits = 2;
  else wbits = 4;

  thrust::host_vector<half> h_raw_scale(sym ? (N * n_group) : (2 * N * n_group));
  const at::Half* s_ptr = s_c.data_ptr<at::Half>();
  if (sym) {
    for (int i = 0; i < N * n_group; ++i) {
      h_raw_scale[i] = *reinterpret_cast<const half*>(&s_ptr[i]);
    }
  } else {
    auto z_c = zp_min_cpu.to(torch::kFloat16).contiguous();
    const at::Half* z_ptr = z_c.data_ptr<at::Half>();
    for (int i = 0; i < N * n_group; ++i) {
      h_raw_scale[2 * i]     = *reinterpret_cast<const half*>(&s_ptr[i]);
      h_raw_scale[2 * i + 1] = *reinterpret_cast<const half*>(&z_ptr[i]);
    }
  }
  auto h_perm_scale = permute_scale(h_raw_scale, N, K, real_gsize, (scheme == SCHEME_W2A4_G128_SYM ? 4 : wbits), sym);

  thrust::host_vector<half> h_pack_b;
  torch::Tensor out_b;
  if (!sym) {
    auto perm_b = permute_weight(h_w, N, K, wbits, PermuteMode::Row);
    h_pack_b = pack_weightonly(perm_b, N, K, wbits, false);
    out_b = torch::empty({N / (16 / wbits), K}, torch::kFloat16);
  } else if (scheme == SCHEME_W2A4_G128_SYM) {
    const int comp_rows = N / 2;
    const int packed_k = K / 4;
    h_pack_b.resize(comp_rows * packed_k);
    for (int cr = 0; cr < comp_rows; ++cr) {
      const int blk16 = cr >> 3;
      const int r = cr & 7;
      const int row_ev = (blk16 << 4) + r;
      const int row_od = row_ev + 8;
      for (int kq = 0; kq < packed_k; ++kq) {
        const int kb = kq << 2;
        uint16_t word = 0;
        for (int m = 0; m < 4; ++m) {
          const uint32_t qe = static_cast<uint32_t>(h_w[row_ev * K + kb + m]) & 0x3u;
          const uint32_t qo = static_cast<uint32_t>(h_w[row_od * K + kb + m]) & 0x3u;
          const uint32_t nib = (qo << 2) | qe;
          word = static_cast<uint16_t>((word << 4) | nib);
        }
        h_pack_b[cr * packed_k + kq] = *reinterpret_cast<const half*>(&word);
      }
    }
    out_b = torch::empty({comp_rows, packed_k}, torch::kFloat16);
  } else {
    thrust::host_vector<int> dummy_a(1 * K, 0);
    if (wbits == 8) {
      auto tup = pack_wxax<int8_t>(dummy_a, h_w, 1, N, K, 8);
      h_pack_b = std::get<1>(tup);
    } else {
      auto tup = pack_wxax<nv_precision::s4>(dummy_a, h_w, 1, N, K, 4);
      h_pack_b = std::get<1>(tup);
    }
    out_b = torch::empty({N, K / (16 / wbits)}, torch::kFloat16);
  }
  std::memcpy(out_b.data_ptr(), h_pack_b.data(), h_pack_b.size() * sizeof(half));

  torch::Tensor out_s = torch::empty({static_cast<int64_t>(h_perm_scale.size())}, torch::kFloat16);
  std::memcpy(out_s.data_ptr(), h_perm_scale.data(), h_perm_scale.size() * sizeof(half));
  return std::make_tuple(out_b, out_s);
}

// ---------------------------------------------------------------------------
// Module B: Pure-GPU CUDA-Graph-Safe Token Routing Histogram & Sort
// ---------------------------------------------------------------------------

template <typename IdxT>
__global__ void moe_histogram_kernel(
    const IdxT* __restrict__ topk_ids,  // [R] where R = T * topk
    int32_t* __restrict__ counts,       // [E]
    int32_t* __restrict__ pair_local_offset,  // [R]
    int R,
    int E) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= R) return;
  const int e = static_cast<int>(topk_ids[idx]);
  if (e >= 0 && e < E) {
    pair_local_offset[idx] = atomicAdd(&counts[e], 1);
  } else {
    pair_local_offset[idx] = -1;
  }
}

__global__ void moe_exclusive_scan_offsets_kernel(
    const int32_t* __restrict__ counts,  // [E]
    int32_t* __restrict__ offsets,       // [E_tot + 1]
    int E,
    int T,
    bool has_shared) {
  // Single warp/block prefix sum for E <= 1024
  __shared__ int32_t s_scan[1024];
  const int tid = threadIdx.x;
  const int val = (tid < E) ? counts[tid] : 0;
  s_scan[tid] = val;
  __syncthreads();

  // Hillis-Steele inclusive scan across blockDim.x (power of 2, e.g. 256 or 1024)
  for (int step = 1; step < blockDim.x; step <<= 1) {
    int add = 0;
    if (tid >= step) add = s_scan[tid - step];
    __syncthreads();
    s_scan[tid] += add;
    __syncthreads();
  }

  if (tid == 0) {
    offsets[0] = 0;
  }
  if (tid < E) {
    offsets[tid + 1] = s_scan[tid];
  }
  if (has_shared && tid == 0) {
    const int total_routed = (E > 0) ? s_scan[E - 1] : 0;
    offsets[E + 1] = total_routed + T;
  }
}

template <typename IdxT>
__global__ void moe_scatter_routing_kernel(
    const IdxT* __restrict__ topk_ids,              // [R]
    const int32_t* __restrict__ pair_local_offset,  // [R]
    const int32_t* __restrict__ offsets,            // [E_tot + 1]
    int32_t* __restrict__ sorted_token_ids,         // [R_tot]
    int32_t* __restrict__ sorted_expert_ids,        // [R_tot]
    int32_t* __restrict__ token_topk_slots,         // [R]
    int T,
    int topk,
    int E,
    bool has_shared) {
  const int R = T * topk;
  const int R_tot = R + (has_shared ? T : 0);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= R_tot) return;

  if (idx < R) {
    const int e = static_cast<int>(topk_ids[idx]);
    const int local_off = pair_local_offset[idx];
    if (e >= 0 && e < E && local_off >= 0) {
      const int slot = offsets[e] + local_off;
      sorted_token_ids[slot]  = idx / topk;
      sorted_expert_ids[slot] = e;
      token_topk_slots[idx]   = slot;
    } else {
      token_topk_slots[idx] = -1;
    }
  } else {
    // Shared expert rows [R .. R + T)
    const int t = idx - R;
    sorted_token_ids[idx]  = t;
    sorted_expert_ids[idx] = E;
  }
}

// Single-CTA fused routing histogram + exclusive scan + scatter for Decode / small-M (R <= 512, E <= 256)
template <typename IdxT>
__global__ void moe_route_sort_small_kernel(
    const IdxT* __restrict__ topk_ids,        // [R]
    int32_t* __restrict__ counts,             // [E]
    int32_t* __restrict__ pair_local_offset,  // [R]
    int32_t* __restrict__ offsets,            // [E_tot + 1]
    int32_t* __restrict__ sorted_token_ids,   // [R_tot]
    int32_t* __restrict__ sorted_expert_ids,  // [R_tot]
    int32_t* __restrict__ token_topk_slots,   // [R]
    int T,
    int topk,
    int E,
    bool has_shared) {
  __shared__ int32_t s_counts[256];
  __shared__ int32_t s_scan[256];
  __shared__ int32_t s_local_off[512];

  const int tid = threadIdx.x;
  const int R = T * topk;
  const int R_tot = R + (has_shared ? T : 0);

  if (tid < 256) {
    s_counts[tid] = 0;
  }
  __syncthreads();

  for (int idx = tid; idx < R; idx += 256) {
    const int e = static_cast<int>(topk_ids[idx]);
    if (e >= 0 && e < E) {
      s_local_off[idx] = atomicAdd(&s_counts[e], 1);
    } else {
      s_local_off[idx] = -1;
    }
  }
  __syncthreads();

  if (tid < E) {
    counts[tid] = s_counts[tid];
  }
  s_scan[tid] = (tid < E) ? s_counts[tid] : 0;
  __syncthreads();

#pragma unroll
  for (int step = 1; step < 256; step <<= 1) {
    const int add = (tid >= step) ? s_scan[tid - step] : 0;
    __syncthreads();
    s_scan[tid] += add;
    __syncthreads();
  }

  const int total_routed = (E > 0) ? s_scan[E - 1] : 0;
  if (tid == 0) {
    offsets[0] = 0;
  }
  if (tid < E) {
    offsets[tid + 1] = s_scan[tid];
  }
  if (has_shared && tid == 0) {
    offsets[E + 1] = total_routed + T;
  }

  for (int idx = tid; idx < R; idx += 256) {
    const int e = static_cast<int>(topk_ids[idx]);
    const int local_off = s_local_off[idx];
    pair_local_offset[idx] = local_off;
    if (e >= 0 && e < E && local_off >= 0) {
      const int base_off = (e == 0) ? 0 : s_scan[e - 1];
      const int slot = base_off + local_off;
      sorted_token_ids[slot]  = idx / topk;
      sorted_expert_ids[slot] = e;
      token_topk_slots[idx]   = slot;
    } else {
      token_topk_slots[idx] = -1;
    }
  }
  if (has_shared) {
    for (int t = tid; t < T; t += 256) {
      const int slot = total_routed + t;
      sorted_token_ids[slot]  = t;
      sorted_expert_ids[slot] = E;
    }
  }
  const int valid_tot = total_routed + (has_shared ? T : 0);
  for (int slot = valid_tot + tid; slot < R_tot; slot += 256) {
    sorted_token_ids[slot]  = 0;
    sorted_expert_ids[slot] = -1;
  }
}

void moe_route_sort_cuda(
    const torch::Tensor& topk_ids,
    int64_t num_experts,
    bool has_shared,
    torch::Tensor& expert_counts,
    torch::Tensor& pair_local_offset,
    torch::Tensor& expert_offsets,
    torch::Tensor& sorted_token_ids,
    torch::Tensor& sorted_expert_ids,
    torch::Tensor& token_topk_slots) {
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dim() == 2);
  TORCH_CHECK(num_experts > 0 && num_experts <= 1024);
  c10::cuda::CUDAGuard guard(topk_ids.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int T = static_cast<int>(topk_ids.size(0));
  const int topk = static_cast<int>(topk_ids.size(1));
  const int E = static_cast<int>(num_experts);
  const int R = T * topk;
  const int R_tot = R + (has_shared ? T : 0);

  auto topk_contig = topk_ids.contiguous();

  if (R <= 512 && E <= 256) {
    if (topk_contig.dtype() == torch::kInt32) {
      moe_route_sort_small_kernel<int32_t><<<1, 256, 0, stream>>>(
          topk_contig.data_ptr<int32_t>(),
          expert_counts.data_ptr<int32_t>(),
          pair_local_offset.data_ptr<int32_t>(),
          expert_offsets.data_ptr<int32_t>(),
          sorted_token_ids.data_ptr<int32_t>(),
          sorted_expert_ids.data_ptr<int32_t>(),
          token_topk_slots.data_ptr<int32_t>(),
          T, topk, E, has_shared);
    } else if (topk_contig.dtype() == torch::kInt64) {
      moe_route_sort_small_kernel<int64_t><<<1, 256, 0, stream>>>(
          topk_contig.data_ptr<int64_t>(),
          expert_counts.data_ptr<int32_t>(),
          pair_local_offset.data_ptr<int32_t>(),
          expert_offsets.data_ptr<int32_t>(),
          sorted_token_ids.data_ptr<int32_t>(),
          sorted_expert_ids.data_ptr<int32_t>(),
          token_topk_slots.data_ptr<int32_t>(),
          T, topk, E, has_shared);
    } else {
      TORCH_CHECK(false, "topk_ids must be int32 or int64");
    }
    return;
  }

  AT_CUDA_CHECK(cudaMemsetAsync(expert_counts.data_ptr<int32_t>(), 0, sizeof(int32_t) * E, stream));

  const int scan_threads = (E <= 64) ? 64 : ((E <= 256) ? 256 : 1024);

  if (topk_contig.dtype() == torch::kInt32) {
    if (R > 0) {
      moe_histogram_kernel<int32_t><<<(R + 255) / 256, 256, 0, stream>>>(
          topk_contig.data_ptr<int32_t>(),
          expert_counts.data_ptr<int32_t>(),
          pair_local_offset.data_ptr<int32_t>(),
          R, E);
    }
    moe_exclusive_scan_offsets_kernel<<<1, scan_threads, 0, stream>>>(
        expert_counts.data_ptr<int32_t>(),
        expert_offsets.data_ptr<int32_t>(),
        E, T, has_shared);
    if (R_tot > 0) {
      moe_scatter_routing_kernel<int32_t><<<(R_tot + 255) / 256, 256, 0, stream>>>(
          topk_contig.data_ptr<int32_t>(),
          pair_local_offset.data_ptr<int32_t>(),
          expert_offsets.data_ptr<int32_t>(),
          sorted_token_ids.data_ptr<int32_t>(),
          sorted_expert_ids.data_ptr<int32_t>(),
          token_topk_slots.data_ptr<int32_t>(),
          T, topk, E, has_shared);
    }
  } else if (topk_contig.dtype() == torch::kInt64) {
    if (R > 0) {
      moe_histogram_kernel<int64_t><<<(R + 255) / 256, 256, 0, stream>>>(
          topk_contig.data_ptr<int64_t>(),
          expert_counts.data_ptr<int32_t>(),
          pair_local_offset.data_ptr<int32_t>(),
          R, E);
    }
    moe_exclusive_scan_offsets_kernel<<<1, scan_threads, 0, stream>>>(
        expert_counts.data_ptr<int32_t>(),
        expert_offsets.data_ptr<int32_t>(),
        E, T, has_shared);
    if (R_tot > 0) {
      moe_scatter_routing_kernel<int64_t><<<(R_tot + 255) / 256, 256, 0, stream>>>(
          topk_contig.data_ptr<int64_t>(),
          pair_local_offset.data_ptr<int32_t>(),
          expert_offsets.data_ptr<int32_t>(),
          sorted_token_ids.data_ptr<int32_t>(),
          sorted_expert_ids.data_ptr<int32_t>(),
          token_topk_slots.data_ptr<int32_t>(),
          T, topk, E, has_shared);
    }
  } else {
    TORCH_CHECK(false, "topk_ids must be int32 or int64");
  }
}

// ---------------------------------------------------------------------------
// Module C: Fused Gather/SwiGLU + Heterogeneous Dynamic Activation Quantization
// ---------------------------------------------------------------------------

// Helper device routine: quantize/write one logical row of length `dim` (dim % 128 == 0)
// Source functor `src_fn(k)` returns `half` value at index `k in [0, dim)`.
template <typename SrcFn>
__device__ __forceinline__ void quantize_or_copy_row_cta256(
    SrcFn src_fn,
    int dim,
    int qtag,
    int m_local,
    int M_e,
    half* __restrict__ exp_act_base,    // start of expert e's activation buffer
    half* __restrict__ exp_scale_base,  // start of expert e's scale buffer
    float* __restrict__ smem_red) {     // float[8] shared memory for block absmax reduction
  const int tid = threadIdx.x;  // 0..255 (8 warps)
  const int lane = tid & 31;
  const int warp_id = tid >> 5;

  if (qtag == ACT_FP16) {
    half* dst_row = exp_act_base + static_cast<int64_t>(m_local) * dim;
    for (int k = tid * 2; k < dim; k += 256 * 2) {
      const half v0 = src_fn(k);
      const half v1 = src_fn(k + 1);
      *reinterpret_cast<half2*>(dst_row + k) = __halves2half2(v0, v1);
    }
    return;
  }

  if (qtag == ACT_INT4_G128) {
    // Warp-per-group (32 lanes * 4 elements = 128 elements = 1 group): ZERO __syncthreads()!
    const int num_groups = dim >> 7;
    uint16_t* dst_row_u16 = reinterpret_cast<uint16_t*>(exp_act_base) + static_cast<int64_t>(m_local) * (dim >> 2);
    for (int g = warp_id; g < num_groups; g += 8) {
      const int k_base = (g << 7) + (lane << 2);
      const float v0 = __half2float(src_fn(k_base));
      const float v1 = __half2float(src_fn(k_base + 1));
      const float v2 = __half2float(src_fn(k_base + 2));
      const float v3 = __half2float(src_fn(k_base + 3));

      float lmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
      for (int mask = 16; mask >= 1; mask >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, mask));
      }

      const half s_h = __float2half_rn(lmax / 7.0f);
      const float s_f = __half2float(s_h);
      const float safe_s = (s_f == 0.0f) ? 1.0f : s_f;

      if (lane == 0) {
        // Group-major [num_groups, M_e] layout matching QuantTileA!
        exp_scale_base[static_cast<int64_t>(g) * M_e + m_local] = s_h;
      }

      const int q0 = (s_f == 0.0f) ? 0 : __float2int_rn(fminf(fmaxf(v0 / safe_s, -7.0f), 7.0f));
      const int q1 = (s_f == 0.0f) ? 0 : __float2int_rn(fminf(fmaxf(v1 / safe_s, -7.0f), 7.0f));
      const int q2 = (s_f == 0.0f) ? 0 : __float2int_rn(fminf(fmaxf(v2 / safe_s, -7.0f), 7.0f));
      const int q3 = (s_f == 0.0f) ? 0 : __float2int_rn(fminf(fmaxf(v3 / safe_s, -7.0f), 7.0f));
      dst_row_u16[(g << 5) + lane] = pack_s4x4_be(q0, q1, q2, q3);
    }
    return;
  }

  // Per-token symmetric quantization: ACT_INT8_PERTOK (qmax=127) or ACT_INT4_PERTOK (qmax=7)
  float thread_max = 0.0f;
  for (int k = tid; k < dim; k += 256) {
    thread_max = fmaxf(thread_max, fabsf(__half2float(src_fn(k))));
  }
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    thread_max = fmaxf(thread_max, __shfl_xor_sync(0xffffffff, thread_max, mask));
  }
  if (lane == 0) {
    smem_red[warp_id] = thread_max;
  }
  __syncthreads();

  if (warp_id == 0) {
    float bmax = (lane < 8) ? smem_red[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask >= 1; mask >>= 1) {
      bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, mask));
    }
    if (lane == 0) {
      const float qmax = (qtag == ACT_INT8_PERTOK) ? 127.0f : 7.0f;
      const half s_h = __float2half_rn(bmax / qmax);
      exp_scale_base[m_local] = s_h;
      smem_red[0] = __half2float(s_h);
    }
  }
  __syncthreads();

  const float s_f = smem_red[0];
  const float safe_s = (s_f == 0.0f) ? 1.0f : s_f;
  if (qtag == ACT_INT8_PERTOK) {
    const int packed_dim = dim >> 1;
    uint16_t* dst_row_u16 = reinterpret_cast<uint16_t*>(exp_act_base) + static_cast<int64_t>(m_local) * packed_dim;
    for (int w = tid; w < packed_dim; w += 256) {
      const float v0 = __half2float(src_fn(w * 2));
      const float v1 = __half2float(src_fn(w * 2 + 1));
      const int q0 = (s_f == 0.0f) ? 0 : __float2int_rn(fminf(fmaxf(v0 / safe_s, -127.0f), 127.0f));
      const int q1 = (s_f == 0.0f) ? 0 : __float2int_rn(fminf(fmaxf(v1 / safe_s, -127.0f), 127.0f));
      dst_row_u16[w] = pack_s8x2_be(q0, q1);
    }
  } else {
    const int packed_dim = dim >> 2;
    uint16_t* dst_row_u16 = reinterpret_cast<uint16_t*>(exp_act_base) + static_cast<int64_t>(m_local) * packed_dim;
    for (int w = tid; w < packed_dim; w += 256) {
      const int k_base = w * 4;
      const float v0 = __half2float(src_fn(k_base));
      const float v1 = __half2float(src_fn(k_base + 1));
      const float v2 = __half2float(src_fn(k_base + 2));
      const float v3 = __half2float(src_fn(k_base + 3));
      const int q0 = (s_f == 0.0f) ? 0 : __float2int_rn(fminf(fmaxf(v0 / safe_s, -7.0f), 7.0f));
      const int q1 = (s_f == 0.0f) ? 0 : __float2int_rn(fminf(fmaxf(v1 / safe_s, -7.0f), 7.0f));
      const int q2 = (s_f == 0.0f) ? 0 : __float2int_rn(fminf(fmaxf(v2 / safe_s, -7.0f), 7.0f));
      const int q3 = (s_f == 0.0f) ? 0 : __float2int_rn(fminf(fmaxf(v3 / safe_s, -7.0f), 7.0f));
      dst_row_u16[w] = pack_s4x4_be(q0, q1, q2, q3);
    }
  }
}

template <typename InT>
__device__ __forceinline__ half to_half_elem(InT v) {
  if constexpr (std::is_same_v<InT, half>) {
    return v;
  } else {
    return __float2half_rn(__bfloat162float(v));
  }
}

template <typename InT>
__global__ void permute_and_quant_act_kernel(
    const InT* __restrict__ hidden_states,          // [T, K]
    const int32_t* __restrict__ expert_offsets,     // [E_tot + 1]
    const int32_t* __restrict__ sorted_token_ids,   // [R_tot]
    const int32_t* __restrict__ sorted_expert_ids,  // [R_tot]
    const int32_t* __restrict__ schemes_gate_up,    // [E_tot]
    half* __restrict__ act1_routed,                 // [R, K]
    half* __restrict__ scale1_routed,               // [R * (K / 128)]
    half* __restrict__ act1_shared,                 // [T, K] (if has_shared)
    half* __restrict__ scale1_shared,               // [T * (K / 128)] (if has_shared)
    int K,
    int R,
    int E,
    bool has_shared) {
  __shared__ float smem_red[8];
  const int slot = blockIdx.x;
  const int e = sorted_expert_ids[slot];
  if (e < 0 || e > E) return;
  const int token_id = sorted_token_ids[slot];
  const int start = expert_offsets[e];
  const int end   = expert_offsets[e + 1];
  const int M_e   = end - start;
  const int m_local = slot - start;
  if (m_local < 0 || m_local >= M_e) return;

  const int qtag = scheme_to_act_qtag(schemes_gate_up[e]);
  const InT* src_row = hidden_states + static_cast<int64_t>(token_id) * K;
  const bool is_shared = has_shared && (e == E);

  half* exp_act_base = is_shared
                           ? act1_shared
                           : (act1_routed + static_cast<int64_t>(start) * K);
  half* exp_scale_base = is_shared
                             ? scale1_shared
                             : (scale1_routed + static_cast<int64_t>(start) * (K >> 7));

  quantize_or_copy_row_cta256(
      [&](int k) { return to_half_elem(src_row[k]); },
      K, qtag, m_local, M_e, exp_act_base, exp_scale_base, smem_red);
}

__global__ void silu_mul_and_quant_act_kernel(
    const half* __restrict__ gate_up_routed,        // [R, 2 * N_routed]
    const half* __restrict__ gate_up_shared,        // [T, 2 * N_shared]
    const int32_t* __restrict__ expert_offsets,     // [E_tot + 1]
    const int32_t* __restrict__ sorted_expert_ids,  // [R_tot]
    const int32_t* __restrict__ schemes_down,       // [E_tot]
    half* __restrict__ act2_routed,                 // [R, N_routed]
    half* __restrict__ scale2_routed,               // [R * (N_routed / 128)]
    half* __restrict__ act2_shared,                 // [T, N_shared]
    half* __restrict__ scale2_shared,               // [T * (N_shared / 128)]
    int N_routed,
    int N_shared,
    int R,
    int E,
    bool has_shared) {
  __shared__ float smem_red[8];
  const int slot = blockIdx.x;
  const int e = sorted_expert_ids[slot];
  if (e < 0 || e > E) return;
  const int start = expert_offsets[e];
  const int end   = expert_offsets[e + 1];
  const int M_e   = end - start;
  const int m_local = slot - start;
  if (m_local < 0 || m_local >= M_e) return;

  const int qtag = scheme_to_act_qtag(schemes_down[e]);
  const bool is_shared = has_shared && (e == E);

  if (!is_shared) {
    const half* row_gu = gate_up_routed + static_cast<int64_t>(slot) * (2 * N_routed);
    half* exp_act_base = act2_routed + static_cast<int64_t>(start) * N_routed;
    half* exp_scale_base = scale2_routed + static_cast<int64_t>(start) * (N_routed >> 7);
    quantize_or_copy_row_cta256(
        [&](int k) { return eval_swiglu_fp16(row_gu[k], row_gu[N_routed + k]); },
        N_routed, qtag, m_local, M_e, exp_act_base, exp_scale_base, smem_red);
  } else {
    const half* row_gu = gate_up_shared + static_cast<int64_t>(m_local) * (2 * N_shared);
    quantize_or_copy_row_cta256(
        [&](int k) { return eval_swiglu_fp16(row_gu[k], row_gu[N_shared + k]); },
        N_shared, qtag, m_local, M_e, act2_shared, scale2_shared, smem_red);
  }
}

void permute_and_quant_act_cuda(
    const torch::Tensor& hidden_states,
    const torch::Tensor& expert_offsets,
    const torch::Tensor& sorted_token_ids,
    const torch::Tensor& sorted_expert_ids,
    const torch::Tensor& schemes_gate_up,
    int64_t num_experts,
    bool has_shared,
    int64_t topk,
    torch::Tensor& act1_routed,
    torch::Tensor& scale1_routed,
    torch::Tensor& act1_shared,
    torch::Tensor& scale1_shared) {
  c10::cuda::CUDAGuard guard(hidden_states.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int T = static_cast<int>(hidden_states.size(0));
  const int K = static_cast<int>(hidden_states.size(1));
  const int E = static_cast<int>(num_experts);
  const int R = T * static_cast<int>(topk);
  const int R_tot = R + (has_shared ? T : 0);
  if (R_tot <= 0) return;

  if (hidden_states.dtype() == torch::kFloat16) {
    permute_and_quant_act_kernel<half><<<R_tot, 256, 0, stream>>>(
        reinterpret_cast<const half*>(hidden_states.data_ptr<at::Half>()),
        expert_offsets.data_ptr<int32_t>(),
        sorted_token_ids.data_ptr<int32_t>(),
        sorted_expert_ids.data_ptr<int32_t>(),
        schemes_gate_up.data_ptr<int32_t>(),
        reinterpret_cast<half*>(act1_routed.data_ptr<at::Half>()),
        reinterpret_cast<half*>(scale1_routed.data_ptr<at::Half>()),
        has_shared ? reinterpret_cast<half*>(act1_shared.data_ptr<at::Half>()) : nullptr,
        has_shared ? reinterpret_cast<half*>(scale1_shared.data_ptr<at::Half>()) : nullptr,
        K, R, E, has_shared);
  } else if (hidden_states.dtype() == torch::kBFloat16) {
    permute_and_quant_act_kernel<nv_bfloat16><<<R_tot, 256, 0, stream>>>(
        reinterpret_cast<const nv_bfloat16*>(hidden_states.data_ptr<at::BFloat16>()),
        expert_offsets.data_ptr<int32_t>(),
        sorted_token_ids.data_ptr<int32_t>(),
        sorted_expert_ids.data_ptr<int32_t>(),
        schemes_gate_up.data_ptr<int32_t>(),
        reinterpret_cast<half*>(act1_routed.data_ptr<at::Half>()),
        reinterpret_cast<half*>(scale1_routed.data_ptr<at::Half>()),
        has_shared ? reinterpret_cast<half*>(act1_shared.data_ptr<at::Half>()) : nullptr,
        has_shared ? reinterpret_cast<half*>(scale1_shared.data_ptr<at::Half>()) : nullptr,
        K, R, E, has_shared);
  } else {
    TORCH_CHECK(false, "hidden_states must be float16 or bfloat16");
  }
}

void silu_mul_and_quant_act_cuda(
    const torch::Tensor& gate_up_routed,
    const torch::Tensor& gate_up_shared,
    const torch::Tensor& expert_offsets,
    const torch::Tensor& sorted_expert_ids,
    const torch::Tensor& schemes_down,
    int64_t num_experts,
    bool has_shared,
    int64_t T_tokens,
    int64_t topk,
    int64_t N_routed,
    int64_t N_shared,
    torch::Tensor& act2_routed,
    torch::Tensor& scale2_routed,
    torch::Tensor& act2_shared,
    torch::Tensor& scale2_shared) {
  c10::cuda::CUDAGuard guard(gate_up_routed.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int T = static_cast<int>(T_tokens);
  const int E = static_cast<int>(num_experts);
  const int R = T * static_cast<int>(topk);
  const int R_tot = R + (has_shared ? T : 0);
  if (R_tot <= 0) return;

  silu_mul_and_quant_act_kernel<<<R_tot, 256, 0, stream>>>(
      reinterpret_cast<const half*>(gate_up_routed.data_ptr<at::Half>()),
      has_shared ? reinterpret_cast<const half*>(gate_up_shared.data_ptr<at::Half>()) : nullptr,
      expert_offsets.data_ptr<int32_t>(),
      sorted_expert_ids.data_ptr<int32_t>(),
      schemes_down.data_ptr<int32_t>(),
      reinterpret_cast<half*>(act2_routed.data_ptr<at::Half>()),
      reinterpret_cast<half*>(scale2_routed.data_ptr<at::Half>()),
      has_shared ? reinterpret_cast<half*>(act2_shared.data_ptr<at::Half>()) : nullptr,
      has_shared ? reinterpret_cast<half*>(scale2_shared.data_ptr<at::Half>()) : nullptr,
      static_cast<int>(N_routed),
      static_cast<int>(N_shared),
      R, E, has_shared);
}

// ---------------------------------------------------------------------------
// Module D: GPU Metadata Setup + 3-Gear Horizontally-Fused Persistent Group-GEMM
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ bool is_wxax_scheme(int32_t scheme) {
  return scheme == SCHEME_W8A8_G_1_SYM || scheme == SCHEME_W4A4_G_1_SYM ||
         scheme == SCHEME_W4A4_G128_SYM || scheme == SCHEME_W2A4_G128_SYM;
}

template <typename TileConfig>
struct QuantTileB_W2A4 {
  static constexpr int BN          = TileConfig::BN;
  static constexpr int BK          = TileConfig::BK;
  static constexpr int CTA_SIZE    = TileConfig::CTA_SIZE;
  static constexpr int WARP_TILE_N = TileConfig::WARP_TILE_N;
  static constexpr int WARP_TILE_K = TileConfig::WARP_TILE_K;
  static constexpr int WARP_FRAG_N = TileConfig::WARP_FRAG_N;
  static constexpr int FRAG_B_TH   = TileConfig::FRAG_B_TH;

  static constexpr int GSIZE          = 128;
  static constexpr bool SYM_QUANT     = true;
  static constexpr int CTA_SCALE_SIZE = BN;
  static constexpr int G2S_SCALE_SIZE = BN;

  static constexpr int TILE_ROW    = BN / 2;
  static constexpr int TILE_COL    = BK / 4;  // 32 halfs = 64 bytes
  static constexpr int ELE_PER_VEC = 8;       // 8 halfs = 16 bytes (uint4)
  static constexpr int VEC_PER_TILE        = TILE_ROW * TILE_COL / ELE_PER_VEC;
  static constexpr int G2S_ACTIVE_THREADS  = VEC_PER_TILE < CTA_SIZE ? VEC_PER_TILE : CTA_SIZE;
  static constexpr int G2S_LD_ROW_PER_ITER = G2S_ACTIVE_THREADS * ELE_PER_VEC / TILE_COL;
  static constexpr int VEC_PER_ROW         = TILE_COL / ELE_PER_VEC;  // 4
  static constexpr int BYTES_PER_ROW       = TILE_COL * sizeof(half);
  static_assert(BYTES_PER_ROW == 64, "QuantTileB_W2A4 expects 64B row swizzle");
  static constexpr int L2_PREFETCH = 64;
  using Smem  = ::smem_t<::SwizzleMode::k64B>;
  using FragB = uint32_t[WARP_FRAG_N][FRAG_B_TH];

  const half* cta_B{nullptr};
  int leading{0};
  int g2s_th_ld_row{};
  int g2s_th_ld_col{};
  bool pred_guard{true};
  uint32_t smem_st_off{};
  uint32_t smem_ld_off{};
  uint32_t _smem_ld_off{};
  int gmem_scale_iter_size{};

  __device__ QuantTileB_W2A4(const half* B, int n, int k, int bx, int /*by*/, int warp_x, int warp_z, int tidx) {
    const int lane = tidx % 32;
    leading = k / 4;
    cta_B   = B + (bx * (BN / 2)) * leading;

    const uint32_t s2r_lane_ld_row = warp_x * (WARP_TILE_N / 2) + (lane % 8);
    const uint32_t s2r_lane_ld_col = (warp_z * (WARP_TILE_K / 4)) / ELE_PER_VEC + ((lane / 8) % 2);
    smem_ld_off  = Smem::template get_permuted_offset<VEC_PER_ROW>(s2r_lane_ld_row, s2r_lane_ld_col);
    _smem_ld_off = smem_ld_off;

    g2s_th_ld_row = tidx / VEC_PER_ROW;
    g2s_th_ld_col = tidx % VEC_PER_ROW;
    gmem_scale_iter_size = n;
    smem_st_off = Smem::template get_permuted_offset<VEC_PER_ROW>(g2s_th_ld_row, g2s_th_ld_col);
    pred_guard  = tidx < G2S_ACTIVE_THREADS;
  }

  __device__ __forceinline__ void load_scale_zp_smem(half* smem, const half* scale_zp, int tidx, bool pred) {
    if (pred) {
#pragma unroll
      for (int i = 0; i < CTA_SCALE_SIZE; i += CTA_SIZE) {
        const int off = i + tidx;
        if (off < CTA_SCALE_SIZE) {
          smem[off] = scale_zp[off];
        }
      }
    }
  }

  __device__ __forceinline__ void load_smem(uint4* smem, bool pred) {
    int st_off = smem_st_off;
#pragma unroll
    for (int i = 0; i < TILE_ROW; i += G2S_LD_ROW_PER_ITER) {
      const int logic_row = g2s_th_ld_row + i;
      const int logic_col = g2s_th_ld_col * ELE_PER_VEC;
      const int ld_off    = logic_row * leading + logic_col;
      ::cp_async_cg_pred<L2_PREFETCH>(smem + st_off, cta_B + ld_off, pred && pred_guard);
      st_off = Smem::template advance_offset_by_row<G2S_LD_ROW_PER_ITER, VEC_PER_ROW>(st_off);
    }
  }

  template <typename T>
  __device__ __forceinline__ void load_frag(int kk, T frag, const uint4* smem) {
    uint32_t ld_off = smem_ld_off;
#pragma unroll
    for (int j = 0; j < WARP_FRAG_N; j += 2) {
      uint32_t raw[2];
      ::ldmatrix_m8n8x2(raw, smem + ld_off);
      unpack_w2x2_to_s4x2(raw[0], frag[j][0], frag[j + 1][0]);
      unpack_w2x2_to_s4x2(raw[1], frag[j][1], frag[j + 1][1]);
      ld_off = Smem::template advance_offset_by_row<8, VEC_PER_ROW>(ld_off);
    }
    smem_ld_off = Smem::template advance_offset_by_column<2>(smem_ld_off, kk);
  }

  __device__ __forceinline__ void advance_gmem() {
    cta_B += BK / 4;
  }

  __device__ __forceinline__ void reset_frag_offset() {
    smem_ld_off = _smem_ld_off;
  }
};

__global__ void setup_group_gemm_meta_kernel(
    const int32_t* __restrict__ expert_offsets,  // [E_tot + 1]
    const int64_t* __restrict__ b_ptrs,          // [E_tot]
    const int64_t* __restrict__ scale_b_ptrs,    // [E_tot]
    const int32_t* __restrict__ schemes,         // [E_tot]
    half* act_routed,
    half* scale_a_routed,
    half* act_shared,
    half* scale_a_shared,
    half* out_routed,
    half* out_shared,
    int N_routed,
    int K_routed,
    int N_shared,
    int K_shared,
    int E,
    bool has_shared,
    int BM_wxa16,
    int BM_wxax,
    int BN,
    half** __restrict__ d_ptr_As,
    half** __restrict__ d_ptr_Bs,
    half** __restrict__ d_ptr_Cs,
    half** __restrict__ d_ptr_scale_a,
    half** __restrict__ d_ptr_scale_b,
    dim3* __restrict__ d_problem_sizes,
    int32_t* __restrict__ d_schemes,
    int32_t* __restrict__ d_tiles_prefix_sum,
    int32_t* __restrict__ d_problem_count) {
  const int E_tot = E + (has_shared ? 1 : 0);
  if (E_tot <= 256) {
    __shared__ int32_t s_active[256];
    __shared__ int32_t s_tiles[256];
    const int tid = threadIdx.x;

    int start = 0;
    int M_e = 0;
    bool is_shared = false;
    int N_e = N_routed;
    int K_e = K_routed;
    int32_t sch = SCHEME_FP16;
    int my_active = 0;
    int my_tiles = 0;

    if (tid < E_tot) {
      start = expert_offsets[tid];
      const int end = expert_offsets[tid + 1];
      M_e = end - start;
      if (M_e > 0) {
        is_shared = has_shared && (tid == E);
        N_e = is_shared ? N_shared : N_routed;
        K_e = is_shared ? K_shared : K_routed;
        sch = schemes[tid];
        const int bm_e = is_wxax_scheme(sch) ? BM_wxax : BM_wxa16;
        const int tiles_m = (M_e + bm_e - 1) / bm_e;
        const int tiles_n = (N_e + BN - 1) / BN;
        my_active = 1;
        my_tiles = tiles_m * tiles_n;
      }
    }

    s_active[tid] = my_active;
    s_tiles[tid]  = my_tiles;
    __syncthreads();

#pragma unroll
    for (int step = 1; step < 256; step <<= 1) {
      const int add_a = (tid >= step) ? s_active[tid - step] : 0;
      const int add_t = (tid >= step) ? s_tiles[tid - step] : 0;
      __syncthreads();
      s_active[tid] += add_a;
      s_tiles[tid]  += add_t;
      __syncthreads();
    }

    if (tid < E_tot && my_active) {
      const int p = s_active[tid] - 1;
      d_ptr_As[p] = is_shared ? act_shared : (act_routed + static_cast<int64_t>(start) * K_routed);
      d_ptr_Bs[p] = reinterpret_cast<half*>(b_ptrs[tid]);
      d_ptr_Cs[p] = is_shared ? out_shared : (out_routed + static_cast<int64_t>(start) * N_routed);
      d_ptr_scale_a[p] = is_shared ? scale_a_shared
                                   : (scale_a_routed + static_cast<int64_t>(start) * (K_routed >> 7));
      d_ptr_scale_b[p] = reinterpret_cast<half*>(scale_b_ptrs[tid]);
      d_problem_sizes[p] = dim3(M_e, N_e, K_e);
      d_schemes[p] = sch;
      d_tiles_prefix_sum[p] = s_tiles[tid];
    }
    if (tid == 0) {
      *d_problem_count = (E_tot > 0) ? s_active[E_tot - 1] : 0;
    }
    return;
  }

  if (threadIdx.x != 0) return;
  int p = 0;
  int prefix_tiles = 0;

  for (int e = 0; e < E_tot; ++e) {
    const int start = expert_offsets[e];
    const int end   = expert_offsets[e + 1];
    const int M_e   = end - start;
    if (M_e <= 0) continue;

    const bool is_shared = has_shared && (e == E);
    const int N_e = is_shared ? N_shared : N_routed;
    const int K_e = is_shared ? K_shared : K_routed;
    const int32_t sch = schemes[e];
    const int bm_e = is_wxax_scheme(sch) ? BM_wxax : BM_wxa16;

    d_ptr_As[p] = is_shared ? act_shared : (act_routed + static_cast<int64_t>(start) * K_routed);
    d_ptr_Bs[p] = reinterpret_cast<half*>(b_ptrs[e]);
    d_ptr_Cs[p] = is_shared ? out_shared : (out_routed + static_cast<int64_t>(start) * N_routed);
    d_ptr_scale_a[p] = is_shared ? scale_a_shared
                                 : (scale_a_routed + static_cast<int64_t>(start) * (K_routed >> 7));
    d_ptr_scale_b[p] = reinterpret_cast<half*>(scale_b_ptrs[e]);
    d_problem_sizes[p] = dim3(M_e, N_e, K_e);
    d_schemes[p] = sch;

    const int tiles_m = (M_e + bm_e - 1) / bm_e;
    const int tiles_n = (N_e + BN - 1) / BN;
    prefix_tiles += tiles_m * tiles_n;
    d_tiles_prefix_sum[p] = prefix_tiles;
    ++p;
  }
  *d_problem_count = p;
}

template <int BM_WXA16_, int WM_WXA16_, int WK_WXA16_, int BM_WXAX_, int WM_WXAX_>
struct GearSuite {
  static constexpr int BM      = BM_WXA16_;
  static constexpr int BM_WXAX = BM_WXAX_;
  static constexpr int BN      = 128;
  static constexpr int WM      = WM_WXA16_;
  static constexpr int WN      = 2;
  static constexpr int WK      = WK_WXA16_;
  static constexpr int STAGE   = 3;
  static constexpr int WARPS   = WM * WN * WK;
  static_assert(WM_WXAX_ * WN * 1 == WARPS, "All branches in GearSuite must have identical warp count");

  using Q_W8A16_G_1  = tiled_gemm::QConfig<half, false, 8, -1, tiled_gemm::PackDim::MN>;
  using Q_W8A16_G128 = tiled_gemm::QConfig<half, false, 8, 128, tiled_gemm::PackDim::MN>;
  using Q_W4A16_G_1  = tiled_gemm::QConfig<half, false, 4, -1, tiled_gemm::PackDim::MN>;
  using Q_W4A16_G128 = tiled_gemm::QConfig<half, false, 4, 128, tiled_gemm::PackDim::MN>;
  using Q_W2A16_G128 = tiled_gemm::QConfig<half, false, 2, 128, tiled_gemm::PackDim::MN>;

  // Note: when WK > 1 (Slice-K in Decode), BK must be 128 so WARP_TILE_K=64 (8 vecs) aligns 128B swizzle!
  static constexpr int BK_FP16 = (WK > 1) ? 128 : 64;

  using CfgFP16       = tiled_gemm::TileConfig<BM,      BN, BK_FP16, WM,       WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, tiled_gemm::NO_QUANT>;
  using CfgW8A16_G_1  = tiled_gemm::TileConfig<BM,      BN, BK_FP16, WM,       WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, Q_W8A16_G_1>;
  using CfgW8A16_G128 = tiled_gemm::TileConfig<BM,      BN, 128,     WM,       WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, Q_W8A16_G128>;
  using CfgW4A16_G_1  = tiled_gemm::TileConfig<BM,      BN, 128,     WM,       WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, Q_W4A16_G_1>;
  using CfgW4A16_G128 = tiled_gemm::TileConfig<BM,      BN, 128,     WM,       WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, Q_W4A16_G128>;
  using CfgW2A16_G128 = tiled_gemm::TileConfig<BM,      BN, 128,     WM,       WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, Q_W2A16_G128>;
  using CfgW8A8_G_1   = tiled_gemm::TileConfig<BM_WXAX, BN, 128,     WM_WXAX_, WN, 1,  STAGE, -1, tiled_gemm::MMA_S8_K32,    tiled_gemm::QCFG_W8A8, tiled_gemm::QCFG_W8A8>;
  using CfgW4A4_G_1   = tiled_gemm::TileConfig<BM_WXAX, BN, 128,     WM_WXAX_, WN, 1,  STAGE, -1, tiled_gemm::MMA_S4_K64,    tiled_gemm::QCFG_W4A4, tiled_gemm::QCFG_W4A4>;
  using CfgW4A4_G128  = tiled_gemm::TileConfig<BM_WXAX, BN, 128,     WM_WXAX_, WN, 1,  STAGE, -1, tiled_gemm::MMA_S4_K64,    tiled_gemm::QCFG_W4A4_G128, tiled_gemm::QCFG_W4A4_G128>;

  static constexpr int kTileBytesFP16      = STAGE * (BM * BK_FP16 + BN * BK_FP16) * 2;
  static constexpr int kTileBytesW8A16G128 = STAGE * (BM * 128 + (BN / 2) * 128) * 2;
  static constexpr int kTileBytesW8A8      = STAGE * (BM_WXAX * 64 + BN * 64) * 2;
  static constexpr int kSliceKBytes        = (WK > 1) ? ((WK - 1) * BM * BN * 4) : 0;
  static constexpr int kMaxTileBytes       = std::max({kTileBytesFP16, kTileBytesW8A16G128, kTileBytesW8A8, kSliceKBytes});
  static constexpr int kMaxScaleBytes      = STAGE * std::max(BN * 4, (BM_WXAX + BN) * 2);
  static constexpr int kTotalSmemBytes     = kMaxTileBytes + kMaxScaleBytes;

  static_assert(kTotalSmemBytes <= 163840, "Exceeds SM80 160KB dynamic shared memory limit");
};

template <typename Suite>
__global__ void hz_fused_gear_kernel(
    half** __restrict__ ptr_As,
    half** __restrict__ ptr_Bs,
    half** __restrict__ ptr_scale_zp_a,
    half** __restrict__ ptr_scale_zp_b,
    half** __restrict__ ptr_Cs,
    dim3* __restrict__ problem_sizes,
    const int32_t* __restrict__ schemes,
    int32_t* __restrict__ problem_tiles_prefix_sum,
    const int32_t* __restrict__ d_problem_count) {
  using namespace tiled_gemm;
  const int problem_count = *d_problem_count;
  if (problem_count <= 0) return;

  extern __shared__ __align__(16) uint8_t smem[];
  half* smem_scale_zp = reinterpret_cast<half*>(smem + Suite::kMaxTileBytes);

  const int lane = threadIdx.x;
  const int tidx = lane + threadIdx.y * WarpSize;

  TileScheduler visitor(problem_sizes, problem_count, problem_tiles_prefix_sum);

  for (int tile_idx = static_cast<int>(blockIdx.x);; tile_idx += static_cast<int>(gridDim.x)) {
    const int problem_idx = visitor.get_problem_idx(tile_idx);
    if (problem_idx < 0) break;

    const int32_t scheme    = schemes[problem_idx];
    const dim3 tile_coord   = (Suite::BM != Suite::BM_WXAX && is_wxax_scheme(scheme))
                                  ? visitor.template get_tile_coord<Suite::BM_WXAX, Suite::BN>(problem_idx, tile_idx)
                                  : visitor.template get_tile_coord<Suite::BM, Suite::BN>(problem_idx, tile_idx);
    const dim3 problem_size = problem_sizes[problem_idx];
    const int M = static_cast<int>(problem_size.x);
    const int N = static_cast<int>(problem_size.y);
    const int K = static_cast<int>(problem_size.z);

    switch (scheme) {
      case SCHEME_FP16: {
        using TileCfg = typename Suite::CfgFP16;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = GemmTileB<half, Layout::ColMajor, TileCfg>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        cta_gemm_multistage_v2<TileCfg>(tile_a, tile_b, tile_c, smem, K, lane,
                                        TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z());
        break;
      }
      case SCHEME_W8A16_G_1_ASYM: {
        using TileCfg = typename Suite::CfgW8A16_G_1;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* gmem_scale = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qb_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                           TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W8A16_G128_ASYM: {
        using TileCfg = typename Suite::CfgW8A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* gmem_scale = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A16_G_1_ASYM: {
        using TileCfg = typename Suite::CfgW4A16_G_1;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* gmem_scale = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qb_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                           TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A16_G128_ASYM: {
        using TileCfg = typename Suite::CfgW4A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* gmem_scale = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W2A16_G128_ASYM: {
        using TileCfg = typename Suite::CfgW2A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* gmem_scale = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W8A8_G_1_SYM: {
        using TileCfg = typename Suite::CfgW8A8_G_1;
        using TileA   = QuantTileA<half, Layout::RowMajor, TileCfg, typename TileCfg::QConfigA>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* smem_sa = smem_scale_zp;
        half* smem_sb = smem_scale_zp + TileA::CTA_SCALE_SIZE;
        half* gmem_sa = ptr_scale_zp_a[problem_idx] + tile_coord.x * TileA::CTA_SCALE_SIZE;
        half* gmem_sb = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qab_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_sa, gmem_sb, smem_sa, smem_sb,
                                            M, N, K, lane, TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A4_G_1_SYM: {
        using TileCfg = typename Suite::CfgW4A4_G_1;
        using TileA   = QuantTileA<half, Layout::RowMajor, TileCfg, typename TileCfg::QConfigA>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* smem_sa = smem_scale_zp;
        half* smem_sb = smem_scale_zp + TileA::CTA_SCALE_SIZE;
        half* gmem_sa = ptr_scale_zp_a[problem_idx] + tile_coord.x * TileA::CTA_SCALE_SIZE;
        half* gmem_sb = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qab_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_sa, gmem_sb, smem_sa, smem_sb,
                                            M, N, K, lane, TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A4_G128_SYM: {
        using TileCfg = typename Suite::CfgW4A4_G128;
        using TileA   = QuantTileA<half, Layout::RowMajor, TileCfg, typename TileCfg::QConfigA>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* smem_sa = smem_scale_zp;
        half* smem_sb = smem_scale_zp + TileCfg::STAGE * TileA::G2S_SCALE_SIZE;
        half* gmem_sa = ptr_scale_zp_a[problem_idx] + tile_coord.x * TileA::CTA_SCALE_SIZE;
        half* gmem_sb = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_w4a4g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_sa, gmem_sb, smem_sa, smem_sb,
                                   M, N, K, lane, TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W2A4_G128_SYM: {
        using TileCfg = typename Suite::CfgW4A4_G128;
        using TileA   = QuantTileA<half, Layout::RowMajor, TileCfg, typename TileCfg::QConfigA>;
        using TileB   = QuantTileB_W2A4<TileCfg>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* smem_sa = smem_scale_zp;
        half* smem_sb = smem_scale_zp + TileCfg::STAGE * TileA::G2S_SCALE_SIZE;
        half* gmem_sa = ptr_scale_zp_a[problem_idx] + tile_coord.x * TileA::CTA_SCALE_SIZE;
        half* gmem_sb = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_w4a4g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_sa, gmem_sb, smem_sa, smem_sb,
                                   M, N, K, lane, TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      default:
        break;
    }

    // Drain any predicated-off cp.async groups & synchronize all warps before next persistent tile
    wait_cp_async_group<0>();
    __syncthreads();
  }
}

// High-occupancy dedicated WxA16 Decode Suite:
//   BM=16, BN=64, BK=128, WM=1, WN=1, WK=4 (Slice-K=4, 4 warps = 128 threads)
//   Dynamic shared memory trimmed to exact max weight bitwidth:
//     W2A16: 19,200 B (18.75 KB -> up to 8 CTAs/SM!)
//     W4A16: 25,344 B (24.75 KB -> up to 6 CTAs/SM!)
//     W8A16: 37,632 B (36.75 KB -> up to 4 CTAs/SM!)
struct DecodeWxA16Suite {
  static constexpr int BM    = 16;
  static constexpr int BN    = 64;
  static constexpr int BK    = 128;
  static constexpr int WM    = 1;
  static constexpr int WN    = 1;
  static constexpr int WK    = 4;
  static constexpr int STAGE = 3;
  static constexpr int WARPS = WM * WN * WK;

  using Q_W8A16_G_1  = tiled_gemm::QConfig<half, false, 8, -1,  tiled_gemm::PackDim::MN>;
  using Q_W8A16_G128 = tiled_gemm::QConfig<half, false, 8, 128, tiled_gemm::PackDim::MN>;
  using Q_W4A16_G_1  = tiled_gemm::QConfig<half, false, 4, -1,  tiled_gemm::PackDim::MN>;
  using Q_W4A16_G128 = tiled_gemm::QConfig<half, false, 4, 128, tiled_gemm::PackDim::MN>;
  using Q_W2A16_G128 = tiled_gemm::QConfig<half, false, 2, 128, tiled_gemm::PackDim::MN>;

  using CfgW8A16_G_1  = tiled_gemm::TileConfig<BM, BN, BK, WM, WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, Q_W8A16_G_1>;
  using CfgW8A16_G128 = tiled_gemm::TileConfig<BM, BN, BK, WM, WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, Q_W8A16_G128>;
  using CfgW4A16_G_1  = tiled_gemm::TileConfig<BM, BN, BK, WM, WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, Q_W4A16_G_1>;
  using CfgW4A16_G128 = tiled_gemm::TileConfig<BM, BN, BK, WM, WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, Q_W4A16_G128>;
  using CfgW2A16_G128 = tiled_gemm::TileConfig<BM, BN, BK, WM, WN, WK, STAGE, -1, tiled_gemm::MMA_FP16_FP32, tiled_gemm::NO_QUANT, Q_W2A16_G128>;

  static constexpr int kSliceKBytes   = (WK - 1) * BM * BN * 4;
  static constexpr int kTileBytesW2   = std::max(STAGE * (BM * BK + (BN / 8) * BK) * 2, kSliceKBytes);
  static constexpr int kTileBytesW4   = std::max(STAGE * (BM * BK + (BN / 4) * BK) * 2, kSliceKBytes);
  static constexpr int kTileBytesW8   = std::max(STAGE * (BM * BK + (BN / 2) * BK) * 2, kSliceKBytes);
  static constexpr int kMaxScaleBytes = STAGE * BN * 4;
  static constexpr int kMaxSmemBytes  = kTileBytesW8 + kMaxScaleBytes;
};

__global__ void hz_fused_wxa16_decode_kernel(
    half** __restrict__ ptr_As,
    half** __restrict__ ptr_Bs,
    half** __restrict__ ptr_scale_zp_b,
    half** __restrict__ ptr_Cs,
    dim3* __restrict__ problem_sizes,
    const int32_t* __restrict__ schemes,
    int32_t* __restrict__ problem_tiles_prefix_sum,
    const int32_t* __restrict__ d_problem_count,
    uint32_t scale_byte_offset) {
  using namespace tiled_gemm;
  using Suite = DecodeWxA16Suite;
  const int problem_count = *d_problem_count;
  if (problem_count <= 0) return;

  extern __shared__ __align__(16) uint8_t smem[];
  half* smem_scale_zp = reinterpret_cast<half*>(smem + scale_byte_offset);

  const int lane = threadIdx.x;
  const int tidx = lane + threadIdx.y * WarpSize;

  TileScheduler visitor(problem_sizes, problem_count, problem_tiles_prefix_sum);

  for (int tile_idx = static_cast<int>(blockIdx.x);; tile_idx += static_cast<int>(gridDim.x)) {
    const int problem_idx = visitor.get_problem_idx(tile_idx);
    if (problem_idx < 0) break;

    const int32_t scheme    = schemes[problem_idx];
    const dim3 tile_coord   = visitor.template get_tile_coord<Suite::BM, Suite::BN>(problem_idx, tile_idx);
    const dim3 problem_size = problem_sizes[problem_idx];
    const int M = static_cast<int>(problem_size.x);
    const int N = static_cast<int>(problem_size.y);
    const int K = static_cast<int>(problem_size.z);

    switch (scheme) {
      case SCHEME_W2A16_G128_ASYM: {
        using TileCfg = Suite::CfgW2A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* gmem_scale = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A16_G128_ASYM: {
        using TileCfg = Suite::CfgW4A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* gmem_scale = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A16_G_1_ASYM: {
        using TileCfg = Suite::CfgW4A16_G_1;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* gmem_scale = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qb_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                           TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W8A16_G128_ASYM: {
        using TileCfg = Suite::CfgW8A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* gmem_scale = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W8A16_G_1_ASYM: {
        using TileCfg = Suite::CfgW8A16_G_1;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(ptr_As[problem_idx], M, K, tile_coord.y, tile_coord.x, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(ptr_Bs[problem_idx], N, K, tile_coord.y, tile_coord.x, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_Cs[problem_idx], M, N, tile_coord.y, tile_coord.x, tidx);
        half* gmem_scale = ptr_scale_zp_b[problem_idx] + tile_coord.y * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qb_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                           TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      default:
        break;
    }

    wait_cp_async_group<0>();
    __syncthreads();
  }
}

// Gear 0 (Decode / Small-M): 4 warps (128 threads)!
//   WxA16 & FP16: BM=16, BN=128, WM=1, WN=2, WK=2 (Slice-K=2 -> 2x memory parallelism & half registers!)
//   WxAx (INT8/4): BM=32, BN=128, WM=2, WN=2, WK=1 (4 warps)
using Gear0Decode  = GearSuite<16,  1, 2, 32,  2>;
using Gear1Medium  = GearSuite<64,  2, 1, 64,  2>;  // BM=64,  BN=128, 4 warps (128 threads)
using Gear2Prefill = GearSuite<128, 4, 1, 128, 4>;  // BM=128, BN=128, 8 warps (256 threads)

// ---------------------------------------------------------------------------
// Direct Single-Matrix GEMM Kernels (Zero Routing / Zero Metadata Indirection)
// ---------------------------------------------------------------------------

__global__ void single_gemm_wxa16_decode_kernel(
    const half* __restrict__ ptr_A,
    const half* __restrict__ ptr_B,
    const half* __restrict__ ptr_scale_zp_b,
    half* __restrict__ ptr_C,
    int M,
    int N,
    int K,
    int32_t scheme,
    uint32_t scale_byte_offset) {
  using namespace tiled_gemm;
  using Suite = DecodeWxA16Suite;

  extern __shared__ __align__(16) uint8_t smem[];
  half* smem_scale_zp = reinterpret_cast<half*>(smem + scale_byte_offset);

  const int lane = threadIdx.x;
  const int tidx = lane + threadIdx.y * WarpSize;
  const int tiles_n = (N + Suite::BN - 1) / Suite::BN;
  const int total_tiles = ((M + Suite::BM - 1) / Suite::BM) * tiles_n;

  for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
    const int tile_m = tile_idx / tiles_n;
    const int tile_n = tile_idx % tiles_n;

    switch (scheme) {
      case SCHEME_W2A16_G128_ASYM: {
        using TileCfg = Suite::CfgW2A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* gmem_scale = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A16_G128_ASYM: {
        using TileCfg = Suite::CfgW4A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* gmem_scale = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A16_G_1_ASYM: {
        using TileCfg = Suite::CfgW4A16_G_1;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* gmem_scale = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qb_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                           TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W8A16_G128_ASYM: {
        using TileCfg = Suite::CfgW8A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* gmem_scale = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W8A16_G_1_ASYM: {
        using TileCfg = Suite::CfgW8A16_G_1;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* gmem_scale = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qb_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                           TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      default:
        break;
    }
    wait_cp_async_group<0>();
    __syncthreads();
  }
}

template <typename Suite>
__global__ void single_gemm_gear_kernel(
    const half* __restrict__ ptr_A,
    const half* __restrict__ ptr_B,
    const half* __restrict__ ptr_scale_zp_a,
    const half* __restrict__ ptr_scale_zp_b,
    half* __restrict__ ptr_C,
    int M,
    int N,
    int K,
    int32_t scheme) {
  using namespace tiled_gemm;
  extern __shared__ __align__(16) uint8_t smem[];
  half* smem_scale_zp = reinterpret_cast<half*>(smem + Suite::kMaxTileBytes);

  const int lane = threadIdx.x;
  const int tidx = lane + threadIdx.y * WarpSize;
  const int bm = is_wxax_scheme(scheme) ? Suite::BM_WXAX : Suite::BM;
  const int tiles_n = (N + Suite::BN - 1) / Suite::BN;
  const int total_tiles = ((M + bm - 1) / bm) * tiles_n;

  for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
    const int tile_m = tile_idx / tiles_n;
    const int tile_n = tile_idx % tiles_n;

    switch (scheme) {
      case SCHEME_FP16: {
        using TileCfg = typename Suite::CfgFP16;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = GemmTileB<half, Layout::ColMajor, TileCfg>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        cta_gemm_multistage_v2<TileCfg>(tile_a, tile_b, tile_c, smem, K, lane,
                                        TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z());
        break;
      }
      case SCHEME_W8A16_G_1_ASYM: {
        using TileCfg = typename Suite::CfgW8A16_G_1;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* gmem_scale = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qb_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                           TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W8A16_G128_ASYM: {
        using TileCfg = typename Suite::CfgW8A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* gmem_scale = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A16_G_1_ASYM: {
        using TileCfg = typename Suite::CfgW4A16_G_1;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* gmem_scale = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qb_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                           TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A16_G128_ASYM: {
        using TileCfg = typename Suite::CfgW4A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* gmem_scale = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W2A16_G128_ASYM: {
        using TileCfg = typename Suite::CfgW2A16_G128;
        using TileA   = GemmTileA<half, Layout::RowMajor, TileCfg>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* gmem_scale = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_wxa16g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_scale, smem_scale_zp, N, K, lane,
                                    TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W8A8_G_1_SYM: {
        using TileCfg = typename Suite::CfgW8A8_G_1;
        using TileA   = QuantTileA<half, Layout::RowMajor, TileCfg, typename TileCfg::QConfigA>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* smem_sa = smem_scale_zp;
        half* smem_sb = smem_scale_zp + TileA::CTA_SCALE_SIZE;
        half* gmem_sa = const_cast<half*>(ptr_scale_zp_a) + tile_m * TileA::CTA_SCALE_SIZE;
        half* gmem_sb = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qab_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_sa, gmem_sb, smem_sa, smem_sb,
                                            M, N, K, lane, TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A4_G_1_SYM: {
        using TileCfg = typename Suite::CfgW4A4_G_1;
        using TileA   = QuantTileA<half, Layout::RowMajor, TileCfg, typename TileCfg::QConfigA>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* smem_sa = smem_scale_zp;
        half* smem_sb = smem_scale_zp + TileA::CTA_SCALE_SIZE;
        half* gmem_sa = const_cast<half*>(ptr_scale_zp_a) + tile_m * TileA::CTA_SCALE_SIZE;
        half* gmem_sb = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_multistage_qab_v2<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_sa, gmem_sb, smem_sa, smem_sb,
                                            M, N, K, lane, TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W4A4_G128_SYM: {
        using TileCfg = typename Suite::CfgW4A4_G128;
        using TileA   = QuantTileA<half, Layout::RowMajor, TileCfg, typename TileCfg::QConfigA>;
        using TileB   = QuantTileB<half, Layout::ColMajor, TileCfg, typename TileCfg::QConfigB>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* smem_sa = smem_scale_zp;
        half* smem_sb = smem_scale_zp + TileCfg::STAGE * TileA::G2S_SCALE_SIZE;
        half* gmem_sa = const_cast<half*>(ptr_scale_zp_a) + tile_m * TileA::CTA_SCALE_SIZE;
        half* gmem_sb = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_w4a4g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_sa, gmem_sb, smem_sa, smem_sb,
                                   M, N, K, lane, TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      case SCHEME_W2A4_G128_SYM: {
        using TileCfg = typename Suite::CfgW4A4_G128;
        using TileA   = QuantTileA<half, Layout::RowMajor, TileCfg, typename TileCfg::QConfigA>;
        using TileB   = QuantTileB_W2A4<TileCfg>;
        using TileC   = GlobalTileC<half, Layout::RowMajor, TileCfg>;
        TileA tile_a(const_cast<half*>(ptr_A), M, K, tile_n, tile_m, TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        TileB tile_b(const_cast<half*>(ptr_B), N, K, tile_n, tile_m, TileCfg::warp_x(), TileCfg::warp_z(), tidx);
        TileC tile_c(ptr_C, M, N, tile_n, tile_m, tidx);
        half* smem_sa = smem_scale_zp;
        half* smem_sb = smem_scale_zp + TileCfg::STAGE * TileA::G2S_SCALE_SIZE;
        half* gmem_sa = const_cast<half*>(ptr_scale_zp_a) + tile_m * TileA::CTA_SCALE_SIZE;
        half* gmem_sb = const_cast<half*>(ptr_scale_zp_b) + tile_n * TileB::CTA_SCALE_SIZE;
        cta_gemm_w4a4g128<TileCfg>(tile_a, tile_b, tile_c, smem, gmem_sa, gmem_sb, smem_sa, smem_sb,
                                   M, N, K, lane, TileCfg::warp_x(), TileCfg::warp_y(), TileCfg::warp_z(), tidx);
        break;
      }
      default:
        break;
    }
    wait_cp_async_group<0>();
    __syncthreads();
  }
}

struct DeviceKernelState {
  bool initialized{false};
  int num_sm{108};
};

static std::mutex g_init_mutex;
static std::array<DeviceKernelState, 16> g_dev_states;

void init_mxmoe_kernels_for_current_device() {
  int dev = 0;
  AT_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 16 && g_dev_states[dev].initialized) return;

  std::lock_guard<std::mutex> lock(g_init_mutex);
  if (dev >= 0 && dev < 16 && g_dev_states[dev].initialized) return;

  int num_sm = 108;
  AT_CUDA_CHECK(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev));

  AT_CUDA_CHECK(cudaFuncSetAttribute(
      hz_fused_wxa16_decode_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      DecodeWxA16Suite::kMaxSmemBytes));
  AT_CUDA_CHECK(cudaFuncSetAttribute(
      hz_fused_gear_kernel<Gear0Decode>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      Gear0Decode::kTotalSmemBytes));
  AT_CUDA_CHECK(cudaFuncSetAttribute(
      hz_fused_gear_kernel<Gear1Medium>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      Gear1Medium::kTotalSmemBytes));
  AT_CUDA_CHECK(cudaFuncSetAttribute(
      hz_fused_gear_kernel<Gear2Prefill>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      Gear2Prefill::kTotalSmemBytes));
  AT_CUDA_CHECK(cudaFuncSetAttribute(
      single_gemm_wxa16_decode_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      DecodeWxA16Suite::kMaxSmemBytes));
  AT_CUDA_CHECK(cudaFuncSetAttribute(
      single_gemm_gear_kernel<Gear0Decode>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      Gear0Decode::kTotalSmemBytes));
  AT_CUDA_CHECK(cudaFuncSetAttribute(
      single_gemm_gear_kernel<Gear1Medium>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      Gear1Medium::kTotalSmemBytes));
  AT_CUDA_CHECK(cudaFuncSetAttribute(
      single_gemm_gear_kernel<Gear2Prefill>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      Gear2Prefill::kTotalSmemBytes));

  if (dev >= 0 && dev < 16) {
    g_dev_states[dev].num_sm = num_sm;
    g_dev_states[dev].initialized = true;
  }
}

int select_auto_gear(int64_t num_tokens, int64_t topk, int64_t num_experts) {
  // Average routed tokens per expert = (num_tokens * topk) / num_experts
  const int64_t total_routed = num_tokens * std::max<int64_t>(topk, 1);
  const int64_t avg_m = total_routed / std::max<int64_t>(num_experts, 1);
  if (num_tokens <= 32 || avg_m <= 16) {
    return 0;  // BM=16
  } else if (num_tokens <= 512 || avg_m <= 64) {
    return 1;  // BM=64
  } else {
    return 2;  // BM=128
  }
}

void mxmoe_group_gemm_cuda(
    torch::Tensor& act_routed,
    torch::Tensor& scale_a_routed,
    torch::Tensor& act_shared,
    torch::Tensor& scale_a_shared,
    torch::Tensor& out_routed,
    torch::Tensor& out_shared,
    const torch::Tensor& expert_offsets,
    const torch::Tensor& b_ptrs,
    const torch::Tensor& scale_b_ptrs,
    const torch::Tensor& schemes,
    int64_t N_routed,
    int64_t K_routed,
    int64_t N_shared,
    int64_t K_shared,
    int64_t num_experts,
    bool has_shared,
    int64_t gear,
    torch::Tensor& meta_ptrs,
    torch::Tensor& meta_ints,
    int64_t wxa16_max_bits = 0,
    int64_t max_tiles_hint = -1) {
  c10::cuda::CUDAGuard guard(act_routed.device());
  init_mxmoe_kernels_for_current_device();

  int dev = 0;
  AT_CUDA_CHECK(cudaGetDevice(&dev));
  const int num_sm = (dev >= 0 && dev < 16) ? g_dev_states[dev].num_sm : 108;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int E = static_cast<int>(num_experts);
  const int E_tot = E + (has_shared ? 1 : 0);
  TORCH_CHECK(meta_ptrs.numel() >= 5 * E_tot, "meta_ptrs workspace too small");
  TORCH_CHECK(meta_ints.numel() >= 5 * E_tot + 4, "meta_ints workspace too small");

  half** base_ptrs = reinterpret_cast<half**>(meta_ptrs.data_ptr<int64_t>());
  half** d_ptr_As      = base_ptrs + 0 * E_tot;
  half** d_ptr_Bs      = base_ptrs + 1 * E_tot;
  half** d_ptr_Cs      = base_ptrs + 2 * E_tot;
  half** d_ptr_scale_a = base_ptrs + 3 * E_tot;
  half** d_ptr_scale_b = base_ptrs + 4 * E_tot;

  int32_t* base_ints = meta_ints.data_ptr<int32_t>();
  dim3* d_problem_sizes       = reinterpret_cast<dim3*>(base_ints);
  int32_t* d_schemes          = base_ints + 3 * E_tot;
  int32_t* d_tiles_prefix_sum = base_ints + 4 * E_tot;
  int32_t* d_problem_count    = base_ints + 5 * E_tot;

  const bool use_fast_wxa16_decode =
      (gear == 0) && (wxa16_max_bits == 2 || wxa16_max_bits == 4 || wxa16_max_bits == 8);

  const int BM_wxa16 = use_fast_wxa16_decode
                           ? DecodeWxA16Suite::BM
                           : ((gear == 0) ? Gear0Decode::BM : ((gear == 1) ? Gear1Medium::BM : Gear2Prefill::BM));
  const int BM_wxax  = (gear == 0) ? Gear0Decode::BM_WXAX : ((gear == 1) ? Gear1Medium::BM_WXAX : Gear2Prefill::BM_WXAX);
  const int BN       = use_fast_wxa16_decode ? DecodeWxA16Suite::BN : 128;

  const int meta_threads = (E_tot <= 256) ? 256 : 1;
  setup_group_gemm_meta_kernel<<<1, meta_threads, 0, stream>>>(
      expert_offsets.data_ptr<int32_t>(),
      b_ptrs.data_ptr<int64_t>(),
      scale_b_ptrs.data_ptr<int64_t>(),
      schemes.data_ptr<int32_t>(),
      reinterpret_cast<half*>(act_routed.data_ptr<at::Half>()),
      reinterpret_cast<half*>(scale_a_routed.data_ptr<at::Half>()),
      has_shared ? reinterpret_cast<half*>(act_shared.data_ptr<at::Half>()) : nullptr,
      has_shared ? reinterpret_cast<half*>(scale_a_shared.data_ptr<at::Half>()) : nullptr,
      reinterpret_cast<half*>(out_routed.data_ptr<at::Half>()),
      has_shared ? reinterpret_cast<half*>(out_shared.data_ptr<at::Half>()) : nullptr,
      static_cast<int>(N_routed),
      static_cast<int>(K_routed),
      static_cast<int>(N_shared),
      static_cast<int>(K_shared),
      E,
      has_shared,
      BM_wxa16,
      BM_wxax,
      BN,
      d_ptr_As,
      d_ptr_Bs,
      d_ptr_Cs,
      d_ptr_scale_a,
      d_ptr_scale_b,
      d_problem_sizes,
      d_schemes,
      d_tiles_prefix_sum,
      d_problem_count);

  if (use_fast_wxa16_decode) {
    uint32_t tile_bytes = DecodeWxA16Suite::kTileBytesW8;
    int max_ctas_per_sm = 4;
    if (wxa16_max_bits == 2) {
      tile_bytes = DecodeWxA16Suite::kTileBytesW2;
      max_ctas_per_sm = 8;
    } else if (wxa16_max_bits == 4) {
      tile_bytes = DecodeWxA16Suite::kTileBytesW4;
      max_ctas_per_sm = 6;
    }
    const uint32_t dyn_smem = tile_bytes + DecodeWxA16Suite::kMaxScaleBytes;
    int grid_ctas = max_ctas_per_sm * num_sm;
    if (max_tiles_hint > 0 && max_tiles_hint < grid_ctas) {
      grid_ctas = static_cast<int>(max_tiles_hint);
    }
    hz_fused_wxa16_decode_kernel<<<dim3(grid_ctas), dim3(32, DecodeWxA16Suite::WARPS), dyn_smem, stream>>>(
        d_ptr_As, d_ptr_Bs, d_ptr_scale_b, d_ptr_Cs,
        d_problem_sizes, d_schemes, d_tiles_prefix_sum, d_problem_count, tile_bytes);
  } else if (gear == 0) {
    int grid_ctas = num_sm;
    if (max_tiles_hint > 0 && max_tiles_hint < grid_ctas) {
      grid_ctas = static_cast<int>(max_tiles_hint);
    }
    hz_fused_gear_kernel<Gear0Decode>
        <<<dim3(grid_ctas), dim3(32, Gear0Decode::WARPS), Gear0Decode::kTotalSmemBytes, stream>>>(
            d_ptr_As, d_ptr_Bs, d_ptr_scale_a, d_ptr_scale_b, d_ptr_Cs,
            d_problem_sizes, d_schemes, d_tiles_prefix_sum, d_problem_count);
  } else if (gear == 1) {
    hz_fused_gear_kernel<Gear1Medium>
        <<<dim3(num_sm), dim3(32, Gear1Medium::WARPS), Gear1Medium::kTotalSmemBytes, stream>>>(
            d_ptr_As, d_ptr_Bs, d_ptr_scale_a, d_ptr_scale_b, d_ptr_Cs,
            d_problem_sizes, d_schemes, d_tiles_prefix_sum, d_problem_count);
  } else {
    hz_fused_gear_kernel<Gear2Prefill>
        <<<dim3(num_sm), dim3(32, Gear2Prefill::WARPS), Gear2Prefill::kTotalSmemBytes, stream>>>(
            d_ptr_As, d_ptr_Bs, d_ptr_scale_a, d_ptr_scale_b, d_ptr_Cs,
            d_problem_sizes, d_schemes, d_tiles_prefix_sum, d_problem_count);
  }
}

// ---------------------------------------------------------------------------
// Module E: Router-Weighted Unpermute + Shared Expert Horizontal Fusion Output
// ---------------------------------------------------------------------------

template <typename OutVecT, typename WeightT>
__global__ void unpermute_and_fuse_shared_kernel(
    const half* __restrict__ down_routed,            // [R, K]
    const half* __restrict__ down_shared,            // [T, K] (nullable)
    const WeightT* __restrict__ topk_weights,        // [T, topk]
    const int32_t* __restrict__ token_topk_slots,    // [T, topk]
    const half* __restrict__ shared_gate_scale,      // [T] (nullable, e.g. Qwen2MoE sigmoid gate)
    OutVecT* __restrict__ output_vec,                // [T, K/2] (half2 or nv_bfloat162)
    float routed_scaling_factor,
    int T,
    int K,
    int topk,
    bool has_shared) {
  // Vectorized 32-bit (2 elements per thread)
  const int K2 = K >> 1;
  const int64_t total_vec = static_cast<int64_t>(T) * K2;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) return;

  const int t  = static_cast<int>(idx / K2);
  const int k2 = static_cast<int>(idx % K2);

  float acc0 = 0.0f;
  float acc1 = 0.0f;

  const int base_pair = t * topk;
  for (int j = 0; j < topk; ++j) {
    const int slot = token_topk_slots[base_pair + j];
    if (slot < 0) continue;
    float w = 0.0f;
    if constexpr (std::is_same_v<WeightT, half>) {
      w = __half2float(topk_weights[base_pair + j]);
    } else {
      w = static_cast<float>(topk_weights[base_pair + j]);
    }
    const half2 v = reinterpret_cast<const half2*>(down_routed)[static_cast<int64_t>(slot) * K2 + k2];
    acc0 += w * __half2float(v.x);
    acc1 += w * __half2float(v.y);
  }

  acc0 *= routed_scaling_factor;
  acc1 *= routed_scaling_factor;

  if (has_shared && down_shared != nullptr) {
    const float sh_s = (shared_gate_scale != nullptr) ? __half2float(shared_gate_scale[t]) : 1.0f;
    const half2 sv = reinterpret_cast<const half2*>(down_shared)[static_cast<int64_t>(t) * K2 + k2];
    acc0 += sh_s * __half2float(sv.x);
    acc1 += sh_s * __half2float(sv.y);
  }

  if constexpr (std::is_same_v<OutVecT, half2>) {
    output_vec[idx] = __floats2half2_rn(acc0, acc1);
  } else {
    output_vec[idx] = __floats2bfloat162_rn(acc0, acc1);
  }
}

void unpermute_and_fuse_shared_cuda(
    const torch::Tensor& down_routed,
    const torch::Tensor& down_shared,
    const torch::Tensor& topk_weights,
    const torch::Tensor& token_topk_slots,
    const c10::optional<torch::Tensor>& shared_gate_scale_opt,
    double routed_scaling_factor,
    bool has_shared,
    torch::Tensor& output) {
  c10::cuda::CUDAGuard guard(down_routed.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int T = static_cast<int>(topk_weights.size(0));
  const int topk = static_cast<int>(topk_weights.size(1));
  const int K = static_cast<int>(output.size(1));
  if (T <= 0) return;

  auto w_contig = topk_weights.contiguous();
  const half* sh_scale_ptr = nullptr;
  if (shared_gate_scale_opt.has_value() && shared_gate_scale_opt.value().defined() &&
      shared_gate_scale_opt.value().numel() > 0) {
    TORCH_CHECK(shared_gate_scale_opt.value().dtype() == torch::kFloat16);
    sh_scale_ptr = reinterpret_cast<const half*>(shared_gate_scale_opt.value().data_ptr<at::Half>());
  }

  const int64_t total_vec = static_cast<int64_t>(T) * (K >> 1);
  const int threads = 256;
  const int blocks  = static_cast<int>((total_vec + threads - 1) / threads);

  if (output.dtype() == torch::kFloat16) {
    half2* out_ptr = reinterpret_cast<half2*>(output.data_ptr<at::Half>());
    if (w_contig.dtype() == torch::kFloat16) {
      unpermute_and_fuse_shared_kernel<half2, half><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const half*>(down_routed.data_ptr<at::Half>()),
          has_shared ? reinterpret_cast<const half*>(down_shared.data_ptr<at::Half>()) : nullptr,
          reinterpret_cast<const half*>(w_contig.data_ptr<at::Half>()),
          token_topk_slots.data_ptr<int32_t>(),
          sh_scale_ptr, out_ptr, static_cast<float>(routed_scaling_factor),
          T, K, topk, has_shared);
    } else if (w_contig.dtype() == torch::kFloat32) {
      unpermute_and_fuse_shared_kernel<half2, float><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const half*>(down_routed.data_ptr<at::Half>()),
          has_shared ? reinterpret_cast<const half*>(down_shared.data_ptr<at::Half>()) : nullptr,
          w_contig.data_ptr<float>(),
          token_topk_slots.data_ptr<int32_t>(),
          sh_scale_ptr, out_ptr, static_cast<float>(routed_scaling_factor),
          T, K, topk, has_shared);
    } else {
      TORCH_CHECK(false, "topk_weights must be float16 or float32");
    }
  } else if (output.dtype() == torch::kBFloat16) {
    nv_bfloat162* out_ptr = reinterpret_cast<nv_bfloat162*>(output.data_ptr<at::BFloat16>());
    if (w_contig.dtype() == torch::kFloat16) {
      unpermute_and_fuse_shared_kernel<nv_bfloat162, half><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const half*>(down_routed.data_ptr<at::Half>()),
          has_shared ? reinterpret_cast<const half*>(down_shared.data_ptr<at::Half>()) : nullptr,
          reinterpret_cast<const half*>(w_contig.data_ptr<at::Half>()),
          token_topk_slots.data_ptr<int32_t>(),
          sh_scale_ptr, out_ptr, static_cast<float>(routed_scaling_factor),
          T, K, topk, has_shared);
    } else if (w_contig.dtype() == torch::kFloat32) {
      unpermute_and_fuse_shared_kernel<nv_bfloat162, float><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const half*>(down_routed.data_ptr<at::Half>()),
          has_shared ? reinterpret_cast<const half*>(down_shared.data_ptr<at::Half>()) : nullptr,
          w_contig.data_ptr<float>(),
          token_topk_slots.data_ptr<int32_t>(),
          sh_scale_ptr, out_ptr, static_cast<float>(routed_scaling_factor),
          T, K, topk, has_shared);
    } else {
      TORCH_CHECK(false, "topk_weights must be float16 or float32");
    }
  } else {
    TORCH_CHECK(false, "output must be float16 or bfloat16");
  }
}

// ---------------------------------------------------------------------------
// Module F: End-to-End Full MoE Layer Forward (Single C++ Entry, Graph-Safe)
// ---------------------------------------------------------------------------

torch::Tensor moe_forward_cuda(
    const torch::Tensor& hidden_states,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const c10::optional<torch::Tensor>& shared_gate_scale_opt,
    const torch::Tensor& b_ptrs_gu,
    const torch::Tensor& scale_b_ptrs_gu,
    const torch::Tensor& schemes_gu,
    const torch::Tensor& b_ptrs_down,
    const torch::Tensor& scale_b_ptrs_down,
    const torch::Tensor& schemes_down,
    int64_t num_experts,
    int64_t N_routed,
    int64_t N_shared,
    bool has_shared,
    double routed_scaling_factor,
    int64_t gear_override,
    // Pre-allocated workspace tensors:
    torch::Tensor& expert_counts,
    torch::Tensor& pair_local_offset,
    torch::Tensor& expert_offsets,
    torch::Tensor& sorted_token_ids,
    torch::Tensor& sorted_expert_ids,
    torch::Tensor& token_topk_slots,
    torch::Tensor& act1_routed,
    torch::Tensor& scale1_routed,
    torch::Tensor& act1_shared,
    torch::Tensor& scale1_shared,
    torch::Tensor& gu_out_routed,
    torch::Tensor& gu_out_shared,
    torch::Tensor& act2_routed,
    torch::Tensor& scale2_routed,
    torch::Tensor& act2_shared,
    torch::Tensor& scale2_shared,
    torch::Tensor& down_out_routed,
    torch::Tensor& down_out_shared,
    torch::Tensor& meta_ptrs,
    torch::Tensor& meta_ints,
    torch::Tensor& final_out,
    int64_t gu_wxa16_max_bits = 0,
    int64_t down_wxa16_max_bits = 0) {
  TORCH_CHECK(hidden_states.is_cuda() &&
              (hidden_states.dtype() == torch::kFloat16 || hidden_states.dtype() == torch::kBFloat16) &&
              hidden_states.dim() == 2);
  const int64_t T = hidden_states.size(0);
  const int64_t K = hidden_states.size(1);
  const int64_t topk = topk_ids.size(1);
  if (T == 0) return final_out.slice(0, 0, 0);

  const int64_t gear = (gear_override >= 0) ? gear_override : select_auto_gear(T, topk, num_experts);

  auto calc_max_tiles_hint = [&](int64_t n_routed_out, int64_t n_shared_out, int64_t wxa16_bits) -> int64_t {
    if (gear != 0) return -1;
    const bool fast_wxa16 = (wxa16_bits == 2 || wxa16_bits == 4 || wxa16_bits == 8);
    const int64_t bm_min = 16;
    const int64_t bn_cur = fast_wxa16 ? DecodeWxA16Suite::BN : 128;
    const int64_t max_routed_m_tiles = (T * topk) / bm_min + std::min<int64_t>(num_experts, T * topk);
    const int64_t routed_n_tiles = (n_routed_out + bn_cur - 1) / bn_cur;
    int64_t tot = max_routed_m_tiles * routed_n_tiles;
    if (has_shared) {
      const int64_t sh_m_tiles = (T + bm_min - 1) / bm_min;
      const int64_t sh_n_tiles = (n_shared_out + bn_cur - 1) / bn_cur;
      tot += sh_m_tiles * sh_n_tiles;
    }
    return tot;
  };

  // 1. Routing sort
  moe_route_sort_cuda(
      topk_ids, num_experts, has_shared,
      expert_counts, pair_local_offset, expert_offsets,
      sorted_token_ids, sorted_expert_ids, token_topk_slots);

  // 2. Gather + GEMM1 heterogeneous activation quantization
  permute_and_quant_act_cuda(
      hidden_states, expert_offsets, sorted_token_ids, sorted_expert_ids, schemes_gu,
      num_experts, has_shared, topk,
      act1_routed, scale1_routed, act1_shared, scale1_shared);

  // 3. Horizontally-fused Group-GEMM 1 (gate_up across routed + shared experts)
  mxmoe_group_gemm_cuda(
      act1_routed, scale1_routed, act1_shared, scale1_shared,
      gu_out_routed, gu_out_shared,
      expert_offsets, b_ptrs_gu, scale_b_ptrs_gu, schemes_gu,
      2 * N_routed, K, 2 * N_shared, K,
      num_experts, has_shared, gear,
      meta_ptrs, meta_ints, gu_wxa16_max_bits,
      calc_max_tiles_hint(2 * N_routed, 2 * N_shared, gu_wxa16_max_bits));

  // 4. Fused SiLU*Mul + GEMM2 heterogeneous activation quantization
  silu_mul_and_quant_act_cuda(
      gu_out_routed, gu_out_shared, expert_offsets, sorted_expert_ids, schemes_down,
      num_experts, has_shared, T, topk, N_routed, N_shared,
      act2_routed, scale2_routed, act2_shared, scale2_shared);

  // 5. Horizontally-fused Group-GEMM 2 (down across routed + shared experts)
  mxmoe_group_gemm_cuda(
      act2_routed, scale2_routed, act2_shared, scale2_shared,
      down_out_routed, down_out_shared,
      expert_offsets, b_ptrs_down, scale_b_ptrs_down, schemes_down,
      K, N_routed, K, N_shared,
      num_experts, has_shared, gear,
      meta_ptrs, meta_ints, down_wxa16_max_bits,
      calc_max_tiles_hint(K, K, down_wxa16_max_bits));

  // 6. Router-weighted Unpermute + Shared-expert output fusion
  auto out_slice = final_out.slice(0, 0, T);
  unpermute_and_fuse_shared_cuda(
      down_out_routed, down_out_shared, topk_weights, token_topk_slots,
      shared_gate_scale_opt, routed_scaling_factor, has_shared, out_slice);

  return out_slice;
}

// ---------------------------------------------------------------------------
// Module G: Standalone Single-Matrix Quantized Linear Forward (Graph-Safe)
// ---------------------------------------------------------------------------

__global__ void cast_bf16_to_fp16_vec2_kernel(
    const nv_bfloat162* __restrict__ src,
    half2* __restrict__ dst,
    int64_t num_vec2) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_vec2) return;
  const float2 f2 = __bfloat1622float2(src[idx]);
  dst[idx] = __floats2half2_rn(f2.x, f2.y);
}

template <typename InT>
__global__ void quant_act_linear_kernel(
    const InT* __restrict__ x,          // [M, K]
    half* __restrict__ act_out,         // [M, K] (packed int4/int8 inside half buffer)
    half* __restrict__ scale_out,       // [M * (K / 128)]
    int M,
    int K,
    int qtag) {
  __shared__ float smem_red[8];
  const int m = blockIdx.x;
  if (m >= M) return;
  const InT* src_row = x + static_cast<int64_t>(m) * K;
  quantize_or_copy_row_cta256(
      [&](int k) { return to_half_elem(src_row[k]); },
      K, qtag, m, M, act_out, scale_out, smem_red);
}

template <typename OutT>
__global__ void copy_slice_fp16_to_out_kernel(
    const half* __restrict__ src,  // [M, N_pad]
    OutT* __restrict__ dst,        // [M, N_orig]
    int M,
    int N_orig,
    int N_pad) {
  const int64_t total = static_cast<int64_t>(M) * N_orig;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int m = static_cast<int>(idx / N_orig);
  const int n = static_cast<int>(idx % N_orig);
  const half v = src[static_cast<int64_t>(m) * N_pad + n];
  if constexpr (std::is_same_v<OutT, half>) {
    dst[idx] = v;
  } else {
    dst[idx] = __float2bfloat16_rn(__half2float(v));
  }
}

torch::Tensor linear_forward_cuda(
    const torch::Tensor& x,
    const torch::Tensor& qweight,
    const torch::Tensor& qscale,
    int64_t scheme,
    int64_t N_orig,
    int64_t N_pad,
    torch::Tensor& ws_act,
    torch::Tensor& ws_scale_a,
    torch::Tensor& ws_out_fp16) {
  TORCH_CHECK(x.is_cuda() && (x.dtype() == torch::kFloat16 || x.dtype() == torch::kBFloat16) && x.dim() == 2,
              "x must be 2D CUDA float16 or bfloat16 [M, K]");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  TORCH_CHECK(K % 128 == 0 && N_pad % 128 == 0 && N_orig <= N_pad);

  auto out = torch::empty({M, N_orig}, x.options());
  if (M == 0) return out;

  c10::cuda::CUDAGuard device_guard(x.device());
  init_mxmoe_kernels_for_current_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int dev = x.get_device();
  const int num_sm = (dev >= 0 && dev < 16) ? g_dev_states[dev].num_sm : 108;

  const int32_t sch = static_cast<int32_t>(scheme);
  const int qtag = scheme_to_act_qtag(sch);

  const half* act_ptr = nullptr;
  const half* scale_a_ptr = nullptr;

  if (qtag == ACT_FP16) {
    if (x.dtype() == torch::kFloat16) {
      act_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    } else {
      const int64_t num_vec2 = (static_cast<int64_t>(M) * K) >> 1;
      cast_bf16_to_fp16_vec2_kernel<<<static_cast<int>((num_vec2 + 255) / 256), 256, 0, stream>>>(
          reinterpret_cast<const nv_bfloat162*>(x.data_ptr<at::BFloat16>()),
          reinterpret_cast<half2*>(ws_act.data_ptr<at::Half>()),
          num_vec2);
      act_ptr = reinterpret_cast<const half*>(ws_act.data_ptr<at::Half>());
    }
  } else {
    half* act_buf = reinterpret_cast<half*>(ws_act.data_ptr<at::Half>());
    half* sc_buf  = reinterpret_cast<half*>(ws_scale_a.data_ptr<at::Half>());
    if (x.dtype() == torch::kFloat16) {
      quant_act_linear_kernel<half><<<M, 256, 0, stream>>>(
          reinterpret_cast<const half*>(x.data_ptr<at::Half>()), act_buf, sc_buf, M, K, qtag);
    } else {
      quant_act_linear_kernel<nv_bfloat16><<<M, 256, 0, stream>>>(
          reinterpret_cast<const nv_bfloat16*>(x.data_ptr<at::BFloat16>()), act_buf, sc_buf, M, K, qtag);
    }
    act_ptr = act_buf;
    scale_a_ptr = sc_buf;
  }

  const bool direct_out = (x.dtype() == torch::kFloat16 && N_orig == N_pad);
  half* gemm_out_ptr = direct_out
                           ? reinterpret_cast<half*>(out.data_ptr<at::Half>())
                           : reinterpret_cast<half*>(ws_out_fp16.data_ptr<at::Half>());
  const half* b_ptr = reinterpret_cast<const half*>(qweight.data_ptr<at::Half>());
  const half* sb_ptr = (qscale.defined() && qscale.numel() > 0)
                           ? reinterpret_cast<const half*>(qscale.data_ptr<at::Half>())
                           : nullptr;

  const bool is_wxa16 = (!is_wxax_scheme(sch)) && (sch != SCHEME_FP16);
  if (is_wxa16 && M <= 16) {
    using DSuite = DecodeWxA16Suite;
    uint32_t tile_bytes = DSuite::kTileBytesW8;
    if (sch == SCHEME_W2A16_G128_ASYM) {
      tile_bytes = DSuite::kTileBytesW2;
    } else if (sch == SCHEME_W4A16_G128_ASYM || sch == SCHEME_W4A16_G_1_ASYM) {
      tile_bytes = DSuite::kTileBytesW4;
    }
    const uint32_t smem_bytes = tile_bytes + DSuite::kMaxScaleBytes;
    const int num_tiles = ((M + DSuite::BM - 1) / DSuite::BM) * ((static_cast<int>(N_pad) + DSuite::BN - 1) / DSuite::BN);
    const int grid = std::min(num_tiles, num_sm * 8);
    const dim3 block(32, DSuite::WARPS, 1);
    single_gemm_wxa16_decode_kernel<<<grid, block, smem_bytes, stream>>>(
        act_ptr, b_ptr, sb_ptr, gemm_out_ptr, M, static_cast<int>(N_pad), K, sch, tile_bytes);
  } else if (M <= 32) {
    using Suite = Gear0Decode;
    const int bm = is_wxax_scheme(sch) ? Suite::BM_WXAX : Suite::BM;
    const int num_tiles = ((M + bm - 1) / bm) * ((static_cast<int>(N_pad) + Suite::BN - 1) / Suite::BN);
    const int grid = std::min(num_tiles, num_sm * 4);
    const dim3 block(32, Suite::WARPS, 1);
    single_gemm_gear_kernel<Suite><<<grid, block, Suite::kTotalSmemBytes, stream>>>(
        act_ptr, b_ptr, scale_a_ptr, sb_ptr, gemm_out_ptr, M, static_cast<int>(N_pad), K, sch);
  } else if (M <= 128) {
    using Suite = Gear1Medium;
    const int bm = is_wxax_scheme(sch) ? Suite::BM_WXAX : Suite::BM;
    const int num_tiles = ((M + bm - 1) / bm) * ((static_cast<int>(N_pad) + Suite::BN - 1) / Suite::BN);
    const int grid = std::min(num_tiles, num_sm * 4);
    const dim3 block(32, Suite::WARPS, 1);
    single_gemm_gear_kernel<Suite><<<grid, block, Suite::kTotalSmemBytes, stream>>>(
        act_ptr, b_ptr, scale_a_ptr, sb_ptr, gemm_out_ptr, M, static_cast<int>(N_pad), K, sch);
  } else {
    using Suite = Gear2Prefill;
    const int bm = is_wxax_scheme(sch) ? Suite::BM_WXAX : Suite::BM;
    const int num_tiles = ((M + bm - 1) / bm) * ((static_cast<int>(N_pad) + Suite::BN - 1) / Suite::BN);
    const int grid = std::min(num_tiles, num_sm * 2);
    const dim3 block(32, Suite::WARPS, 1);
    single_gemm_gear_kernel<Suite><<<grid, block, Suite::kTotalSmemBytes, stream>>>(
        act_ptr, b_ptr, scale_a_ptr, sb_ptr, gemm_out_ptr, M, static_cast<int>(N_pad), K, sch);
  }

  if (!direct_out) {
    const int64_t total = static_cast<int64_t>(M) * N_orig;
    const int blocks = static_cast<int>((total + 255) / 256);
    if (out.dtype() == torch::kFloat16) {
      copy_slice_fp16_to_out_kernel<half><<<blocks, 256, 0, stream>>>(
          gemm_out_ptr, reinterpret_cast<half*>(out.data_ptr<at::Half>()),
          M, static_cast<int>(N_orig), static_cast<int>(N_pad));
    } else {
      copy_slice_fp16_to_out_kernel<nv_bfloat16><<<blocks, 256, 0, stream>>>(
          gemm_out_ptr, reinterpret_cast<nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          M, static_cast<int>(N_orig), static_cast<int>(N_pad));
    }
  }
  return out;
}

}  // namespace mxmoe_rt

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init_kernels", &mxmoe_rt::init_mxmoe_kernels_for_current_device);
  m.def("select_auto_gear", &mxmoe_rt::select_auto_gear);
  m.def("pack_int_weight", &mxmoe_rt::pack_int_weight_cuda);
  m.def("pack_int_weight_host_ref", &mxmoe_rt::pack_int_weight_host_ref);
  m.def("moe_route_sort", &mxmoe_rt::moe_route_sort_cuda);
  m.def("permute_and_quant_act", &mxmoe_rt::permute_and_quant_act_cuda);
  m.def("silu_mul_and_quant_act", &mxmoe_rt::silu_mul_and_quant_act_cuda);
  m.def(
      "mxmoe_group_gemm",
      &mxmoe_rt::mxmoe_group_gemm_cuda,
      py::arg("act_routed"),
      py::arg("scale_a_routed"),
      py::arg("act_shared"),
      py::arg("scale_a_shared"),
      py::arg("out_routed"),
      py::arg("out_shared"),
      py::arg("expert_offsets"),
      py::arg("b_ptrs"),
      py::arg("scale_b_ptrs"),
      py::arg("schemes"),
      py::arg("N_routed"),
      py::arg("K_routed"),
      py::arg("N_shared"),
      py::arg("K_shared"),
      py::arg("num_experts"),
      py::arg("has_shared"),
      py::arg("gear"),
      py::arg("meta_ptrs"),
      py::arg("meta_ints"),
      py::arg("wxa16_max_bits") = 0,
      py::arg("max_tiles_hint") = -1);
  m.def("unpermute_and_fuse_shared", &mxmoe_rt::unpermute_and_fuse_shared_cuda);
  m.def(
      "moe_forward",
      &mxmoe_rt::moe_forward_cuda,
      py::arg("hidden_states"),
      py::arg("topk_ids"),
      py::arg("topk_weights"),
      py::arg("shared_gate_scale_opt"),
      py::arg("b_ptrs_gu"),
      py::arg("scale_b_ptrs_gu"),
      py::arg("schemes_gu"),
      py::arg("b_ptrs_down"),
      py::arg("scale_b_ptrs_down"),
      py::arg("schemes_down"),
      py::arg("num_experts"),
      py::arg("N_routed"),
      py::arg("N_shared"),
      py::arg("has_shared"),
      py::arg("routed_scaling_factor"),
      py::arg("gear_override"),
      py::arg("expert_counts"),
      py::arg("pair_local_offset"),
      py::arg("expert_offsets"),
      py::arg("sorted_token_ids"),
      py::arg("sorted_expert_ids"),
      py::arg("token_topk_slots"),
      py::arg("act1_routed"),
      py::arg("scale1_routed"),
      py::arg("act1_shared"),
      py::arg("scale1_shared"),
      py::arg("gu_out_routed"),
      py::arg("gu_out_shared"),
      py::arg("act2_routed"),
      py::arg("scale2_routed"),
      py::arg("act2_shared"),
      py::arg("scale2_shared"),
      py::arg("down_out_routed"),
      py::arg("down_out_shared"),
      py::arg("meta_ptrs"),
      py::arg("meta_ints"),
      py::arg("final_out"),
      py::arg("gu_wxa16_max_bits") = 0,
      py::arg("down_wxa16_max_bits") = 0);
  m.def(
      "linear_forward",
      &mxmoe_rt::linear_forward_cuda,
      py::arg("x"),
      py::arg("qweight"),
      py::arg("qscale"),
      py::arg("scheme"),
      py::arg("N_orig"),
      py::arg("N_pad"),
      py::arg("ws_act"),
      py::arg("ws_scale_a"),
      py::arg("ws_out_fp16"));
}
