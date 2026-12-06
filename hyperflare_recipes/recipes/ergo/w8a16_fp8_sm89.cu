// ============================================================================
// Native SM89 (Ada Lovelace, RTX 4090 D) Static-Weight W8A16 FP8 Split-K
// Native-BF16 Tensor-Core GEMV/GEMM (`w8a16_fp8_sm89.cu`)
//
// Computes Y[M, N] = (X[M, K] @ W_fp8[N, K]^T) * W_scale[N]
//   - X:       [M, K] BF16 (ZERO runtime activation quantization, ZERO FP16 clamp!)
//   - W_fp8:   [N, K] FP8 E4M3FN row-major (exact same layout as torch._scaled_mm!)
//   - W_scale: [N] FP32 per-row weight scale
//   - Y:       [M, N] BF16 or FP32 (supports lm_head_verify FP32 & router FP32!)
//
// Uses native `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` so BF16
// activations (including DSpark values up to 215k) pass untouched with exact
// FP32 accumulation, while FP8 weights convert bit-exact via `cvt.rn.f16x2.e4m3x2`
// -> bf16x2 (hidden behind GDDR6X latency).
// ============================================================================
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ uint32_t fp8x2_e4m3_to_bf16x2_u32(uint16_t x) {
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u32) : "h"(x));
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_u32);
    float2 f2 = __half22float2(h2);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void fp8x16_to_bf16x8x2(uint4 raw, uint4& lo, uint4& hi) {
    lo.x = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(raw.x & 0xFFFFu));
    lo.y = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(raw.x >> 16));
    lo.z = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(raw.y & 0xFFFFu));
    lo.w = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(raw.y >> 16));
    hi.x = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(raw.z & 0xFFFFu));
    hi.y = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(raw.z >> 16));
    hi.z = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(raw.w & 0xFFFFu));
    hi.w = fp8x2_e4m3_to_bf16x2_u32(static_cast<uint16_t>(raw.w >> 16));
}

// ============================================================================
// Templated W8A16 BF16-MMA Split-K Kernel:
//   WARPS_N in {1, 2} (BN = 16 or 32), WARPS_K = 4 / WARPS_N (4 or 2)
//   MAX_MT in {1, 2, 5} (M <= 8, 16, 40)
//   ZERO __syncthreads() in K-loop! Shared-memory union for final reduction!
// ============================================================================
template <int WARPS_N, int MAX_MT, bool OUT_FP32>
__device__ __forceinline__ void w8a16_fp8_bf16mma_impl(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w_fp8,
    const float*    __restrict__ w_scale,
    void*           __restrict__ out_ptr,
    float*          __restrict__ partial,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k
) {
    constexpr int NUM_WARPS = 4;
    constexpr int WARPS_K = NUM_WARPS / WARPS_N;
    constexpr int BN = WARPS_N * 16;
    constexpr int MAX_M = MAX_MT * 8;

    const int n_block = static_cast<int>(blockIdx.x);
    const int k_split = static_cast<int>(blockIdx.y);
    const int n0_cta  = n_block * BN;
    if (n0_cta >= N) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = warp / WARPS_K;     // 0..WARPS_N-1
    const int warp_k = warp % WARPS_K;     // 0..WARPS_K-1
    const int n0     = n0_cta + warp_n * 16;
    const int g      = lane >> 2;          // 0..7
    const int t      = lane & 3;           // 0..3

    const int total_k64 = K >> 6;
    const int k64_per_split = (total_k64 + split_k - 1) / split_k;
    const int k64_start = k_split * k64_per_split;
    const int k64_end   = min(total_k64, k64_start + k64_per_split);

    union SmemBuf {
        struct {
            uint4 sm_w[NUM_WARPS][16][8];
            uint4 sm_x[NUM_WARPS][MAX_M][8];
        } tile;
        float sm_red[WARPS_K][MAX_M][BN];
    };
    alignas(16) __shared__ SmemBuf sm;

    const int a_ld_row = lane & 15;
    const int a_ld_c   = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_c   = (lane >> 3) & 1;

    float acc[MAX_MT][4];
    #pragma unroll
    for (int mt = 0; mt < MAX_MT; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    const bool n_valid = (n0 < N);
    const uint8_t* w_row0 = w_fp8 + static_cast<int64_t>(n0 + g) * K;
    const uint8_t* w_row1 = w_fp8 + static_cast<int64_t>(n0 + g + 8) * K;

    if (n_valid) {
        for (int k64 = k64_start + warp_k; k64 < k64_end; k64 += WARPS_K) {
            const int k_off16 = (k64 << 6) + (t << 4);
            const int sw_g = g & 7;

            // 1. Load W[16, 64] FP8 (coalesced 128-bit) -> bit-exact BF16 in swizzled SMEM
            uint4 raw_w0 = __ldg(reinterpret_cast<const uint4*>(w_row0 + k_off16));
            uint4 raw_w1 = __ldg(reinterpret_cast<const uint4*>(w_row1 + k_off16));
            uint4 w0_lo, w0_hi, w1_lo, w1_hi;
            fp8x16_to_bf16x8x2(raw_w0, w0_lo, w0_hi);
            fp8x16_to_bf16x8x2(raw_w1, w1_lo, w1_hi);
            sm.tile.sm_w[warp][g    ][(t << 1)       ^ sw_g] = w0_lo;
            sm.tile.sm_w[warp][g    ][((t << 1) + 1) ^ sw_g] = w0_hi;
            sm.tile.sm_w[warp][g + 8][(t << 1)       ^ sw_g] = w1_lo;
            sm.tile.sm_w[warp][g + 8][((t << 1) + 1) ^ sw_g] = w1_hi;

            // 2. Load X[M, 64] BF16 directly (ZERO conversion, 100% L1/L2 resident!)
            #pragma unroll
            for (int mt = 0; mt < MAX_MT; ++mt) {
                const int m_idx = mt * 8 + g;
                uint4 x_lo = make_uint4(0u, 0u, 0u, 0u);
                uint4 x_hi = make_uint4(0u, 0u, 0u, 0u);
                if (m_idx < M) {
                    const uint16_t* xp = x_bf16 + static_cast<int64_t>(m_idx) * K + k_off16;
                    x_lo = __ldg(reinterpret_cast<const uint4*>(xp));
                    x_hi = __ldg(reinterpret_cast<const uint4*>(xp + 8));
                }
                sm.tile.sm_x[warp][m_idx][(t << 1)       ^ sw_g] = x_lo;
                sm.tile.sm_x[warp][m_idx][((t << 1) + 1) ^ sw_g] = x_hi;
            }
            __syncwarp();

            // 3. 4 K16 native BF16 Tensor-Core steps (reusing W across all MAX_MT M-tiles!)
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int a_col = (ks << 1) + a_ld_c;
                const uint32_t a_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sm.tile.sm_w[warp][a_ld_row][a_col ^ (a_ld_row & 7)])
                );
                uint32_t a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr)
                );
                const int b_col = (ks << 1) + b_ld_c;
                #pragma unroll
                for (int mt = 0; mt < MAX_MT; ++mt) {
                    const int bm = mt * 8 + b_ld_row;
                    const uint32_t b_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sm.tile.sm_x[warp][bm][b_col ^ (b_ld_row & 7)])
                    );
                    uint32_t b0, b1;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                        : "=r"(b0), "=r"(b1) : "r"(b_addr)
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            __syncwarp();
        }
    }

    __syncthreads(); // Ensure tile union is no longer read before writing sm_red!
    if (n_valid) {
        const int n_off = warp_n * 16;
        #pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            const int m0 = mt * 8 + (t << 1);
            sm.sm_red[warp_k][m0    ][n_off + g    ] = acc[mt][0];
            sm.sm_red[warp_k][m0 + 1][n_off + g    ] = acc[mt][1];
            sm.sm_red[warp_k][m0    ][n_off + g + 8] = acc[mt][2];
            sm.sm_red[warp_k][m0 + 1][n_off + g + 8] = acc[mt][3];
        }
    }
    __syncthreads();

    const int total_out = M * BN;
    for (int idx = tid; idx < total_out; idx += NUM_WARPS * 32) {
        const int m_idx = idx / BN;
        const int n_loc = idx - m_idx * BN;
        const int n_glb = n0_cta + n_loc;
        if (n_glb >= N) continue;
        float val = 0.0f;
        #pragma unroll
        for (int wk = 0; wk < WARPS_K; ++wk) {
            val += sm.sm_red[wk][m_idx][n_loc];
        }
        if (split_k > 1) {
            partial[(static_cast<int64_t>(k_split) * M + m_idx) * N + n_glb] = val;
        } else {
            val *= __ldg(&w_scale[n_glb]);
            if constexpr (OUT_FP32) {
                reinterpret_cast<float*>(out_ptr)[static_cast<int64_t>(m_idx) * N + n_glb] = val;
            } else {
                reinterpret_cast<uint16_t*>(out_ptr)[static_cast<int64_t>(m_idx) * N + n_glb] = f32_to_bf16(val);
            }
        }
    }
}

// BN=16 (WARPS_N=1, WARPS_K=4)
extern "C" __global__ void __launch_bounds__(128, 4) w8a16_bn16_m8_bf16(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<1, 1, false>(x, w, ws, out, p, M, N, K, sk); }

extern "C" __global__ void __launch_bounds__(128, 4) w8a16_bn16_m16_bf16(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<1, 2, false>(x, w, ws, out, p, M, N, K, sk); }

extern "C" __global__ void __launch_bounds__(128, 2) w8a16_bn16_m40_bf16(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<1, 5, false>(x, w, ws, out, p, M, N, K, sk); }

extern "C" __global__ void __launch_bounds__(128, 4) w8a16_bn16_m8_fp32(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<1, 1, true>(x, w, ws, out, p, M, N, K, sk); }

extern "C" __global__ void __launch_bounds__(128, 4) w8a16_bn16_m16_fp32(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<1, 2, true>(x, w, ws, out, p, M, N, K, sk); }

extern "C" __global__ void __launch_bounds__(128, 2) w8a16_bn16_m40_fp32(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<1, 5, true>(x, w, ws, out, p, M, N, K, sk); }

// BN=32 (WARPS_N=2, WARPS_K=2)
extern "C" __global__ void __launch_bounds__(128, 4) w8a16_bn32_m8_bf16(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<2, 1, false>(x, w, ws, out, p, M, N, K, sk); }

extern "C" __global__ void __launch_bounds__(128, 4) w8a16_bn32_m16_bf16(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<2, 2, false>(x, w, ws, out, p, M, N, K, sk); }

extern "C" __global__ void __launch_bounds__(128, 2) w8a16_bn32_m40_bf16(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<2, 5, false>(x, w, ws, out, p, M, N, K, sk); }

extern "C" __global__ void __launch_bounds__(128, 4) w8a16_bn32_m8_fp32(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<2, 1, true>(x, w, ws, out, p, M, N, K, sk); }

extern "C" __global__ void __launch_bounds__(128, 4) w8a16_bn32_m16_fp32(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<2, 2, true>(x, w, ws, out, p, M, N, K, sk); }

extern "C" __global__ void __launch_bounds__(128, 2) w8a16_bn32_m40_fp32(
    const uint16_t* x, const uint8_t* w, const float* ws, void* out, float* p, int32_t M, int32_t N, int32_t K, int32_t sk
) { w8a16_fp8_bf16mma_impl<2, 5, true>(x, w, ws, out, p, M, N, K, sk); }

// Deterministic Split-K reduction + per-row weight scale + BF16/FP32 epilogue
extern "C" __global__ void w8a16_fp8_splitk_reduce_bf16(
    const float* __restrict__ partial,
    const float* __restrict__ w_scale,
    uint16_t*    __restrict__ out,
    int32_t M, int32_t N, int32_t split_k
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = M * N;
    if (idx >= total) return;
    const int n = idx % N;
    const int64_t stride = static_cast<int64_t>(total);
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) sum += partial[s * stride + idx];
    out[idx] = f32_to_bf16(sum * __ldg(&w_scale[n]));
}

extern "C" __global__ void w8a16_fp8_splitk_reduce_fp32(
    const float* __restrict__ partial,
    const float* __restrict__ w_scale,
    float*       __restrict__ out,
    int32_t M, int32_t N, int32_t split_k
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = M * N;
    if (idx >= total) return;
    const int n = idx % N;
    const int64_t stride = static_cast<int64_t>(total);
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) sum += partial[s * stride + idx];
    out[idx] = sum * __ldg(&w_scale[n]);
}
