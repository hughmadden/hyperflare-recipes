// ============================================================================
// Wave-5 Native SM89 (Ada Lovelace, RTX 4090 D) Amazon Ergo TFQ5 (3.0 bpw)
// Hybrid Attn=TP8 / MoE=EP8 (E_local=32, H=8192, I_full=4096) Kernel Suite
//
// Compiled to pure ELF64 cubin (CUDA_DISABLE_JIT=1 / cuModuleLoadData ready):
//   nvcc -O3 --use_fast_math -std=c++17 --cubin -arch=sm_89 ergo_tfq5_ep8_sm89.cu
//
// Zero CPU sync on variable M_e (100% static CUDA Graph safe), 0 B stack frame,
// 0 B register spills, all kernels <= 48 KiB static SMEM!
//
// Components:
//   0. EP8 Route Grouping (global_to_local filter + d_counts/d_offsets +
//      route_to_pos + ErgoTask descriptors for BM in {16, 32, 64, 128}).
//   1. Engine A: Fused Single-Launch Grouped TFQ5 Prefill (BM=64 1x8 warps &
//      BM=128 4x4 warps with XOR-swizzled ldmatrix, FP16, FP8 e4m3, and
//      hybrid FP8-up -> FP16-down).
//   2. Engine B: Bank-Free Direct TFQ5 Dequant (FP16 & E4M3, 128B coalesced)
//      + Device-Count-Aware Persistent SM89 TC GEMMs (3-stage cp.async,
//      XOR-swizzled ldmatrix.x4, full-rate m16n8k16 FP16 & m16n8k32 FP8 with
//      native 128x128 TFQ5 sc + 1x128 act_sc) + Fused Prep / Epilogue /
//      FWHT+RMSNorm+Accum glue kernels.
//   3. EP8 Decode (T=1..144) with bank-free LUT, I=4096 streaming & split-K
//      down (including fast nb==1 chunked-8 path) + EP8 Fused Local Finalize
//      (exact FP32 per-expert RMSNorm + BF16 round + router_weight + accum).
// ============================================================================
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math.h>

static constexpr int RATE_X2 = 6;                    // 3.0 bpw (Ergo-TFQ-Balanced)
static constexpr uint32_t TW = 4u * RATE_X2;         // 24 u32 words (96 B) per 16x16 tile
static constexpr uint32_t BLK_WORDS = 64u * TW;      // 1536 u32 words (6144 B) per 128x128 block
static constexpr uint32_t MAX_GLOBAL_EXPERTS = 512u; // covers E_total=256 with headroom
static constexpr uint32_t MAX_LOCAL_EXPERTS  = 128u; // exact EP2xTP4 (128 experts/socket)

// 16-byte aligned task descriptor (slot >= 0 -> VRAM[slot]; slot <= -2 -> stage[-slot-2]; -1 -> Host[eid])
struct ErgoTask {
    uint32_t expert_id;
    int32_t  slot;
    uint32_t start;
    uint32_t count;
};

// ============================================================================
// Common Device Primitives
// ============================================================================
__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float bf16_round_f32(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return __bfloat162float(b);
}

__device__ __forceinline__ uint2 f32x4_to_h2x2_sat(float4 v) {
    __half2 h01 = __floats2half2_rn(
        fminf(fmaxf(v.x, -65504.0f), 65504.0f),
        fminf(fmaxf(v.y, -65504.0f), 65504.0f));
    __half2 h23 = __floats2half2_rn(
        fminf(fmaxf(v.z, -65504.0f), 65504.0f),
        fminf(fmaxf(v.w, -65504.0f), 65504.0f));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h01);
    out.y = *reinterpret_cast<const uint32_t*>(&h23);
    return out;
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4(float4 v) {
    __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b01);
    out.y = *reinterpret_cast<const uint32_t*>(&b23);
    return out;
}

// SM89 native hardware FP32 -> E4M3x2 conversion:
// PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b puts a in upper byte (15:8), b in lower byte (7:0).
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float4 v) {
    uint16_t lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v.y), "f"(v.x));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v.w), "f"(v.z));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p)
    );
    return v;
}

__device__ __forceinline__ void st_wb_u4(uint4* p, uint4 v) {
    asm volatile(
        "st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16_zfill(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ uint64_t l2_policy_w(bool keep_l2) {
    uint64_t pol;
    if (keep_l2) {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    }
    return pol;
}

__device__ __forceinline__ void cp_async_16_w_hint(uint32_t smem_addr, const void* gmem_ptr, uint64_t pol) {
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Separable contiguous 128-point orthonormal FWHT: H_128 = H_32 (x) H_4.
__device__ __forceinline__ void tfq5_fwht128_contig4(float4& v, uint32_t lane) {
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v.x = a0 + a1;
    v.y = b0 + b1;
    v.z = a0 - a1;
    v.w = b0 - b1;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        bool lo = ((lane & static_cast<uint32_t>(d)) == 0u);
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    constexpr float inv = 0.08838834764831845f;
    v.x *= inv;
    v.y *= inv;
    v.z *= inv;
    v.w *= inv;
}

// Bank-free TFQ5 (RATE_X2=6) Direct FP16 B-Fragment Decoder (LUT templated u16 or u32)
template <typename LutT>
__device__ __forceinline__ void tfq5_decode_b_fp16_reg6(
    uint32_t w_tile,
    const LutT* __restrict__ sm_lut,
    uint32_t lane,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    const uint32_t b0 = 19u + 24u * lane;
    const uint32_t widx = b0 >> 5;
    const uint32_t off  = b0 & 31u;
    const uint32_t t0_raw = __shfl_sync(0xFFFFFFFFu, w_tile, (widx > 0u) ? (widx - 1u) : 0u);
    const uint32_t t0 = (widx == 0u) ? 0x00005A5Au : t0_raw;
    const uint32_t t1 = __shfl_sync(0xFFFFFFFFu, w_tile, widx);
    const uint32_t t2_raw = __shfl_sync(0xFFFFFFFFu, w_tile, (widx + 1u < 24u) ? (widx + 1u) : 23u);
    const uint32_t t2 = (widx + 1u < 24u) ? t2_raw : 0u;

    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);

    const uint32_t s0 =  hi32 >> 16;
    const uint32_t s1 = (hi32 >> 13) & 0xFFFFu;
    const uint32_t s2 = (hi32 >> 10) & 0xFFFFu;
    const uint32_t s3 = (hi32 >>  7) & 0xFFFFu;
    const uint32_t s4 = (hi32 >>  4) & 0xFFFFu;
    const uint32_t s5 = (hi32 >>  1) & 0xFFFFu;
    const uint32_t s6 = __funnelshift_r(lo32, hi32, 30u) & 0xFFFFu;
    const uint32_t s7 = __funnelshift_r(lo32, hi32, 27u) & 0xFFFFu;

    const uint32_t h0 = static_cast<uint32_t>(sm_lut[(s0 * 0x61C88647u) >> 21]);
    const uint32_t h1 = static_cast<uint32_t>(sm_lut[(s1 * 0x61C88647u) >> 21]);
    const uint32_t h2 = static_cast<uint32_t>(sm_lut[(s2 * 0x61C88647u) >> 21]);
    const uint32_t h3 = static_cast<uint32_t>(sm_lut[(s3 * 0x61C88647u) >> 21]);
    const uint32_t h4 = static_cast<uint32_t>(sm_lut[(s4 * 0x61C88647u) >> 21]);
    const uint32_t h5 = static_cast<uint32_t>(sm_lut[(s5 * 0x61C88647u) >> 21]);
    const uint32_t h6 = static_cast<uint32_t>(sm_lut[(s6 * 0x61C88647u) >> 21]);
    const uint32_t h7 = static_cast<uint32_t>(sm_lut[(s7 * 0x61C88647u) >> 21]);

    b0_lo = __byte_perm(h0, h1, 0x5410u);
    b1_lo = __byte_perm(h2, h3, 0x5410u);
    b0_hi = __byte_perm(h4, h5, 0x5410u);
    b1_hi = __byte_perm(h6, h7, 0x5410u);
}

// Bank-free TFQ5 Direct E4M3 16x16 Tile Decoder -> Contiguous 4-byte K-layout!
// Outputs:
//   b_lo: 4 contiguous e4m3 bytes at row=(lane>>2),     k=4*(lane&3)+{0,1,2,3}
//   b_hi: 4 contiguous e4m3 bytes at row=(lane>>2)+8,   k=4*(lane&3)+{0,1,2,3}
// Exact match for mma.m16n8k32 B-fragment (half of K=32) AND coalesced SMEM stores!
__device__ __forceinline__ void tfq5_decode_b_e4m3_contig4(
    uint32_t w_tile,
    const uint32_t* __restrict__ sm_lut_e4m3,
    uint32_t lane,
    uint32_t& b_lo, uint32_t& b_hi
) {
    const uint32_t b0 = 19u + 24u * lane;
    const uint32_t widx = b0 >> 5;
    const uint32_t off  = b0 & 31u;
    const uint32_t t0_raw = __shfl_sync(0xFFFFFFFFu, w_tile, (widx > 0u) ? (widx - 1u) : 0u);
    const uint32_t t0 = (widx == 0u) ? 0x00005A5Au : t0_raw;
    const uint32_t t1 = __shfl_sync(0xFFFFFFFFu, w_tile, widx);
    const uint32_t t2_raw = __shfl_sync(0xFFFFFFFFu, w_tile, (widx + 1u < 24u) ? (widx + 1u) : 23u);
    const uint32_t t2 = (widx + 1u < 24u) ? t2_raw : 0u;

    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);

    const uint32_t s0 =  hi32 >> 16;
    const uint32_t s1 = (hi32 >> 13) & 0xFFFFu;
    const uint32_t s2 = (hi32 >> 10) & 0xFFFFu;
    const uint32_t s3 = (hi32 >>  7) & 0xFFFFu;
    const uint32_t s4 = (hi32 >>  4) & 0xFFFFu;
    const uint32_t s5 = (hi32 >>  1) & 0xFFFFu;
    const uint32_t s6 = __funnelshift_r(lo32, hi32, 30u) & 0xFFFFu;
    const uint32_t s7 = __funnelshift_r(lo32, hi32, 27u) & 0xFFFFu;

    const uint32_t e0 = sm_lut_e4m3[(s0 * 0x61C88647u) >> 21];
    const uint32_t e1 = sm_lut_e4m3[(s1 * 0x61C88647u) >> 21];
    const uint32_t e2 = sm_lut_e4m3[(s2 * 0x61C88647u) >> 21];
    const uint32_t e3 = sm_lut_e4m3[(s3 * 0x61C88647u) >> 21];
    const uint32_t e4 = sm_lut_e4m3[(s4 * 0x61C88647u) >> 21];
    const uint32_t e5 = sm_lut_e4m3[(s5 * 0x61C88647u) >> 21];
    const uint32_t e6 = sm_lut_e4m3[(s6 * 0x61C88647u) >> 21];
    const uint32_t e7 = sm_lut_e4m3[(s7 * 0x61C88647u) >> 21];

    // Pack {e0, e1} (k=2t+{0,1}) in lo16, {e2, e3} (k=2t+{8,9}) in hi16
    const uint32_t v_lo = __byte_perm(__byte_perm(e0, e1, 0x0040u), __byte_perm(e2, e3, 0x0040u), 0x5410u);
    const uint32_t v_hi = __byte_perm(__byte_perm(e4, e5, 0x0040u), __byte_perm(e6, e7, 0x0040u), 0x5410u);

    // 4-lane shuffle to contiguous k = 4*t + {0,1,2,3}
    const uint32_t t = lane & 3u;
    const uint32_t base = lane & ~3u;
    const uint32_t src_a = base | ((t & 1u) << 1);
    const uint32_t src_b = src_a | 1u;
    const uint32_t va_lo = __shfl_sync(0xFFFFFFFFu, v_lo, src_a);
    const uint32_t vb_lo = __shfl_sync(0xFFFFFFFFu, v_lo, src_b);
    const uint32_t va_hi = __shfl_sync(0xFFFFFFFFu, v_hi, src_a);
    const uint32_t vb_hi = __shfl_sync(0xFFFFFFFFu, v_hi, src_b);
    const uint32_t sel = (t < 2u) ? 0x5410u : 0x7632u;
    b_lo = __byte_perm(va_lo, vb_lo, sel);
    b_hi = __byte_perm(va_hi, vb_hi, sel);
}

__device__ __forceinline__ void tfq5_mma_f16_16x16x16_smem(
    float (&d)[8], const __half* __restrict__ sm_a, uint32_t stride, uint32_t kc,
    uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane
) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = sm_a + g * stride + kc + t;
    const __half* a1p = a0p + 8u * stride;
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8u);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 8u);
    mma_m16n8k16_f16(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0_lo, b1_lo);
    mma_m16n8k16_f16(d[4], d[5], d[6], d[7], a0, a1, a2, a3, b0_hi, b1_hi);
}

__device__ __forceinline__ void tfq5_mma_e4m3_16x16x32_smem(
    float (&d)[8], const uint8_t* __restrict__ sm_a, uint32_t stride, uint32_t kc,
    uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane
) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 2;
    const uint8_t* a0p = sm_a + g * stride + kc + t;
    const uint8_t* a1p = a0p + 8u * stride;
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 16u);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 16u);
    mma_m16n8k32_e4m3(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0_lo, b1_lo);
    mma_m16n8k32_e4m3(d[4], d[5], d[6], d[7], a0, a1, a2, a3, b0_hi, b1_hi);
}


__device__ __forceinline__ uint32_t ld_cs256_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_w256_pol_u32(const uint32_t* p, uint64_t pol) {
    uint32_t v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(pol)
    );
    return v;
}


// ============================================================================
// Section 0: EP2xTP4 Route Grouper (E_local <= 128, deterministic, 0 atomics,
//            optional work_ctr[0..3] reset, compact [0..R_s) route indices!)
// ============================================================================
template <uint32_t BM>
__device__ __forceinline__ void ep2tp4_route_group_impl(
    const int32_t* __restrict__ topk_ids,          // [max_tokens * top_k]
    const int32_t* __restrict__ valid_tokens_ptr,  // [1] or nullptr
    const int32_t* __restrict__ global_to_local,   // [E_global] (-1 if other socket) or nullptr
    const int32_t* __restrict__ expert_to_slot,    // [E_local] (>=0 VRAM, <=-2 stage, -1 Host) or nullptr
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr (Elastic VMM)
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t max_routes_cap,
    uint32_t* __restrict__ d_counts,               // [E_local]
    uint32_t* __restrict__ d_offsets,              // [E_local]
    uint32_t* __restrict__ d_total_routes,         // [1]
    int32_t* __restrict__ sorted_tok_ids,          // [max_routes_cap]
    int32_t* __restrict__ sorted_route_idx,        // [max_routes_cap]
    int32_t* __restrict__ route_to_pos,            // [max_tokens * top_k] or nullptr
    ErgoTask* __restrict__ tasks,                  // [max_tasks]
    uint32_t* __restrict__ num_tasks_out,          // [1]
    uint32_t* __restrict__ work_ctr                // [4] or nullptr (reset to 0!)
) {
    __shared__ int32_t  s_g2l[MAX_GLOBAL_EXPERTS];
    __shared__ uint32_t s_w_cnt[8][MAX_LOCAL_EXPERTS];
    __shared__ uint32_t s_counts[MAX_LOCAL_EXPERTS];
    __shared__ uint32_t s_offsets[MAX_LOCAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (work_ctr != nullptr && tid < 4u) {
        work_ctr[tid] = 0u;
    }

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    const uint32_t max_routes_all = max_tokens * top_k;

    for (uint32_t i = tid; i < 8u * MAX_LOCAL_EXPERTS; i += 256u) {
        s_w_cnt[i / MAX_LOCAL_EXPERTS][i % MAX_LOCAL_EXPERTS] = 0u;
    }
    if (global_to_local != nullptr) {
        for (uint32_t g = tid; g < num_global_experts; g += 256u) s_g2l[g] = global_to_local[g];
    }
    __syncthreads();

    const uint32_t per_warp = ((n_routes + 255u) >> 8) * 32u;
    const uint32_t c0 = (warp * per_warp < n_routes) ? (warp * per_warp) : n_routes;
    const uint32_t c1 = (c0 + per_warp < n_routes) ? (c0 + per_warp) : n_routes;

    for (uint32_t r_b = c0; r_b < c1; r_b += 32u) {
        const uint32_t r = r_b + lane;
        int32_t key = -1;
        if (r < c1) {
            int32_t ge = topk_ids[r];
            if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
                int32_t le = (global_to_local != nullptr) ? s_g2l[ge] : ge;
                if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) key = le;
            }
        }
        uint32_t m = __match_any_sync(0xFFFFFFFFu, key);
        if (key >= 0 && (m & ((1u << lane) - 1u)) == 0u) {
            s_w_cnt[warp][key] += __popc(m);
        }
    }
    __syncthreads();

    if (tid < num_local_experts) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_w_cnt[w][tid];
        s_counts[tid] = tot;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t eff_slots = max_slots;
        if (active_slots_ptr != nullptr) {
            int32_t as = active_slots_ptr[0];
            if (as < 0) as = 0;
            if (static_cast<uint32_t>(as) < eff_slots) eff_slots = static_cast<uint32_t>(as);
        }
        uint32_t acc = 0u, nt = 0u;
        for (uint32_t e = 0u; e < num_local_experts; ++e) {
            uint32_t c = s_counts[e];
            if (acc >= max_routes_cap) c = 0u;
            else if (acc + c > max_routes_cap) c = max_routes_cap - acc;
            s_counts[e] = c;
            s_offsets[e] = acc;
            d_counts[e] = c;
            d_offsets[e] = acc;
            if (c > 0u) {
                int32_t sl = (expert_to_slot != nullptr) ? expert_to_slot[e] : static_cast<int32_t>(e);
                if (sl >= static_cast<int32_t>(eff_slots)) sl = -1;
                uint32_t off = acc;
                uint32_t rem = c;
                while (rem > 0u) {
                    uint32_t take = (rem < BM) ? rem : BM;
                    tasks[nt++] = ErgoTask{e, sl, off, take};
                    off += take;
                    rem -= take;
                }
                acc += c;
            }
        }
        d_total_routes[0] = acc;
        num_tasks_out[0] = nt;
    }
    __syncthreads();

    if (tid < num_local_experts) {
        uint32_t cur = s_offsets[tid];
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t c = s_w_cnt[w][tid];
            s_w_cnt[w][tid] = cur;
            cur += c;
        }
    }
    __syncthreads();

    for (uint32_t r_b = c0; r_b < c1; r_b += 32u) {
        const uint32_t r = r_b + lane;
        int32_t key = -1;
        if (r < c1) {
            int32_t ge = topk_ids[r];
            if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
                int32_t le = (global_to_local != nullptr) ? s_g2l[ge] : ge;
                if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) key = le;
            }
        }
        uint32_t m = __match_any_sync(0xFFFFFFFFu, key);
        if (r < c1) {
            if (key >= 0) {
                uint32_t rank_in_warp = __popc(m & ((1u << lane) - 1u));
                uint32_t pos = s_w_cnt[warp][key] + rank_in_warp;
                if (pos < max_routes_cap) {
                    sorted_tok_ids[pos] = static_cast<int32_t>(r / top_k);
                    sorted_route_idx[pos] = static_cast<int32_t>(r);
                    if (route_to_pos != nullptr) route_to_pos[r] = static_cast<int32_t>(pos);
                } else {
                    if (route_to_pos != nullptr) route_to_pos[r] = -1;
                }
                if (rank_in_warp == 0u) s_w_cnt[warp][key] += __popc(m);
            } else if (route_to_pos != nullptr) {
                route_to_pos[r] = -1;
            }
        }
    }
    if (route_to_pos != nullptr) {
        for (uint32_t r = n_routes + tid; r < max_routes_all; r += 256u) {
            route_to_pos[r] = -1;
        }
    }
}

#define DEFINE_EP2TP4_ROUTE_GROUP(NAME, BM) \
extern "C" __global__ __launch_bounds__(256, 2) void NAME( \
    const int32_t* topk_ids, const int32_t* valid_tokens_ptr, \
    const int32_t* global_to_local, const int32_t* expert_to_slot, \
    const int32_t* active_slots_ptr, \
    uint32_t max_tokens, uint32_t top_k, uint32_t num_global_experts, \
    uint32_t num_local_experts, uint32_t max_slots, uint32_t max_routes_cap, \
    uint32_t* d_counts, uint32_t* d_offsets, uint32_t* d_total_routes, \
    int32_t* sorted_tok_ids, int32_t* sorted_route_idx, int32_t* route_to_pos, \
    ErgoTask* tasks, uint32_t* num_tasks_out, uint32_t* work_ctr \
) { \
    ep2tp4_route_group_impl<BM>( \
        topk_ids, valid_tokens_ptr, global_to_local, expert_to_slot, active_slots_ptr, \
        max_tokens, top_k, num_global_experts, num_local_experts, max_slots, max_routes_cap, \
        d_counts, d_offsets, d_total_routes, sorted_tok_ids, sorted_route_idx, route_to_pos, \
        tasks, num_tasks_out, work_ctr); \
}

DEFINE_EP2TP4_ROUTE_GROUP(ep2tp4_route_group_bm8,   8u)
DEFINE_EP2TP4_ROUTE_GROUP(ep2tp4_route_group_bm16,  16u)
DEFINE_EP2TP4_ROUTE_GROUP(ep2tp4_route_group_bm32,  32u)
DEFINE_EP2TP4_ROUTE_GROUP(ep2tp4_route_group_bm64,  64u)
DEFINE_EP2TP4_ROUTE_GROUP(ep2tp4_route_group_bm128, 128u)
DEFINE_EP2TP4_ROUTE_GROUP(ep2tp4_route_group_bm256, 256u)
DEFINE_EP2TP4_ROUTE_GROUP(ep2tp4_route_group_bm320, 320u)


// ============================================================================
// Section 1: EP2xTP4 Sharded Local Finalize (post 4-GPU intra-socket RS)
//   Each GPU sr in {0..3} owns recv_shard covering pos in [pos_start, pos_end).
//   Zero atomics, exact FP32 per-expert RMSNorm + BF16 round + router weight sum!
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void ep2tp4_local_finalize_bf16(
    const uint16_t* __restrict__ recv_shard,       // [pos_end - pos_start, H] BF16
    const float* __restrict__ expert_out_norm,     // [E_local, H] FP32
    const float* __restrict__ topk_weights,        // [T * top_k] FP32
    const int32_t* __restrict__ topk_ids,          // [T * top_k] int32
    const int32_t* __restrict__ global_to_local,   // [E_global] int32 or nullptr
    const int32_t* __restrict__ route_to_pos,      // [T * top_k] int32 (-1 if other socket)
    const int32_t* __restrict__ valid_tokens_ptr,  // [1] or nullptr
    const uint16_t* __restrict__ shared_partial,   // [T, H] BF16 or nullptr
    uint16_t* __restrict__ out_bf16,               // [T, H] BF16
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t H,
    uint32_t chunk_rows,
    uint32_t sock_rank,
    uint32_t sock_world,
    float eps,
    float extra_scale
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= max_tokens) return;
    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ float s_warp_sq[8];

    const uint32_t n_bi = H >> 10;  // 8 for H=8192
    float4 acc[8];
    #pragma unroll
    for (uint32_t bi = 0u; bi < 8u; ++bi) acc[bi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (tok < n_tok) {
        const uint32_t q = chunk_rows / sock_world;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t ridx = tok * top_k + k;
            const int32_t pos_s = route_to_pos[ridx];
            if (pos_s < 0) continue;
            const uint32_t pos = static_cast<uint32_t>(pos_s);
            const uint32_t chunk_idx = pos / chunk_rows;
            const uint32_t in_chunk = pos - chunk_idx * chunk_rows;
            if ((in_chunk / q) != sock_rank) continue;
            const uint32_t local_row = chunk_idx * q + (in_chunk - sock_rank * q);

            const int32_t ge = topk_ids[ridx];
            if (ge < 0) continue;
            const int32_t eid_s = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (eid_s < 0) continue;
            const uint32_t eid = static_cast<uint32_t>(eid_s);
            const float w = topk_weights[ridx] * extra_scale;

            const uint16_t* src_row = recv_shard + static_cast<uint64_t>(local_row) * H;
            const float* norm_row = expert_out_norm + static_cast<uint64_t>(eid) * H;

            float4 x_reg[8];
            float local_sq = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_bi) {
                    const uint32_t col = (bi * 256u + tid) * 4u;
                    uint2 xu2 = *reinterpret_cast<const uint2*>(src_row + col);
                    float4 x = make_float4(
                        bf16_lo_to_f32(xu2.x), bf16_hi_to_f32(xu2.x),
                        bf16_lo_to_f32(xu2.y), bf16_hi_to_f32(xu2.y));
                    x_reg[bi] = x;
                    local_sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, local_sq))));
                }
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, d);
            if (lane == 0u) s_warp_sq[warp] = local_sq;
            __syncthreads();
            float total_sq = (lane < 8u) ? s_warp_sq[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, d);
            total_sq = __shfl_sync(0xFFFFFFFFu, total_sq, 0);
            const float rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + eps);

            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_bi) {
                    const uint32_t col = (bi * 256u + tid) * 4u;
                    float4 sc = __ldg(reinterpret_cast<const float4*>(norm_row + col));
                    float4 x = x_reg[bi];
                    acc[bi].x = fmaf(bf16_round_f32(x.x * rstd * sc.x), w, acc[bi].x);
                    acc[bi].y = fmaf(bf16_round_f32(x.y * rstd * sc.y), w, acc[bi].y);
                    acc[bi].z = fmaf(bf16_round_f32(x.z * rstd * sc.z), w, acc[bi].z);
                    acc[bi].w = fmaf(bf16_round_f32(x.w * rstd * sc.w), w, acc[bi].w);
                }
            }
        }
        if (shared_partial != nullptr) {
            const uint16_t* sh_row = shared_partial + static_cast<uint64_t>(tok) * H;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_bi) {
                    const uint32_t col = (bi * 256u + tid) * 4u;
                    uint2 su2 = *reinterpret_cast<const uint2*>(sh_row + col);
                    acc[bi].x += bf16_lo_to_f32(su2.x);
                    acc[bi].y += bf16_hi_to_f32(su2.x);
                    acc[bi].z += bf16_lo_to_f32(su2.y);
                    acc[bi].w += bf16_hi_to_f32(su2.y);
                }
            }
        }
    }

    uint16_t* dst_row = out_bf16 + static_cast<uint64_t>(tok) * H;
    #pragma unroll
    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        if (bi < n_bi) {
            const uint32_t col = (bi * 256u + tid) * 4u;
            *reinterpret_cast<uint2*>(dst_row + col) = f32x4_to_bf16x4(acc[bi]);
        }
    }
}


// Tessera #1816: 2-pass multi-CTA split-H decode finalize (bit-exact with ep2tp4_local_finalize_bf16!)
// Pass 1: Compute exact per-owned-row RMS rstd (grid = (r_cap / sock_world, 1, 1), 256 threads)
//   - Skips unused padding rows immediately via num_active_routes_ptr!
//   - full_ar_mode == 0: ReduceScatter shard [r_cap/sock_world, H], chunk-contiguous ownership
//   - full_ar_mode == 1: OneshotAllReduce full [r_cap, H], cyclic (pos % sock_world == sock_rank) ownership!
extern "C" __global__ __launch_bounds__(256, 4) void ep2tp4_rms_scales(
    const uint16_t* __restrict__ recv_buf,
    const int32_t* __restrict__ num_active_routes_ptr,
    float* __restrict__ rstd_out,
    uint32_t H,
    uint32_t chunk_rows,
    uint32_t sock_rank,
    uint32_t sock_world,
    uint32_t full_ar_mode,
    float eps
) {
    const uint32_t local_row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint32_t src_row_idx;
    uint32_t global_pos;
    if (full_ar_mode != 0u) {
        global_pos = local_row * sock_world + sock_rank;
        src_row_idx = global_pos;
    } else {
        const uint32_t q = chunk_rows / sock_world;
        const uint32_t chunk_idx = local_row / q;
        const uint32_t in_q = local_row - chunk_idx * q;
        global_pos = chunk_idx * chunk_rows + sock_rank * q + in_q;
        src_row_idx = local_row;
    }

    if (num_active_routes_ptr != nullptr) {
        const int32_t na = num_active_routes_ptr[0];
        if (na <= 0 || global_pos >= static_cast<uint32_t>(na)) {
            if (tid == 0u) rstd_out[local_row] = 0.0f;
            return;
        }
    }

    __shared__ float s_warp_sq[8];
    const uint32_t n_bi = H >> 10;  // H / 1024 = 8
    const uint16_t* src_row = recv_buf + static_cast<uint64_t>(src_row_idx) * H;
    float local_sq = 0.0f;
    #pragma unroll
    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        if (bi < n_bi) {
            const uint32_t col = (bi * 256u + tid) * 4u;
            uint2 xu2 = *reinterpret_cast<const uint2*>(src_row + col);
            float4 x = make_float4(
                bf16_lo_to_f32(xu2.x), bf16_hi_to_f32(xu2.x),
                bf16_lo_to_f32(xu2.y), bf16_hi_to_f32(xu2.y));
            local_sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, local_sq))));
        }
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, d);
    if (lane == 0u) s_warp_sq[warp] = local_sq;
    __syncthreads();
    if (warp == 0u) {
        float total_sq = (lane < 8u) ? s_warp_sq[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, d);
        if (lane == 0u) {
            rstd_out[local_row] = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + eps);
        }
    }
}

// Pass 2: Multi-CTA split-H scale + router-weight mix (grid = (bpr=8, max_tokens, 1), 256 threads, 0 __syncthreads!)
//   - Saturates 72 CTAs at B1W9 (8x occupancy vs single-CTA finalize!)
//   - Bit-exact with ep2tp4_local_finalize_bf16 for full_ar_mode == 0!
extern "C" __global__ __launch_bounds__(256, 4) void ep2tp4_rms_scale_mix(
    const uint16_t* __restrict__ recv_buf,
    const float* __restrict__ rstd_buf,
    const float* __restrict__ expert_out_norm,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ global_to_local,
    const int32_t* __restrict__ route_to_pos,
    const int32_t* __restrict__ valid_tokens_ptr,
    const uint16_t* __restrict__ shared_partial,
    uint16_t* __restrict__ out_bf16,
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t H,
    uint32_t chunk_rows,
    uint32_t sock_rank,
    uint32_t sock_world,
    uint32_t full_ar_mode,
    float extra_scale
) {
    const uint32_t bi = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (tok >= max_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t col = (bi * 256u + tid) * 4u;
    if (col >= H) return;

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tok < n_tok) {
        const uint32_t q = chunk_rows / sock_world;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t ridx = tok * top_k + k;
            const int32_t pos_s = route_to_pos[ridx];
            if (pos_s < 0) continue;
            const uint32_t pos = static_cast<uint32_t>(pos_s);

            uint32_t local_row;
            uint32_t src_row_idx;
            if (full_ar_mode != 0u) {
                if ((pos % sock_world) != sock_rank) continue;
                local_row = pos / sock_world;
                src_row_idx = pos;
            } else {
                const uint32_t chunk_idx = pos / chunk_rows;
                const uint32_t in_chunk = pos - chunk_idx * chunk_rows;
                if ((in_chunk / q) != sock_rank) continue;
                local_row = chunk_idx * q + (in_chunk - sock_rank * q);
                src_row_idx = local_row;
            }

            const int32_t ge = topk_ids[ridx];
            if (ge < 0) continue;
            const int32_t eid_s = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (eid_s < 0) continue;
            const uint32_t eid = static_cast<uint32_t>(eid_s);
            const float w = topk_weights[ridx] * extra_scale;
            const float rstd = __ldg(&rstd_buf[local_row]);

            const uint16_t* src_row = recv_buf + static_cast<uint64_t>(src_row_idx) * H + col;
            const float* norm_row = expert_out_norm + static_cast<uint64_t>(eid) * H + col;
            uint2 xu2 = *reinterpret_cast<const uint2*>(src_row);
            float4 sc = __ldg(reinterpret_cast<const float4*>(norm_row));
            acc.x = fmaf(bf16_round_f32(bf16_lo_to_f32(xu2.x) * rstd * sc.x), w, acc.x);
            acc.y = fmaf(bf16_round_f32(bf16_hi_to_f32(xu2.x) * rstd * sc.y), w, acc.y);
            acc.z = fmaf(bf16_round_f32(bf16_lo_to_f32(xu2.y) * rstd * sc.z), w, acc.z);
            acc.w = fmaf(bf16_round_f32(bf16_hi_to_f32(xu2.y) * rstd * sc.w), w, acc.w);
        }
        if (shared_partial != nullptr) {
            uint2 su2 = *reinterpret_cast<const uint2*>(shared_partial + static_cast<uint64_t>(tok) * H + col);
            acc.x += bf16_lo_to_f32(su2.x);
            acc.y += bf16_hi_to_f32(su2.x);
            acc.z += bf16_lo_to_f32(su2.y);
            acc.w += bf16_hi_to_f32(su2.y);
        }
    }
    *reinterpret_cast<uint2*>(out_bf16 + static_cast<uint64_t>(tok) * H + col) = f32x4_to_bf16x4(acc);
}

// ============================================================================
// Section 2: EP2xTP4 v6.2 Champion Decode Kernels (I_local=1024, E_local=128)
// ============================================================================
// 100% Bit-Exact TFQ5 (RATE_X2=6) Direct FP16 B-Fragment Decoder
__device__ __forceinline__ void tfq5_decode_b_fp16_v6(
    uint32_t w_tile,
    const uint16_t* __restrict__ sm_lut,
    uint32_t lane,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    const uint32_t b0 = 19u + 24u * lane;
    const uint32_t widx = b0 >> 5;
    const uint32_t off  = b0 & 31u;
    const uint32_t t0_raw = __shfl_sync(0xFFFFFFFFu, w_tile, (widx > 0u) ? (widx - 1u) : 0u);
    const uint32_t t0 = (widx == 0u) ? 0x00005A5Au : t0_raw;
    const uint32_t t1 = __shfl_sync(0xFFFFFFFFu, w_tile, widx);
    const uint32_t t2_raw = __shfl_sync(0xFFFFFFFFu, w_tile, (widx + 1u < 24u) ? (widx + 1u) : 23u);
    const uint32_t t2 = (widx + 1u < 24u) ? t2_raw : 0u;

    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);
    const uint32_t tail = __funnelshift_r(lo32, hi32, 27u);

    const uint32_t s0 =  hi32 >> 16;
    const uint32_t s1 = (hi32 >> 13) & 0xFFFFu;
    const uint32_t s2 = (hi32 >> 10) & 0xFFFFu;
    const uint32_t s3 = (hi32 >>  7) & 0xFFFFu;
    const uint32_t s4 = (hi32 >>  4) & 0xFFFFu;
    const uint32_t s5 = (hi32 >>  1) & 0xFFFFu;
    const uint32_t s6 = (tail >>  3) & 0xFFFFu;
    const uint32_t s7 =  tail        & 0xFFFFu;

    const uint32_t h0 = sm_lut[(s0 * 0x61C88647u) >> 21];
    const uint32_t h1 = sm_lut[(s1 * 0x61C88647u) >> 21];
    const uint32_t h2 = sm_lut[(s2 * 0x61C88647u) >> 21];
    const uint32_t h3 = sm_lut[(s3 * 0x61C88647u) >> 21];
    const uint32_t h4 = sm_lut[(s4 * 0x61C88647u) >> 21];
    const uint32_t h5 = sm_lut[(s5 * 0x61C88647u) >> 21];
    const uint32_t h6 = sm_lut[(s6 * 0x61C88647u) >> 21];
    const uint32_t h7 = sm_lut[(s7 * 0x61C88647u) >> 21];

    b0_lo = __byte_perm(h0, h1, 0x5410u);
    b1_lo = __byte_perm(h2, h3, 0x5410u);
    b0_hi = __byte_perm(h4, h5, 0x5410u);
    b1_hi = __byte_perm(h6, h7, 0x5410u);
}

// Fast 8-row HMMA (nb <= 8): only loads a0, a2 (2 LDS.32 instead of 4!), a1=a3=0!
__device__ __forceinline__ void tfq5_mma_f16_8x16x16(
    float (&d)[8], const __half* __restrict__ sm_a, uint32_t kc,
    uint32_t nb, uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane
) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    uint32_t a0 = 0u, a2 = 0u;
    if (g < nb) {
        const __half* a0p = sm_a + g * 136u + kc + t;
        a0 = *reinterpret_cast<const uint32_t*>(a0p);
        a2 = *reinterpret_cast<const uint32_t*>(a0p + 8u);
    }
    const uint32_t z0 = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(z0), "r"(a2), "r"(z0), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi)
    );
}

__device__ __forceinline__ void tfq5_mma_f16_16x16x16(
    float (&d)[8], const __half* __restrict__ sm_a, uint32_t kc,
    uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane
) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = sm_a + g * 136u + kc + t;
    const __half* a1p = a0p + 8u * 136u;
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8u);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 8u);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi)
    );
}

// ============================================================================
template <uint32_t BM>
union V6UpSmBuf {
    __half a[((BM < 16u) ? 16u : BM) * 136];
    float  out[((BM < 16u) ? BM : 16u) * 128];
};

__device__ __forceinline__ void v6_up_epilogue_row(
    float4 v,
    float2 sv01, float2 sv23, float2 dsu01, float2 dsu23,
    uint32_t pos, uint32_t br, uint32_t n_br, uint32_t I_local, uint32_t lane,
    __half* __restrict__ act_rot, float* __restrict__ act_bc_scale
) {
    tfq5_fwht128_contig4(v, lane);
    float u0 = fmaxf(v.x * sv01.x, 0.0f);
    float u1 = fmaxf(v.y * sv01.y, 0.0f);
    float u2 = fmaxf(v.z * sv23.x, 0.0f);
    float u3 = fmaxf(v.w * sv23.y, 0.0f);
    float4 z = make_float4(
        bf16_round_f32(u0 * u0) * dsu01.x,
        bf16_round_f32(u1 * u1) * dsu01.y,
        bf16_round_f32(u2 * u2) * dsu23.x,
        bf16_round_f32(u3 * u3) * dsu23.y
    );
    tfq5_fwht128_contig4(z, lane);
    float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
    const float inv_s = 1.0f / s_bc;
    __half* dst = act_rot + static_cast<uint64_t>(pos) * I_local + br * 128u;
    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
    if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
}

template <uint32_t BM, bool USE_KSPLIT>
__device__ __forceinline__ void ergo_v6_up_hmma_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ stage_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_up,
    const __half* __restrict__ su_up,
    const __half* __restrict__ sv_up,
    const __half* __restrict__ su_down,
    const uint16_t* __restrict__ lut_fp16,
    const uint16_t* __restrict__ X_bf16,
    const int32_t* __restrict__ sorted_tok_ids,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks_ptr,
    __half* __restrict__ act_rot,
    float* __restrict__ act_bc_scale,
    float* __restrict__ sk_partials,
    uint32_t* __restrict__ sk_barrier,
    uint32_t* __restrict__ work_ctr,
    uint32_t H,
    uint32_t I_local,
    uint32_t total_routes,
    uint32_t ksplit
) {
    const uint32_t nt = num_tasks_ptr[0];
    if (nt == 0u) return;

    const uint32_t n_br = I_local >> 7;
    const uint32_t n_bc = H >> 7;
    const uint32_t ks_eff = USE_KSPLIT ? ksplit : 1u;
    const uint32_t total_tiles = nt * n_br * ks_eff;
    const uint32_t chunk = USE_KSPLIT ? ((n_bc + ksplit - 1u) / ksplit) : n_bc;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    __shared__ uint16_t sm_lut[2048];
    __shared__ V6UpSmBuf<BM> sm_buf;
    __shared__ int32_t sm_tok[BM];
    __shared__ uint32_t s_tile;
    __shared__ uint32_t s_done;
    __shared__ uint64_t s_w_pol;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    if (tid == 0u) s_tile = atomicAdd(&work_ctr[0], 1u);
    __syncthreads();

    while (true) {
        const uint32_t tile = s_tile;
        if (tile >= total_tiles) break;

        uint32_t task_idx, br, kp;
        if constexpr (USE_KSPLIT) {
            const uint32_t tb = tile / ksplit;
            kp = tile - tb * ksplit;
            task_idx = tb / n_br;
            br = tb - task_idx * n_br;
        } else {
            kp = 0u;
            task_idx = tile / n_br;
            br = tile - task_idx * n_br;
        }

        const ErgoTask task = tasks[task_idx];
        const uint32_t eid = task.expert_id;
        const int32_t slot = task.slot;
        const uint32_t start = task.start;
        const uint32_t nb = task.count;

        const uint32_t bc0 = USE_KSPLIT ? (kp * chunk) : 0u;
        const uint32_t bc1 = USE_KSPLIT ? ((bc0 + chunk < n_bc) ? (bc0 + chunk) : n_bc) : n_bc;

        if (tid == 0u) {
            const bool keep_l2 = (task_idx + 1u < nt) && (tasks[task_idx + 1u].expert_id == eid);
            s_w_pol = l2_policy_w(keep_l2);
        }
        if (tid < nb) sm_tok[tid] = sorted_tok_ids[start + tid];
        __syncthreads();
        const uint64_t w_pol = s_w_pol;

        const uint64_t br_w_stride = static_cast<uint64_t>(n_bc) * BLK_WORDS;
        const uint64_t slab_words = static_cast<uint64_t>(n_br) * br_w_stride * 2ull;
        const uint64_t alt_idx = (slot <= -2)
            ? static_cast<uint64_t>(-slot - 2)
            : static_cast<uint64_t>(eid);
        const uint32_t* expert_base = (slot >= 0)
            ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
            : ((slot <= -2 && stage_W_packed != nullptr)
                ? (stage_W_packed + alt_idx * slab_words)
                : (host_W_packed + static_cast<uint64_t>(eid) * slab_words));
        const uint32_t* W_rb = expert_base + static_cast<uint64_t>(br) * br_w_stride;
        const __half* su_ptr = su_up + static_cast<uint64_t>(eid) * H;
        const __half* sc_row = sc_up + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

        constexpr uint32_t MS_CNT = (BM >= 16u) ? (BM / 16u) : 1u;
        if constexpr (BM == 8u && USE_KSPLIT) {
            float a0 = 0.0f, a1 = 0.0f, a4 = 0.0f, a5 = 0.0f;
            const uint32_t max_c = 16u / nb; // sm_buf.a has 16*136 = 4352B -> ALL 4 bc blocks at ks=16 for nb<=4!
            for (uint32_t bc_blk = bc0; bc_blk < bc1; bc_blk += max_c) {
                const uint32_t chunk_n = (bc1 - bc_blk < max_c) ? (bc1 - bc_blk) : max_c;
                const uint32_t total_fwht = chunk_n * nb;
                for (uint32_t wi = warp; wi < total_fwht; wi += 8u) {
                    const uint32_t bi = wi / nb;
                    const uint32_t m  = wi - bi * nb;
                    const uint32_t c0 = (bc_blk + bi) * 128u;
                    const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
                    uint2 x_u2  = __ldg(reinterpret_cast<const uint2*>(src + 4u * lane));
                    uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
                    float2 su01 = __half22float2(u32_to_h2(su_u2.x));
                    float2 su23 = __half22float2(u32_to_h2(su_u2.y));
                    float4 v = make_float4(
                        bf16_lo_to_f32(x_u2.x) * su01.x,
                        bf16_hi_to_f32(x_u2.x) * su01.y,
                        bf16_lo_to_f32(x_u2.y) * su23.x,
                        bf16_hi_to_f32(x_u2.y) * su23.y
                    );
                    tfq5_fwht128_contig4(v, lane);
                    *reinterpret_cast<uint2*>(sm_buf.a + wi * 136u + 4u * lane) = f32x4_to_h2x2_sat(v);
                }
                const uint32_t* tw0 = W_rb + static_cast<uint64_t>(bc_blk) * BLK_WORDS
                                    + static_cast<uint64_t>(warp) * TW;
                uint32_t w_cur = (lane < 24u) ? ld_w256_pol_u32(tw0 + lane, w_pol) : 0u;
                __syncthreads();

                for (uint32_t bi = 0u; bi < chunk_n; ++bi) {
                    const uint32_t bc = bc_blk + bi;
                    const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                            + static_cast<uint64_t>(warp) * TW;
                    const __half* sm_a_bi = sm_buf.a + (bi * nb) * 136u;
                    float b0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    #pragma unroll
                    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                        uint32_t w_next = 0u;
                        if (lane < 24u) {
                            if (tc8 + 1u < 8u) {
                                w_next = ld_w256_pol_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane, w_pol);
                            } else if (bi + 1u < chunk_n) {
                                w_next = ld_w256_pol_u32(tw_base + static_cast<uint64_t>(BLK_WORDS) + lane, w_pol);
                            }
                        }
                        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                        tfq5_decode_b_fp16_v6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                        tfq5_mma_f16_8x16x16(b0, sm_a_bi, tc8 * 16u, nb, b0_lo, b1_lo, b0_hi, b1_hi, lane);
                        w_cur = w_next;
                    }
                    const float fsc = __half2float(__ldg(&sc_row[bc]));
                    a0 = fmaf(b0[0], fsc, a0);
                    a1 = fmaf(b0[1], fsc, a1);
                    a4 = fmaf(b0[4], fsc, a4);
                    a5 = fmaf(b0[5], fsc, a5);
                }
                if (bc_blk + max_c < bc1) __syncthreads();
            }
            const uint32_t g = lane >> 2, t = lane & 3u;
            const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;
            const uint32_t r0 = br * 128u;
            if (g < nb) {
                float* p = sk_partials + (static_cast<uint64_t>(kp) * total_routes + start + g) * I_local + r0;
                *reinterpret_cast<float2*>(p + c_lo) = make_float2(a0, a1);
                *reinterpret_cast<float2*>(p + c_hi) = make_float2(a4, a5);
            }
        } else {
            float acc[MS_CNT][8];
            #pragma unroll
            for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

            if (USE_KSPLIT && nb <= 8u) {
                const uint32_t max_c = (BM == 32u)
                    ? ((BM / nb < 16u) ? (BM / nb) : 16u)
                    : ((nb == 1u) ? 8u : ((nb == 2u) ? 4u : ((nb <= 4u) ? 2u : 1u)));
                for (uint32_t bc_blk = bc0; bc_blk < bc1; bc_blk += max_c) {
                    const uint32_t chunk_n = (bc1 - bc_blk < max_c) ? (bc1 - bc_blk) : max_c;
                    const uint32_t total_fwht = chunk_n * nb;
                    if constexpr (BM == 32u) {
                        for (uint32_t wi = warp; wi < total_fwht; wi += 8u) {
                            const uint32_t bi = wi / nb;
                            const uint32_t m  = wi - bi * nb;
                            const uint32_t c0 = (bc_blk + bi) * 128u;
                            const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
                            uint2 x_u2  = __ldg(reinterpret_cast<const uint2*>(src + 4u * lane));
                            uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
                            float2 su01 = __half22float2(u32_to_h2(su_u2.x));
                            float2 su23 = __half22float2(u32_to_h2(su_u2.y));
                            float4 v = make_float4(
                                bf16_lo_to_f32(x_u2.x) * su01.x,
                                bf16_hi_to_f32(x_u2.x) * su01.y,
                                bf16_lo_to_f32(x_u2.y) * su23.x,
                                bf16_hi_to_f32(x_u2.y) * su23.y
                            );
                            tfq5_fwht128_contig4(v, lane);
                            *reinterpret_cast<uint2*>(sm_buf.a + wi * 136u + 4u * lane) = f32x4_to_h2x2_sat(v);
                        }
                    } else {
                        if (warp < total_fwht) {
                            const uint32_t bi = warp / nb;
                            const uint32_t m  = warp - bi * nb;
                            const uint32_t c0 = (bc_blk + bi) * 128u;
                            const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
                            uint2 x_u2  = __ldg(reinterpret_cast<const uint2*>(src + 4u * lane));
                            uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
                            float2 su01 = __half22float2(u32_to_h2(su_u2.x));
                            float2 su23 = __half22float2(u32_to_h2(su_u2.y));
                            float4 v = make_float4(
                                bf16_lo_to_f32(x_u2.x) * su01.x,
                                bf16_hi_to_f32(x_u2.x) * su01.y,
                                bf16_lo_to_f32(x_u2.y) * su23.x,
                                bf16_hi_to_f32(x_u2.y) * su23.y
                            );
                            tfq5_fwht128_contig4(v, lane);
                            *reinterpret_cast<uint2*>(sm_buf.a + warp * 136u + 4u * lane) = f32x4_to_h2x2_sat(v);
                        }
                    }
                    const uint32_t* tw0 = W_rb + static_cast<uint64_t>(bc_blk) * BLK_WORDS
                                        + static_cast<uint64_t>(warp) * TW;
                    uint32_t w_cur = (lane < 24u) ? ld_w256_pol_u32(tw0 + lane, w_pol) : 0u;
                    __syncthreads();

                    for (uint32_t bi = 0u; bi < chunk_n; ++bi) {
                        const uint32_t bc = bc_blk + bi;
                        const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                                + static_cast<uint64_t>(warp) * TW;
                        const __half* sm_a_bi = sm_buf.a + (bi * nb) * 136u;
                        float b0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        #pragma unroll
                        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                            uint32_t w_next = 0u;
                            if (lane < 24u) {
                                if (tc8 + 1u < 8u) {
                                    w_next = ld_w256_pol_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane, w_pol);
                                } else if (bi + 1u < chunk_n) {
                                    w_next = ld_w256_pol_u32(tw_base + static_cast<uint64_t>(BLK_WORDS) + lane, w_pol);
                                }
                            }
                            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                            tfq5_decode_b_fp16_v6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                            tfq5_mma_f16_8x16x16(b0, sm_a_bi, tc8 * 16u, nb, b0_lo, b1_lo, b0_hi, b1_hi, lane);
                            w_cur = w_next;
                        }
                        const float fsc = __half2float(__ldg(&sc_row[bc]));
                        acc[0][0] = fmaf(b0[0], fsc, acc[0][0]);
                        acc[0][1] = fmaf(b0[1], fsc, acc[0][1]);
                        acc[0][4] = fmaf(b0[4], fsc, acc[0][4]);
                        acc[0][5] = fmaf(b0[5], fsc, acc[0][5]);
                    }
                    if (bc_blk + max_c < bc1) __syncthreads();
                }
            } else if (USE_KSPLIT && BM == 32u && nb <= 16u) {
                for (uint32_t bc_blk = bc0; bc_blk < bc1; bc_blk += 2u) {
                    const uint32_t chunk_n = (bc1 - bc_blk < 2u) ? (bc1 - bc_blk) : 2u;
                    const uint32_t total_fwht = chunk_n * nb;
                    for (uint32_t wi = warp; wi < total_fwht; wi += 8u) {
                        const uint32_t bi = wi / nb;
                        const uint32_t m  = wi - bi * nb;
                        const uint32_t c0 = (bc_blk + bi) * 128u;
                        const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
                        uint2 x_u2  = __ldg(reinterpret_cast<const uint2*>(src + 4u * lane));
                        uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
                        float2 su01 = __half22float2(u32_to_h2(su_u2.x));
                        float2 su23 = __half22float2(u32_to_h2(su_u2.y));
                        float4 v = make_float4(
                            bf16_lo_to_f32(x_u2.x) * su01.x,
                            bf16_hi_to_f32(x_u2.x) * su01.y,
                            bf16_lo_to_f32(x_u2.y) * su23.x,
                            bf16_hi_to_f32(x_u2.y) * su23.y
                        );
                        tfq5_fwht128_contig4(v, lane);
                        *reinterpret_cast<uint2*>(sm_buf.a + (bi * 16u + m) * 136u + 4u * lane) = f32x4_to_h2x2_sat(v);
                    }
                    const uint32_t* tw0 = W_rb + static_cast<uint64_t>(bc_blk) * BLK_WORDS
                                        + static_cast<uint64_t>(warp) * TW;
                    uint32_t w_cur = (lane < 24u) ? ld_w256_pol_u32(tw0 + lane, w_pol) : 0u;
                    __syncthreads();

                    for (uint32_t bi = 0u; bi < chunk_n; ++bi) {
                        const uint32_t bc = bc_blk + bi;
                        const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                                + static_cast<uint64_t>(warp) * TW;
                        const __half* sm_a_bi = sm_buf.a + (bi * 16u) * 136u;
                        float b0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        #pragma unroll
                        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                            uint32_t w_next = 0u;
                            if (lane < 24u) {
                                if (tc8 + 1u < 8u) {
                                    w_next = ld_w256_pol_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane, w_pol);
                                } else if (bi + 1u < chunk_n) {
                                    w_next = ld_w256_pol_u32(tw_base + static_cast<uint64_t>(BLK_WORDS) + lane, w_pol);
                                }
                            }
                            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                            tfq5_decode_b_fp16_v6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                            tfq5_mma_f16_16x16x16(b0, sm_a_bi, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
                            w_cur = w_next;
                        }
                        const float fsc = __half2float(__ldg(&sc_row[bc]));
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc[0][i] = fmaf(b0[i], fsc, acc[0][i]);
                    }
                    if (bc_blk + 2u < bc1) __syncthreads();
                }
            } else {
                for (uint32_t bc = bc0; bc < bc1; ++bc) {
                    const uint32_t c0 = bc * 128u;
                    uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
                    float2 su01 = __half22float2(u32_to_h2(su_u2.x));
                    float2 su23 = __half22float2(u32_to_h2(su_u2.y));
                    for (uint32_t m = warp; m < nb; m += 8u) {
                        const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
                        uint2 x_u2 = __ldg(reinterpret_cast<const uint2*>(src + 4u * lane));
                        float4 v = make_float4(
                            bf16_lo_to_f32(x_u2.x) * su01.x,
                            bf16_hi_to_f32(x_u2.x) * su01.y,
                            bf16_lo_to_f32(x_u2.y) * su23.x,
                            bf16_hi_to_f32(x_u2.y) * su23.y
                        );
                        tfq5_fwht128_contig4(v, lane);
                        *reinterpret_cast<uint2*>(sm_buf.a + m * 136u + 4u * lane) = f32x4_to_h2x2_sat(v);
                    }
                    const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                            + static_cast<uint64_t>(warp) * TW;
                    uint32_t w_cur = (lane < 24u) ? ld_w256_pol_u32(tw_base + lane, w_pol) : 0u;
                    __syncthreads();

                    float b0[MS_CNT][8];
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

                    #pragma unroll
                    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                        uint32_t w_next = (tc8 + 1u < 8u && lane < 24u)
                            ? ld_w256_pol_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane, w_pol) : 0u;
                        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                        tfq5_decode_b_fp16_v6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                        #pragma unroll
                        for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                            if (ms * 16u < nb) {
                                tfq5_mma_f16_16x16x16(b0[ms], sm_buf.a + ms * 16u * 136u, tc8 * 16u,
                                                      b0_lo, b1_lo, b0_hi, b1_hi, lane);
                            }
                        }
                        w_cur = w_next;
                    }
                    const float fsc = __half2float(__ldg(&sc_row[bc]));
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc[ms][i] = fmaf(b0[ms][i], fsc, acc[ms][i]);
                    if (!USE_KSPLIT || (bc + 1u < bc1)) __syncthreads();
                }
            }

            const uint32_t g = lane >> 2, t = lane & 3u;
            const uint32_t r_lo = g, r_hi = g + 8u;
            const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;
            const uint32_t r0 = br * 128u;
            if constexpr (USE_KSPLIT) {
                float* plane = sk_partials + static_cast<uint64_t>(kp) * total_routes * I_local;
                #pragma unroll
                for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                    const uint32_t m0 = ms * 16u;
                    if (m0 + r_lo < nb) {
                        float* p = plane + static_cast<uint64_t>(start + m0 + r_lo) * I_local + r0;
                        *reinterpret_cast<float2*>(p + c_lo) = make_float2(acc[ms][0], acc[ms][1]);
                        *reinterpret_cast<float2*>(p + c_hi) = make_float2(acc[ms][4], acc[ms][5]);
                    }
                    if (m0 + r_hi < nb) {
                        float* p = plane + static_cast<uint64_t>(start + m0 + r_hi) * I_local + r0;
                        *reinterpret_cast<float2*>(p + c_lo) = make_float2(acc[ms][2], acc[ms][3]);
                        *reinterpret_cast<float2*>(p + c_hi) = make_float2(acc[ms][6], acc[ms][7]);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                    const uint32_t m_base = ms * 16u;
                    if (m_base < nb) {
                        const uint32_t pass_rows = (nb - m_base < 16u) ? (nb - m_base) : 16u;
                        if (r_lo < pass_rows) {
                            float* p = sm_buf.out + r_lo * 128u;
                            p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                            p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
                        }
                        if (r_hi < pass_rows) {
                            float* p = sm_buf.out + r_hi * 128u;
                            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
                        }
                        __syncthreads();
                        const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_local + r0;
                        const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_local + r0;
                        uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_ptr  + 4u * lane));
                        uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(dsu_ptr + 4u * lane));
                        float2 sv01  = __half22float2(u32_to_h2(sv_u2.x));
                        float2 sv23  = __half22float2(u32_to_h2(sv_u2.y));
                        float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
                        float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
                        for (uint32_t r_p = warp; r_p < pass_rows; r_p += 8u) {
                            float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                            v6_up_epilogue_row(v, sv01, sv23, dsu01, dsu23, start + m_base + r_p,
                                               br, n_br, I_local, lane, act_rot, act_bc_scale);
                        }
                        if (ms + 1u < MS_CNT && (ms + 1u) * 16u < nb) __syncthreads();
                    }
                }
            }
        }

        if constexpr (USE_KSPLIT) {
            const uint32_t r0 = br * 128u;
            __threadfence();
            __syncthreads();
            if (tid == 0u) s_done = atomicAdd(&sk_barrier[task_idx * n_br + br], 1u) + 1u;
            __syncthreads();
            if (s_done == ksplit) {
                if (tid == 0u) sk_barrier[task_idx * n_br + br] = 0u;
                const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_local + r0;
                const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_local + r0;
                uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_ptr  + 4u * lane));
                uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(dsu_ptr + 4u * lane));
                float2 sv01  = __half22float2(u32_to_h2(sv_u2.x));
                float2 sv23  = __half22float2(u32_to_h2(sv_u2.y));
                float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
                float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
                const uint64_t plane_elems = static_cast<uint64_t>(total_routes) * I_local;
                for (uint32_t m = warp; m < nb; m += 8u) {
                    const uint32_t pos = start + m;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (uint32_t kpi = 0u; kpi < ksplit; ++kpi) {
                        const float* src = sk_partials + static_cast<uint64_t>(kpi) * plane_elems
                                         + static_cast<uint64_t>(pos) * I_local + r0;
                        float4 pv = *reinterpret_cast<const float4*>(src + 4u * lane);
                        v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
                    }
                    v6_up_epilogue_row(v, sv01, sv23, dsu01, dsu23, pos, br, n_br, I_local, lane, act_rot, act_bc_scale);
                }
            }
        }
        if (tid == 0u) s_tile = atomicAdd(&work_ctr[0], 1u);
        __syncthreads();
    }
}

// ============================================================================
// Kernel 2: Persistent Low-Barrier Resident-8 / Resident-16 Down Kernel (BR=1)
//   - BM16 (MIN_B=5, 48 regs, 570 CTAs = 83.3% occ!):
//       Separate sm_out[8*128] (4 KiB) + union(a_res8[4*8*136], a_str[16*136])
//       = 16.9 KiB SMEM (< 20 KiB/CTA @ 5 CTAs/SM -> ONLY 3 BARRIERS/TILE!).
//   - BM32 (MIN_B=4, 64 regs, 456 CTAs!):
//       UNION(a_res16[4*16*136]=17.4 KiB, a_str[32*136]=8.7 KiB, out[8*128]=4 KiB)
//       = 21.7 KiB SMEM (< 25 KiB/CTA @ 4 CTAs/SM) -> 1-BARRIER RESIDENT PATH
//       for ALL nb <= 16 (~92% of all tasks at T=72..144!!).
// ============================================================================
template <uint32_t BM>
union V6DownBr1SmBuf {
    __half a_res[8u * 8u * 136u];
    __half a_str[BM * 136u];
    float  out[8 * 128];
};

template <uint32_t BM>
__device__ __forceinline__ void ergo_v6_down_br1_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ stage_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_down,
    const __half* __restrict__ sv_down,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ act_rot,
    const float* __restrict__ act_bc_scale,
    const int32_t* __restrict__ sorted_route_idx,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks_ptr,
    uint16_t* __restrict__ raw_routes,
    uint32_t* __restrict__ work_ctr,
    uint32_t H,
    uint32_t I_local
) {
    const uint32_t nt = num_tasks_ptr[0];
    if (nt == 0u) return;

    const uint32_t n_br = H >> 7;
    const uint32_t n_bc = I_local >> 7; // 4 for I_local=512
    const uint32_t total_tiles = nt * n_br;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    __shared__ uint16_t sm_lut[2048];
    __shared__ V6DownBr1SmBuf<BM> sm_buf;
    
    __shared__ float sm_sc[64]; // 8*8 resident scales
    __shared__ int32_t sm_ridx[BM];
    __shared__ uint32_t s_tile;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    if (tid == 0u) s_tile = atomicAdd(&work_ctr[1], 1u);
    __syncthreads();

    const uint64_t br_w_stride = static_cast<uint64_t>(n_bc) * BLK_WORDS;
    const uint64_t up_words = static_cast<uint64_t>(n_br) * br_w_stride;
    const uint64_t slab_words = up_words * 2ull;
    constexpr uint32_t MS_CNT = BM / 16u;
    float* out_ptr = sm_buf.out;

    while (true) {
        const uint32_t tile = s_tile;
        if (tile >= total_tiles) break;

        const uint32_t task_idx = tile / n_br;
        const uint32_t br = tile - task_idx * n_br;
        const ErgoTask task = tasks[task_idx];
        const uint32_t eid = task.expert_id;
        const int32_t slot = task.slot;
        const uint32_t start = task.start;
        const uint32_t nb = task.count;

        const bool keep_l2 = (task_idx + 1u < nt) && (tasks[task_idx + 1u].expert_id == eid);
        const uint64_t w_pol = l2_policy_w(keep_l2);
        if (tid < nb) sm_ridx[tid] = (sorted_route_idx != nullptr) ? sorted_route_idx[start + tid] : static_cast<int32_t>(start + tid);

        const uint64_t alt_idx = (slot <= -2)
            ? static_cast<uint64_t>(-slot - 2)
            : static_cast<uint64_t>(eid);
        const uint32_t* expert_dn_base = ((slot >= 0)
            ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
            : ((slot <= -2 && stage_W_packed != nullptr)
                ? (stage_W_packed + alt_idx * slab_words)
                : (host_W_packed + static_cast<uint64_t>(eid) * slab_words))) + up_words;
        const uint32_t* W_rb = expert_dn_base + static_cast<uint64_t>(br) * br_w_stride;
        const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;
        const uint32_t r0 = br * 128u;

        if (nb <= 8u && n_bc <= 8u) {
            if (tid < n_bc * 8u) {
                uint32_t bci = tid >> 3, ri = tid & 7u;
                sm_sc[tid] = (ri < nb) ? __ldg(&act_bc_scale[static_cast<uint64_t>(start + ri) * n_bc + bci]) : 1.0f;
            }
            const uint32_t total_u4 = n_bc * nb * 16u;
            for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
                uint32_t row_id = idx >> 4;
                uint32_t cl = (idx & 15u) << 3;
                uint32_t bci = row_id / nb;
                uint32_t rl  = row_id - bci * nb;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                    act_rot + static_cast<uint64_t>(start + rl) * I_local + bci * 128u + cl));
                *reinterpret_cast<uint4*>(sm_buf.a_res + (bci * 8u + rl) * 136u + cl) = xv;
            }
            uint32_t w_cur = (lane < 24u) ? ld_w256_pol_u32(W_rb + static_cast<uint64_t>(warp) * TW + lane, w_pol) : 0u;
            __syncthreads();

            float a0 = 0.0f, a1 = 0.0f, a4 = 0.0f, a5 = 0.0f;
            for (uint32_t bc = 0u; bc < n_bc; ++bc) {
                const __half* sm_a_bc = sm_buf.a_res + bc * 8u * 136u;
                const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                        + static_cast<uint64_t>(warp) * TW;
                float b0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                    uint32_t w_next = 0u;
                    if (lane < 24u) {
                        if (tc8 + 1u < 8u) {
                            w_next = ld_w256_pol_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane, w_pol);
                        } else if (bc + 1u < n_bc) {
                            w_next = ld_w256_pol_u32(tw_base + static_cast<uint64_t>(BLK_WORDS) + lane, w_pol);
                        }
                    }
                    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                    tfq5_decode_b_fp16_v6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                    tfq5_mma_f16_8x16x16(b0, sm_a_bc, tc8 * 16u, nb, b0_lo, b1_lo, b0_hi, b1_hi, lane);
                    w_cur = w_next;
                }
                const float s_lo = __half2float(__ldg(&sc_row[bc])) * sm_sc[bc * 8u + g];
                a0 = fmaf(b0[0], s_lo, a0); a1 = fmaf(b0[1], s_lo, a1);
                a4 = fmaf(b0[4], s_lo, a4); a5 = fmaf(b0[5], s_lo, a5);
            }
            __syncthreads();
            if (g < nb) {
                float* p = out_ptr + g * 128u;
                p[c_lo + 0u] = a0; p[c_lo + 1u] = a1;
                p[c_hi + 0u] = a4; p[c_hi + 1u] = a5;
            }
            __syncthreads();
            if (warp < nb) {
                const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
                uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
                float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
                float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
                float4 v = *reinterpret_cast<const float4*>(out_ptr + warp * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[warp]);
                uint16_t* dst = raw_routes + dst_row * H + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            }
            if (tid == 0u) s_tile = atomicAdd(&work_ctr[1], 1u);
            __syncthreads();
        } else if (BM == 32u && nb <= 16u && n_bc <= 4u) {
            // BM32 RESIDENT-16 PATH: load ALL 4 bc blocks x nb<=16 at once -> ZERO barriers across 32 tiles!
            if (tid < n_bc * 16u) {
                uint32_t bci = tid >> 4, ri = tid & 15u;
                sm_sc[tid] = (ri < nb) ? __ldg(&act_bc_scale[static_cast<uint64_t>(start + ri) * n_bc + bci]) : 1.0f;
            }
            const uint32_t total_u4 = n_bc * nb * 16u;
            for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
                uint32_t row_id = idx >> 4;
                uint32_t cl = (idx & 15u) << 3;
                uint32_t bci = row_id / nb;
                uint32_t rl  = row_id - bci * nb;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                    act_rot + static_cast<uint64_t>(start + rl) * I_local + bci * 128u + cl));
                *reinterpret_cast<uint4*>(sm_buf.a_res + (bci * 16u + rl) * 136u + cl) = xv;
            }
            uint32_t w_cur = (lane < 24u) ? ld_w256_pol_u32(W_rb + static_cast<uint64_t>(warp) * TW + lane, w_pol) : 0u;
            __syncthreads();

            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint32_t bc = 0u; bc < n_bc; ++bc) {
                const __half* sm_a_bc = sm_buf.a_res + bc * 16u * 136u;
                const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                        + static_cast<uint64_t>(warp) * TW;
                float b0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                    uint32_t w_next = 0u;
                    if (lane < 24u) {
                        if (tc8 + 1u < 8u) {
                            w_next = ld_w256_pol_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane, w_pol);
                        } else if (bc + 1u < n_bc) {
                            w_next = ld_w256_pol_u32(tw_base + static_cast<uint64_t>(BLK_WORDS) + lane, w_pol);
                        }
                    }
                    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                    tfq5_decode_b_fp16_v6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                    tfq5_mma_f16_16x16x16(b0, sm_a_bc, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
                    w_cur = w_next;
                }
                const float fsc = __half2float(__ldg(&sc_row[bc]));
                const float s_lo = fsc * sm_sc[bc * 16u + r_lo];
                const float s_hi = fsc * sm_sc[bc * 16u + r_hi];
                acc[0] = fmaf(b0[0], s_lo, acc[0]); acc[1] = fmaf(b0[1], s_lo, acc[1]);
                acc[2] = fmaf(b0[2], s_hi, acc[2]); acc[3] = fmaf(b0[3], s_hi, acc[3]);
                acc[4] = fmaf(b0[4], s_lo, acc[4]); acc[5] = fmaf(b0[5], s_lo, acc[5]);
                acc[6] = fmaf(b0[6], s_hi, acc[6]); acc[7] = fmaf(b0[7], s_hi, acc[7]);
            }
            __syncthreads();
            {
                float* p = out_ptr + g * 128u;
                p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
                p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
            }
            __syncthreads();
            {
                const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
                uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
                float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
                float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
                float4 v = *reinterpret_cast<const float4*>(out_ptr + warp * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[warp]);
                uint16_t* dst = raw_routes + dst_row * H + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            }
            __syncthreads();
            const uint32_t hi_rows = nb - 8u;
            if (g < hi_rows) {
                float* p = out_ptr + g * 128u;
                p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
                p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
            }
            __syncthreads();
            if (warp < hi_rows) {
                const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
                uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
                float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
                float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
                float4 v = *reinterpret_cast<const float4*>(out_ptr + warp * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[8u + warp]);
                uint16_t* dst = raw_routes + dst_row * H + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            }
            if (tid == 0u) s_tile = atomicAdd(&work_ctr[1], 1u);
            __syncthreads();
        } else {
            // Streaming path for nb in 9..16 (BM16) or 17..32 (BM32)
            float acc[MS_CNT][8];
            #pragma unroll
            for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

            for (uint32_t bc = 0u; bc < n_bc; ++bc) {
                if (tid < BM) {
                    sm_sc[tid] = (tid < nb)
                        ? __ldg(&act_bc_scale[static_cast<uint64_t>(start + tid) * n_bc + bc])
                        : 1.0f;
                }
                const uint32_t total_u4 = nb * 16u;
                for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
                    uint32_t rl = idx >> 4, cl = (idx & 15u) << 3;
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                        act_rot + static_cast<uint64_t>(start + rl) * I_local + bc * 128u + cl));
                    *reinterpret_cast<uint4*>(sm_buf.a_str + rl * 136u + cl) = xv;
                }
                const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                        + static_cast<uint64_t>(warp) * TW;
                uint32_t w_cur = (lane < 24u) ? ld_w256_pol_u32(tw_base + lane, w_pol) : 0u;
                __syncthreads();

                float b0[MS_CNT][8];
                #pragma unroll
                for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

                #pragma unroll
                for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                    uint32_t w_next = (tc8 + 1u < 8u && lane < 24u)
                        ? ld_w256_pol_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane, w_pol) : 0u;
                    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                    tfq5_decode_b_fp16_v6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                    #pragma unroll
                    for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                        if (ms * 16u < nb) {
                            tfq5_mma_f16_16x16x16(b0[ms], sm_buf.a_str + ms * 16u * 136u, tc8 * 16u,
                                                  b0_lo, b1_lo, b0_hi, b1_hi, lane);
                        }
                    }
                    w_cur = w_next;
                }
                const float fsc = __half2float(__ldg(&sc_row[bc]));
                #pragma unroll
                for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                    const float s_lo = fsc * sm_sc[ms * 16u + r_lo];
                    const float s_hi = fsc * sm_sc[ms * 16u + r_hi];
                    acc[ms][0] = fmaf(b0[ms][0], s_lo, acc[ms][0]); acc[ms][1] = fmaf(b0[ms][1], s_lo, acc[ms][1]);
                    acc[ms][2] = fmaf(b0[ms][2], s_hi, acc[ms][2]); acc[ms][3] = fmaf(b0[ms][3], s_hi, acc[ms][3]);
                    acc[ms][4] = fmaf(b0[ms][4], s_lo, acc[ms][4]); acc[ms][5] = fmaf(b0[ms][5], s_lo, acc[ms][5]);
                    acc[ms][6] = fmaf(b0[ms][6], s_hi, acc[ms][6]); acc[ms][7] = fmaf(b0[ms][7], s_hi, acc[ms][7]);
                }
                __syncthreads();
            }

            #pragma unroll
            for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                const uint32_t m_base = ms * 16u;
                if (m_base < nb) {
                    const uint32_t pass_rows = (nb - m_base < 16u) ? (nb - m_base) : 16u;
                    const uint32_t lo_rows = (pass_rows < 8u) ? pass_rows : 8u;
                    if (g < lo_rows) {
                        float* p = out_ptr + g * 128u;
                        p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                        p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
                    }
                    __syncthreads();
                    if (warp < lo_rows) {
                        const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
                        uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
                        float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
                        float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
                        float4 v = *reinterpret_cast<const float4*>(out_ptr + warp * 128u + 4u * lane);
                        tfq5_fwht128_contig4(v, lane);
                        const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[m_base + warp]);
                        uint16_t* dst = raw_routes + dst_row * H + r0;
                        *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                            make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
                    }
                    __syncthreads();

                    if (pass_rows > 8u) {
                        const uint32_t hi_rows = pass_rows - 8u;
                        if (g < hi_rows) {
                            float* p = out_ptr + g * 128u;
                            p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                            p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
                        }
                        __syncthreads();
                        if (warp < hi_rows) {
                            const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
                            uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
                            float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
                            float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
                            float4 v = *reinterpret_cast<const float4*>(out_ptr + warp * 128u + 4u * lane);
                            tfq5_fwht128_contig4(v, lane);
                            const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[m_base + 8u + warp]);
                            uint16_t* dst = raw_routes + dst_row * H + r0;
                            *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                                make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
                        }
                        if (ms + 1u < MS_CNT && (ms + 1u) * 16u < nb) __syncthreads();
                    }
                }
            }
            if (tid == 0u) s_tile = atomicAdd(&work_ctr[1], 1u);
            __syncthreads();
        }
    }
}

#define DEFINE_V6_UP(NAME, BM, SK, MIN_B) \
extern "C" __global__ __launch_bounds__(256, MIN_B) void NAME( \
    const uint32_t* vram_W_packed, const uint32_t* stage_W_packed, const uint32_t* host_W_packed, \
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down, \
    const uint16_t* lut_fp16, const uint16_t* X_bf16, const int32_t* sorted_tok_ids, \
    const ErgoTask* tasks, const uint32_t* num_tasks_ptr, __half* act_rot, float* act_bc_scale, \
    float* sk_partials, uint32_t* sk_barrier, uint32_t* work_ctr, \
    uint32_t H, uint32_t I_local, uint32_t total_routes, uint32_t ksplit \
) { \
    ergo_v6_up_hmma_impl<BM, SK>( \
        vram_W_packed, stage_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_fp16, X_bf16, \
        sorted_tok_ids, tasks, num_tasks_ptr, act_rot, act_bc_scale, sk_partials, sk_barrier, \
        work_ctr, H, I_local, total_routes, ksplit); \
}

#define DEFINE_V6_DOWN_BR1(NAME, BM, MIN_B) \
extern "C" __global__ __launch_bounds__(256, MIN_B) void NAME( \
    const uint32_t* vram_W_packed, const uint32_t* stage_W_packed, const uint32_t* host_W_packed, \
    const __half* sc_down, const __half* sv_down, const uint16_t* lut_fp16, \
    const __half* act_rot, const float* act_bc_scale, const int32_t* sorted_route_idx, \
    const ErgoTask* tasks, const uint32_t* num_tasks_ptr, uint16_t* raw_routes, \
    uint32_t* work_ctr, uint32_t H, uint32_t I_local \
) { \
    ergo_v6_down_br1_impl<BM>( \
        vram_W_packed, stage_W_packed, host_W_packed, sc_down, sv_down, lut_fp16, act_rot, act_bc_scale, \
        sorted_route_idx, tasks, num_tasks_ptr, raw_routes, work_ctr, H, I_local); \
}

DEFINE_V6_UP(ep2tp4_v6_up_bm8_sk,    8,  true,  5)
DEFINE_V6_UP(ep2tp4_v6_up_bm16_sk,   16, true,  4)
DEFINE_V6_UP(ep2tp4_v6_up_bm16_nosk, 16, false, 4)
DEFINE_V6_UP(ep2tp4_v6_up_bm32_sk,   32, true,  4)
DEFINE_V6_UP(ep2tp4_v6_up_bm32_nosk, 32, false, 4)

DEFINE_V6_DOWN_BR1(ep2tp4_v6_down_bm16_br1, 16, 4)
DEFINE_V6_DOWN_BR1(ep2tp4_v6_down_bm32_br1, 32, 4)
//     decode steps without ever evicting [0..R-1] or same-step hits.
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void ep2tp4_decode_lru_plan(
    const int32_t* __restrict__ topk_ids,          // [max_tokens * top_k]
    const int32_t* __restrict__ valid_tokens_ptr,  // [1] or nullptr
    const int32_t* __restrict__ global_to_local,   // [E_global] or nullptr
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr (Elastic VMM v2!)
    int32_t* __restrict__ expert_to_slot,          // [E_local] in-out
    int32_t* __restrict__ slot_to_expert,          // [max_slots] in-out
    int64_t* __restrict__ slot_stamp,              // [max_slots] in-out
    int64_t* __restrict__ lru_clock,               // [1] in-out
    int32_t* __restrict__ miss_cold_idx,           // [E_local] out
    int32_t* __restrict__ miss_dst_slot,           // [E_local] out
    uint32_t* __restrict__ num_misses_out,         // [1] out
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t static_hot,
    uint32_t max_slots,
    int32_t allow_evict
) {
    __shared__ uint32_t sm_hit[MAX_LOCAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    if (tid < MAX_LOCAL_EXPERTS) sm_hit[tid] = 0u;
    __syncthreads();

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t ge = topk_ids[r];
        if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
            int32_t le = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (le >= static_cast<int32_t>(static_hot) && static_cast<uint32_t>(le) < num_local_experts) {
                sm_hit[le] = 1u;
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t eff_slots = max_slots;
        if (active_slots_ptr != nullptr) {
            int32_t as = active_slots_ptr[0];
            if (as < 1) as = 1;
            if (static_cast<uint32_t>(as) < eff_slots) eff_slots = static_cast<uint32_t>(as);
        }
        // Elastic VMM shrink cleanup: invalidate any slots >= eff_slots
        for (uint32_t s = eff_slots; s < max_slots; ++s) {
            int32_t oe = slot_to_expert[s];
            if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
                if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
            }
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
        }
        for (uint32_t le = static_hot; le < num_local_experts; ++le) {
            int32_t sl = expert_to_slot[le];
            if (sl >= static_cast<int32_t>(eff_slots)) expert_to_slot[le] = -1;
        }

        int64_t clk = lru_clock[0] + 1;
        lru_clock[0] = clk;
        uint32_t n_miss = 0u;

        // First touch all hit cold experts already in dynamic LRU slots so none can be evicted this step.
        for (uint32_t le = static_hot; le < num_local_experts; ++le) {
            if (!sm_hit[le]) continue;
            int32_t slot = expert_to_slot[le];
            if (slot >= static_cast<int32_t>(static_hot) && static_cast<uint32_t>(slot) < eff_slots) {
                slot_stamp[slot] = clk;
            }
        }

        // Fill misses into dynamic LRU slots [static_hot .. eff_slots - 1]
        uint32_t n_cold_fill = 0u;
        if (allow_evict > 0 && eff_slots > static_hot) {
            for (uint32_t le = static_hot; le < num_local_experts; ++le) {
                if (!sm_hit[le]) continue;
                int32_t slot = expert_to_slot[le];
                if (slot >= 0) continue;

                int32_t best_s = -1;
                int64_t best_ts = 0x7fffffffffffffffLL;
                int32_t best_old_e = -1;
                for (uint32_t s = static_hot; s < eff_slots; ++s) {
                    int64_t ts = slot_stamp[s];
                    if (ts >= clk) continue;  // never evict a same-step hit or same-step fill
                    if (allow_evict == 2 && ts > 0) continue;  // fill-free-only
                    if (ts == 0) {
                        best_s = static_cast<int32_t>(s);
                        best_ts = 0;
                        break;
                    }
                    int32_t oe = slot_to_expert[s];
                    // Strictly oldest timestamp first; break ties by evicting COLDEST census expert (highest oe), NEVER slot 0!
                    if (ts < best_ts || (ts == best_ts && oe > best_old_e)) {
                        best_ts = ts;
                        best_old_e = oe;
                        best_s = static_cast<int32_t>(s);
                    }
                }
                if (best_s < 0) break;

                int32_t old_e = slot_to_expert[best_s];
                if (old_e >= static_cast<int32_t>(static_hot) && static_cast<uint32_t>(old_e) < num_local_experts) {
                    expert_to_slot[old_e] = (static_hot == 0u) ? -1 : (-static_cast<int32_t>(old_e - static_hot) - 2);
                }
                expert_to_slot[le] = best_s;
                slot_to_expert[best_s] = static_cast<int32_t>(le);
                if (best_ts == 0) {
                    // Census-ranked initial stamp so hotter census experts (lower le) are never evicted first!
                    slot_stamp[best_s] = clk + static_cast<int64_t>(num_local_experts - le);
                    n_cold_fill++;
                } else {
                    slot_stamp[best_s] = clk;
                }
                miss_cold_idx[n_miss] = static_cast<int32_t>(le - static_hot);
                miss_dst_slot[n_miss] = best_s;
                n_miss++;
            }
        }
        if (n_cold_fill > 0u) {
            lru_clock[0] = clk + static_cast<int64_t>(num_local_experts);
        }
        num_misses_out[0] = n_miss;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ep2tp4_decode_lru_gather(
    const uint4* __restrict__ host_W_packed,       // [C, u4_per_expert]
    uint4* __restrict__ vram_W_packed,             // [max_slots, u4_per_expert]
    const int32_t* __restrict__ miss_cold_idx,
    const int32_t* __restrict__ miss_dst_slot,
    const uint32_t* __restrict__ num_misses_ptr,
    uint64_t u4_per_expert
) {
    const uint32_t n_miss = num_misses_ptr[0];
    if (n_miss == 0u) return;

    constexpr uint64_t CHUNK_U4 = 1024ull;
    const uint32_t chunks_per_e = static_cast<uint32_t>((u4_per_expert + CHUNK_U4 - 1ull) / CHUNK_U4);
    const uint32_t total_chunks = n_miss * chunks_per_e;
    const uint32_t tid = threadIdx.x;

    for (uint32_t cid = blockIdx.x; cid < total_chunks; cid += gridDim.x) {
        const uint32_t m = cid / chunks_per_e;
        const uint32_t c = cid - m * chunks_per_e;
        const uint64_t base = static_cast<uint64_t>(c) * CHUNK_U4;
        const uint4* src = host_W_packed + static_cast<uint64_t>(miss_cold_idx[m]) * u4_per_expert + base;
        uint4* dst = vram_W_packed + static_cast<uint64_t>(miss_dst_slot[m]) * u4_per_expert + base;

        if (base + CHUNK_U4 <= u4_per_expert) {
            uint4 v0 = __ldcs(src + tid +   0u);
            uint4 v1 = __ldcs(src + tid + 256u);
            uint4 v2 = __ldcs(src + tid + 512u);
            uint4 v3 = __ldcs(src + tid + 768u);
            dst[tid +   0u] = v0;
            dst[tid + 256u] = v1;
            dst[tid + 512u] = v2;
            dst[tid + 768u] = v3;
        } else {
            const uint64_t rem = u4_per_expert - base;
            for (uint64_t off = tid; off < rem; off += 256ull) {
                dst[off] = __ldcs(src + off);
            }
        }
    }
}

// Dynamic Full-LRU Prefill Staging Planner (v5b-EP8):
// Packs all 13 planning slices into a single 1024-int32 scratch tensor plan_buf:
//   [  0..255]: pass1_g2l  (resident VRAM local expert id or -1)
//   [256..511]: pass2_g2l  (staged cold local expert id or -1)
//   [512..543]: pass1_e2s  (VRAM slot 0..max_slots-1 or -1)
//   [544..575]: pass2_e2s  (stage_buf slot 0..stage_cap-1 or -1)
//   [576..607]: fill_src   (cold-boot fill host index)
//   [608..639]: fill_dst   (cold-boot fill vram slot)
//   [640..671]: stage_a_src
//   [672..703]: stage_a_dst
//   [704..735]: stage_b_src
//   [736..767]: stage_b_dst
//   [768]:      num_fill
//   [769]:      num_a
//   [770]:      num_b
extern "C" __global__ __launch_bounds__(256, 2) void ep2tp4_prefill_stage_plan(
    const int32_t* __restrict__ global_to_local,   // [num_global_experts]
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr (Elastic VMM)
    int32_t* __restrict__ expert_to_slot,          // [num_local_experts] in-out
    int32_t* __restrict__ slot_to_expert,          // [max_slots] in-out
    int64_t* __restrict__ slot_stamp,              // [max_slots] in-out
    int64_t* __restrict__ lru_clock,               // [1] in-out
    int32_t* __restrict__ plan_buf,                // [1024] out
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t stage_cap,
    uint32_t half_a_cap,
    uint32_t k_spare
) {
    const uint32_t tid = threadIdx.x;
    // EP2xTP4 2048-int32 plan_buf layout (E_local <= 128):
    //   [   0.. 255]: pass1_g2l    [ 256.. 511]: pass2_g2l
    //   [ 512.. 639]: pass1_e2s    [ 640.. 767]: pass2_e2s    [ 768.. 895]: all_e2s
    //   [ 896..1023]: fill_src     [1024..1151]: fill_dst
    //   [1152..1279]: stage_a_src  [1280..1407]: stage_a_dst
    //   [1408..1535]: stage_b_src  [1536..1663]: stage_b_dst
    //   [1664]: num_fill, [1665]: num_a, [1666]: num_b
    int32_t* pass1_g2l   = plan_buf + 0;
    int32_t* pass2_g2l   = plan_buf + 256;
    int32_t* pass1_e2s   = plan_buf + 512;
    int32_t* pass2_e2s   = plan_buf + 640;
    int32_t* all_e2s     = plan_buf + 768;
    int32_t* fill_src    = plan_buf + 896;
    int32_t* fill_dst    = plan_buf + 1024;
    int32_t* stage_a_src = plan_buf + 1152;
    int32_t* stage_a_dst = plan_buf + 1280;
    int32_t* stage_b_src = plan_buf + 1408;
    int32_t* stage_b_dst = plan_buf + 1536;

    if (tid == 0u) {
        uint32_t eff_slots = max_slots;
        if (active_slots_ptr != nullptr) {
            int32_t as = active_slots_ptr[0];
            if (as < 1) as = 1;
            if (static_cast<uint32_t>(as) < eff_slots) eff_slots = static_cast<uint32_t>(as);
        }
        const uint32_t eff_k_spare = (k_spare < eff_slots) ? k_spare : 0u;
        const uint32_t live_cap = eff_slots - eff_k_spare;

        int64_t clk = lru_clock[0] + 1;
        lru_clock[0] = clk;

        // 0. Elastic VMM shrink cleanup: invalidate any slots >= eff_slots
        for (uint32_t s = eff_slots; s < max_slots; ++s) {
            int32_t oe = slot_to_expert[s];
            if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
                if (expert_to_slot[oe] == static_cast<int32_t>(s)) {
                    expert_to_slot[oe] = -1;
                }
            }
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
        }
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            int32_t sl = expert_to_slot[le];
            if (sl >= static_cast<int32_t>(eff_slots)) {
                expert_to_slot[le] = -1;
            }
        }

        // 1. Cold-boot / Elastic-grow fill: populate empty VRAM slots up to live_cap (preserving eff_k_spare spares!)
        uint32_t n_res = 0u;
        for (uint32_t s = 0u; s < eff_slots; ++s) {
            if (slot_to_expert[s] >= 0) n_res++;
        }
        uint32_t n_fill = 0u;
        for (uint32_t s = 0u; s < eff_slots && n_res < live_cap; ++s) {
            if (slot_to_expert[s] >= 0) continue;
            int32_t pick = -1;
            for (uint32_t le = 0u; le < num_local_experts; ++le) {
                if (expert_to_slot[le] < 0) {
                    pick = static_cast<int32_t>(le);
                    break;
                }
            }
            if (pick < 0) break;
            expert_to_slot[pick] = static_cast<int32_t>(s);
            slot_to_expert[s] = pick;
            // Census-ranked initial timestamps: hottest expert (pick=0) gets highest stamp, coldest gets lowest!
            slot_stamp[s] = clk + static_cast<int64_t>(num_local_experts - static_cast<uint32_t>(pick));
            fill_src[n_fill] = pick;
            fill_dst[n_fill] = static_cast<int32_t>(s);
            n_fill++;
            n_res++;
        }
        if (n_fill > 0u) {
            lru_clock[0] = clk + static_cast<int64_t>(num_local_experts);
        }

        // 2. Partition all num_local_experts into Pass 1 (resident VRAM) and Pass 2 (stage_buf <= -2 | host -1).
        uint32_t n_miss = 0u;
        uint32_t n_a = 0u;
        uint32_t n_b = 0u;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            int32_t sl = expert_to_slot[le];
            if (sl >= 0 && static_cast<uint32_t>(sl) < eff_slots) {
                pass1_e2s[le] = sl;
                pass2_e2s[le] = -1;
                all_e2s[le]   = sl;
            } else if (n_miss < stage_cap) {
                int32_t st_code = -static_cast<int32_t>(n_miss) - 2;
                pass1_e2s[le] = -1;
                pass2_e2s[le] = st_code;
                all_e2s[le]   = st_code;
                if (n_a < half_a_cap) {
                    stage_a_src[n_a] = static_cast<int32_t>(le);
                    stage_a_dst[n_a] = static_cast<int32_t>(n_miss);
                    n_a++;
                } else {
                    stage_b_src[n_b] = static_cast<int32_t>(le);
                    stage_b_dst[n_b] = static_cast<int32_t>(n_miss);
                    n_b++;
                }
                n_miss++;
            } else {
                // Elastic overflow beyond stage_cap: 3-pointer p5k kernel reads host_W_packed[le] directly!
                pass1_e2s[le] = -1;
                pass2_e2s[le] = -1;
                all_e2s[le]   = -1;
            }
        }
        plan_buf[1664] = static_cast<int32_t>(n_fill);
        plan_buf[1665] = static_cast<int32_t>(n_a);
        plan_buf[1666] = static_cast<int32_t>(n_b);
    }
    __syncthreads();

    // 3. Parallel 256-thread build of pass1_g2l and pass2_g2l (pass2 covers BOTH staged <=-2 and host -1!).
    for (uint32_t g = tid; g < num_global_experts; g += 256u) {
        int32_t le = global_to_local[g];
        if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) {
            pass1_g2l[g] = (pass1_e2s[le] >= 0) ? le : -1;
            pass2_g2l[g] = (pass1_e2s[le] < 0) ? le : -1;
        } else {
            pass1_g2l[g] = -1;
            pass2_g2l[g] = -1;
        }
    }
}


// === EngA-v4 F16Acc + p5k3_up_prep_fast_a64 + ep8_sm_copy_coalesced ===
using TaskDesc = ErgoTask;
__device__ __forceinline__ void st_cs_u4(uint4* p, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"
    );
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Unpack 4 u32 (two m16n8k32 f16 results = 16x16 tile) and FMA into FP32 acc[8]
__device__ __forceinline__ void accum_f16_16x16_scaled(
    float (&acc)[8],
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    float s_lo, float s_hi
) {
    float2 f0 = __half22float2(u32_to_h2(c0));
    float2 f1 = __half22float2(u32_to_h2(c1));
    float2 f2 = __half22float2(u32_to_h2(c2));
    float2 f3 = __half22float2(u32_to_h2(c3));
    acc[0] = fmaf(f0.x, s_lo, acc[0]);
    acc[1] = fmaf(f0.y, s_lo, acc[1]);
    acc[2] = fmaf(f1.x, s_hi, acc[2]);
    acc[3] = fmaf(f1.y, s_hi, acc[3]);
    acc[4] = fmaf(f2.x, s_lo, acc[4]);
    acc[5] = fmaf(f2.y, s_lo, acc[5]);
    acc[6] = fmaf(f3.x, s_hi, acc[6]);
    acc[7] = fmaf(f3.y, s_hi, acc[7]);
}

// Separable contiguous 128-point orthonormal FWHT: H_128 = H_32 (x) H_4.
template <uint32_t BM, bool IS_DOWN, bool DIRECT_SCATTER>
__device__ __forceinline__ void p5k_fused_bm_f16acc_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ stage_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_w,
    const __half* __restrict__ sv_w,
    const __half* __restrict__ su_next,
    const uint8_t* __restrict__ lut_e4m3,
    const uint8_t* __restrict__ A_rot,
    const float* __restrict__ A_sc,
    const int32_t* __restrict__ sorted_ridx,
    const TaskDesc* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ out_void,
    float* __restrict__ out_sc,
    uint32_t N,
    uint32_t K
) {
    static_assert(BM == 256u || BM == 320u, "BM must be 256 or 320");
    const uint32_t task_idx = blockIdx.y;
    const uint32_t nt = num_tasks[0];
    if (task_idx >= nt) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = N >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = K >> 7;

    const TaskDesc task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;
    const bool keep_l2 = (task_idx + 1u < nt) && (tasks[task_idx + 1u].expert_id == eid);

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 2, wn = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    extern __shared__ uint8_t sm_dyn[];
    uint32_t* sm_lut   = reinterpret_cast<uint32_t*>(sm_dyn);
    float*    sm_asc   = reinterpret_cast<float*>(sm_dyn + 8192u);
    uint32_t* sm_wraw  = reinterpret_cast<uint32_t*>(sm_dyn + 9728u);
    uint8_t*  sm_b     = sm_dyn + 15872u;
    float*    sm_out   = reinterpret_cast<float*>(sm_dyn + 15872u);

    for (uint32_t i = tid; i < 2048u; i += 512u) sm_lut[i] = static_cast<uint32_t>(lut_e4m3[i]);

    const uint64_t mat_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = mat_words * 2ull;
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : ((slot <= -2 && stage_W_packed != nullptr)
            ? (stage_W_packed + static_cast<uint64_t>(-slot - 2) * slab_words)
            : (host_W_packed + static_cast<uint64_t>(eid) * slab_words)))
        + (IS_DOWN ? mat_words : 0ull)
        + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_w + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;
    const uint8_t* A_base = A_rot + static_cast<uint64_t>(start) * K;
    const float*   Asc_base = A_sc + static_cast<uint64_t>(start) * n_bc;

    const uint32_t sm_w_base = smem_u32addr(sm_wraw);
    const uint32_t sm_b_base = smem_u32addr(sm_b);
    const bool has_h1 = (nb > 128u);
    const bool has_h2 = (BM == 320u) && (nb > 256u);

    // Prefetch bc=0 packed TFQ5 block (6144 B = 384 x 16B) right away!
    if (tid < 384u) {
        cp_async_16_w_hint(sm_w_base + tid * 16u, W_rb + tid * 4u, l2_policy_w(keep_l2));
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc[2][2][2][8];
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[mh][mi][ni][k] = 0.0f;

    float acc2[2][8];
    if constexpr (BM == 320u) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc2[ni][k] = 0.0f;
    }

    const uint32_t ld_r0 = tid >> 3;
    const uint32_t ld_r1 = ld_r0 + 64u;
    const uint32_t ld_c  = tid & 7u;
    const uint32_t a_off0 = ld_r0 * 128u + (ld_c ^ (ld_r0 & 7u)) * 16u;
    const uint32_t a_off1 = ld_r1 * 128u + (ld_c ^ (ld_r1 & 7u)) * 16u;
    const uint32_t dec_tr8 = warp & 7u;
    const uint32_t tc0 = (warp >> 3) * 4u;
    const uint32_t r_lo_dec = dec_tr8 * 16u + g;
    const uint32_t r_hi_dec = r_lo_dec + 8u;

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (tid < BM) {
            sm_asc[tid] = (tid < nb) ? __ldg(&Asc_base[static_cast<uint64_t>(tid) * n_bc + bc]) : 1.0f;
        }
        {
            const uint32_t k_off = bc * 128u + ld_c * 16u;
            cp_async_16_zfill(sm_b_base + 16384u + a_off0, A_base + static_cast<uint64_t>(ld_r0) * K + k_off, ld_r0 < nb);
            if (nb > 64u) cp_async_16_zfill(sm_b_base + 16384u + a_off1, A_base + static_cast<uint64_t>(ld_r1) * K + k_off, ld_r1 < nb);
            if (has_h1) {
                cp_async_16_zfill(sm_b_base + 32768u + a_off0, A_base + static_cast<uint64_t>(128u + ld_r0) * K + k_off, 128u + ld_r0 < nb);
                if (nb > 192u) cp_async_16_zfill(sm_b_base + 32768u + a_off1, A_base + static_cast<uint64_t>(128u + ld_r1) * K + k_off, 128u + ld_r1 < nb);
            }
            if constexpr (BM == 320u) {
                if (has_h2) {
                    cp_async_16_zfill(sm_b_base + 49152u + a_off0, A_base + static_cast<uint64_t>(256u + ld_r0) * K + k_off, 256u + ld_r0 < nb);
                }
            }
            cp_async_commit();
        }

        // Decode 64 TFQ5 tiles from SMEM sm_wraw -> sm_b (0 DRAM latency!)
        {
            #pragma unroll 1
            for (uint32_t dt = 0u; dt < 4u; ++dt) {
                const uint32_t tc8 = tc0 + dt;
                uint32_t w_cur = (lane < 24u) ? sm_wraw[(tc8 * 8u + dec_tr8) * TW + lane] : 0u;
                uint32_t b_lo, b_hi;
                tfq5_decode_b_e4m3_contig4(w_cur, sm_lut, lane, b_lo, b_hi);
                *reinterpret_cast<uint32_t*>(sm_b + r_lo_dec * 128u + (tc8 ^ (r_lo_dec & 7u)) * 16u + t * 4u) = b_lo;
                *reinterpret_cast<uint32_t*>(sm_b + r_hi_dec * 128u + (tc8 ^ (r_hi_dec & 7u)) * 16u + t * 4u) = b_hi;
            }
        }
        cp_async_wait<0>();
        __syncthreads();

        // Prefetch NEXT bc's 6 KiB TFQ5 packed weights OVERLAPPED WITH FULL-RATE MMA!
        if (bc + 1u < n_bc) {
            if (tid < 384u) {
                cp_async_16_w_hint(sm_w_base + tid * 16u, W_rb + static_cast<uint64_t>(bc + 1u) * BLK_WORDS + tid * 4u, l2_policy_w(keep_l2));
            }
            cp_async_commit();
        }

        const float fsc = __half2float(__ldg(&sc_row[bc]));

        #define RUN_PAIR_F16ACC(SM_A_PTR, ROW_BASE, S_LO, S_HI, ACC0, ACC1) do { \
            const uint32_t row_a = (ROW_BASE) + (lane & 15u); \
            const uint32_t nr0 = wn * 32u + ((lane >> 4) * 8u + (lane & 7u)); \
            const uint32_t nr1 = nr0 + 16u; \
            uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u; \
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u; \
            _Pragma("unroll 1") \
            for (uint32_t k32 = 0u; k32 < 4u; ++k32) { \
                uint32_t a0, a1, a2, a3, p0, p1, p2, p3, q0, q1, q2, q3; \
                ldmatrix_x4(a0, a1, a2, a3, (SM_A_PTR) + row_a * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a & 7u)) * 16u); \
                ldmatrix_x4(p0, p1, p2, p3, sm_b_base + nr0 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 16u); \
                ldmatrix_x4(q0, q1, q2, q3, sm_b_base + nr1 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr1 & 7u)) * 16u); \
                mma_m16n8k32_e4m3_f16(c0, c1, a0, a1, a2, a3, p0, p1); \
                mma_m16n8k32_e4m3_f16(c2, c3, a0, a1, a2, a3, p2, p3); \
                mma_m16n8k32_e4m3_f16(d0, d1, a0, a1, a2, a3, q0, q1); \
                mma_m16n8k32_e4m3_f16(d2, d3, a0, a1, a2, a3, q2, q3); \
            } \
            accum_f16_16x16_scaled((ACC0), c0, c1, c2, c3, (S_LO), (S_HI)); \
            accum_f16_16x16_scaled((ACC1), d0, d1, d2, d3, (S_LO), (S_HI)); \
        } while (0)

        if constexpr (!IS_DOWN) {
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                if (wm * 32u + mi * 16u < nb) {
                    const float s_lo = fsc * sm_asc[wm * 32u + mi * 16u + g];
                    const float s_hi = fsc * sm_asc[wm * 32u + mi * 16u + g + 8u];
                    RUN_PAIR_F16ACC(sm_b_base + 16384u, wm * 32u + mi * 16u, s_lo, s_hi, acc[0][mi][0], acc[0][mi][1]);
                }
            }
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                if (128u + wm * 32u + mi * 16u < nb) {
                    const float s_lo = fsc * sm_asc[128u + wm * 32u + mi * 16u + g];
                    const float s_hi = fsc * sm_asc[128u + wm * 32u + mi * 16u + g + 8u];
                    RUN_PAIR_F16ACC(sm_b_base + 32768u, wm * 32u + mi * 16u, s_lo, s_hi, acc[1][mi][0], acc[1][mi][1]);
                }
            }
            if constexpr (BM == 320u) {
                if (256u + wm * 16u < nb) {
                    const float s_lo = fsc * sm_asc[256u + wm * 16u + g];
                    const float s_hi = fsc * sm_asc[256u + wm * 16u + g + 8u];
                    RUN_PAIR_F16ACC(sm_b_base + 49152u, wm * 16u, s_lo, s_hi, acc2[0], acc2[1]);
                }
            }
        } else {
            if (has_h1) {
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    const float s_lo = fsc * sm_asc[wm * 32u + mi * 16u + g];
                    const float s_hi = fsc * sm_asc[wm * 32u + mi * 16u + g + 8u];
                    RUN_PAIR_F16ACC(sm_b_base + 16384u, wm * 32u + mi * 16u, s_lo, s_hi, acc[0][mi][0], acc[0][mi][1]);
                }
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    if (128u + wm * 32u + mi * 16u < nb) {
                        const float s_lo = fsc * sm_asc[128u + wm * 32u + mi * 16u + g];
                        const float s_hi = fsc * sm_asc[128u + wm * 32u + mi * 16u + g + 8u];
                        RUN_PAIR_F16ACC(sm_b_base + 32768u, wm * 32u + mi * 16u, s_lo, s_hi, acc[1][mi][0], acc[1][mi][1]);
                    }
                }
                if constexpr (BM == 320u) {
                    if (has_h2 && (256u + wm * 16u < nb)) {
                        const float s_lo = fsc * sm_asc[256u + wm * 16u + g];
                        const float s_hi = fsc * sm_asc[256u + wm * 16u + g + 8u];
                        RUN_PAIR_F16ACC(sm_b_base + 49152u, wm * 16u, s_lo, s_hi, acc2[0], acc2[1]);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    if (wm * 32u + mi * 16u < nb) {
                        const float s_lo = fsc * sm_asc[wm * 32u + mi * 16u + g];
                        const float s_hi = fsc * sm_asc[wm * 32u + mi * 16u + g + 8u];
                        RUN_PAIR_F16ACC(sm_b_base + 16384u, wm * 32u + mi * 16u, s_lo, s_hi, acc[0][mi][0], acc[0][mi][1]);
                    }
                }
            }
        }
        #undef RUN_PAIR_F16ACC

        if (bc + 1u < n_bc) cp_async_wait<0>();
        __syncthreads();
    }

    const uint32_t r0 = br * 128u;
    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_w + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = make_float2(1.0f, 1.0f), dsu23 = make_float2(1.0f, 1.0f);
    if constexpr (!IS_DOWN) {
        uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_next + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
        dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
        dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
    }

    auto emit_epilogue_quarter = [&](uint32_t m_off, uint32_t pass_rows) {
        for (uint32_t r_p = warp; r_p < pass_rows; r_p += 16u) {
            float4 v = *reinterpret_cast<const float4*>(sm_out + r_p * 128u + 4u * lane);
            tfq5_fwht128_contig4(v, lane);
            const uint64_t pos = static_cast<uint64_t>(start + m_off + r_p);
            if constexpr (IS_DOWN) {
                const uint64_t dst_row = DIRECT_SCATTER ? static_cast<uint64_t>(sorted_ridx[pos]) : pos;
                uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + dst_row * N + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            } else {
                float u0 = fmaxf(v.x * sv01.x, 0.0f), u1 = fmaxf(v.y * sv01.y, 0.0f);
                float u2 = fmaxf(v.z * sv23.x, 0.0f), u3 = fmaxf(v.w * sv23.y, 0.0f);
                float4 z = make_float4(
                    bf16_round_f32(u0 * u0) * dsu01.x, bf16_round_f32(u1 * u1) * dsu01.y,
                    bf16_round_f32(u2 * u2) * dsu23.x, bf16_round_f32(u3 * u3) * dsu23.y);
                tfq5_fwht128_contig4(z, lane);
                float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                const float s_bc = (amax > 0.0f) ? (amax * (1.0f / 64.0f)) : 1.0f;
                const float inv_s = 1.0f / s_bc;
                uint8_t* dst = reinterpret_cast<uint8_t*>(out_void) + pos * N + r0;
                *reinterpret_cast<uint32_t*>(dst + 4u * lane) = f32x4_to_e4m3x4(
                    make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                if (lane == 0u) out_sc[pos * n_br + br] = s_bc;
            }
        }
    };

    #pragma unroll
    for (uint32_t mh = 0u; mh < 2u; ++mh) {
        #pragma unroll
        for (uint32_t sub_h = 0u; sub_h < 2u; ++sub_h) {
            const uint32_t m_off = mh * 128u + sub_h * 64u;
            if (m_off < nb) {
                const uint32_t pass_rows = (nb - m_off < 64u) ? (nb - m_off) : 64u;
                if ((wm >> 1) == sub_h) {
                    const uint32_t local_wm = wm & 1u;
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        const uint32_t r_lo = local_wm * 32u + mi * 16u + g;
                        const uint32_t r_hi = r_lo + 8u;
                        #pragma unroll
                        for (uint32_t ni = 0u; ni < 2u; ++ni) {
                            const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                            const uint32_t c_hi = c_lo + 8u;
                            if (r_lo < pass_rows) {
                                float* p = sm_out + r_lo * 128u;
                                p[c_lo + 0u] = acc[mh][mi][ni][0]; p[c_lo + 1u] = acc[mh][mi][ni][1];
                                p[c_hi + 0u] = acc[mh][mi][ni][4]; p[c_hi + 1u] = acc[mh][mi][ni][5];
                            }
                            if (r_hi < pass_rows) {
                                float* p = sm_out + r_hi * 128u;
                                p[c_lo + 0u] = acc[mh][mi][ni][2]; p[c_lo + 1u] = acc[mh][mi][ni][3];
                                p[c_hi + 0u] = acc[mh][mi][ni][6]; p[c_hi + 1u] = acc[mh][mi][ni][7];
                            }
                        }
                    }
                }
                __syncthreads();
                emit_epilogue_quarter(m_off, pass_rows);
                __syncthreads();
            }
        }
    }
    if constexpr (BM == 320u) {
        if (has_h2) {
            const uint32_t pass_rows = nb - 256u;
            const uint32_t r_lo = wm * 16u + g;
            const uint32_t r_hi = r_lo + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                const uint32_t c_hi = c_lo + 8u;
                if (r_lo < pass_rows) {
                    float* p = sm_out + r_lo * 128u;
                    p[c_lo + 0u] = acc2[ni][0]; p[c_lo + 1u] = acc2[ni][1];
                    p[c_hi + 0u] = acc2[ni][4]; p[c_hi + 1u] = acc2[ni][5];
                }
                if (r_hi < pass_rows) {
                    float* p = sm_out + r_hi * 128u;
                    p[c_lo + 0u] = acc2[ni][2]; p[c_lo + 1u] = acc2[ni][3];
                    p[c_hi + 0u] = acc2[ni][6]; p[c_hi + 1u] = acc2[ni][7];
                }
            }
            __syncthreads();
            emit_epilogue_quarter(256u, pass_rows);
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void ep2tp4_p5k_fused_up_bm256_f16acc(
    const uint32_t* vram_W, const uint32_t* stage_W, const uint32_t* host_W,
    const __half* sc_up, const __half* sv_up, const __half* su_dn,
    const uint8_t* lut_e4m3, const uint8_t* A_rot, const float* A_sc,
    const TaskDesc* tasks, const uint32_t* num_tasks,
    uint8_t* act_rot, float* act_sc, uint32_t N, uint32_t K
) {
    p5k_fused_bm_f16acc_impl<256u, false, false>(
        vram_W, stage_W, host_W, sc_up, sv_up, su_dn, lut_e4m3, A_rot, A_sc, nullptr,
        tasks, num_tasks, act_rot, act_sc, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void ep2tp4_p5k_fused_up_bm320_f16acc(
    const uint32_t* vram_W, const uint32_t* stage_W, const uint32_t* host_W,
    const __half* sc_up, const __half* sv_up, const __half* su_dn,
    const uint8_t* lut_e4m3, const uint8_t* A_rot, const float* A_sc,
    const TaskDesc* tasks, const uint32_t* num_tasks,
    uint8_t* act_rot, float* act_sc, uint32_t N, uint32_t K
) {
    p5k_fused_bm_f16acc_impl<320u, false, false>(
        vram_W, stage_W, host_W, sc_up, sv_up, su_dn, lut_e4m3, A_rot, A_sc, nullptr,
        tasks, num_tasks, act_rot, act_sc, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void ep2tp4_p5k_fused_down_bm256_f16acc(
    const uint32_t* vram_W, const uint32_t* stage_W, const uint32_t* host_W,
    const __half* sc_dn, const __half* sv_dn,
    const uint8_t* lut_e4m3, const uint8_t* act_rot, const float* act_sc,
    const TaskDesc* tasks, const uint32_t* num_tasks,
    uint16_t* out_bf16, uint32_t N, uint32_t K
) {
    p5k_fused_bm_f16acc_impl<256u, true, false>(
        vram_W, stage_W, host_W, sc_dn, sv_dn, nullptr, lut_e4m3, act_rot, act_sc, nullptr,
        tasks, num_tasks, out_bf16, nullptr, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void ep2tp4_p5k_fused_down_bm320_f16acc(
    const uint32_t* vram_W, const uint32_t* stage_W, const uint32_t* host_W,
    const __half* sc_dn, const __half* sv_dn,
    const uint8_t* lut_e4m3, const uint8_t* act_rot, const float* act_sc,
    const TaskDesc* tasks, const uint32_t* num_tasks,
    uint16_t* out_bf16, uint32_t N, uint32_t K
) {
    p5k_fused_bm_f16acc_impl<320u, true, false>(
        vram_W, stage_W, host_W, sc_dn, sv_dn, nullptr, lut_e4m3, act_rot, act_sc, nullptr,
        tasks, num_tasks, out_bf16, nullptr, N, K);
}


// ============================================================================
// Prefill-5k+: Fast Up-Prep a64 (general H) + Coalesced SM-Copy
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void ep2tp4_p5k3_up_prep_fast_a64(
    const uint16_t* __restrict__ X_bf16,
    const __half* __restrict__ su_up,
    const int32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_offsets,
    uint8_t* __restrict__ A_rot,
    float* __restrict__ A_sc,
    uint32_t e0,
    uint32_t B_exp,
    uint32_t H
) {
    const uint32_t n_bc = H >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ uint32_t s_end[MAX_LOCAL_EXPERTS];
    __shared__ uint32_t s_base, s_total, s_eid, s_tok;
    if (threadIdx.x < B_exp) s_end[threadIdx.x] = d_offsets[e0 + threadIdx.x] + d_counts[e0 + threadIdx.x];
    if (threadIdx.x == 0u) {
        uint32_t base = d_offsets[e0];
        uint32_t last = d_offsets[e0 + B_exp - 1u] + d_counts[e0 + B_exp - 1u];
        s_base = base;
        s_total = (last > base) ? (last - base) : 0u;
    }
    __syncthreads();

    const uint32_t base_pos = s_base;
    const uint32_t total_routes = s_total;
    if (total_routes == 0u) return;

    for (uint32_t rel_pos = blockIdx.x; rel_pos < total_routes; rel_pos += gridDim.x) {
        const uint32_t pos = base_pos + rel_pos;
        if (threadIdx.x == 0u) {
            uint32_t lo = 0u, hi = B_exp - 1u;
            while (lo < hi) {
                uint32_t mid = (lo + hi) >> 1;
                if (pos < s_end[mid]) hi = mid; else lo = mid + 1u;
            }
            s_eid = e0 + lo;
            s_tok = static_cast<uint32_t>(sorted_tok[pos]);
        }
        __syncthreads();
        const uint32_t eid = s_eid;
        const uint32_t tok = s_tok;
        const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(tok) * H;
        const __half* su_row  = su_up  + static_cast<uint64_t>(eid) * H;
        uint8_t* dst_row = A_rot + static_cast<uint64_t>(pos) * H;
        float* asc_row = A_sc + static_cast<uint64_t>(pos) * n_bc;

        for (uint32_t bc = warp; bc < n_bc; bc += 8u) {
            const uint32_t c0 = bc * 128u;
            uint2 x_u2  = __ldg(reinterpret_cast<const uint2*>(x_row + c0 + 4u * lane));
            uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_row + c0 + 4u * lane));
            float2 su01 = __half22float2(u32_to_h2(su_u2.x));
            float2 su23 = __half22float2(u32_to_h2(su_u2.y));
            float4 v = make_float4(
                bf16_lo_to_f32(x_u2.x) * su01.x, bf16_hi_to_f32(x_u2.x) * su01.y,
                bf16_lo_to_f32(x_u2.y) * su23.x, bf16_hi_to_f32(x_u2.y) * su23.y
            );
            tfq5_fwht128_contig4(v, lane);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            const float sa = (amax > 0.0f) ? (amax * (1.0f / 64.0f)) : 1.0f;
            const float inv_sa = 1.0f / sa;
            *reinterpret_cast<uint32_t*>(dst_row + c0 + 4u * lane) = f32x4_to_e4m3x4(
                make_float4(v.x * inv_sa, v.y * inv_sa, v.z * inv_sa, v.w * inv_sa));
            if (lane == 0u) asc_row[bc] = sa;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void ep2tp4_sm_copy_coalesced(
    const uint4* __restrict__ host_src,
    uint4* __restrict__ vram_dst,
    const int32_t* __restrict__ src_ids,
    const int32_t* __restrict__ dst_ids,
    const int32_t* __restrict__ d_num_experts,
    uint64_t u4_per_expert
) {
    const int32_t num_experts = d_num_experts[0];
    if (num_experts <= 0) return;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (int32_t e = 0; e < num_experts; ++e) {
        const uint4* src = host_src + static_cast<uint64_t>(src_ids[e]) * u4_per_expert;
        uint4* dst       = vram_dst + static_cast<uint64_t>(dst_ids[e]) * u4_per_expert;
        uint64_t i = tid;
        for (; i + 3ull * stride < u4_per_expert; i += 4ull * stride) {
            uint4 v0 = ld_cs_u4(src + i);
            uint4 v1 = ld_cs_u4(src + i + stride);
            uint4 v2 = ld_cs_u4(src + i + 2ull * stride);
            uint4 v3 = ld_cs_u4(src + i + 3ull * stride);
            st_cs_u4(dst + i, v0);
            st_cs_u4(dst + i + stride, v1);
            st_cs_u4(dst + i + 2ull * stride, v2);
            st_cs_u4(dst + i + 3ull * stride, v3);
        }
        for (; i < u4_per_expert; i += stride) {
            st_cs_u4(dst + i, ld_cs_u4(src + i));
        }
    }
}



// ============================================================================
// Wave 7C / v7-EP8: Async Exact-32 TinyLFU + Dekker Epoch-RCU + Zero-PCIe
// End-of-Prefill D2D Working-Set Install (Elastic VMM v2 active_slots_ptr aware)
// ============================================================================
__device__ __forceinline__ uint32_t ep8_ld_acq_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ep8_ld_rlx_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void ep8_st_rel_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void ep8_st_rel_s32(int32_t* p, int32_t v) {
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ep8_atom_inc_acq_rel_u32(uint32_t* p) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t ep8_clamp_eff_slots(const int32_t* active_slots_ptr, uint32_t max_slots) {
    uint32_t eff = max_slots;
    if (active_slots_ptr != nullptr) {
        int32_t as = active_slots_ptr[0];
        if (as < 1) as = 1;
        if (static_cast<uint32_t>(as) < eff) eff = static_cast<uint32_t>(as);
    }
    return eff;
}

// Kernel A: Prefill Per-Local-Expert Frequency Accumulator (1 CTA, 256 th)
extern "C" __global__ __launch_bounds__(256, 2) void ep2tp4_prefill_accum_freq(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ valid_tokens_ptr,
    const int32_t* __restrict__ global_to_local,
    uint32_t* __restrict__ prefill_freq,
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t reset_before_accum
) {
    __shared__ uint32_t s_cnt[MAX_LOCAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    if (tid < MAX_LOCAL_EXPERTS) s_cnt[tid] = 0u;
    __syncthreads();

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t ge = topk_ids[r];
        if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
            int32_t le = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) {
                atomicAdd(&s_cnt[static_cast<uint32_t>(le)], 1u);
            }
        }
    }
    __syncthreads();

    if (tid < num_local_experts) {
        if (reset_before_accum) prefill_freq[tid] = s_cnt[tid];
        else                    prefill_freq[tid] += s_cnt[tid];
    }
}

// Kernel B: Zero-PCIe End-of-Prefill D2D Working-Set Install Planner (1 CTA, 64 th)
//   - Selects top (eff_slots - k_spare) local experts available in VRAM U stage_buf.
//   - Emits (d2d_src_stage[m], d2d_dst_vram[m], d2d_count[0]) for 900 GB/s D2D copy.
//   - Primes TinyLFU freq_table, zeroes prefill_freq for next prompt, updates slot_stamp.
extern "C" __global__ __launch_bounds__(64, 2) void ep2tp4_prefill_d2d_install_plan(
    const int32_t* __restrict__ active_slots_ptr,
    const int32_t* __restrict__ stage_all_e2s,      // [E_l] from plan_buf+800: >=0 VRAM, <=-2 stage, -1 host
    uint32_t* __restrict__ prefill_freq,            // [E_l] in-out (zeroed after seeding)
    int32_t* __restrict__ expert_to_slot,           // [E_l] in-out
    int32_t* __restrict__ slot_to_expert,           // [max_slots] in-out
    int64_t* __restrict__ slot_stamp,               // [max_slots] in-out
    uint16_t* __restrict__ freq_table,              // [E_l] in-out
    uint32_t* __restrict__ last_seen,               // [E_l] in-out
    uint32_t* __restrict__ slot_born,               // [max_slots] in-out
    uint32_t* __restrict__ lfu_meta,                // [8] in-out
    int32_t* __restrict__ d2d_src_stage_out,        // [E_l] out
    int32_t* __restrict__ d2d_dst_vram_out,         // [E_l] out
    int32_t* __restrict__ d2d_count_out,            // [1] out
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t k_spare,
    uint32_t d2d_seed_cap
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    const uint32_t eff_slots = ep8_clamp_eff_slots(active_slots_ptr, max_slots);
    const uint32_t eff_k_spare = (k_spare < eff_slots) ? k_spare : 0u;
    const uint32_t live_cap = eff_slots - eff_k_spare;
    uint32_t step_now = lfu_meta[0] + 1u;
    lfu_meta[0] = step_now;
    lfu_meta[2] = eff_slots;

    // Elastic cleanup >= eff_slots
    for (uint32_t s = eff_slots; s < max_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
        }
        slot_to_expert[s] = -1;
        slot_stamp[s] = 0;
        slot_born[s] = 0u;
    }

    __shared__ uint64_t keys[MAX_LOCAL_EXPERTS];
    __shared__ uint32_t pf_local[MAX_LOCAL_EXPERTS];
    __shared__ uint8_t  in_hot[MAX_LOCAL_EXPERTS];
    uint32_t max_pf = 0u;

    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        in_hot[le] = 0u;
        uint32_t pf = prefill_freq[le];
        pf_local[le] = pf;
        if (pf > max_pf) max_pf = pf;
        int32_t cur_s = expert_to_slot[le];
        bool is_res = (cur_s >= 0 && static_cast<uint32_t>(cur_s) < eff_slots);
        int32_t se = stage_all_e2s[le];
        bool in_stage = (se <= -2);
        if (is_res || in_stage) {
            uint32_t pf_clip = (pf < 0xFFFFFFu) ? pf : 0xFFFFFFu;
            uint32_t hist = static_cast<uint32_t>(freq_table[le]);
            // Rank descending: [63:40]=pf_clip, [39:24]=hist, [23]=is_res, [15:0]=65535-le (census tie-break)
            keys[le] = (static_cast<uint64_t>(pf_clip) << 40) |
                       (static_cast<uint64_t>(hist) << 24) |
                       (static_cast<uint64_t>(is_res ? 1u : 0u) << 23) |
                       static_cast<uint64_t>(65535u - le);
        } else {
            keys[le] = 0ull;
        }
    }

    // Select top live_cap experts (num_local_experts <= 32, O(E_l * live_cap) <= 736 ops in registers!)
    uint32_t picked = 0u;
    for (uint32_t k = 0u; k < live_cap && k < num_local_experts; ++k) {
        uint64_t best_k = 0ull;
        int32_t best_e = -1;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            if (in_hot[le]) continue;
            if (keys[le] > best_k) {
                best_k = keys[le];
                best_e = static_cast<int32_t>(le);
            }
        }
        if (best_e < 0) break;
        in_hot[best_e] = 1u;
        picked++;
    }

    // Collect free/evictable VRAM slots [0..eff_slots-1]
    __shared__ int32_t free_slots[MAX_LOCAL_EXPERTS];
    uint32_t n_free = 0u;
    for (uint32_t s = 0u; s < eff_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe < 0 || static_cast<uint32_t>(oe) >= num_local_experts) {
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
            slot_born[s] = 0u;
            free_slots[n_free++] = static_cast<int32_t>(s);
        } else if (!in_hot[oe]) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
            slot_born[s] = 0u;
            free_slots[n_free++] = static_cast<int32_t>(s);
        }
    }

    // Install incoming top experts from stage_buf -> free VRAM slots (leaving eff_k_spare clean spares!)
    uint32_t n_d2d = 0u;
    uint32_t usable_free = (n_free > eff_k_spare) ? (n_free - eff_k_spare) : 0u;
    for (uint32_t le = 0u; le < num_local_experts && n_d2d < usable_free; ++le) {
        if (!in_hot[le]) continue;
        int32_t cur_s = expert_to_slot[le];
        if (cur_s >= 0 && static_cast<uint32_t>(cur_s) < eff_slots) continue; // already resident!
        int32_t se = stage_all_e2s[le];
        if (se > -2) continue; // not in stage_buf
        int32_t src_stage = -se - 2;
        int32_t dst_vram = free_slots[n_d2d];
        expert_to_slot[le] = dst_vram;
        slot_to_expert[dst_vram] = static_cast<int32_t>(le);
        slot_stamp[dst_vram] = static_cast<int64_t>(step_now);
        slot_born[dst_vram] = step_now;
        last_seen[le] = step_now;
        d2d_src_stage_out[n_d2d] = src_stage;
        d2d_dst_vram_out[n_d2d] = dst_vram;
        n_d2d++;
    }
    d2d_count_out[0] = static_cast<int32_t>(n_d2d);

    // Seed TinyLFU freq_table from prefill_freq (capped at d2d_seed_cap) & reset prefill_freq for next prompt
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        uint32_t pf = pf_local[le];
        if (max_pf > 0u && pf > 0u) {
            uint32_t seed = 1u + (pf * (d2d_seed_cap > 1u ? (d2d_seed_cap - 1u) : 1u)) / max_pf;
            uint32_t old_f = static_cast<uint32_t>(freq_table[le]);
            uint32_t blended = (old_f >> 1) + seed;
            if (blended > 65535u) blended = 65535u;
            freq_table[le] = static_cast<uint16_t>(blended);
            last_seen[le] = step_now;
        }
        prefill_freq[le] = 0u;
    }
}

// Kernel C: Zero-PCIe GDDR6X D2D Working-Set Copy (64 CTAs x 256 th, ~900 GB/s)
extern "C" __global__ __launch_bounds__(256, 4) void ep2tp4_prefill_d2d_copy(
    const uint4* __restrict__ stage_W_packed,
    uint4* __restrict__ vram_W_packed,
    const int32_t* __restrict__ d2d_src_stage,
    const int32_t* __restrict__ d2d_dst_vram,
    const int32_t* __restrict__ d2d_count_ptr,
    uint64_t u4_per_expert
) {
    const int32_t count = d2d_count_ptr[0];
    if (count <= 0) return;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (int32_t m = 0; m < count; ++m) {
        const uint4* src = stage_W_packed + static_cast<uint64_t>(d2d_src_stage[m]) * u4_per_expert;
        uint4* dst       = vram_W_packed  + static_cast<uint64_t>(d2d_dst_vram[m])  * u4_per_expert;
        uint64_t i = tid;
        for (; i + 3ull * stride < u4_per_expert; i += 4ull * stride) {
            uint4 v0 = ld_cs_u4(src + i);
            uint4 v1 = ld_cs_u4(src + i + stride);
            uint4 v2 = ld_cs_u4(src + i + 2ull * stride);
            uint4 v3 = ld_cs_u4(src + i + 3ull * stride);
            st_cs_u4(dst + i, v0);
            st_cs_u4(dst + i + stride, v1);
            st_cs_u4(dst + i + 2ull * stride, v2);
            st_cs_u4(dst + i + 3ull * stride, v3);
        }
        for (; i < u4_per_expert; i += stride) {
            st_cs_u4(dst + i, ld_cs_u4(src + i));
        }
    }
}

// Kernel D: Async Exact-32 TinyLFU Decode Planner (1 CTA, 256 th on main_stream)
//   - Dekker Half 1 (layer_epoch even->odd)
//   - Exact-32 uncapped uint16_t TinyLFU with periodic halving (recipes#125)
//   - ADMIT_THRESHOLD=2 (recipes#150) + Elastic VMM shrink repair (guarantees k_spare free slots!)
//   - Emits up to max_promote=1 async H2D promotion into rotating spare slot (disjoint from compute!)
extern "C" __global__ __launch_bounds__(256, 2) void ep2tp4_parallax_lfu_plan(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ valid_tokens_ptr,
    const int32_t* __restrict__ global_to_local,
    const int32_t* __restrict__ active_slots_ptr,
    int32_t* __restrict__ expert_to_slot,
    int32_t* __restrict__ slot_to_expert,
    int64_t* __restrict__ slot_stamp,
    uint16_t* __restrict__ freq_table,
    uint32_t* __restrict__ last_seen,
    uint32_t* __restrict__ slot_born,
    uint32_t* __restrict__ cooldown,
    uint32_t* __restrict__ lfu_meta,
    uint32_t* __restrict__ layer_epoch,
    int32_t* __restrict__ promote_src,
    int32_t* __restrict__ promote_dst,
    int32_t* __restrict__ promote_vic_e,
    int32_t* __restrict__ promote_vic_s,
    uint32_t* __restrict__ num_promote_out,
    const int32_t* __restrict__ zs_pref_slot,      // [E_local] in or nullptr
    int32_t* __restrict__ step_e2s,                // [E_local] out or nullptr (>=0 VRAM, <=-2 stage, -1 host)
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t k_spare,
    uint32_t max_promote,
    uint32_t reset_window,
    uint32_t cooldown_steps,
    uint32_t min_tenure,
    uint32_t admit_threshold
) {
    __shared__ uint32_t s_counts[MAX_LOCAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    if (tid < MAX_LOCAL_EXPERTS) s_counts[tid] = 0u;
    __syncthreads();

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t ge = topk_ids[r];
        if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
            int32_t le = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) {
                atomicAdd(&s_counts[static_cast<uint32_t>(le)], 1u);
            }
        }
    }
    __syncthreads();

    if (tid != 0u) return;

    // 1. Dekker Half 1: mark layer ACTIVE (even -> odd)
    if (layer_epoch != nullptr) {
        ep8_atom_inc_acq_rel_u32(layer_epoch);
        asm volatile("fence.sc.gpu;" ::: "memory");
    }

    const uint32_t eff_slots = ep8_clamp_eff_slots(active_slots_ptr, max_slots);
    const uint32_t eff_k_spare = (k_spare < eff_slots) ? k_spare : 0u;
    uint32_t step_now = lfu_meta[0] + 1u;
    lfu_meta[0] = step_now;
    lfu_meta[2] = eff_slots;

    // 2. Elastic shrink cleanup >= eff_slots
    for (uint32_t s = eff_slots; s < max_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
        }
        slot_to_expert[s] = -1;
        slot_stamp[s] = 0;
        slot_born[s] = 0u;
    }

    // 3. Exact-32 TinyLFU update + periodic halving (recipes#125 uncapped relative frequency)
    uint32_t local_routes = 0u;
    bool do_halve = false;
    __shared__ uint32_t f_arr[MAX_LOCAL_EXPERTS];
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        int32_t sl = expert_to_slot[le];
        if (sl >= static_cast<int32_t>(eff_slots)) {
            sl = -1;
            expert_to_slot[le] = -1;
        }
        uint32_t c = s_counts[le];
        local_routes += c;
        uint32_t f = static_cast<uint32_t>(freq_table[le]) + c;
        if (f >= 60000u) do_halve = true;
        f_arr[le] = f;
        if (c > 0u) {
            last_seen[le] = step_now;
            if (sl >= 0) slot_stamp[sl] = static_cast<int64_t>(step_now);
        }
    }
    uint32_t we = lfu_meta[1] + local_routes;
    if (reset_window > 0u && we >= reset_window) do_halve = true;
    if (do_halve) {
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            f_arr[le] >>= 1;
        }
        we >>= 1;
    }
    lfu_meta[1] = we;
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        uint32_t f = (f_arr[le] > 65535u) ? 65535u : f_arr[le];
        f_arr[le] = f;
        freq_table[le] = static_cast<uint16_t>(f);
    }

    // 4. Boot / Elastic Shrink Repair: guarantee >= eff_k_spare clean spare slots in [0..eff_slots-1]
    //    ONLY frees UNHIT resident slots BEFORE MoE runs -> zero disruption to current-step hits!
    __shared__ int32_t spares[MAX_LOCAL_EXPERTS];
    uint32_t n_spares = 0u;
    for (uint32_t s = 0u; s < eff_slots; ++s) {
        if (slot_to_expert[s] < 0) spares[n_spares++] = static_cast<int32_t>(s);
    }
    while (n_spares < eff_k_spare) {
        uint64_t best_vk = ~0ull;
        int32_t best_s = -1;
        for (uint32_t s = 0u; s < eff_slots; ++s) {
            int32_t ve = slot_to_expert[s];
            if (ve < 0 || static_cast<uint32_t>(ve) >= num_local_experts) continue;
            if (s_counts[ve] > 0u) continue;
            uint32_t census_inv = 255u - static_cast<uint32_t>(ve);
            uint64_t vk = (static_cast<uint64_t>(f_arr[ve]) << 44) |
                          (static_cast<uint64_t>(last_seen[ve] & 0xFFFFFFFFu) << 12) |
                          static_cast<uint64_t>(census_inv);
            if (vk < best_vk) {
                best_vk = vk;
                best_s = static_cast<int32_t>(s);
            }
        }
        if (best_s < 0) break;
        int32_t ve = slot_to_expert[best_s];
        expert_to_slot[ve] = -1;
        slot_to_expert[best_s] = -1;
        slot_stamp[best_s] = 0;
        slot_born[best_s] = 0u;
        spares[n_spares++] = best_s;
    }

    // 5. Select up to max_promote missed candidates (ADMIT_THRESHOLD + TinyLFU admission!)
    uint32_t n_prom = 0u;
    const uint32_t cap = (max_promote < n_spares) ? max_promote : n_spares;
    __shared__ uint8_t vic_taken[MAX_LOCAL_EXPERTS];
    for (uint32_t s = 0u; s < eff_slots; ++s) vic_taken[s] = 0u;
    __shared__ uint8_t cand_taken[MAX_LOCAL_EXPERTS];
    for (uint32_t le = 0u; le < num_local_experts; ++le) cand_taken[le] = 0u;

    // Count extra empty slots beyond eff_k_spare (e.g. after Elastic grow S=8->24): fill directly without eviction!
    uint32_t extra_empty = (n_spares > eff_k_spare) ? (n_spares - eff_k_spare) : 0u;

    for (uint32_t m = 0u; m < cap; ++m) {
        // Pick hottest missed local expert passing cooldown + ADMIT_THRESHOLD
        uint64_t best_ck = 0ull;
        int32_t best_e = -1;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            if (cand_taken[le] || s_counts[le] == 0u) continue;
            if (expert_to_slot[le] >= 0) continue; // already resident
            // When growing into extra empty slots, admit immediately even at freq==1!
            uint32_t req_f = (extra_empty > 0u) ? 1u : admit_threshold;
            if (f_arr[le] < req_f) continue;
            if (extra_empty == 0u && cooldown_steps > 0u && (step_now - cooldown[le]) < cooldown_steps) continue;
            uint32_t census_inv = 255u - le;
            uint64_t ck = (static_cast<uint64_t>(f_arr[le]) << 40) |
                          (static_cast<uint64_t>(s_counts[le] & 0xFFFFu) << 24) |
                          (static_cast<uint64_t>(census_inv) << 8) |
                          static_cast<uint64_t>(le + 1u);
            if (ck > best_ck) {
                best_ck = ck;
                best_e = static_cast<int32_t>(le);
            }
        }
        if (best_e < 0) break;
        cand_taken[best_e] = 1u;

        int32_t dst_slot = spares[m];
        if (extra_empty > 0u) {
            // Pure fill into grown/empty slot — no victim needed!
            extra_empty--;
            promote_src[n_prom] = best_e;
            promote_dst[n_prom] = dst_slot;
            promote_vic_e[n_prom] = -1;
            promote_vic_s[n_prom] = -1;
            n_prom++;
            continue;
        }

        // Find coldest eligible victim among UNHIT resident slots (respecting min_tenure)
        uint64_t best_vk = ~0ull;
        int32_t best_vs = -1;
        for (uint32_t s = 0u; s < eff_slots; ++s) {
            if (vic_taken[s]) continue;
            int32_t ve = slot_to_expert[s];
            if (ve < 0 || static_cast<uint32_t>(ve) >= num_local_experts) continue;
            if (s_counts[ve] > 0u) continue; // never evict a current-step hit
            if (min_tenure > 0u && (step_now - slot_born[s]) < min_tenure) continue;
            uint32_t census_inv = 255u - static_cast<uint32_t>(ve);
            uint64_t vk = (static_cast<uint64_t>(f_arr[ve]) << 44) |
                          (static_cast<uint64_t>(last_seen[ve] & 0xFFFFFFFFu) << 12) |
                          static_cast<uint64_t>(census_inv);
            if (vk < best_vk) {
                best_vk = vk;
                best_vs = static_cast<int32_t>(s);
            }
        }
        if (best_vs < 0) break;
        int32_t ve = slot_to_expert[best_vs];
        // TinyLFU admission gate (recipes#125: admit iff cand_freq > vic_freq, or tie & older/colder victim)
        uint32_t cf = f_arr[best_e];
        uint32_t vf = f_arr[ve];
        if (cf < vf) break;
        if (cf == vf && last_seen[ve] + 2u >= step_now) continue;

        vic_taken[best_vs] = 1u;
        promote_src[n_prom] = best_e;
        promote_dst[n_prom] = dst_slot;
        promote_vic_e[n_prom] = ve;
        promote_vic_s[n_prom] = best_vs;
        n_prom++;
    }
    if (step_e2s != nullptr) {
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            int32_t sl = expert_to_slot[le];
            if (sl >= 0 && static_cast<uint32_t>(sl) < eff_slots) {
                step_e2s[le] = sl;
            } else {
                int32_t zs_p = (zs_pref_slot != nullptr) ? zs_pref_slot[le] : -1;
                step_e2s[le] = (zs_p >= 0) ? (-zs_p - 2) : -1;
            }
        }
    }
    ep8_st_rel_u32(num_promote_out, n_prom);
}

// Kernel E: Dekker Layer Exit (1 CTA, 32 th on main_stream after MoE finalize)
extern "C" __global__ __launch_bounds__(32, 1) void ep2tp4_parallax_layer_exit(
    uint32_t* __restrict__ layer_epoch
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u && layer_epoch != nullptr) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        ep8_atom_inc_acq_rel_u32(layer_epoch);
    }
}

// Kernel F: Async Streaming SM-Copy into Spare Slot (1..4 CTAs x 256 th on copy_stream)
//   - Instant exit (<0.5 us) when num_promote == 0!
extern "C" __global__ __launch_bounds__(256, 2) void ep2tp4_parallax_async_sm_copy_cs(
    const uint4* __restrict__ host_W_packed,
    uint4* __restrict__ vram_W_packed,
    const int32_t* __restrict__ promote_src,
    const int32_t* __restrict__ promote_dst,
    const uint32_t* __restrict__ num_promote_ptr,
    uint64_t u4_per_expert
) {
    const uint32_t n_prom = ep8_ld_acq_u32(num_promote_ptr);
    if (n_prom == 0u || n_prom > MAX_LOCAL_EXPERTS) return;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint32_t m = 0u; m < n_prom; ++m) {
        const int32_t src_e = promote_src[m];
        const int32_t dst_s = promote_dst[m];
        if (src_e < 0 || static_cast<uint32_t>(src_e) >= MAX_LOCAL_EXPERTS) continue;
        if (dst_s < 0 || static_cast<uint32_t>(dst_s) >= MAX_LOCAL_EXPERTS) continue;
        const uint4* src = host_W_packed + static_cast<uint64_t>(src_e) * u4_per_expert;
        uint4* dst       = vram_W_packed + static_cast<uint64_t>(dst_s) * u4_per_expert;
        uint64_t i = tid;
        for (; i + 3ull * stride < u4_per_expert; i += 4ull * stride) {
            uint4 v0 = ld_cs_u4(src + i);
            uint4 v1 = ld_cs_u4(src + i + stride);
            uint4 v2 = ld_cs_u4(src + i + 2ull * stride);
            uint4 v3 = ld_cs_u4(src + i + 3ull * stride);
            st_cs_u4(dst + i, v0);
            st_cs_u4(dst + i + stride, v1);
            st_cs_u4(dst + i + 2ull * stride, v2);
            st_cs_u4(dst + i + 3ull * stride, v3);
        }
        for (; i < u4_per_expert; i += stride) {
            st_cs_u4(dst + i, ld_cs_u4(src + i));
        }
    }
}

// Kernel G: Dekker / Epoch-RCU Atomic Swap Commit (1 CTA, 32 th on copy_stream AFTER ev_moe_done)
extern "C" __global__ __launch_bounds__(32, 1) void ep2tp4_parallax_dekker_commit(
    const int32_t* __restrict__ active_slots_ptr,
    int32_t* __restrict__ expert_to_slot,
    int32_t* __restrict__ slot_to_expert,
    int64_t* __restrict__ slot_stamp,
    uint32_t* __restrict__ last_seen,
    uint32_t* __restrict__ slot_born,
    uint32_t* __restrict__ cooldown,
    const uint32_t* __restrict__ lfu_meta,
    const uint32_t* __restrict__ layer_epoch,
    const int32_t* __restrict__ promote_src,
    const int32_t* __restrict__ promote_dst,
    const int32_t* __restrict__ promote_vic_e,
    const int32_t* __restrict__ promote_vic_s,
    uint32_t* __restrict__ num_promote_ptr,
    uint32_t num_local_experts,
    uint32_t max_slots
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    const uint32_t n_prom = ep8_ld_acq_u32(num_promote_ptr);
    if (n_prom == 0u) return;

    const uint32_t eff_slots = ep8_clamp_eff_slots(active_slots_ptr, max_slots);
    const uint32_t step_now = lfu_meta[0];

    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    for (uint32_t m = 0u; m < n_prom; ++m) {
        const int32_t e_in = promote_src[m];
        const int32_t dst_s = promote_dst[m];
        const int32_t vic_e = promote_vic_e[m];
        if (dst_s < 0 || static_cast<uint32_t>(dst_s) >= eff_slots) continue;
        if (e_in < 0 || static_cast<uint32_t>(e_in) >= num_local_experts) continue;
        if (vic_e >= 0 && static_cast<uint32_t>(vic_e) < num_local_experts) {
            ep8_st_rel_s32(expert_to_slot + vic_e, -1);
            cooldown[vic_e] = step_now;
        }
        ep8_st_rel_s32(expert_to_slot + e_in, dst_s);
    }

    // Dekker Half 2: verify even layer_epoch (always even under event-chained CUDA Graph!)
    asm volatile("fence.sc.gpu;" ::: "memory");
    if (layer_epoch != nullptr) {
        uint32_t ep = ep8_ld_acq_u32(layer_epoch);
        if (ep & 1u) {
            uint32_t cur = ep;
            while (cur == ep) {
                asm volatile("nanosleep.u32 32;");
                cur = ep8_ld_rlx_u32(layer_epoch);
            }
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
        }
    }

    for (uint32_t m = 0u; m < n_prom; ++m) {
        const int32_t e_in = promote_src[m];
        const int32_t dst_s = promote_dst[m];
        const int32_t vic_s = promote_vic_s[m];
        if (dst_s < 0 || static_cast<uint32_t>(dst_s) >= eff_slots) continue;
        if (e_in < 0 || static_cast<uint32_t>(e_in) >= num_local_experts) continue;
        slot_to_expert[dst_s] = e_in;
        slot_stamp[dst_s] = static_cast<int64_t>(step_now);
        slot_born[dst_s] = step_now;
        last_seen[e_in] = step_now;
        if (vic_s >= 0 && static_cast<uint32_t>(vic_s) < eff_slots && vic_s != dst_s) {
            slot_to_expert[vic_s] = -1;
            slot_stamp[vic_s] = 0;
            slot_born[vic_s] = 0u;
        }
    }
    ep8_st_rel_u32(num_promote_ptr, 0u);
}

// ============================================================================
// Section 4: Zero-Shot Predictive Prefetch Planner (k=0.5 / k=1.0)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void ep2tp4_zeroshot_prefetch_plan(
    const float* __restrict__ pred_logits_f32,     // [max_tokens, E_global] FP32 (matches moe.py router_logits_ex!)
    const float* __restrict__ router_bias,         // [E_global] FP32 or nullptr (exact Ergo sigmoid + bias!)
    const int32_t* __restrict__ valid_tokens_ptr,  // [1] or nullptr
    const int32_t* __restrict__ global_to_local,   // [E_global]
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr (Elastic VMM v2 S=96<->32 safe!)
    const int32_t* __restrict__ expert_to_slot,    // [E_local]
    int32_t* __restrict__ zs_pref_slot,            // [E_local] out: 0..B-1 if prefetched, else -1
    int32_t* __restrict__ pref_src,                // [B_cap] out
    int32_t* __restrict__ pref_dst,                // [B_cap] out
    uint32_t* __restrict__ num_pref_out,           // [1] out
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t budget_B,
    float margin_tau
) {
    __shared__ uint32_t s_votes[MAX_LOCAL_EXPERTS];
    __shared__ int32_t  s_g2l[MAX_GLOBAL_EXPERTS];
    __shared__ int32_t  s_e2s[MAX_LOCAL_EXPERTS];
    __shared__ float    s_rbias[MAX_GLOBAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < MAX_LOCAL_EXPERTS) {
        s_votes[tid] = 0u;
    }
    for (uint32_t g = tid; g < num_global_experts; g += 256u) {
        s_g2l[g] = (global_to_local != nullptr) ? global_to_local[g] : static_cast<int32_t>(g);
        s_rbias[g] = (router_bias != nullptr) ? router_bias[g] : 0.0f;
    }
    if (tid < num_local_experts) {
        int32_t sl = expert_to_slot[tid];
        uint32_t eff_slots = ep8_clamp_eff_slots(active_slots_ptr, max_slots);
        if (sl >= static_cast<int32_t>(eff_slots)) sl = -1;
        s_e2s[tid] = sl;
        zs_pref_slot[tid] = -1;
    }
    __syncthreads();

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }

    for (uint32_t tok = warp; tok < n_tok; tok += 8u) {
        const float* row = pred_logits_f32 + static_cast<uint64_t>(tok) * num_global_experts;
        float vals[8];
        int32_t gids[8];
        int n_mine = 0;
        for (uint32_t e = lane; e < num_global_experts && n_mine < 8; e += 32u) {
            const float logit = row[e];
            vals[n_mine] = (1.0f / (1.0f + __expf(-logit))) + s_rbias[e];
            gids[n_mine] = static_cast<int32_t>(e);
            n_mine++;
        }
        float kth_val = -1e30f;
        uint32_t picked_mask = 0u;
        for (uint32_t ki = 0u; ki < top_k; ++ki) {
            float best_v = -1e30f;
            int best_i = -1;
            for (int i = 0; i < n_mine; ++i) {
                if ((picked_mask & (1u << i)) == 0u && vals[i] > best_v) {
                    best_v = vals[i];
                    best_i = i;
                }
            }
            float wmax = best_v;
            int wlane = (best_i >= 0) ? static_cast<int>(lane) : 999;
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wmax, d);
                int ol = __shfl_xor_sync(0xFFFFFFFFu, wlane, d);
                if (ov > wmax || (ov == wmax && ol < wlane)) {
                    wmax = ov;
                    wlane = ol;
                }
            }
            kth_val = wmax;
            if (static_cast<int>(lane) == wlane && best_i >= 0) {
                picked_mask |= (1u << best_i);
            }
        }
        const float cutoff = kth_val + margin_tau;
        for (int i = 0; i < n_mine; ++i) {
            if (vals[i] >= cutoff) {
                int32_t le = s_g2l[gids[i]];
                if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts && s_e2s[le] < 0) {
                    float gap = vals[i] - cutoff;
                    uint32_t bonus = (gap > 0.0f) ? static_cast<uint32_t>(gap * 4096.0f) : 0u;
                    if (bonus > 511u) bonus = 511u;
                    uint32_t weight = ((picked_mask & (1u << i)) != 0u) ? (1024u + bonus) : (1u + bonus);
                    atomicAdd(&s_votes[le], weight);
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t n_pref = 0u;
        for (uint32_t b = 0u; b < budget_B; ++b) {
            uint32_t best_v = 0u;
            int32_t best_e = -1;
            for (uint32_t le = 0u; le < num_local_experts; ++le) {
                if (s_votes[le] > best_v) {
                    best_v = s_votes[le];
                    best_e = static_cast<int32_t>(le);
                }
            }
            if (best_e < 0) break;
            s_votes[best_e] = 0u;
            pref_src[n_pref] = best_e;
            pref_dst[n_pref] = static_cast<int32_t>(n_pref);
            zs_pref_slot[best_e] = static_cast<int32_t>(n_pref);
            n_pref++;
        }
        ep8_st_rel_u32(num_pref_out, n_pref);
    }
}


// ============================================================================
// Section 5: EP2xTP4 Exact-128 TinyLFU + Coalesced Stage-Gather Planner
//   - Elastic VMM v2 active_slots-aware (S=96<->32)
//   - Admits misses into VRAM cache [0..eff_slots-1] ONLY via Exact-128 TinyLFU
//     (or immediately into empty slots on cold-boot / Elastic grow!)
//   - Non-admitted misses gather coalesced at 24 GB/s into stage_buf[0..stage_cap-1]
//     (ZERO cache pollution, ZERO scattered PCIe reads inside v6_dec!)
//   - Any overflow beyond stage_cap cleanly falls back to host_W_packed (-1)!
//   - Optional zs_pref_slot[E_local] (pre-staged in stage_buf by Zero-Shot prefetcher):
//     if >= 0, expert is ALREADY in stage_buf -> ZERO copy cost!
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void ep2tp4_tinylfu_stage_gather_plan(
    const int32_t* __restrict__ topk_ids,          // [max_tokens * top_k]
    const int32_t* __restrict__ valid_tokens_ptr,  // [1] or nullptr
    const int32_t* __restrict__ global_to_local,   // [E_global] or nullptr
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr
    int32_t* __restrict__ expert_to_slot,          // [E_local] in-out (persistent VRAM slots)
    int32_t* __restrict__ slot_to_expert,          // [max_slots] in-out
    int64_t* __restrict__ slot_stamp,              // [max_slots] in-out
    int64_t* __restrict__ lru_clock,               // [1] in-out
    uint16_t* __restrict__ freq_table,             // [E_local] in-out
    uint32_t* __restrict__ lfu_meta,               // [8] in-out ([0]=step, [1]=window_events)
    int32_t* __restrict__ step_e2s,                // [E_local] out (this step: >=0 VRAM, <=-2 stage, -1 host)
    int32_t* __restrict__ vram_miss_src,           // [E_local] out
    int32_t* __restrict__ vram_miss_dst,           // [E_local] out
    uint32_t* __restrict__ num_vram_miss_out,      // [1] out
    int32_t* __restrict__ stage_miss_src,          // [stage_cap] out
    int32_t* __restrict__ stage_miss_dst,          // [stage_cap] out
    uint32_t* __restrict__ num_stage_miss_out,     // [1] out
    const int32_t* __restrict__ zs_pref_slot,      // [E_local] in or nullptr (0..B-1 if prefetched in stage_buf)
    const uint32_t* __restrict__ zs_num_pref_ptr,  // [1] in or nullptr (exact count of reserved stage slots)
    int32_t* __restrict__ d2d_src,                 // [E_local] out or nullptr (stage_buf -> VRAM Zero-PCIe D2D!)
    int32_t* __restrict__ d2d_dst,                 // [E_local] out or nullptr
    int32_t* __restrict__ num_d2d_out,             // [1] out or nullptr (int32 for ep2tp4_prefill_d2d_copy!)
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t stage_cap,
    uint32_t admit_threshold,                      // e.g. 2 (0 => pure LRU admit-all; 999999 => pure stage-gather!)
    uint32_t reset_window                          // e.g. 4096 route hits before halving
) {
    __shared__ uint32_t s_cnt[MAX_LOCAL_EXPERTS];
    __shared__ uint32_t s_freq[MAX_LOCAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    if (tid < MAX_LOCAL_EXPERTS) s_cnt[tid] = 0u;
    __syncthreads();

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t ge = topk_ids[r];
        if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
            int32_t le = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) {
                atomicAdd(&s_cnt[static_cast<uint32_t>(le)], 1u);
            }
        }
    }
    __syncthreads();

    if (tid != 0u) return;

    const uint32_t eff_slots = ep8_clamp_eff_slots(active_slots_ptr, max_slots);

    // 1. Elastic VMM shrink cleanup >= eff_slots
    for (uint32_t s = eff_slots; s < max_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
        }
        slot_to_expert[s] = -1;
        slot_stamp[s] = 0;
    }
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        int32_t sl = expert_to_slot[le];
        if (sl >= static_cast<int32_t>(eff_slots)) expert_to_slot[le] = -1;
    }

    int64_t clk = lru_clock[0] + 1;
    lru_clock[0] = clk;

    // 2. Exact-128 TinyLFU frequency update + periodic halving + touch resident hits
    uint32_t local_routes = 0u;
    bool do_halve = false;
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        uint32_t c = s_cnt[le];
        local_routes += c;
        uint32_t f = static_cast<uint32_t>(freq_table[le]) + c;
        if (f >= 60000u) do_halve = true;
        s_freq[le] = f;
        int32_t sl = expert_to_slot[le];
        if (c > 0u && sl >= 0 && static_cast<uint32_t>(sl) < eff_slots) {
            slot_stamp[sl] = clk;
        }
        step_e2s[le] = (sl >= 0 && static_cast<uint32_t>(sl) < eff_slots) ? sl : -1;
    }
    uint32_t we = lfu_meta[1] + local_routes;
    if (reset_window > 0u && we >= reset_window) do_halve = true;
    if (do_halve) {
        for (uint32_t le = 0u; le < num_local_experts; ++le) s_freq[le] >>= 1;
        we >>= 1;
    }
    lfu_meta[0] = lfu_meta[0] + 1u;
    lfu_meta[1] = we;
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        uint32_t f = (s_freq[le] > 65535u) ? 65535u : s_freq[le];
        s_freq[le] = f;
        freq_table[le] = static_cast<uint16_t>(f);
    }

    // 3. Process misses: fill free VRAM slots first, then TinyLFU-admit into VRAM, else coalesced stage_buf!
    //    Zero-Shot hits (zs_pref_slot[le] >= 0) are ALREADY resident in stage_buf[zs_p]:
    //      - If admitted into VRAM: Zero-PCIe 800 GB/s D2D copy (stage_buf[zs_p] -> vram_cache[slot])!
    //      - If unadmitted: 0 us copy, v6_dec reads directly from stage_buf[zs_p]!
    uint32_t n_vram = 0u;
    uint32_t n_stage = 0u;
    int32_t  n_d2d = 0;
    uint32_t n_cold_fill = 0u;
    uint32_t eff_zs_res = 0u;
    if (zs_pref_slot != nullptr && zs_num_pref_ptr != nullptr) {
        uint32_t np = zs_num_pref_ptr[0];
        eff_zs_res = (np <= stage_cap) ? np : stage_cap;
    }
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        if (s_cnt[le] == 0u) continue;
        if (expert_to_slot[le] >= 0) continue; // VRAM hit!

        const int32_t zs_p = (zs_pref_slot != nullptr) ? zs_pref_slot[le] : -1;
        const bool is_zs_hit = (zs_p >= 0 && static_cast<uint32_t>(zs_p) < eff_zs_res);

        // Check for an empty VRAM slot first (cold boot or post-Elastic-grow)
        int32_t empty_s = -1;
        for (uint32_t s = 0u; s < eff_slots; ++s) {
            if (slot_to_expert[s] < 0) {
                empty_s = static_cast<int32_t>(s);
                break;
            }
        }
        if (empty_s >= 0) {
            expert_to_slot[le] = empty_s;
            slot_to_expert[empty_s] = static_cast<int32_t>(le);
            slot_stamp[empty_s] = clk + static_cast<int64_t>(num_local_experts - le);
            if (is_zs_hit && d2d_src != nullptr && d2d_dst != nullptr) {
                d2d_src[n_d2d] = zs_p;
                d2d_dst[n_d2d] = empty_s;
                n_d2d++;
                step_e2s[le] = -zs_p - 2;
            } else {
                step_e2s[le] = empty_s;
                vram_miss_src[n_vram] = static_cast<int32_t>(le);
                vram_miss_dst[n_vram] = empty_s;
                n_vram++;
            }
            n_cold_fill++;
            continue;
        }

        // Candidate admission check: admit into VRAM iff freq >= admit_threshold AND beats coldest unhit victim!
        bool admitted = false;
        if (admit_threshold == 0u || s_freq[le] >= admit_threshold) {
            int32_t best_s = -1;
            uint32_t best_vf = 0xFFFFFFFFu;
            int64_t best_ts = 0x7fffffffffffffffLL;
            int32_t best_oe = -1;
            for (uint32_t s = 0u; s < eff_slots; ++s) {
                int64_t ts = slot_stamp[s];
                if (ts >= clk) continue; // never evict a same-step hit or same-step fill!
                int32_t oe = slot_to_expert[s];
                if (oe < 0 || static_cast<uint32_t>(oe) >= num_local_experts) continue;
                uint32_t vf = (admit_threshold == 0u) ? 0u : s_freq[oe];
                if (vf < best_vf || (vf == best_vf && (ts < best_ts || (ts == best_ts && oe > best_oe)))) {
                    best_vf = vf;
                    best_ts = ts;
                    best_oe = oe;
                    best_s = static_cast<int32_t>(s);
                }
            }
            if (best_s >= 0 && (admit_threshold == 0u || s_freq[le] > best_vf || (s_freq[le] == best_vf && best_ts + 4 < clk))) {
                if (best_oe >= 0) expert_to_slot[best_oe] = -1;
                expert_to_slot[le] = best_s;
                slot_to_expert[best_s] = static_cast<int32_t>(le);
                slot_stamp[best_s] = clk;
                if (is_zs_hit && d2d_src != nullptr && d2d_dst != nullptr) {
                    d2d_src[n_d2d] = zs_p;
                    d2d_dst[n_d2d] = best_s;
                    n_d2d++;
                    step_e2s[le] = -zs_p - 2;
                } else {
                    step_e2s[le] = best_s;
                    vram_miss_src[n_vram] = static_cast<int32_t>(le);
                    vram_miss_dst[n_vram] = best_s;
                    n_vram++;
                }
                admitted = true;
            }
        }

        if (!admitted) {
            if (is_zs_hit) {
                step_e2s[le] = -zs_p - 2;
            } else if (eff_zs_res + n_stage < stage_cap) {
                const uint32_t dst_slot = eff_zs_res + n_stage;
                stage_miss_src[n_stage] = static_cast<int32_t>(le);
                stage_miss_dst[n_stage] = static_cast<int32_t>(dst_slot);
                step_e2s[le] = -static_cast<int32_t>(dst_slot) - 2;
                n_stage++;
            } else {
                // Elastic overflow (>stage_cap simultaneous misses): fallback to host_W_packed
                step_e2s[le] = -1;
            }
        }
    }
    if (n_cold_fill > 0u) {
        lru_clock[0] = clk + static_cast<int64_t>(num_local_experts);
    }
    num_vram_miss_out[0] = n_vram;
    num_stage_miss_out[0] = n_stage;
    if (num_d2d_out != nullptr) num_d2d_out[0] = n_d2d;
}
