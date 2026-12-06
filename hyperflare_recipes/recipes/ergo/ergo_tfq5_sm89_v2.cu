// ============================================================================
// Native SM89 (Ada Lovelace, RTX 4090 D) Amazon Ergo TFQ5 (3.0 bpw) Grouped MoE
// v2 + Fused In-Graph GPU LRU Expert Cache + Elastic VMM + Zero-Copy Overflow
//
// Compiled to pure ELF64 cubin:
//   nvcc -O3 --use_fast_math -std=c++17 --cubin -arch=sm_89 ergo_tfq5_sm89_v2.cu
// Loaded via cuModuleLoadData + cuLaunchKernel so heliopause captures & strips
// the cubin natively for CUDA_DISABLE_JIT=1 Flare runtime.
//
// v2 Micro-Optimizations over Gate-1 v1 (preserving exact FP64 parity
// cos >= 0.999998, 0 non-finite at ReLU^2=154,624, 0 spills, 0 stack frame,
// bit-exact LRU/overflow/shrink):
//   (a) Coarsened Up kernels: BR_PER_CTA=4 for BM16 (up_bm16_br4, up_bm16_br4_sk)
//       and BR_PER_CTA=2 for BM32 (up_bm32_br2) + 8-warp parallel nb==1 FWHT
//       in chunks of <=8 bc blocks (1 barrier for bc_count <= 8) + #pragma unroll
//       on MS_CNT epilogues (eliminates 64-byte stack frame) + BR=1 fallbacks.
//   (b) Separable contiguous FWHT128 (H_128 = H_32 (x) H_4: local H_4 on
//       contiguous {4*l..4*l+3} then warp-shuffle H_32) with coalesced 64-bit
//       uint2 & 128-bit float4 loads/stores + 32-bit TFQ5 decoder shifts
//       (__funnelshift_r + __byte_perm, bit-exact with v1).
//   (c) Fused ergo_tfq5_lru_resolve_and_group_bm{16,32} with SMEM slot_stamp
//       256-thread parallel argmin victim search + optional zero-overhead
//       lru_stats[6] + 228-CTA L2-warm 4x-unrolled load-before-store lru_gather
//       (ld.global.nc.L1::no_allocate.v4.u32 -> st.global.wb.v4.u32).
//   (d) Down sm_out shrunk to 8x128 (4 KiB, saving 4 KiB SMEM/CTA) with
//       8-row parallel epilogue halves + parallel BR_PER_CTA-warp nb==1 epilogue
//       (2 barriers total regardless of BR_PER_CTA).
//
// Unified per-expert weight slab layout (exact 3.000 MiB/expert at TP8):
//   W_packed[slot, total_words_per_expert]:
//     [0 .. up_words - 1]                  : W_up[n_br_up, n_bc_up, 1536] u32
//     [up_words .. up_words + dn_words - 1]: W_dn[n_br_dn, n_bc_dn, 1536] u32
//   Small metadata stays 100% resident in VRAM indexed by expert_id:
//     sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn (FP16).
// ============================================================================
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math.h>

static constexpr int RATE_X2 = 6;                 // 3.0 bpw (Ergo-TFQ-Balanced)
static constexpr uint32_t TW = 4u * RATE_X2;      // 24 u32 words (96 B) per 16x16 tile
static constexpr uint32_t BLK_WORDS = 64u * TW;   // 1536 u32 words (6144 B) per 128x128 block
static constexpr uint32_t MAX_EXPERTS = 512u;     // covers Ergo E=256 with headroom

// ============================================================================
// Device Primitives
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

// Separable contiguous 128-point orthonormal FWHT: H_128 = H_32 (x) H_4.
// Lane l in [0..31] holds contiguous elements {4*l, 4*l+1, 4*l+2, 4*l+3}.
// Local H_4 operates on low 2 index bits (i & 3); warp-shuffle XOR H_32
// operates on high 5 index bits (i >> 2). Produces exact same 128-point
// transform as v1's stride-32 layout with 100% coalesced uint2/float4 I/O.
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

// Coalesced-Warp-Shuffle TFQ5 (RATE_X2=6) Direct FP16 B-Fragment Decoder
// 32-bit hi32 shifts + 2 __funnelshift_r + __byte_perm (bit-exact with v1!)
__device__ __forceinline__ void tfq5_decode_b_fp16_reg6(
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

    const uint32_t s0 =  hi32 >> 16;
    const uint32_t s1 = (hi32 >> 13) & 0xFFFFu;
    const uint32_t s2 = (hi32 >> 10) & 0xFFFFu;
    const uint32_t s3 = (hi32 >>  7) & 0xFFFFu;
    const uint32_t s4 = (hi32 >>  4) & 0xFFFFu;
    const uint32_t s5 = (hi32 >>  1) & 0xFFFFu;
    const uint32_t s6 = __funnelshift_r(lo32, hi32, 30u) & 0xFFFFu;
    const uint32_t s7 = __funnelshift_r(lo32, hi32, 27u) & 0xFFFFu;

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

// 16-byte aligned task descriptor (slot >= 0 -> VRAM[slot]; slot < 0 -> Host[expert_id])
struct ErgoTask {
    uint32_t expert_id;
    int32_t  slot;
    uint32_t start;
    uint32_t count;
};

// ============================================================================
// Kernel 0A+0C (Fused): In-Graph GPU LRU Resolve + Route Grouper (1 CTA, 256 th)
//   - Single CTA fuses LRU cache resolve & BM16/BM32 route grouping!
//   - Caches slot_stamp[0..eff_slots-1] in SMEM for 256-thread parallel argmin
//     victim search (lexicographic (stamp, slot) tie-break: 100% bit-exact!)
//   - Respects live valid_tokens[0] and live active_slots[0] (Elastic VMM!)
//   - Optional zero-overhead uint64_t* lru_stats[6] (skipped when nullptr):
//       [0] routes, [1] unique_needed, [2] unique_hits,
//       [3] misses, [4] host_overflows, [5] steps
// ============================================================================
template <uint32_t BM>
__device__ __forceinline__ void ergo_tfq5_lru_resolve_and_group_impl(
    const int32_t* __restrict__ topk_ids,          // [max_tokens * top_k]
    const int32_t* __restrict__ valid_tokens_ptr,  // [1] or nullptr
    int32_t* __restrict__ expert_to_slot,          // [E_global]
    int32_t* __restrict__ slot_to_expert,          // [max_slots]
    int64_t* __restrict__ slot_stamp,              // [max_slots]
    int64_t* __restrict__ lru_clock,               // [1]
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr
    int32_t* __restrict__ miss_expert_ids,         // [E_global]
    int32_t* __restrict__ miss_dst_slots,          // [E_global]
    uint32_t* __restrict__ num_misses_out,         // [1]
    int32_t* __restrict__ sorted_tok_ids,          // [max_tokens * top_k]
    int32_t* __restrict__ sorted_route_idx,        // [max_tokens * top_k]
    ErgoTask* __restrict__ tasks,                  // [max_tasks]
    uint32_t* __restrict__ num_tasks_out,          // [1]
    uint64_t* __restrict__ lru_stats,              // [6] or nullptr
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_experts,
    uint32_t max_slots,
    uint32_t allow_evict
) {
    __shared__ uint32_t s_counts[MAX_EXPERTS];
    __shared__ uint32_t s_cursor[MAX_EXPERTS];
    __shared__ int32_t  s_e2s[MAX_EXPERTS];
    __shared__ int64_t  s_stamp[MAX_EXPERTS];
    __shared__ int32_t  s_miss_list[MAX_EXPERTS];
    __shared__ int64_t  s_red_st[8];
    __shared__ int32_t  s_red_s[8];
    __shared__ uint32_t s_eff_slots;
    __shared__ int64_t  s_clk;
    __shared__ uint32_t s_n_unique;
    __shared__ uint32_t s_n_hits;
    __shared__ uint32_t s_n_miss_cand;
    __shared__ int32_t  s_victim;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;

    for (uint32_t e = tid; e < num_experts; e += 256u) {
        s_counts[e] = 0u;
    }
    if (tid == 0u) {
        uint32_t es = max_slots;
        if (active_slots_ptr != nullptr) {
            int32_t as = active_slots_ptr[0];
            if (as < 0) as = 0;
            if (static_cast<uint32_t>(as) < es) es = static_cast<uint32_t>(as);
        }
        s_eff_slots = es;
        int64_t c = lru_clock[0] + 1;
        lru_clock[0] = c;
        s_clk = c;
    }
    __syncthreads();

    const uint32_t eff_slots = s_eff_slots;
    const int64_t clk = s_clk;

    // Parallel histogram + parallel Elastic VMM shrink + SMEM stamp cache
    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t e = topk_ids[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            atomicAdd(&s_counts[static_cast<uint32_t>(e)], 1u);
        }
    }
    for (uint32_t s = eff_slots + tid; s < max_slots; s += 256u) {
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_experts) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
        }
    }
    for (uint32_t s = tid; s < eff_slots; s += 256u) {
        s_stamp[s] = slot_stamp[s];
    }
    __syncthreads();

    // Load post-shrink expert_to_slot into SMEM & touch/pin all resident hits in parallel
    for (uint32_t e = tid; e < num_experts; e += 256u) {
        int32_t sl = expert_to_slot[e];
        s_e2s[e] = sl;
        if (s_counts[e] > 0u && sl >= 0 && static_cast<uint32_t>(sl) < eff_slots) {
            s_stamp[sl] = clk;
            slot_stamp[sl] = clk;
        }
    }
    __syncthreads();

    // Collect ordered miss candidates & unique/hit counts from SMEM (zero global reads)
    if (tid == 0u) {
        uint32_t n_u = 0u, n_h = 0u, n_mc = 0u;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            if (s_counts[e] > 0u) {
                ++n_u;
                int32_t cur = s_e2s[e];
                if (cur >= 0 && static_cast<uint32_t>(cur) < eff_slots) {
                    ++n_h;
                } else {
                    s_miss_list[n_mc++] = static_cast<int32_t>(e);
                }
            }
        }
        s_n_unique = n_u;
        s_n_hits = n_h;
        s_n_miss_cand = n_mc;
    }
    __syncthreads();

    // Pass 2: 256-thread parallel SMEM argmin victim search (exact lexicographic tie-break)
    const uint32_t n_miss_cand = s_n_miss_cand;
    uint32_t n_miss = 0u;
    if (allow_evict && eff_slots > 0u && n_miss_cand > 0u) {
        for (uint32_t mi = 0u; mi < n_miss_cand; ++mi) {
            int64_t best_st = clk;
            int32_t best_s  = 0x7FFFFFFF;
            for (uint32_t s = tid; s < eff_slots; s += 256u) {
                int64_t st = s_stamp[s];
                if (st < best_st) {
                    best_st = st;
                    best_s  = static_cast<int32_t>(s);
                }
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                int64_t ost = __shfl_down_sync(0xFFFFFFFFu, best_st, d);
                int32_t os  = __shfl_down_sync(0xFFFFFFFFu, best_s,  d);
                if (ost < best_st || (ost == best_st && os < best_s)) {
                    best_st = ost;
                    best_s  = os;
                }
            }
            if (lane == 0u) {
                s_red_st[warp] = best_st;
                s_red_s[warp]  = best_s;
            }
            __syncthreads();

            if (tid == 0u) {
                int64_t g_st = clk;
                int32_t g_s  = -1;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    int64_t wst = s_red_st[w];
                    int32_t ws  = s_red_s[w];
                    // allow_evict == 1: full LRU (evict oldest stamp < clk);
                    // allow_evict == 2: fill-free-only (populate stamp == 0 on cold boot,
                    //                   never evict hot decode experts during prefill).
                    const bool eligible = (allow_evict == 1u) ? (wst < clk) : (wst == 0);
                    if (eligible && (g_s < 0 || wst < g_st || (wst == g_st && ws < g_s))) {
                        g_st = wst;
                        g_s  = ws;
                    }
                }
                s_victim = g_s;
                if (g_s >= 0) {
                    const uint32_t e = static_cast<uint32_t>(s_miss_list[mi]);
                    int32_t prev_e = slot_to_expert[g_s];
                    if (prev_e >= 0 && static_cast<uint32_t>(prev_e) < num_experts) {
                        if (s_e2s[prev_e] == g_s) {
                            s_e2s[prev_e] = -1;
                            expert_to_slot[prev_e] = -1;
                        }
                    }
                    slot_to_expert[g_s] = static_cast<int32_t>(e);
                    s_e2s[e] = g_s;
                    expert_to_slot[e] = g_s;
                    s_stamp[g_s] = clk;
                    slot_stamp[g_s] = clk;
                    miss_expert_ids[n_miss] = static_cast<int32_t>(e);
                    miss_dst_slots[n_miss]  = g_s;
                }
            }
            __syncthreads();
            if (s_victim < 0) break; // all eff_slots pinned -> remaining overflow to Host zero-copy
            ++n_miss;
        }
    }

    // Emit num_misses, optional lru_stats[6], tasks, s_cursor, num_tasks
    if (tid == 0u) {
        num_misses_out[0] = n_miss;
        uint32_t acc = 0u, nt = 0u;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            uint32_t c = s_counts[e];
            s_cursor[e] = acc;
            if (c > 0u) {
                int32_t sl = s_e2s[e];
                if (sl >= static_cast<int32_t>(eff_slots)) sl = -1;
                uint32_t off = acc;
                while (c > 0u) {
                    uint32_t take = (c < BM) ? c : BM;
                    tasks[nt++] = ErgoTask{e, sl, off, take};
                    off += take;
                    c -= take;
                }
                acc += s_counts[e];
            }
        }
        num_tasks_out[0] = nt;
        if (lru_stats != nullptr) {
            lru_stats[0] += static_cast<uint64_t>(acc);
            lru_stats[1] += static_cast<uint64_t>(s_n_unique);
            lru_stats[2] += static_cast<uint64_t>(s_n_hits);
            lru_stats[3] += static_cast<uint64_t>(n_miss);
            lru_stats[4] += static_cast<uint64_t>(n_miss_cand - n_miss);
            lru_stats[5] += 1ull;
        }
    }
    __syncthreads();

    // Parallel scatter of sorted_tok_ids and sorted_route_idx
    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t e = topk_ids[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            uint32_t pos = atomicAdd(&s_cursor[static_cast<uint32_t>(e)], 1u);
            sorted_tok_ids[pos] = static_cast<int32_t>(r / top_k);
            sorted_route_idx[pos] = static_cast<int32_t>(r);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ergo_tfq5_lru_resolve_and_group_bm16(
    const int32_t* topk_ids, const int32_t* valid_tokens_ptr,
    int32_t* expert_to_slot, int32_t* slot_to_expert, int64_t* slot_stamp, int64_t* lru_clock,
    const int32_t* active_slots_ptr, int32_t* miss_expert_ids, int32_t* miss_dst_slots,
    uint32_t* num_misses_out, int32_t* sorted_tok_ids, int32_t* sorted_route_idx,
    ErgoTask* tasks, uint32_t* num_tasks_out, uint64_t* lru_stats,
    uint32_t max_tokens, uint32_t top_k, uint32_t num_experts, uint32_t max_slots, uint32_t allow_evict
) {
    ergo_tfq5_lru_resolve_and_group_impl<16>(
        topk_ids, valid_tokens_ptr, expert_to_slot, slot_to_expert, slot_stamp, lru_clock,
        active_slots_ptr, miss_expert_ids, miss_dst_slots, num_misses_out,
        sorted_tok_ids, sorted_route_idx, tasks, num_tasks_out, lru_stats,
        max_tokens, top_k, num_experts, max_slots, allow_evict);
}

extern "C" __global__ __launch_bounds__(256, 2) void ergo_tfq5_lru_resolve_and_group_bm32(
    const int32_t* topk_ids, const int32_t* valid_tokens_ptr,
    int32_t* expert_to_slot, int32_t* slot_to_expert, int64_t* slot_stamp, int64_t* lru_clock,
    const int32_t* active_slots_ptr, int32_t* miss_expert_ids, int32_t* miss_dst_slots,
    uint32_t* num_misses_out, int32_t* sorted_tok_ids, int32_t* sorted_route_idx,
    ErgoTask* tasks, uint32_t* num_tasks_out, uint64_t* lru_stats,
    uint32_t max_tokens, uint32_t top_k, uint32_t num_experts, uint32_t max_slots, uint32_t allow_evict
) {
    ergo_tfq5_lru_resolve_and_group_impl<32>(
        topk_ids, valid_tokens_ptr, expert_to_slot, slot_to_expert, slot_stamp, lru_clock,
        active_slots_ptr, miss_expert_ids, miss_dst_slots, num_misses_out,
        sorted_tok_ids, sorted_route_idx, tasks, num_tasks_out, lru_stats,
        max_tokens, top_k, num_experts, max_slots, allow_evict);
}

// ============================================================================
// Kernel 0B: 228-CTA L2-Warm Vectorized Host->VRAM Miss Gather
//   - Distributed across (miss_idx, 16 KiB chunk) with 4x unrolled
//     load-before-store (ld.global.nc.L1::no_allocate.v4.u32 -> st.global.wb.v4.u32)
//   - Saturates PCIe Gen4 on single-miss (192 contiguous 16 KiB chunks in flight
//     across 114 SMs) and keeps freshly gathered slabs warm in 72 MiB L2!
//   - Zero-cost instant exit when num_misses[0] == 0.
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void ergo_tfq5_lru_gather_kernel(
    const uint4* __restrict__ host_W_packed,
    uint4* __restrict__ vram_W_packed,
    const int32_t* __restrict__ miss_expert_ids,
    const int32_t* __restrict__ miss_dst_slots,
    const uint32_t* __restrict__ num_misses_ptr,
    uint64_t u4_per_expert
) {
    const uint32_t n_miss = num_misses_ptr[0];
    if (n_miss == 0u) return;

    constexpr uint64_t CHUNK_U4 = 1024ull; // 4 x 256 threads x 16 B = 16 KiB contiguous chunk
    const uint32_t chunks_per_e = static_cast<uint32_t>((u4_per_expert + CHUNK_U4 - 1ull) / CHUNK_U4);
    const uint32_t total_chunks = n_miss * chunks_per_e;
    const uint32_t tid = threadIdx.x;

    for (uint32_t cid = blockIdx.x; cid < total_chunks; cid += gridDim.x) {
        const uint32_t m = cid / chunks_per_e;
        const uint32_t c = cid - m * chunks_per_e;
        const uint64_t base = static_cast<uint64_t>(c) * CHUNK_U4;
        const uint4* src = host_W_packed + static_cast<uint64_t>(miss_expert_ids[m]) * u4_per_expert + base;
        uint4* dst = vram_W_packed + static_cast<uint64_t>(miss_dst_slots[m]) * u4_per_expert + base;

        if (base + CHUNK_U4 <= u4_per_expert) {
            uint4 v0 = ld_cs_u4(src + tid +   0u);
            uint4 v1 = ld_cs_u4(src + tid + 256u);
            uint4 v2 = ld_cs_u4(src + tid + 512u);
            uint4 v3 = ld_cs_u4(src + tid + 768u);
            st_wb_u4(dst + tid +   0u, v0);
            st_wb_u4(dst + tid + 256u, v1);
            st_wb_u4(dst + tid + 512u, v2);
            st_wb_u4(dst + tid + 768u, v3);
        } else {
            const uint64_t rem = u4_per_expert - base;
            for (uint64_t off = tid; off < rem; off += 256ull) {
                st_wb_u4(dst + off, ld_cs_u4(src + off));
            }
        }
    }
}

// ============================================================================
// Kernel 0B2: Layer-Once Transient Prefill Staging Planner (1 CTA, 256 th)
//   - For chunked prefill (tokens > chunk, e.g. P1024/P1536/P2048/P4096):
//     1) On cold boot (any VRAM slot with stamp == 0), assigns uncached experts
//        to fill empty VRAM slots permanently (fill_e / fill_s / num_fill).
//     2) Never evicts occupied VRAM slots (zero decode LRU thrashing!).
//     3) Assigns all remaining uncached experts to transient GDDR6X staging
//        slots 0..stage_cap-1 (stage_e / stage_s / num_stage) and emits
//        stage_e2s[e] = >=0 (VRAM slot) | <=-2 (-(k+2) -> stage slot k) | -1.
//   - Followed by two ergo_tfq5_lru_gather_kernel calls (fill exits in 0.5 us
//     once warm; stage copies uncached Host experts ONCE for ALL prefill chunks!).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void ergo_tfq5_stage_uncached_plan(
    int32_t* __restrict__ expert_to_slot,
    int32_t* __restrict__ slot_to_expert,
    int64_t* __restrict__ slot_stamp,
    int64_t* __restrict__ lru_clock,
    const int32_t* __restrict__ active_slots_ptr,
    int32_t* __restrict__ fill_e_out,
    int32_t* __restrict__ fill_s_out,
    uint32_t* __restrict__ num_fill_out,
    int32_t* __restrict__ stage_e_out,
    int32_t* __restrict__ stage_s_out,
    uint32_t* __restrict__ num_stage_out,
    int32_t* __restrict__ stage_e2s_out,
    uint32_t num_experts,
    uint32_t max_slots,
    uint32_t stage_cap
) {
    __shared__ int32_t free_slots[MAX_EXPERTS];
    if (threadIdx.x != 0u) return;

    uint32_t eff_slots = max_slots;
    if (active_slots_ptr != nullptr) {
        int32_t as = active_slots_ptr[0];
        if (as < 0) as = 0;
        if (static_cast<uint32_t>(as) < eff_slots) eff_slots = static_cast<uint32_t>(as);
    }

    // Invalidate any slots above eff_slots (Elastic VMM compatibility)
    for (uint32_t s = eff_slots; s < max_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_experts) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
        }
    }

    int64_t clk = lru_clock[0] + 1;
    lru_clock[0] = clk;

    // Collect any empty VRAM slots (cold boot: slot_stamp == 0) in SMEM (0 stack frame)
    uint32_t n_free = 0u;
    for (uint32_t s = 0u; s < eff_slots; ++s) {
        if (slot_stamp[s] == 0) {
            free_slots[n_free++] = static_cast<int32_t>(s);
        }
    }

    uint32_t n_fill = 0u;
    uint32_t n_stage = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        int32_t sl = expert_to_slot[e];
        if (sl >= 0 && static_cast<uint32_t>(sl) < eff_slots) {
            stage_e2s_out[e] = sl;
        } else if (n_fill < n_free) {
            int32_t dst_s = free_slots[n_fill];
            expert_to_slot[e] = dst_s;
            slot_to_expert[dst_s] = static_cast<int32_t>(e);
            slot_stamp[dst_s] = clk;
            fill_e_out[n_fill] = static_cast<int32_t>(e);
            fill_s_out[n_fill] = dst_s;
            stage_e2s_out[e] = dst_s;
            ++n_fill;
        } else if (n_stage < stage_cap) {
            stage_e_out[n_stage] = static_cast<int32_t>(e);
            stage_s_out[n_stage] = static_cast<int32_t>(n_stage);
            stage_e2s_out[e] = -static_cast<int32_t>(n_stage) - 2;
            ++n_stage;
        } else {
            stage_e2s_out[e] = -1;
        }
    }
    num_fill_out[0] = n_fill;
    num_stage_out[0] = n_stage;
}

// ============================================================================
// Kernel 0C (Standalone): Single-CTA CUDA-Graph-Safe Route Grouper (all-VRAM)
//   - Used when host_W_packed == nullptr (no LRU resolve/gather needed).
// ============================================================================
template <uint32_t BM>
__device__ __forceinline__ void ergo_tfq5_route_group_impl(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ valid_tokens_ptr,
    const int32_t* __restrict__ expert_to_slot,
    const int32_t* __restrict__ active_slots_ptr,
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_experts,
    uint32_t max_slots,
    int32_t* __restrict__ sorted_tok_ids,
    int32_t* __restrict__ sorted_route_idx,
    ErgoTask* __restrict__ tasks,
    uint32_t* __restrict__ num_tasks_out
) {
    __shared__ uint32_t s_counts[MAX_EXPERTS];
    __shared__ uint32_t s_cursor[MAX_EXPERTS];
    const uint32_t tid = threadIdx.x;

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;

    for (uint32_t e = tid; e < num_experts; e += 256u) s_counts[e] = 0u;
    __syncthreads();

    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t e = topk_ids[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            atomicAdd(&s_counts[static_cast<uint32_t>(e)], 1u);
        }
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
        for (uint32_t e = 0u; e < num_experts; ++e) {
            uint32_t c = s_counts[e];
            s_cursor[e] = acc;
            if (c > 0u) {
                int32_t sl = (expert_to_slot != nullptr) ? expert_to_slot[e] : static_cast<int32_t>(e);
                if (sl >= static_cast<int32_t>(eff_slots)) sl = -1;
                uint32_t off = acc;
                while (c > 0u) {
                    uint32_t take = (c < BM) ? c : BM;
                    tasks[nt++] = ErgoTask{e, sl, off, take};
                    off += take;
                    c -= take;
                }
                acc += s_counts[e];
            }
        }
        num_tasks_out[0] = nt;
    }
    __syncthreads();

    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t e = topk_ids[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            uint32_t pos = atomicAdd(&s_cursor[static_cast<uint32_t>(e)], 1u);
            sorted_tok_ids[pos] = static_cast<int32_t>(r / top_k);
            sorted_route_idx[pos] = static_cast<int32_t>(r);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ergo_tfq5_route_group_bm16(
    const int32_t* topk_ids, const int32_t* valid_tokens_ptr,
    const int32_t* expert_to_slot, const int32_t* active_slots_ptr,
    uint32_t max_tokens, uint32_t top_k, uint32_t num_experts, uint32_t max_slots,
    int32_t* sorted_tok_ids, int32_t* sorted_route_idx, ErgoTask* tasks, uint32_t* num_tasks_out
) {
    ergo_tfq5_route_group_impl<16>(
        topk_ids, valid_tokens_ptr, expert_to_slot, active_slots_ptr,
        max_tokens, top_k, num_experts, max_slots, sorted_tok_ids, sorted_route_idx, tasks, num_tasks_out);
}

extern "C" __global__ __launch_bounds__(256, 2) void ergo_tfq5_route_group_bm32(
    const int32_t* topk_ids, const int32_t* valid_tokens_ptr,
    const int32_t* expert_to_slot, const int32_t* active_slots_ptr,
    uint32_t max_tokens, uint32_t top_k, uint32_t num_experts, uint32_t max_slots,
    int32_t* sorted_tok_ids, int32_t* sorted_route_idx, ErgoTask* tasks, uint32_t* num_tasks_out
) {
    ergo_tfq5_route_group_impl<32>(
        topk_ids, valid_tokens_ptr, expert_to_slot, active_slots_ptr,
        max_tokens, top_k, num_experts, max_slots, sorted_tok_ids, sorted_route_idx, tasks, num_tasks_out);
}

// ============================================================================
// Kernel 1A: Coarsened Grouped FP16-MMA Up + Contiguous FWHT + FP32 ReLU^2
//   - BR_PER_CTA=4 (BM16) / BR_PER_CTA=2 (BM32) eliminates 4x / 2x redundant
//     X*su_up + FWHT128 recomputation and cuts CTA barriers 2x-10x!
//   - For nb==1: all 8 warps compute up to 8 bc FWHTs in parallel (1 single
//     barrier for bc_count <= 8), then sweep db=0..BR_PER_CTA-1 with pipelined
//     weight prefetch and parallel BR_PER_CTA-warp epilogue!
//   - BR_PER_CTA=1 fallbacks retained for non-divisible n_br_up (e.g. I=128).
// ============================================================================
template <uint32_t BM>
union ErgoUpSmBuf {
    __half a[BM * 136];
    float  out[((BM < 16u) ? BM : 16u) * 128];
};

template <uint32_t BM, uint32_t BR_PER_CTA, bool USE_KSPLIT>
__device__ __forceinline__ void ergo_tfq5_up_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_up,
    const __half* __restrict__ su_up,
    const __half* __restrict__ sv_up,
    const __half* __restrict__ su_down,
    const uint16_t* __restrict__ lut_fp16,
    const uint16_t* __restrict__ X_bf16,
    const int32_t* __restrict__ sorted_tok_ids,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    __half* __restrict__ act_rot,
    float* __restrict__ act_bc_scale,
    float* __restrict__ sk_partials,
    uint32_t H,
    uint32_t I_local,
    uint32_t total_routes,
    uint32_t ksplit
) {
    static_assert(BR_PER_CTA >= 1u && BR_PER_CTA <= 8u, "BR_PER_CTA must be in 1..8");
    const uint32_t task_idx = USE_KSPLIT ? blockIdx.z : blockIdx.y;
    if (task_idx >= num_tasks[0]) return;

    const uint32_t n_br = I_local >> 7;
    const uint32_t br_base = blockIdx.x * BR_PER_CTA;
    if (br_base >= n_br) return;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start;
    const uint32_t nb = task.count;
    const uint32_t kp = USE_KSPLIT ? blockIdx.y : 0u;

    const uint32_t n_bc = H >> 7;
    const uint32_t chunk = USE_KSPLIT ? ((n_bc + ksplit - 1u) / ksplit) : n_bc;
    const uint32_t bc0 = USE_KSPLIT ? (kp * chunk) : 0u;
    const uint32_t bc1 = USE_KSPLIT ? ((bc0 + chunk < n_bc) ? (bc0 + chunk) : n_bc) : n_bc;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint16_t sm_lut[2048];
    __shared__ ErgoUpSmBuf<BM> sm_buf;
    __shared__ int32_t sm_tok[BM];
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    if (tid < nb) sm_tok[tid] = sorted_tok_ids[start + tid];
    __syncthreads();

    const uint64_t br_w_stride = static_cast<uint64_t>(n_bc) * BLK_WORDS;
    const uint64_t up_words = static_cast<uint64_t>(n_br) * br_w_stride;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2)
        ? static_cast<uint64_t>(-slot - 2)
        : static_cast<uint64_t>(eid);
    const uint32_t* expert_base = (slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words);
    const uint32_t* W_base0 = expert_base + static_cast<uint64_t>(br_base) * br_w_stride;
    const __half* su_ptr = su_up + static_cast<uint64_t>(eid) * H;

    // ------------------------------------------------------------------------
    // Fast Path for nb == 1: 8-warp parallel FWHT in chunks of <= 8 bc blocks!
    //   - Single __syncthreads() when bc_count <= 8 (ksplit=8 or 16 on H=8192)
    //   - Pipelined weight prefetch across tc8 -> bi -> db
    //   - Parallel BR_PER_CTA-warp epilogue for !USE_KSPLIT
    // ------------------------------------------------------------------------
    if (nb == 1u) {
        const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(sm_tok[0]) * H;
        float acc_lo[BR_PER_CTA];
        float acc_hi[BR_PER_CTA];
        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            acc_lo[db] = 0.0f;
            acc_hi[db] = 0.0f;
        }

        for (uint32_t bc_blk = bc0; bc_blk < bc1; bc_blk += 8u) {
            const uint32_t chunk_n = (bc1 - bc_blk < 8u) ? (bc1 - bc_blk) : 8u;
            if (warp < chunk_n) {
                const uint32_t c0 = (bc_blk + warp) * 128u;
                uint2 x_u2  = __ldg(reinterpret_cast<const uint2*>(x_row + c0 + 4u * lane));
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
                *reinterpret_cast<uint2*>(sm_buf.a + warp * 128u + 4u * lane) = f32x4_to_h2x2_sat(v);
            }
            const uint32_t* tw_first = W_base0 + static_cast<uint64_t>(bc_blk) * BLK_WORDS
                                     + static_cast<uint64_t>(warp) * TW;
            uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_first + lane) : 0u;
            __syncthreads();

            #pragma unroll
            for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
                const uint32_t br = br_base + db;
                if (br >= n_br) break;
                const uint32_t* W_rb = W_base0 + static_cast<uint64_t>(db) * br_w_stride;
                const __half* sc_row = sc_up + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;
                for (uint32_t bi = 0u; bi < chunk_n; ++bi) {
                    const uint32_t bc = bc_blk + bi;
                    const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                            + static_cast<uint64_t>(warp) * TW;
                    const uint32_t* sm_x_h2 = reinterpret_cast<const uint32_t*>(sm_buf.a + bi * 128u);
                    float blk_lo = 0.0f, blk_hi = 0.0f;
                    #pragma unroll
                    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                        uint32_t w_next = 0u;
                        if (lane < 24u) {
                            if (tc8 + 1u < 8u) {
                                w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
                            } else if (bi + 1u < chunk_n) {
                                w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(BLK_WORDS) + lane);
                            } else if (db + 1u < BR_PER_CTA && (br + 1u) < n_br) {
                                w_next = ld_cs_u32(W_rb + br_w_stride
                                                   + static_cast<uint64_t>(bc_blk) * BLK_WORDS
                                                   + static_cast<uint64_t>(warp) * TW + lane);
                            }
                        }
                        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                        tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                        float2 x0 = __half22float2(u32_to_h2(sm_x_h2[tc8 * 8u + t]));
                        float2 x1 = __half22float2(u32_to_h2(sm_x_h2[tc8 * 8u + 4u + t]));
                        float2 w0 = __half22float2(u32_to_h2(b0_lo));
                        float2 w1 = __half22float2(u32_to_h2(b1_lo));
                        float2 w2 = __half22float2(u32_to_h2(b0_hi));
                        float2 w3 = __half22float2(u32_to_h2(b1_hi));
                        blk_lo = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, blk_lo))));
                        blk_hi = fmaf(w2.x, x0.x, fmaf(w2.y, x0.y, fmaf(w3.x, x1.x, fmaf(w3.y, x1.y, blk_hi))));
                        w_cur = w_next;
                    }
                    const float fsc = __half2float(__ldg(&sc_row[bc]));
                    acc_lo[db] = fmaf(blk_lo, fsc, acc_lo[db]);
                    acc_hi[db] = fmaf(blk_hi, fsc, acc_hi[db]);
                }
            }
            if (bc_blk + 8u < bc1) __syncthreads();
        }

        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            acc_lo[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[db], 1);
            acc_lo[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[db], 2);
            acc_hi[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[db], 1);
            acc_hi[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[db], 2);
        }

        if constexpr (USE_KSPLIT) {
            if (t == 0u) {
                float* base_yr = sk_partials + static_cast<uint64_t>(kp) * total_routes * I_local
                                 + static_cast<uint64_t>(start) * I_local + warp * 16u + g;
                #pragma unroll
                for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
                    const uint32_t br = br_base + db;
                    if (br < n_br) {
                        float* yr = base_yr + br * 128u;
                        yr[0] = acc_lo[db];
                        yr[8] = acc_hi[db];
                    }
                }
            }
            return;
        } else {
            __syncthreads(); // protect sm_buf.a -> sm_buf.out union transition
            if (t == 0u) {
                #pragma unroll
                for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
                    if (br_base + db < n_br) {
                        sm_buf.out[db * 128u + warp * 16u + g]      = acc_lo[db];
                        sm_buf.out[db * 128u + warp * 16u + g + 8u] = acc_hi[db];
                    }
                }
            }
            __syncthreads();
            if (warp < BR_PER_CTA) {
                const uint32_t br = br_base + warp;
                if (br < n_br) {
                    const uint32_t r0 = br * 128u;
                    const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_local + r0;
                    const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_local + r0;
                    uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_ptr  + 4u * lane));
                    uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(dsu_ptr + 4u * lane));
                    float2 sv01  = __half22float2(u32_to_h2(sv_u2.x));
                    float2 sv23  = __half22float2(u32_to_h2(sv_u2.y));
                    float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
                    float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
                    float4 v = *reinterpret_cast<const float4*>(sm_buf.out + warp * 128u + 4u * lane);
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
                    __half* dst = act_rot + static_cast<uint64_t>(start) * I_local + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) act_bc_scale[static_cast<uint64_t>(start) * n_br + br] = s_bc;
                }
            }
            return;
        }
    }

    // ------------------------------------------------------------------------
    // Multi-Row MMA Path (nb >= 2): Compute X*su_up + FWHT128 ONCE per bc,
    // then sweep all db = 0..BR_PER_CTA-1 with pipelined weight prefetch!
    // ------------------------------------------------------------------------
    constexpr uint32_t MS_CNT = BM / 16u;
    float acc[BR_PER_CTA][MS_CNT][8];
    #pragma unroll
    for (uint32_t db = 0u; db < BR_PER_CTA; ++db)
        #pragma unroll
        for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[db][ms][i] = 0.0f;

    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        const uint32_t c0 = bc * 128u;
        uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
        float2 su01 = __half22float2(u32_to_h2(su_u2.x));
        float2 su23 = __half22float2(u32_to_h2(su_u2.y));

        for (uint32_t m = warp; m < nb; m += 8u) {
            __half* dst = sm_buf.a + m * 136u;
            const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
            uint2 x_u2 = __ldg(reinterpret_cast<const uint2*>(src + 4u * lane));
            float4 v = make_float4(
                bf16_lo_to_f32(x_u2.x) * su01.x,
                bf16_hi_to_f32(x_u2.x) * su01.y,
                bf16_lo_to_f32(x_u2.y) * su23.x,
                bf16_hi_to_f32(x_u2.y) * su23.y
            );
            tfq5_fwht128_contig4(v, lane);
            *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(v);
        }
        const uint32_t* tw_bc0 = W_base0 + static_cast<uint64_t>(bc) * BLK_WORDS
                               + static_cast<uint64_t>(warp) * TW;
        uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_bc0 + lane) : 0u;
        __syncthreads();

        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            const uint32_t br = br_base + db;
            if (br >= n_br) break;
            const uint32_t* tw_base = tw_bc0 + static_cast<uint64_t>(db) * br_w_stride;

            float b0[MS_CNT][8];
            #pragma unroll
            for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
                #pragma unroll
                for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

            #pragma unroll
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t w_next = 0u;
                if (lane < 24u) {
                    if (tc8 + 1u < 8u) {
                        w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
                    } else if (db + 1u < BR_PER_CTA && (br + 1u) < n_br) {
                        w_next = ld_cs_u32(tw_base + br_w_stride + lane);
                    }
                }
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                #pragma unroll
                for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                    if (ms * 16u < nb) {
                        tfq5_mma_f16_16x16x16(b0[ms], sm_buf.a + ms * 16u * 136u, tc8 * 16u,
                                              b0_lo, b1_lo, b0_hi, b1_hi, lane);
                    }
                }
                w_cur = w_next;
            }
            const float fsc = __half2float(__ldg(&sc_up[(static_cast<uint64_t>(eid) * n_br + br) * n_bc + bc]));
            #pragma unroll
            for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[db][ms][i] = fmaf(b0[ms][i], fsc, acc[db][ms][i]);
        }
        if (!USE_KSPLIT || (bc + 1u < bc1)) __syncthreads();
    }

    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    if constexpr (USE_KSPLIT) {
        float* plane = sk_partials + static_cast<uint64_t>(kp) * total_routes * I_local;
        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            const uint32_t br = br_base + db;
            if (br >= n_br) break;
            const uint32_t r0 = br * 128u;
            #pragma unroll
            for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                const uint32_t m0 = ms * 16u;
                if (m0 + r_lo < nb) {
                    float* p = plane + static_cast<uint64_t>(start + m0 + r_lo) * I_local + r0;
                    p[c_lo + 0u] = acc[db][ms][0]; p[c_lo + 1u] = acc[db][ms][1];
                    p[c_hi + 0u] = acc[db][ms][4]; p[c_hi + 1u] = acc[db][ms][5];
                }
                if (m0 + r_hi < nb) {
                    float* p = plane + static_cast<uint64_t>(start + m0 + r_hi) * I_local + r0;
                    p[c_lo + 0u] = acc[db][ms][2]; p[c_lo + 1u] = acc[db][ms][3];
                    p[c_hi + 0u] = acc[db][ms][6]; p[c_hi + 1u] = acc[db][ms][7];
                }
            }
        }
        return;
    }

    #pragma unroll
    for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
        const uint32_t br = br_base + db;
        if (br >= n_br) break;
        const uint32_t r0 = br * 128u;
        const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_local + r0;
        const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_local + r0;
        uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_ptr  + 4u * lane));
        uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(dsu_ptr + 4u * lane));
        float2 sv01  = __half22float2(u32_to_h2(sv_u2.x));
        float2 sv23  = __half22float2(u32_to_h2(sv_u2.y));
        float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
        float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));

        #pragma unroll
        for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
            const uint32_t m_base = ms * 16u;
            if (m_base < nb) {
                const uint32_t pass_rows = (nb - m_base < 16u) ? (nb - m_base) : 16u;
                if (r_lo < pass_rows) {
                    float* p = sm_buf.out + r_lo * 128u;
                    p[c_lo + 0u] = acc[db][ms][0]; p[c_lo + 1u] = acc[db][ms][1];
                    p[c_hi + 0u] = acc[db][ms][4]; p[c_hi + 1u] = acc[db][ms][5];
                }
                if (r_hi < pass_rows) {
                    float* p = sm_buf.out + r_hi * 128u;
                    p[c_lo + 0u] = acc[db][ms][2]; p[c_lo + 1u] = acc[db][ms][3];
                    p[c_hi + 0u] = acc[db][ms][6]; p[c_hi + 1u] = acc[db][ms][7];
                }
                __syncthreads();
                for (uint32_t r_p = warp; r_p < pass_rows; r_p += 8u) {
                    const float* ys = sm_buf.out + r_p * 128u;
                    float4 v = *reinterpret_cast<const float4*>(ys + 4u * lane);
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
                    const uint32_t pos = start + m_base + r_p;
                    __half* dst = act_rot + static_cast<uint64_t>(pos) * I_local + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
                }
                __syncthreads();
            }
        }
    }
}

#define DEFINE_UP_KERNEL(NAME, BM, BR, SK, MIN_B) \
extern "C" __global__ __launch_bounds__(256, MIN_B) void NAME( \
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed, \
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down, \
    const uint16_t* lut_fp16, const uint16_t* X_bf16, const int32_t* sorted_tok_ids, \
    const ErgoTask* tasks, const uint32_t* num_tasks, __half* act_rot, float* act_bc_scale, \
    float* sk_partials, uint32_t H, uint32_t I_local, uint32_t total_routes, uint32_t ksplit \
) { \
    ergo_tfq5_up_impl<BM, BR, SK>( \
        vram_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_fp16, X_bf16, \
        sorted_tok_ids, tasks, num_tasks, act_rot, act_bc_scale, sk_partials, H, I_local, total_routes, ksplit); \
}

// Coarsened Up kernels (primary paths) + BR=1 single-br fallbacks
DEFINE_UP_KERNEL(ergo_tfq5_up_bm16,        16, 1, false, 3)
DEFINE_UP_KERNEL(ergo_tfq5_up_bm16_sk,     16, 1, true,  3)
DEFINE_UP_KERNEL(ergo_tfq5_up_bm16_br4,    16, 4, false, 2)
DEFINE_UP_KERNEL(ergo_tfq5_up_bm16_br4_sk, 16, 4, true,  2)
DEFINE_UP_KERNEL(ergo_tfq5_up_bm32,        32, 1, false, 2)
DEFINE_UP_KERNEL(ergo_tfq5_up_bm32_br2,    32, 2, false, 2)

// ============================================================================
// Kernel 1B: Split-K Up Epilogue (multi-warp row-parallel, coalesced float4/uint2)
// ============================================================================
extern "C" __global__ void ergo_tfq5_up_sk_epilogue(
    const float* __restrict__ sk_partials,
    const __half* __restrict__ sv_up,
    const __half* __restrict__ su_down,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    __half* __restrict__ act_rot,
    float* __restrict__ act_bc_scale,
    uint32_t I_local,
    uint32_t total_routes,
    uint32_t ksplit
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const ErgoTask task = tasks[task_idx];
    const uint32_t warp = threadIdx.x >> 5;
    if (warp >= task.count) return;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    const uint32_t eid = task.expert_id;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = I_local >> 7;
    const uint32_t r0 = br * 128u;

    const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_local + r0;
    const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_local + r0;
    uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_ptr  + 4u * lane));
    uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(dsu_ptr + 4u * lane));
    float2 sv01  = __half22float2(u32_to_h2(sv_u2.x));
    float2 sv23  = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
    float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));

    const uint64_t plane_elems = static_cast<uint64_t>(total_routes) * I_local;
    for (uint32_t m = warp; m < task.count; m += n_warps) {
        const uint32_t pos = task.start + m;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t kp = 0u; kp < ksplit; ++kp) {
            const float* src = sk_partials + static_cast<uint64_t>(kp) * plane_elems
                             + static_cast<uint64_t>(pos) * I_local + r0;
            float4 pv = *reinterpret_cast<const float4*>(src + 4u * lane);
            v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
        }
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
        __half* dst = act_rot + static_cast<uint64_t>(pos) * I_local + r0;
        *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
            make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
        if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
    }
}

// ============================================================================
// Kernel 2A: Coarsened Multi-BR Down Kernel (for I_local <= 512, n_bc <= 4)
//   - Shrunk sm_out[8 * 128] (4 KiB vs 8 KiB in v1!)
//   - nb==1: zero intra-loop barriers, pipelined prefetch across tc8->bc->db,
//     single barrier + BR_PER_CTA-warp parallel epilogue!
//   - nb>1: #pragma unroll on MS_CNT (0 stack frame), 8-row parallel epilogue
//     halves (skips high half when pass_rows <= 8), contiguous float4/uint2!
// ============================================================================
template <uint32_t BM, uint32_t BR_PER_CTA>
__device__ __forceinline__ void ergo_tfq5_down_resident_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_down,
    const __half* __restrict__ sv_down,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ act_rot,
    const float* __restrict__ act_bc_scale,
    const int32_t* __restrict__ sorted_route_idx,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    uint16_t* __restrict__ raw_routes,
    uint32_t H,
    uint32_t I_local
) {
    static_assert(BR_PER_CTA >= 1u && BR_PER_CTA <= 8u, "sm_out holds 8 rows");
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t n_br = H >> 7;
    const uint32_t br_base = blockIdx.x * BR_PER_CTA;
    if (br_base >= n_br) return;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;
    const uint32_t n_bc = I_local >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    __shared__ uint16_t sm_lut[2048];
    __shared__ __half   sm_a[4 * BM * 136];
    __shared__ float    sm_sc[4 * BM];
    __shared__ float    sm_out[8 * 128];
    __shared__ int32_t  sm_ridx[BM];

    const uint64_t br_w_stride = static_cast<uint64_t>(n_bc) * BLK_WORDS;
    const uint64_t up_words = static_cast<uint64_t>(n_br) * br_w_stride;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2)
        ? static_cast<uint64_t>(-slot - 2)
        : static_cast<uint64_t>(eid);
    const uint32_t* expert_dn_base = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words)) + up_words;
    const uint32_t* W_base0 = expert_dn_base + static_cast<uint64_t>(br_base) * br_w_stride;

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    if (tid < nb) sm_ridx[tid] = sorted_route_idx[start + tid];
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (tid < BM) {
            sm_sc[bc * BM + tid] = (tid < nb)
                ? __ldg(&act_bc_scale[static_cast<uint64_t>(start + tid) * n_bc + bc])
                : 1.0f;
        }
        const uint32_t total_u4 = nb * 16u;
        for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
            uint32_t rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 xv = *reinterpret_cast<const uint4*>(
                act_rot + static_cast<uint64_t>(start + rl) * I_local + bc * 128u + cl);
            *reinterpret_cast<uint4*>(sm_a + (bc * BM + rl) * 136u + cl) = xv;
        }
    }
    uint32_t w_cur = (lane < 24u) ? ld_cs_u32(W_base0 + static_cast<uint64_t>(warp) * TW + lane) : 0u;
    __syncthreads();

    // ------------------------------------------------------------------------
    // Fast Path for nb == 1: Zero intra-loop barriers + parallel epilogue!
    // ------------------------------------------------------------------------
    if (nb == 1u) {
        const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[0]);
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            const uint32_t br = br_base + db;
            if (br >= n_br) break;
            const uint32_t* W_rb = W_base0 + static_cast<uint64_t>(db) * br_w_stride;
            const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

            float acc_lo = 0.0f, acc_hi = 0.0f;
            for (uint32_t bc = 0u; bc < n_bc; ++bc) {
                const uint32_t* sm_x_h2 = reinterpret_cast<const uint32_t*>(sm_a + bc * BM * 136u);
                const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                        + static_cast<uint64_t>(warp) * TW;
                float blk_lo = 0.0f, blk_hi = 0.0f;
                #pragma unroll
                for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                    uint32_t w_next = 0u;
                    if (lane < 24u) {
                        if (tc8 + 1u < 8u) {
                            w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
                        } else if (bc + 1u < n_bc) {
                            w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(BLK_WORDS) + lane);
                        } else if (db + 1u < BR_PER_CTA && (br + 1u) < n_br) {
                            w_next = ld_cs_u32(W_rb + br_w_stride + static_cast<uint64_t>(warp) * TW + lane);
                        }
                    }
                    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                    tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                    float2 x0 = __half22float2(u32_to_h2(sm_x_h2[tc8 * 8u + t]));
                    float2 x1 = __half22float2(u32_to_h2(sm_x_h2[tc8 * 8u + 4u + t]));
                    float2 w0 = __half22float2(u32_to_h2(b0_lo));
                    float2 w1 = __half22float2(u32_to_h2(b1_lo));
                    float2 w2 = __half22float2(u32_to_h2(b0_hi));
                    float2 w3 = __half22float2(u32_to_h2(b1_hi));
                    blk_lo = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, blk_lo))));
                    blk_hi = fmaf(w2.x, x0.x, fmaf(w2.y, x0.y, fmaf(w3.x, x1.x, fmaf(w3.y, x1.y, blk_hi))));
                    w_cur = w_next;
                }
                const float fsc = __half2float(__ldg(&sc_row[bc])) * sm_sc[bc * BM];
                acc_lo = fmaf(blk_lo, fsc, acc_lo);
                acc_hi = fmaf(blk_hi, fsc, acc_hi);
            }
            acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
            acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
            acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);
            acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
            if (t == 0u) {
                sm_out[db * 128u + warp * 16u + g]      = acc_lo;
                sm_out[db * 128u + warp * 16u + g + 8u] = acc_hi;
            }
        }
        __syncthreads();
        if (warp < BR_PER_CTA) {
            const uint32_t br = br_base + warp;
            if (br < n_br) {
                const uint32_t r0 = br * 128u;
                const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
                uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
                float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
                float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
                float4 v = *reinterpret_cast<const float4*>(sm_out + warp * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                uint16_t* dst = raw_routes + dst_row * H + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Multi-Row MMA Path (nb >= 2): Shrunk sm_out[8*128] + unrolled MS_CNT
    // ------------------------------------------------------------------------
    constexpr uint32_t MS_CNT = BM / 16u;
    const uint32_t r_lo = g, r_hi = g + 8u;
    for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
        const uint32_t br = br_base + db;
        if (br >= n_br) break;
        const uint32_t* W_rb = W_base0 + static_cast<uint64_t>(db) * br_w_stride;
        const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

        float acc[MS_CNT][8];
        #pragma unroll
        for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

        for (uint32_t bc = 0u; bc < n_bc; ++bc) {
            const __half* sm_a_bc = sm_a + bc * BM * 136u;
            const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                    + static_cast<uint64_t>(warp) * TW;

            float b0[MS_CNT][8];
            #pragma unroll
            for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
                #pragma unroll
                for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

            #pragma unroll
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t w_next = 0u;
                if (lane < 24u) {
                    if (tc8 + 1u < 8u) {
                        w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
                    } else if (bc + 1u < n_bc) {
                        w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(BLK_WORDS) + lane);
                    } else if (db + 1u < BR_PER_CTA && (br + 1u) < n_br) {
                        w_next = ld_cs_u32(W_rb + br_w_stride + static_cast<uint64_t>(warp) * TW + lane);
                    }
                }
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                #pragma unroll
                for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                    if (ms * 16u < nb) {
                        tfq5_mma_f16_16x16x16(b0[ms], sm_a_bc + ms * 16u * 136u, tc8 * 16u,
                                              b0_lo, b1_lo, b0_hi, b1_hi, lane);
                    }
                }
                w_cur = w_next;
            }
            const float fsc = __half2float(__ldg(&sc_row[bc]));
            #pragma unroll
            for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
                const float s_lo = fsc * sm_sc[bc * BM + ms * 16u + r_lo];
                const float s_hi = fsc * sm_sc[bc * BM + ms * 16u + r_hi];
                acc[ms][0] = fmaf(b0[ms][0], s_lo, acc[ms][0]); acc[ms][1] = fmaf(b0[ms][1], s_lo, acc[ms][1]);
                acc[ms][2] = fmaf(b0[ms][2], s_hi, acc[ms][2]); acc[ms][3] = fmaf(b0[ms][3], s_hi, acc[ms][3]);
                acc[ms][4] = fmaf(b0[ms][4], s_lo, acc[ms][4]); acc[ms][5] = fmaf(b0[ms][5], s_lo, acc[ms][5]);
                acc[ms][6] = fmaf(b0[ms][6], s_hi, acc[ms][6]); acc[ms][7] = fmaf(b0[ms][7], s_hi, acc[ms][7]);
            }
        }

        const uint32_t r0 = br * 128u;
        const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
        uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
        float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
        float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));

        #pragma unroll
        for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
            const uint32_t m_base = ms * 16u;
            if (m_base < nb) {
                const uint32_t pass_rows = (nb - m_base < 16u) ? (nb - m_base) : 16u;
                const uint32_t lo_rows = (pass_rows < 8u) ? pass_rows : 8u;
                // Low 8 rows (m_base + 0..lo_rows-1) via 8 warps in parallel
                if (g < lo_rows) {
                    float* p = sm_out + g * 128u;
                    p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                    p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
                }
                __syncthreads();
                if (warp < lo_rows) {
                    float4 v = *reinterpret_cast<const float4*>(sm_out + warp * 128u + 4u * lane);
                    tfq5_fwht128_contig4(v, lane);
                    const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[m_base + warp]);
                    uint16_t* dst = raw_routes + dst_row * H + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                        make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
                }
                __syncthreads();

                // High 8 rows (m_base + 8..pass_rows-1), skipped completely if pass_rows <= 8!
                if (pass_rows > 8u) {
                    const uint32_t hi_rows = pass_rows - 8u;
                    if (g < hi_rows) {
                        float* p = sm_out + g * 128u;
                        p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                        p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
                    }
                    __syncthreads();
                    if (warp < hi_rows) {
                        float4 v = *reinterpret_cast<const float4*>(sm_out + warp * 128u + 4u * lane);
                        tfq5_fwht128_contig4(v, lane);
                        const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[m_base + 8u + warp]);
                        uint16_t* dst = raw_routes + dst_row * H + r0;
                        *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                            make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
                    }
                    __syncthreads();
                }
            }
        }
    }
}

// Generic streaming Down fallback for I_local > 512 (TP1/TP2/TP4!)
template <uint32_t BM>
__device__ __forceinline__ void ergo_tfq5_down_streaming_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_down,
    const __half* __restrict__ sv_down,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ act_rot,
    const float* __restrict__ act_bc_scale,
    const int32_t* __restrict__ sorted_route_idx,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    uint16_t* __restrict__ raw_routes,
    uint32_t H,
    uint32_t I_local
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = H >> 7;
    const uint32_t n_bc = I_local >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    __shared__ uint16_t sm_lut[2048];
    __shared__ ErgoUpSmBuf<BM> sm_buf;
    __shared__ float sm_sc[BM];
    __shared__ int32_t sm_ridx[BM];
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    if (tid < nb) sm_ridx[tid] = sorted_route_idx[start + tid];
    __syncthreads();

    const uint64_t up_words = static_cast<uint64_t>(n_bc) * n_br * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2)
        ? static_cast<uint64_t>(-slot - 2)
        : static_cast<uint64_t>(eid);
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + up_words + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

    constexpr uint32_t MS_CNT = BM / 16u;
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
            uint4 xv = *reinterpret_cast<const uint4*>(
                act_rot + static_cast<uint64_t>(start + rl) * I_local + bc * 128u + cl);
            *reinterpret_cast<uint4*>(sm_buf.a + rl * 136u + cl) = xv;
        }
        const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS
                                + static_cast<uint64_t>(warp) * TW;
        uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;
        __syncthreads();

        float b0[MS_CNT][8];
        #pragma unroll
        for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint32_t w_next = 0u;
            if (tc8 + 1u < 8u && lane < 24u) {
                w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
            }
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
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

    const uint32_t r0 = br * 128u;
    const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
    float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));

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
            for (uint32_t r_p = warp; r_p < pass_rows; r_p += 8u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[m_base + r_p]);
                uint16_t* dst = raw_routes + dst_row * H + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            }
            __syncthreads();
        }
    }
}

#define DEFINE_DOWN_RES(NAME, BM, BR, MIN_B) \
extern "C" __global__ __launch_bounds__(256, MIN_B) void NAME( \
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed, \
    const __half* sc_down, const __half* sv_down, const uint16_t* lut_fp16, \
    const __half* act_rot, const float* act_bc_scale, const int32_t* sorted_route_idx, \
    const ErgoTask* tasks, const uint32_t* num_tasks, uint16_t* raw_routes, \
    uint32_t H, uint32_t I_local \
) { \
    ergo_tfq5_down_resident_impl<BM, BR>( \
        vram_W_packed, host_W_packed, sc_down, sv_down, lut_fp16, act_rot, act_bc_scale, \
        sorted_route_idx, tasks, num_tasks, raw_routes, H, I_local); \
}

DEFINE_DOWN_RES(ergo_tfq5_down_bm16_br2, 16, 2, 3)
DEFINE_DOWN_RES(ergo_tfq5_down_bm16_br4, 16, 4, 3)
DEFINE_DOWN_RES(ergo_tfq5_down_bm16_br8, 16, 8, 3)
DEFINE_DOWN_RES(ergo_tfq5_down_bm32_br4, 32, 4, 2)
DEFINE_DOWN_RES(ergo_tfq5_down_bm32_br8, 32, 8, 2)

extern "C" __global__ __launch_bounds__(256, 3) void ergo_tfq5_down_bm16_stream(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_down, const __half* sv_down, const uint16_t* lut_fp16,
    const __half* act_rot, const float* act_bc_scale, const int32_t* sorted_route_idx,
    const ErgoTask* tasks, const uint32_t* num_tasks, uint16_t* raw_routes,
    uint32_t H, uint32_t I_local
) {
    ergo_tfq5_down_streaming_impl<16>(
        vram_W_packed, host_W_packed, sc_down, sv_down, lut_fp16, act_rot, act_bc_scale,
        sorted_route_idx, tasks, num_tasks, raw_routes, H, I_local);
}

extern "C" __global__ __launch_bounds__(256, 2) void ergo_tfq5_down_bm32_stream(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_down, const __half* sv_down, const uint16_t* lut_fp16,
    const __half* act_rot, const float* act_bc_scale, const int32_t* sorted_route_idx,
    const ErgoTask* tasks, const uint32_t* num_tasks, uint16_t* raw_routes,
    uint32_t H, uint32_t I_local
) {
    ergo_tfq5_down_streaming_impl<32>(
        vram_W_packed, host_W_packed, sc_down, sv_down, lut_fp16, act_rot, act_bc_scale,
        sorted_route_idx, tasks, num_tasks, raw_routes, H, I_local);
}
