// ============================================================================
// Native SM89 (Ada Lovelace, RTX 4090 D) Amazon Ergo TFQ5 (3.0 bpw) Grouped MoE
// + In-Graph GPU LRU Expert Cache + Elastic VMM active_slots + Zero-Copy Overflow
//
// Compiled to pure ELF64 cubin:
//   nvcc -O3 --use_fast_math -std=c++17 --cubin -arch=sm_89 ergo_tfq5_sm89.cu
// Loaded via cuModuleLoadData + cuLaunchKernel so heliopause captures & strips
// the cubin natively for CUDA_DISABLE_JIT=1 Flare runtime!
//
// Proven Gate-1 v1 performance on real TensorFold/Ergo-TFQ-Balanced moe_L01.tffp5:
//   - Exact FP64 parity: cos=0.9999985, 0 non-finite even at ReLU^2=154,624
//   - Cold GDDR6X TP8 MoE: T=1 0.076ms, T=9 0.372ms, T=36 0.946ms,
//     T=72 1.257ms, T=144 1.385ms, T=512 1.724ms (0 register spills)
//   - Host->VRAM 3.000 MiB/expert PCIe Gen4 gather: 24.6 GB/s (128 us/expert)
//
// Unified per-expert weight slab layout (exact 3.000 MiB/expert at TP8):
//   W_packed[slot, total_words_per_expert]:
//     [0 .. up_words - 1]                  : W_up[n_br_up, n_bc_up, 1536] u32
//     [up_words .. up_words + dn_words - 1]: W_dn[n_br_dn, n_bc_dn, 1536] u32
//   Small metadata stays 100% resident in VRAM indexed by expert_id (0.54 GiB/GPU
//   across all 63 layers): sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn (FP16).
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

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float bf16_round_f32(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return __bfloat162float(b);
}

__device__ __forceinline__ __half float2half_sat(float v) {
    return __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void tfq5_fwht128_warp4(float4& v, uint32_t lane) {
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
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    constexpr float inv = 0.08838834764831845f;
    v = make_float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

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
    const uint64_t bits = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);

    uint32_t s0 = static_cast<uint32_t>((bits >> 48u) & 0xFFFFull);
    uint32_t s1 = static_cast<uint32_t>((bits >> 45u) & 0xFFFFull);
    uint32_t s2 = static_cast<uint32_t>((bits >> 42u) & 0xFFFFull);
    uint32_t s3 = static_cast<uint32_t>((bits >> 39u) & 0xFFFFull);
    uint32_t s4 = static_cast<uint32_t>((bits >> 36u) & 0xFFFFull);
    uint32_t s5 = static_cast<uint32_t>((bits >> 33u) & 0xFFFFull);
    uint32_t s6 = static_cast<uint32_t>((bits >> 30u) & 0xFFFFull);
    uint32_t s7 = static_cast<uint32_t>((bits >> 27u) & 0xFFFFull);

    uint32_t h0 = sm_lut[(s0 * 0x61C88647u) >> 21];
    uint32_t h1 = sm_lut[(s1 * 0x61C88647u) >> 21];
    uint32_t h2 = sm_lut[(s2 * 0x61C88647u) >> 21];
    uint32_t h3 = sm_lut[(s3 * 0x61C88647u) >> 21];
    uint32_t h4 = sm_lut[(s4 * 0x61C88647u) >> 21];
    uint32_t h5 = sm_lut[(s5 * 0x61C88647u) >> 21];
    uint32_t h6 = sm_lut[(s6 * 0x61C88647u) >> 21];
    uint32_t h7 = sm_lut[(s7 * 0x61C88647u) >> 21];

    b0_lo = h0 | (h1 << 16);
    b1_lo = h2 | (h3 << 16);
    b0_hi = h4 | (h5 << 16);
    b1_hi = h6 | (h7 << 16);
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
// Kernel 0A: In-Graph GPU LRU Cache Resolve (1 CTA, 256 threads, CUDA-Graph safe)
//   - Respects live valid_tokens[0] and live active_slots[0] (Elastic VMM!)
//   - Pins all currently-hit needed experts; evicts oldest unpinned LRU slots
//   - Any overflow experts beyond active_slots stay uncached (slot=-1 -> Host zero-copy!)
// ============================================================================
extern "C" __global__ void ergo_tfq5_lru_resolve_kernel(
    const int32_t* __restrict__ topk_ids,          // [max_tokens * top_k]
    const int32_t* __restrict__ valid_tokens_ptr,  // [1] or nullptr (uses max_tokens)
    int32_t* __restrict__ expert_to_slot,          // [E_global]
    int32_t* __restrict__ slot_to_expert,          // [max_slots]
    int64_t* __restrict__ slot_stamp,              // [max_slots]
    int64_t* __restrict__ lru_clock,               // [1]
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr (uses max_slots)
    int32_t* __restrict__ miss_expert_ids,         // [E_global]
    int32_t* __restrict__ miss_dst_slots,          // [E_global]
    uint32_t* __restrict__ num_misses_out,         // [1]
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_experts,
    uint32_t max_slots,
    uint32_t allow_evict
) {
    __shared__ uint32_t s_needed[MAX_EXPERTS];
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < num_experts; e += blockDim.x) s_needed[e] = 0u;
    __syncthreads();

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    for (uint32_t r = tid; r < n_routes; r += blockDim.x) {
        int32_t e = topk_ids[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            s_needed[static_cast<uint32_t>(e)] = 1u;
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

        // Handle Elastic VMM shrink cleanly: invalidate any mapping >= eff_slots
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

        // Pass 1: Touch & pin all already-resident needed experts
        for (uint32_t e = 0u; e < num_experts; ++e) {
            if (s_needed[e]) {
                int32_t s = expert_to_slot[e];
                if (s >= 0 && static_cast<uint32_t>(s) < eff_slots) {
                    slot_stamp[s] = clk;
                }
            }
        }

        // Pass 2: Assign LRU victim slots for misses (stop if all eff_slots pinned to clk!)
        uint32_t n_miss = 0u;
        if (allow_evict && eff_slots > 0u) {
            for (uint32_t e = 0u; e < num_experts; ++e) {
                if (!s_needed[e]) continue;
                int32_t cur = expert_to_slot[e];
                if (cur >= 0 && static_cast<uint32_t>(cur) < eff_slots) continue;

                // Find oldest unpinned slot (stamp < clk)
                int32_t victim = -1;
                int64_t best_stamp = clk;
                for (uint32_t s = 0u; s < eff_slots; ++s) {
                    int64_t st = slot_stamp[s];
                    if (st < best_stamp) {
                        best_stamp = st;
                        victim = static_cast<int32_t>(s);
                        if (st == 0) break; // empty slot!
                    }
                }
                if (victim < 0) break; // all eff_slots pinned by current batch -> remaining overflow to zero-copy Host!

                int32_t prev_e = slot_to_expert[victim];
                if (prev_e >= 0 && static_cast<uint32_t>(prev_e) < num_experts) {
                    if (expert_to_slot[prev_e] == victim) expert_to_slot[prev_e] = -1;
                }
                slot_to_expert[victim] = static_cast<int32_t>(e);
                expert_to_slot[e] = victim;
                slot_stamp[victim] = clk;
                miss_expert_ids[n_miss] = static_cast<int32_t>(e);
                miss_dst_slots[n_miss] = victim;
                ++n_miss;
            }
        }
        num_misses_out[0] = n_miss;
    }
}

// ============================================================================
// Kernel 0B: Vectorized 128-bit Host->VRAM Miss Gather (128 CTAs x 256 threads)
//   - Copies 3.000 MiB/expert at ~24.6 GB/s on 8x RTX 4090 D SM89 PCIe Gen4
//   - Zero-cost instant exit when num_misses[0] == 0!
// ============================================================================
extern "C" __global__ void ergo_tfq5_lru_gather_kernel(
    const uint4* __restrict__ host_W_packed,
    uint4* __restrict__ vram_W_packed,
    const int32_t* __restrict__ miss_expert_ids,
    const int32_t* __restrict__ miss_dst_slots,
    const uint32_t* __restrict__ num_misses_ptr,
    uint64_t u4_per_expert
) {
    const uint32_t n_miss = num_misses_ptr[0];
    if (n_miss == 0u) return;
    const uint64_t tid_global = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint32_t m = 0u; m < n_miss; ++m) {
        const uint4* src = host_W_packed + static_cast<uint64_t>(miss_expert_ids[m]) * u4_per_expert;
        uint4* dst = vram_W_packed + static_cast<uint64_t>(miss_dst_slots[m]) * u4_per_expert;
        for (uint64_t i = tid_global; i < u4_per_expert; i += stride) {
            dst[i] = __ldg(&src[i]);
        }
    }
}

// ============================================================================
// Kernel 0C: Single-CTA CUDA-Graph-Safe Route Grouper (BM=16 or BM=32)
//   - Respects live valid_tokens[0]
//   - Emits task.slot = expert_to_slot[e] (or e if expert_to_slot == nullptr)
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

    for (uint32_t e = tid; e < num_experts; e += blockDim.x) s_counts[e] = 0u;
    __syncthreads();

    for (uint32_t r = tid; r < n_routes; r += blockDim.x) {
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

    for (uint32_t r = tid; r < n_routes; r += blockDim.x) {
        int32_t e = topk_ids[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            uint32_t pos = atomicAdd(&s_cursor[static_cast<uint32_t>(e)], 1u);
            sorted_tok_ids[pos] = static_cast<int32_t>(r / top_k);
            sorted_route_idx[pos] = static_cast<int32_t>(r);
        }
    }
}

extern "C" __global__ void ergo_tfq5_route_group_bm16(
    const int32_t* topk_ids, const int32_t* valid_tokens_ptr,
    const int32_t* expert_to_slot, const int32_t* active_slots_ptr,
    uint32_t max_tokens, uint32_t top_k, uint32_t num_experts, uint32_t max_slots,
    int32_t* sorted_tok_ids, int32_t* sorted_route_idx, ErgoTask* tasks, uint32_t* num_tasks_out
) {
    ergo_tfq5_route_group_impl<16>(
        topk_ids, valid_tokens_ptr, expert_to_slot, active_slots_ptr,
        max_tokens, top_k, num_experts, max_slots, sorted_tok_ids, sorted_route_idx, tasks, num_tasks_out);
}

extern "C" __global__ void ergo_tfq5_route_group_bm32(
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
// Kernel 1A: Optimized Grouped FP16-MMA Up + Fused FWHT + FP32 ReLU^2 + Down-FWHT
// ============================================================================
template <uint32_t BM>
union ErgoUpSmBuf {
    __half a[BM * 136];
    float  out[((BM < 16u) ? BM : 16u) * 128];
};

template <uint32_t BM, bool USE_KSPLIT>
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
    const uint32_t task_idx = USE_KSPLIT ? blockIdx.z : blockIdx.y;
    if (task_idx >= num_tasks[0]) return;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start;
    const uint32_t nb = task.count;
    const uint32_t br = blockIdx.x;
    const uint32_t kp = USE_KSPLIT ? blockIdx.y : 0u;

    const uint32_t n_br = I_local >> 7;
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

    // Per-expert slab stride in u32 words = up_words + dn_words = 2 * n_br * n_bc * BLK_WORDS
    const uint64_t up_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint32_t* expert_base = (slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + static_cast<uint64_t>(eid) * slab_words);
    const uint32_t* W_rb = expert_base + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_up + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;
    const __half* su_ptr = su_up + static_cast<uint64_t>(eid) * H;
    const uint32_t r0 = br * 128u;

    if (nb == 1u) {
        const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(sm_tok[0]) * H;
        float acc_lo = 0.0f, acc_hi = 0.0f;
        for (uint32_t bc = bc0; bc < bc1; ++bc) {
            const uint32_t c0 = bc * 128u;
            if (warp == 0u) {
                float4 v = make_float4(
                    bf16_to_f32(__ldg(&x_row[c0 + lane +  0u])) * __half2float(__ldg(&su_ptr[c0 + lane +  0u])),
                    bf16_to_f32(__ldg(&x_row[c0 + lane + 32u])) * __half2float(__ldg(&su_ptr[c0 + lane + 32u])),
                    bf16_to_f32(__ldg(&x_row[c0 + lane + 64u])) * __half2float(__ldg(&su_ptr[c0 + lane + 64u])),
                    bf16_to_f32(__ldg(&x_row[c0 + lane + 96u])) * __half2float(__ldg(&su_ptr[c0 + lane + 96u]))
                );
                tfq5_fwht128_warp4(v, lane);
                sm_buf.a[lane +  0u] = float2half_sat(v.x);
                sm_buf.a[lane + 32u] = float2half_sat(v.y);
                sm_buf.a[lane + 64u] = float2half_sat(v.z);
                sm_buf.a[lane + 96u] = float2half_sat(v.w);
            }
            const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
            uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;
            __syncthreads();

            const uint32_t* sm_x_h2 = reinterpret_cast<const uint32_t*>(sm_buf.a);
            float blk_lo = 0.0f, blk_hi = 0.0f;
            #pragma unroll
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t w_next = 0u;
                if (tc8 + 1u < 8u && lane < 24u) {
                    w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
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
            acc_lo = fmaf(blk_lo, fsc, acc_lo);
            acc_hi = fmaf(blk_hi, fsc, acc_hi);
            __syncthreads();
        }
        acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
        acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
        acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);
        acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);

        if constexpr (USE_KSPLIT) {
            if (t == 0u) {
                float* yr = sk_partials + static_cast<uint64_t>(kp) * total_routes * I_local
                            + static_cast<uint64_t>(start) * I_local + r0 + warp * 16u + g;
                yr[0] = acc_lo; yr[8] = acc_hi;
            }
            return;
        } else {
            if (t == 0u) {
                sm_buf.out[warp * 16u + g]      = acc_lo;
                sm_buf.out[warp * 16u + g + 8u] = acc_hi;
            }
            __syncthreads();
            if (warp == 0u) {
                const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_local + r0;
                const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_local + r0;
                float4 v = make_float4(sm_buf.out[lane], sm_buf.out[lane + 32u], sm_buf.out[lane + 64u], sm_buf.out[lane + 96u]);
                tfq5_fwht128_warp4(v, lane);
                float u0 = fmaxf(v.x * __half2float(__ldg(&sv_ptr[lane +  0u])), 0.0f);
                float u1 = fmaxf(v.y * __half2float(__ldg(&sv_ptr[lane + 32u])), 0.0f);
                float u2 = fmaxf(v.z * __half2float(__ldg(&sv_ptr[lane + 64u])), 0.0f);
                float u3 = fmaxf(v.w * __half2float(__ldg(&sv_ptr[lane + 96u])), 0.0f);
                float4 z = make_float4(
                    bf16_round_f32(u0 * u0) * __half2float(__ldg(&dsu_ptr[lane +  0u])),
                    bf16_round_f32(u1 * u1) * __half2float(__ldg(&dsu_ptr[lane + 32u])),
                    bf16_round_f32(u2 * u2) * __half2float(__ldg(&dsu_ptr[lane + 64u])),
                    bf16_round_f32(u3 * u3) * __half2float(__ldg(&dsu_ptr[lane + 96u]))
                );
                tfq5_fwht128_warp4(z, lane);
                float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
                const float inv_s = 1.0f / s_bc;
                __half* dst = act_rot + static_cast<uint64_t>(start) * I_local + r0;
                dst[lane +  0u] = float2half_sat(z.x * inv_s);
                dst[lane + 32u] = float2half_sat(z.y * inv_s);
                dst[lane + 64u] = float2half_sat(z.z * inv_s);
                dst[lane + 96u] = float2half_sat(z.w * inv_s);
                if (lane == 0u) act_bc_scale[static_cast<uint64_t>(start) * n_br + br] = s_bc;
            }
            return;
        }
    }

    constexpr uint32_t MS_CNT = BM / 16u;
    float acc[MS_CNT][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        const uint32_t c0 = bc * 128u;
        float su0 = __half2float(__ldg(&su_ptr[c0 + lane +  0u]));
        float su1 = __half2float(__ldg(&su_ptr[c0 + lane + 32u]));
        float su2 = __half2float(__ldg(&su_ptr[c0 + lane + 64u]));
        float su3 = __half2float(__ldg(&su_ptr[c0 + lane + 96u]));

        for (uint32_t m = warp; m < nb; m += 8u) {
            __half* dst = sm_buf.a + m * 136u;
            const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
            float4 v = make_float4(
                bf16_to_f32(__ldg(&src[lane +  0u])) * su0,
                bf16_to_f32(__ldg(&src[lane + 32u])) * su1,
                bf16_to_f32(__ldg(&src[lane + 64u])) * su2,
                bf16_to_f32(__ldg(&src[lane + 96u])) * su3
            );
            tfq5_fwht128_warp4(v, lane);
            dst[lane +  0u] = float2half_sat(v.x);
            dst[lane + 32u] = float2half_sat(v.y);
            dst[lane + 64u] = float2half_sat(v.z);
            dst[lane + 96u] = float2half_sat(v.w);
        }
        const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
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
                    tfq5_mma_f16_16x16x16(b0[ms], sm_buf.a + ms * 16u * 136u, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
                }
            }
            w_cur = w_next;
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = fmaf(b0[ms][i], fsc, acc[ms][i]);
        __syncthreads();
    }

    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    if constexpr (USE_KSPLIT) {
        float* plane = sk_partials + static_cast<uint64_t>(kp) * total_routes * I_local;
        #pragma unroll
        for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
            const uint32_t m0 = ms * 16u;
            if (m0 + r_lo < nb) {
                float* p = plane + static_cast<uint64_t>(start + m0 + r_lo) * I_local + r0;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (m0 + r_hi < nb) {
                float* p = plane + static_cast<uint64_t>(start + m0 + r_hi) * I_local + r0;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
        }
        return;
    }

    const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_local + r0;
    const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_local + r0;
    float sv0 = __half2float(__ldg(&sv_ptr[lane +  0u])), sv1 = __half2float(__ldg(&sv_ptr[lane + 32u]));
    float sv2 = __half2float(__ldg(&sv_ptr[lane + 64u])), sv3 = __half2float(__ldg(&sv_ptr[lane + 96u]));
    float dsu0 = __half2float(__ldg(&dsu_ptr[lane +  0u])), dsu1 = __half2float(__ldg(&dsu_ptr[lane + 32u]));
    float dsu2 = __half2float(__ldg(&dsu_ptr[lane + 64u])), dsu3 = __half2float(__ldg(&dsu_ptr[lane + 96u]));

    for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
        const uint32_t m_base = ms * 16u;
        if (m_base >= nb) break;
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
            const float* ys = sm_buf.out + r_p * 128u;
            float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp4(v, lane);
            float u0 = fmaxf(v.x * sv0, 0.0f), u1 = fmaxf(v.y * sv1, 0.0f);
            float u2 = fmaxf(v.z * sv2, 0.0f), u3 = fmaxf(v.w * sv3, 0.0f);
            float4 z = make_float4(
                bf16_round_f32(u0 * u0) * dsu0, bf16_round_f32(u1 * u1) * dsu1,
                bf16_round_f32(u2 * u2) * dsu2, bf16_round_f32(u3 * u3) * dsu3
            );
            tfq5_fwht128_warp4(z, lane);
            float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
            const float inv_s = 1.0f / s_bc;
            const uint32_t pos = start + m_base + r_p;
            __half* dst = act_rot + static_cast<uint64_t>(pos) * I_local + r0;
            dst[lane +  0u] = float2half_sat(z.x * inv_s);
            dst[lane + 32u] = float2half_sat(z.y * inv_s);
            dst[lane + 64u] = float2half_sat(z.z * inv_s);
            dst[lane + 96u] = float2half_sat(z.w * inv_s);
            if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void ergo_tfq5_up_bm16(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down,
    const uint16_t* lut_fp16, const uint16_t* X_bf16, const int32_t* sorted_tok_ids,
    const ErgoTask* tasks, const uint32_t* num_tasks, __half* act_rot, float* act_bc_scale,
    float* sk_partials, uint32_t H, uint32_t I_local, uint32_t total_routes, uint32_t ksplit
) {
    ergo_tfq5_up_impl<16, false>(
        vram_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_fp16, X_bf16,
        sorted_tok_ids, tasks, num_tasks, act_rot, act_bc_scale, sk_partials, H, I_local, total_routes, ksplit);
}

extern "C" __global__ __launch_bounds__(256, 3) void ergo_tfq5_up_bm16_sk(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down,
    const uint16_t* lut_fp16, const uint16_t* X_bf16, const int32_t* sorted_tok_ids,
    const ErgoTask* tasks, const uint32_t* num_tasks, __half* act_rot, float* act_bc_scale,
    float* sk_partials, uint32_t H, uint32_t I_local, uint32_t total_routes, uint32_t ksplit
) {
    ergo_tfq5_up_impl<16, true>(
        vram_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_fp16, X_bf16,
        sorted_tok_ids, tasks, num_tasks, act_rot, act_bc_scale, sk_partials, H, I_local, total_routes, ksplit);
}

extern "C" __global__ __launch_bounds__(256, 3) void ergo_tfq5_up_bm32(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down,
    const uint16_t* lut_fp16, const uint16_t* X_bf16, const int32_t* sorted_tok_ids,
    const ErgoTask* tasks, const uint32_t* num_tasks, __half* act_rot, float* act_bc_scale,
    float* sk_partials, uint32_t H, uint32_t I_local, uint32_t total_routes, uint32_t ksplit
) {
    ergo_tfq5_up_impl<32, false>(
        vram_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_fp16, X_bf16,
        sorted_tok_ids, tasks, num_tasks, act_rot, act_bc_scale, sk_partials, H, I_local, total_routes, ksplit);
}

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
    const uint32_t eid = task.expert_id;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = I_local >> 7;
    const uint32_t r0 = br * 128u;
    const uint32_t lane = threadIdx.x;

    const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_local + r0;
    const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_local + r0;
    float sv0 = __half2float(__ldg(&sv_ptr[lane +  0u])), sv1 = __half2float(__ldg(&sv_ptr[lane + 32u]));
    float sv2 = __half2float(__ldg(&sv_ptr[lane + 64u])), sv3 = __half2float(__ldg(&sv_ptr[lane + 96u]));
    float dsu0 = __half2float(__ldg(&dsu_ptr[lane +  0u])), dsu1 = __half2float(__ldg(&dsu_ptr[lane + 32u]));
    float dsu2 = __half2float(__ldg(&dsu_ptr[lane + 64u])), dsu3 = __half2float(__ldg(&dsu_ptr[lane + 96u]));

    const uint64_t plane_elems = static_cast<uint64_t>(total_routes) * I_local;
    for (uint32_t m = 0u; m < task.count; ++m) {
        const uint32_t pos = task.start + m;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t kp = 0u; kp < ksplit; ++kp) {
            const float* src = sk_partials + static_cast<uint64_t>(kp) * plane_elems + static_cast<uint64_t>(pos) * I_local + r0;
            v.x += src[lane +  0u]; v.y += src[lane + 32u]; v.z += src[lane + 64u]; v.w += src[lane + 96u];
        }
        tfq5_fwht128_warp4(v, lane);
        float u0 = fmaxf(v.x * sv0, 0.0f), u1 = fmaxf(v.y * sv1, 0.0f);
        float u2 = fmaxf(v.z * sv2, 0.0f), u3 = fmaxf(v.w * sv3, 0.0f);
        float4 z = make_float4(
            bf16_round_f32(u0 * u0) * dsu0, bf16_round_f32(u1 * u1) * dsu1,
            bf16_round_f32(u2 * u2) * dsu2, bf16_round_f32(u3 * u3) * dsu3
        );
        tfq5_fwht128_warp4(z, lane);
        float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
        const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
        const float inv_s = 1.0f / s_bc;
        __half* dst = act_rot + static_cast<uint64_t>(pos) * I_local + r0;
        dst[lane +  0u] = float2half_sat(z.x * inv_s);
        dst[lane + 32u] = float2half_sat(z.y * inv_s);
        dst[lane + 64u] = float2half_sat(z.z * inv_s);
        dst[lane + 96u] = float2half_sat(z.w * inv_s);
        if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
    }
}

// ============================================================================
// Kernel 2A: Coarsened Multi-BR Down Kernel (for I_local <= 512, n_bc <= 4!)
//   - Resident act_rot in SMEM ONCE across BR_PER_CTA output blocks!
//   - Covers TP8 Ergo (I_local=512) & all synthetic tests (I_local in {128..512})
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
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;
    const uint32_t br_base = blockIdx.x * BR_PER_CTA;
    const uint32_t n_br = H >> 7;
    const uint32_t n_bc = I_local >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    __shared__ uint16_t sm_lut[2048];
    __shared__ __half   sm_a[4 * BM * 136];
    __shared__ float    sm_sc[4 * BM];
    __shared__ float    sm_out[16 * 128];
    __shared__ int32_t  sm_ridx[BM];

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    if (tid < nb) sm_ridx[tid] = sorted_route_idx[start + tid];
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (tid < nb) sm_sc[bc * BM + tid] = __ldg(&act_bc_scale[static_cast<uint64_t>(start + tid) * n_bc + bc]);
        const uint32_t total_u4 = nb * 16u;
        for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
            uint32_t rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 xv = *reinterpret_cast<const uint4*>(
                act_rot + static_cast<uint64_t>(start + rl) * I_local + bc * 128u + cl);
            *reinterpret_cast<uint4*>(sm_a + (bc * BM + rl) * 136u + cl) = xv;
        }
    }
    __syncthreads();

    const uint64_t up_words = static_cast<uint64_t>(n_bc) * n_br * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint32_t* expert_dn_base = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + static_cast<uint64_t>(eid) * slab_words)) + up_words;

    if (nb == 1u) {
        const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[0]);
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            const uint32_t br = br_base + db;
            if (br >= n_br) break;
            const uint32_t* W_rb = expert_dn_base + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
            const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

            float acc_lo = 0.0f, acc_hi = 0.0f;
            for (uint32_t bc = 0u; bc < n_bc; ++bc) {
                const uint32_t* sm_x_h2 = reinterpret_cast<const uint32_t*>(sm_a + bc * BM * 136u);
                const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
                uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;
                float blk_lo = 0.0f, blk_hi = 0.0f;
                #pragma unroll
                for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                    uint32_t w_next = 0u;
                    if (tc8 + 1u < 8u && lane < 24u) {
                        w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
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
                sm_out[warp * 16u + g]      = acc_lo;
                sm_out[warp * 16u + g + 8u] = acc_hi;
            }
            __syncthreads();
            if (warp == 0u) {
                const uint32_t r0 = br * 128u;
                const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
                float4 v = make_float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
                tfq5_fwht128_warp4(v, lane);
                uint16_t* dst = raw_routes + dst_row * H + r0;
                dst[lane +  0u] = f32_to_bf16_u16(v.x * __half2float(__ldg(&sv_ptr[lane +  0u])));
                dst[lane + 32u] = f32_to_bf16_u16(v.y * __half2float(__ldg(&sv_ptr[lane + 32u])));
                dst[lane + 64u] = f32_to_bf16_u16(v.z * __half2float(__ldg(&sv_ptr[lane + 64u])));
                dst[lane + 96u] = f32_to_bf16_u16(v.w * __half2float(__ldg(&sv_ptr[lane + 96u])));
            }
            __syncthreads();
        }
        return;
    }

    constexpr uint32_t MS_CNT = BM / 16u;
    const uint32_t r_lo = g, r_hi = g + 8u;
    for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
        const uint32_t br = br_base + db;
        if (br >= n_br) break;
        const uint32_t* W_rb = expert_dn_base + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
        const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

        float acc[MS_CNT][8];
        #pragma unroll
        for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

        for (uint32_t bc = 0u; bc < n_bc; ++bc) {
            const __half* sm_a_bc = sm_a + bc * BM * 136u;
            const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
            uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;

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
                        tfq5_mma_f16_16x16x16(b0[ms], sm_a_bc + ms * 16u * 136u, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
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
        float sv0 = __half2float(__ldg(&sv_ptr[lane +  0u])), sv1 = __half2float(__ldg(&sv_ptr[lane + 32u]));
        float sv2 = __half2float(__ldg(&sv_ptr[lane + 64u])), sv3 = __half2float(__ldg(&sv_ptr[lane + 96u]));

        for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
            const uint32_t m_base = ms * 16u;
            if (m_base >= nb) break;
            const uint32_t pass_rows = (nb - m_base < 16u) ? (nb - m_base) : 16u;
            if (r_lo < pass_rows) {
                float* p = sm_out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (r_hi < pass_rows) {
                float* p = sm_out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < pass_rows; r_p += 8u) {
                const float* ys = sm_out + r_p * 128u;
                float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
                tfq5_fwht128_warp4(v, lane);
                const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[m_base + r_p]);
                uint16_t* dst = raw_routes + dst_row * H + r0;
                dst[lane +  0u] = f32_to_bf16_u16(v.x * sv0);
                dst[lane + 32u] = f32_to_bf16_u16(v.y * sv1);
                dst[lane + 64u] = f32_to_bf16_u16(v.z * sv2);
                dst[lane + 96u] = f32_to_bf16_u16(v.w * sv3);
            }
            __syncthreads();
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
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + static_cast<uint64_t>(eid) * slab_words))
        + up_words + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

    constexpr uint32_t MS_CNT = BM / 16u;
    float acc[MS_CNT][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS_CNT; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (tid < nb) sm_sc[tid] = __ldg(&act_bc_scale[static_cast<uint64_t>(start + tid) * n_bc + bc]);
        const uint32_t total_u4 = nb * 16u;
        for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
            uint32_t rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 xv = *reinterpret_cast<const uint4*>(
                act_rot + static_cast<uint64_t>(start + rl) * I_local + bc * 128u + cl);
            *reinterpret_cast<uint4*>(sm_buf.a + rl * 136u + cl) = xv;
        }
        const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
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
                    tfq5_mma_f16_16x16x16(b0[ms], sm_buf.a + ms * 16u * 136u, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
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
    float sv0 = __half2float(__ldg(&sv_ptr[lane +  0u])), sv1 = __half2float(__ldg(&sv_ptr[lane + 32u]));
    float sv2 = __half2float(__ldg(&sv_ptr[lane + 64u])), sv3 = __half2float(__ldg(&sv_ptr[lane + 96u]));

    for (uint32_t ms = 0u; ms < MS_CNT; ++ms) {
        const uint32_t m_base = ms * 16u;
        if (m_base >= nb) break;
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
            const float* ys = sm_buf.out + r_p * 128u;
            float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp4(v, lane);
            const uint64_t dst_row = static_cast<uint64_t>(sm_ridx[m_base + r_p]);
            uint16_t* dst = raw_routes + dst_row * H + r0;
            dst[lane +  0u] = f32_to_bf16_u16(v.x * sv0);
            dst[lane + 32u] = f32_to_bf16_u16(v.y * sv1);
            dst[lane + 64u] = f32_to_bf16_u16(v.z * sv2);
            dst[lane + 96u] = f32_to_bf16_u16(v.w * sv3);
        }
        __syncthreads();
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
