// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// Generic dual-tensor Elastic VMM v2 / Parallax EP (EP4 E_local=64 & EP8 E_local=32)
// expert-cache planning, SM-copy, and zero-PCIe D2D working-set install kernels.
//
// Key SM120 / EP4 invariants:
//   1. MAX_LOCAL_EXPERTS = 64u, PLAN_STRIDE = 64u, PLAN_BUF_ELEMS = 1536u (6 KiB):
//      every slice in plan_buf is 64 int32s wide so E_local = 64 never overflows.
//   2. Zero-tax All-VRAM fast exit when eff_slots >= num_local_experts and every local
//      expert is resident in [0..eff_slots-1] (verified in parallel across 1 warp/CTA):
//      skips route scanning, TinyLFU updates, and H2D/D2D copies (~20 ns no-op) while
//      staying 100% sound across asynchronous Helios Elastic VMM shrink/grow events.
//   3. All MAX_LOCAL_EXPERTS-sized scratch arrays live in __shared__ memory so ptxas
//      achieves 0 bytes stack frame and 0 register spills on sm_120a and sm_89.

#include <cuda_runtime.h>
#include <stdint.h>

static constexpr uint32_t MAX_LOCAL_EXPERTS    = 64u;
static constexpr uint32_t PLAN_STRIDE          = 64u;
static constexpr uint32_t PLAN_PASS1_G2L_OFF   = 0u;     // [   0.. 255]
static constexpr uint32_t PLAN_PASS2_G2L_OFF   = 256u;   // [ 256.. 511]
static constexpr uint32_t PLAN_PASS1_E2S_OFF   = 512u;   // [ 512.. 575]
static constexpr uint32_t PLAN_PASS2_E2S_OFF   = 576u;   // [ 576.. 639]
static constexpr uint32_t PLAN_FILL_SRC_OFF    = 640u;   // [ 640.. 703]
static constexpr uint32_t PLAN_FILL_DST_OFF    = 704u;   // [ 704.. 767]
static constexpr uint32_t PLAN_STAGE_A_SRC_OFF = 768u;   // [ 768.. 831]
static constexpr uint32_t PLAN_STAGE_A_DST_OFF = 832u;   // [ 832.. 895]
static constexpr uint32_t PLAN_STAGE_B_SRC_OFF = 896u;   // [ 896.. 959]
static constexpr uint32_t PLAN_STAGE_B_DST_OFF = 960u;   // [ 960..1023]
static constexpr uint32_t PLAN_ALL_E2S_OFF     = 1024u;  // [1024..1087]
static constexpr uint32_t PLAN_NUM_FILL_OFF    = 1088u;  // [1088]
static constexpr uint32_t PLAN_NUM_STAGE_A_OFF = 1089u;  // [1089]
static constexpr uint32_t PLAN_NUM_STAGE_B_OFF = 1090u;  // [1090]
static constexpr uint32_t PLAN_BUF_ELEMS       = 1536u;  // 6 KiB total

static_assert(PLAN_PASS2_G2L_OFF == PLAN_PASS1_G2L_OFF + 256u, "pass1_g2l overlap");
static_assert(PLAN_PASS1_E2S_OFF == PLAN_PASS2_G2L_OFF + 256u, "pass2_g2l overlap");
static_assert(PLAN_PASS2_E2S_OFF == PLAN_PASS1_E2S_OFF + PLAN_STRIDE, "pass1_e2s overlap");
static_assert(PLAN_FILL_SRC_OFF == PLAN_PASS2_E2S_OFF + PLAN_STRIDE, "pass2_e2s overlap");
static_assert(PLAN_FILL_DST_OFF == PLAN_FILL_SRC_OFF + PLAN_STRIDE, "fill_src overlap");
static_assert(PLAN_STAGE_A_SRC_OFF == PLAN_FILL_DST_OFF + PLAN_STRIDE, "fill_dst overlap");
static_assert(PLAN_STAGE_A_DST_OFF == PLAN_STAGE_A_SRC_OFF + PLAN_STRIDE, "stage_a_src overlap");
static_assert(PLAN_STAGE_B_SRC_OFF == PLAN_STAGE_A_DST_OFF + PLAN_STRIDE, "stage_a_dst overlap");
static_assert(PLAN_STAGE_B_DST_OFF == PLAN_STAGE_B_SRC_OFF + PLAN_STRIDE, "stage_b_src overlap");
static_assert(PLAN_ALL_E2S_OFF == PLAN_STAGE_B_DST_OFF + PLAN_STRIDE, "stage_b_dst overlap");
static_assert(PLAN_NUM_FILL_OFF == PLAN_ALL_E2S_OFF + PLAN_STRIDE, "all_e2s overlap");
static_assert(PLAN_NUM_STAGE_B_OFF < PLAN_BUF_ELEMS, "plan_buf too small");

// ============================================================================
// Device memory / atomic primitives
// ============================================================================

__device__ __forceinline__ uint4 ep_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p)
    );
    return v;
}

__device__ __forceinline__ void ep_st_cs_u4(uint4* p, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"
    );
}

__device__ __forceinline__ uint32_t ep_ld_acq_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ep_ld_rlx_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void ep_st_rel_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void ep_st_rel_s32(int32_t* p, int32_t v) {
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ep_atom_inc_acq_rel_u32(uint32_t* p) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t ep_clamp_eff_slots(const int32_t* active_slots_ptr, uint32_t max_slots) {
    uint32_t eff = max_slots;
    if (active_slots_ptr != nullptr) {
        int32_t as = active_slots_ptr[0];
        if (as < 1) as = 1;
        if (static_cast<uint32_t>(as) < eff) eff = static_cast<uint32_t>(as);
    }
    return eff;
}

// SM90+/SM120 Programmatic Dependent Launch (PDL) barriers (no-op on SM89).
__device__ __forceinline__ void ep_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void ep_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// ============================================================================
// 1. Coalesced Streaming SM-Copy (H2D / D2D) — 1-branch fast exit on count==0
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 4) void ep_sm_copy_coalesced(
    const uint4* __restrict__ host_src,
    uint4* __restrict__ vram_dst,
    const int32_t* __restrict__ src_ids,
    const int32_t* __restrict__ dst_ids,
    const int32_t* __restrict__ d_num_experts,
    uint64_t u4_per_expert
) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    ep_pdl_wait();
    const int32_t num_experts = d_num_experts[0];
    if (num_experts <= 0) {
        ep_pdl_launch_dependents();
        return;
    }
    for (int32_t e = 0; e < num_experts; ++e) {
        const uint4* src = host_src + static_cast<uint64_t>(src_ids[e]) * u4_per_expert;
        uint4* dst       = vram_dst + static_cast<uint64_t>(dst_ids[e]) * u4_per_expert;
        uint64_t i = tid;
        for (; i + 3ull * stride < u4_per_expert; i += 4ull * stride) {
            uint4 v0 = ep_ld_cs_u4(src + i);
            uint4 v1 = ep_ld_cs_u4(src + i + stride);
            uint4 v2 = ep_ld_cs_u4(src + i + 2ull * stride);
            uint4 v3 = ep_ld_cs_u4(src + i + 3ull * stride);
            ep_st_cs_u4(dst + i, v0);
            ep_st_cs_u4(dst + i + stride, v1);
            ep_st_cs_u4(dst + i + 2ull * stride, v2);
            ep_st_cs_u4(dst + i + 3ull * stride, v3);
        }
        for (; i < u4_per_expert; i += stride) {
            ep_st_cs_u4(dst + i, ep_ld_cs_u4(src + i));
        }
    }
    ep_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void ep_prefill_d2d_copy(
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
            uint4 v0 = ep_ld_cs_u4(src + i);
            uint4 v1 = ep_ld_cs_u4(src + i + stride);
            uint4 v2 = ep_ld_cs_u4(src + i + 2ull * stride);
            uint4 v3 = ep_ld_cs_u4(src + i + 3ull * stride);
            ep_st_cs_u4(dst + i, v0);
            ep_st_cs_u4(dst + i + stride, v1);
            ep_st_cs_u4(dst + i + 2ull * stride, v2);
            ep_st_cs_u4(dst + i + 3ull * stride, v3);
        }
        for (; i < u4_per_expert; i += stride) {
            ep_st_cs_u4(dst + i, ep_ld_cs_u4(src + i));
        }
    }
}

// ============================================================================
// 2. Dynamic Elastic Prefill Staging Planner (1 CTA, 256 th, 64-stride plan_buf)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void ep_prefill_stage_plan(
    const int32_t* __restrict__ global_to_local,   // [num_global_experts]
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr (Elastic VMM)
    int32_t* __restrict__ expert_to_slot,          // [num_local_experts] in-out
    int32_t* __restrict__ slot_to_expert,          // [max_slots] in-out
    int64_t* __restrict__ slot_stamp,              // [max_slots] in-out
    int64_t* __restrict__ lru_clock,               // [1] in-out
    int32_t* __restrict__ plan_buf,                // [PLAN_BUF_ELEMS] out
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t stage_cap,
    uint32_t half_a_cap,
    uint32_t k_spare
) {
    const uint32_t tid = threadIdx.x;
    int32_t* pass1_g2l   = plan_buf + PLAN_PASS1_G2L_OFF;
    int32_t* pass2_g2l   = plan_buf + PLAN_PASS2_G2L_OFF;
    int32_t* pass1_e2s   = plan_buf + PLAN_PASS1_E2S_OFF;
    int32_t* pass2_e2s   = plan_buf + PLAN_PASS2_E2S_OFF;
    int32_t* fill_src    = plan_buf + PLAN_FILL_SRC_OFF;
    int32_t* fill_dst    = plan_buf + PLAN_FILL_DST_OFF;
    int32_t* stage_a_src = plan_buf + PLAN_STAGE_A_SRC_OFF;
    int32_t* stage_a_dst = plan_buf + PLAN_STAGE_A_DST_OFF;
    int32_t* stage_b_src = plan_buf + PLAN_STAGE_B_SRC_OFF;
    int32_t* stage_b_dst = plan_buf + PLAN_STAGE_B_DST_OFF;
    int32_t* all_e2s     = plan_buf + PLAN_ALL_E2S_OFF;

    // Zero-tax All-VRAM fast exit: when eff_slots >= num_local_experts, k_spare == 0,
    // and every local expert [0..E_local-1] is already resident in [0..eff_slots-1].
    const uint32_t eff_slots = ep_clamp_eff_slots(active_slots_ptr, max_slots);
    const bool maybe_all_vram = (eff_slots >= num_local_experts) && (k_spare == 0u);
    int local_missing = 0;
    int32_t my_sl = -1;
    if (maybe_all_vram && tid < num_local_experts) {
        my_sl = expert_to_slot[tid];
        if (my_sl < 0 || static_cast<uint32_t>(my_sl) >= eff_slots ||
            slot_to_expert[my_sl] != static_cast<int32_t>(tid)) {
            local_missing = 1;
        }
    }
    if (maybe_all_vram && !__syncthreads_or(local_missing)) {
        if (tid < num_local_experts) {
            pass1_e2s[tid] = my_sl;
            pass2_e2s[tid] = -1;
            all_e2s[tid]   = my_sl;
        }
        for (uint32_t g = tid; g < num_global_experts; g += 256u) {
            int32_t le = (global_to_local != nullptr) ? global_to_local[g] : static_cast<int32_t>(g);
            pass1_g2l[g] = (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) ? le : -1;
            pass2_g2l[g] = -1;
        }
        if (tid == 0u) {
            plan_buf[PLAN_NUM_FILL_OFF]    = 0;
            plan_buf[PLAN_NUM_STAGE_A_OFF] = 0;
            plan_buf[PLAN_NUM_STAGE_B_OFF] = 0;
        }
        return;
    }

    if (tid == 0u) {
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

        // 1. Cold-boot / Elastic-grow fill: populate empty VRAM slots up to live_cap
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
            slot_stamp[s] = clk + static_cast<int64_t>(num_local_experts - static_cast<uint32_t>(pick));
            fill_src[n_fill] = pick;
            fill_dst[n_fill] = static_cast<int32_t>(s);
            n_fill++;
            n_res++;
        }
        if (n_fill > 0u) {
            lru_clock[0] = clk + static_cast<int64_t>(num_local_experts);
        }

        // 2. Partition all num_local_experts into VRAM (>=0), stage_buf (<=-2), or host (-1)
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
                // Elastic overflow beyond stage_cap: MoE kernel reads host_w directly!
                pass1_e2s[le] = -1;
                pass2_e2s[le] = -1;
                all_e2s[le]   = -1;
            }
        }
        plan_buf[PLAN_NUM_FILL_OFF]    = static_cast<int32_t>(n_fill);
        plan_buf[PLAN_NUM_STAGE_A_OFF] = static_cast<int32_t>(n_a);
        plan_buf[PLAN_NUM_STAGE_B_OFF] = static_cast<int32_t>(n_b);
    }
    __syncthreads();

    for (uint32_t g = tid; g < num_global_experts; g += 256u) {
        int32_t le = (global_to_local != nullptr) ? global_to_local[g] : static_cast<int32_t>(g);
        if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) {
            pass1_g2l[g] = (pass1_e2s[le] >= 0) ? le : -1;
            pass2_g2l[g] = (pass1_e2s[le] < 0) ? le : -1;
        } else {
            pass1_g2l[g] = -1;
            pass2_g2l[g] = -1;
        }
    }
}

// ============================================================================
// 3. Prefill Per-Local-Expert Frequency Accumulator & End-of-Prefill D2D Plan
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void ep_prefill_accum_freq(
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

extern "C" __global__ __launch_bounds__(64, 2) void ep_prefill_d2d_install_plan(
    const int32_t* __restrict__ active_slots_ptr,
    const int32_t* __restrict__ stage_all_e2s,      // [E_l] from plan_buf+PLAN_ALL_E2S_OFF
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
    if (blockIdx.x != 0u) return;
    const uint32_t tid = threadIdx.x;

    // Zero-tax All-VRAM fast exit when all local experts are already resident.
    const uint32_t eff_slots = ep_clamp_eff_slots(active_slots_ptr, max_slots);
    const bool maybe_all_vram = (eff_slots >= num_local_experts) && (k_spare == 0u);
    int local_missing = 0;
    if (maybe_all_vram && tid < num_local_experts) {
        const int32_t sl = expert_to_slot[tid];
        if (sl < 0 || static_cast<uint32_t>(sl) >= eff_slots ||
            slot_to_expert[sl] != static_cast<int32_t>(tid)) {
            local_missing = 1;
        }
    }
    if (maybe_all_vram && !__syncthreads_or(local_missing)) {
        if (tid < num_local_experts) {
            prefill_freq[tid] = 0u;
        }
        if (tid == 0u) {
            lfu_meta[2] = eff_slots;
            lfu_meta[3] = 0u;
            d2d_count_out[0] = 0;
        }
        return;
    }

    __shared__ uint64_t s_keys[MAX_LOCAL_EXPERTS];
    __shared__ uint32_t s_pf_local[MAX_LOCAL_EXPERTS];
    __shared__ uint8_t  s_in_hot[MAX_LOCAL_EXPERTS];
    __shared__ int32_t  s_free_slots[MAX_LOCAL_EXPERTS];

    if (tid != 0u) return;

    const uint32_t eff_k_spare = (k_spare < eff_slots) ? k_spare : 0u;
    const uint32_t live_cap = eff_slots - eff_k_spare;
    uint32_t step_now = lfu_meta[0] + 1u;
    lfu_meta[0] = step_now;
    lfu_meta[2] = eff_slots;

    for (uint32_t s = eff_slots; s < max_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
        }
        slot_to_expert[s] = -1;
        slot_stamp[s] = 0;
        slot_born[s] = 0u;
    }

    uint32_t max_pf = 0u;
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        s_in_hot[le] = 0u;
        uint32_t pf = prefill_freq[le];
        s_pf_local[le] = pf;
        if (pf > max_pf) max_pf = pf;
        int32_t cur_s = expert_to_slot[le];
        bool is_res = (cur_s >= 0 && static_cast<uint32_t>(cur_s) < eff_slots);
        int32_t se = stage_all_e2s[le];
        bool in_stage = (se <= -2);
        if (is_res || in_stage) {
            uint32_t pf_clip = (pf < 0xFFFFFFu) ? pf : 0xFFFFFFu;
            uint32_t hist = static_cast<uint32_t>(freq_table[le]);
            s_keys[le] = (static_cast<uint64_t>(pf_clip) << 40) |
                         (static_cast<uint64_t>(hist) << 24) |
                         (static_cast<uint64_t>(is_res ? 1u : 0u) << 23) |
                         static_cast<uint64_t>(65535u - le);
        } else {
            s_keys[le] = 0ull;
        }
    }

    for (uint32_t k = 0u; k < live_cap && k < num_local_experts; ++k) {
        uint64_t best_k = 0ull;
        int32_t best_e = -1;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            if (s_in_hot[le]) continue;
            if (s_keys[le] > best_k) {
                best_k = s_keys[le];
                best_e = static_cast<int32_t>(le);
            }
        }
        if (best_e < 0) break;
        s_in_hot[best_e] = 1u;
    }

    uint32_t n_free = 0u;
    for (uint32_t s = 0u; s < eff_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe < 0 || static_cast<uint32_t>(oe) >= num_local_experts) {
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
            slot_born[s] = 0u;
            s_free_slots[n_free++] = static_cast<int32_t>(s);
        } else if (!s_in_hot[oe]) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
            slot_born[s] = 0u;
            s_free_slots[n_free++] = static_cast<int32_t>(s);
        }
    }

    uint32_t n_d2d = 0u;
    uint32_t usable_free = (n_free > eff_k_spare) ? (n_free - eff_k_spare) : 0u;
    for (uint32_t le = 0u; le < num_local_experts && n_d2d < usable_free; ++le) {
        if (!s_in_hot[le]) continue;
        int32_t cur_s = expert_to_slot[le];
        if (cur_s >= 0 && static_cast<uint32_t>(cur_s) < eff_slots) continue;
        int32_t se = stage_all_e2s[le];
        if (se > -2) continue;
        int32_t src_stage = -se - 2;
        int32_t dst_vram = s_free_slots[n_d2d];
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
    lfu_meta[3] = (eff_slots < num_local_experts || n_free > n_d2d) ? 1u : 0u;

    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        uint32_t pf = s_pf_local[le];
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

// ============================================================================
// 4. Single-Copy Synchronous Exact-E_local TinyLFU Decode Planner (k_spare==0)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void ep_singlecopy_lfu_plan(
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
    int32_t* __restrict__ promote_src,
    int32_t* __restrict__ promote_dst,
    int32_t* __restrict__ num_promote_out,
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t max_promote,
    uint32_t reset_window,
    uint32_t cooldown_steps,
    uint32_t min_tenure,
    uint32_t admit_threshold
) {
    const uint32_t tid = threadIdx.x;
    ep_pdl_wait();

    // Zero-tax All-VRAM fast exit (~20 ns): when eff_slots >= num_local_experts and
    // every local expert [0..E_local-1] is already resident in [0..eff_slots-1].
    const uint32_t eff_slots = ep_clamp_eff_slots(active_slots_ptr, max_slots);
    const bool maybe_all_vram = (eff_slots >= num_local_experts);
    int local_missing = 0;
    if (maybe_all_vram && tid < num_local_experts) {
        const int32_t sl = expert_to_slot[tid];
        if (sl < 0 || static_cast<uint32_t>(sl) >= eff_slots ||
            slot_to_expert[sl] != static_cast<int32_t>(tid)) {
            local_missing = 1;
        }
    }
    if (maybe_all_vram && !__syncthreads_or(local_missing)) {
        if (tid == 0u) {
            lfu_meta[2] = eff_slots;
            lfu_meta[3] = 0u;
            num_promote_out[0] = 0;
        }
        __syncthreads();
        ep_pdl_launch_dependents();
        return;
    }

    __shared__ uint32_t s_counts[MAX_LOCAL_EXPERTS];
    __shared__ uint32_t s_f_arr[MAX_LOCAL_EXPERTS];
    __shared__ int32_t  s_empty_slots[MAX_LOCAL_EXPERTS];
    __shared__ uint8_t  s_vic_taken[MAX_LOCAL_EXPERTS];
    __shared__ uint8_t  s_cand_taken[MAX_LOCAL_EXPERTS];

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

    if (tid == 0u) {
        uint32_t step_now = lfu_meta[0] + 1u;
        lfu_meta[0] = step_now;
        lfu_meta[2] = eff_slots;

        // 1. Elastic shrink cleanup >= eff_slots
        for (uint32_t s = eff_slots; s < max_slots; ++s) {
            int32_t oe = slot_to_expert[s];
            if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
                if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
            }
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
            slot_born[s] = 0u;
        }

        // 2. TinyLFU update + periodic halving
        uint32_t local_routes = 0u;
        bool do_halve = false;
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
            s_f_arr[le] = f;
            if (c > 0u) {
                last_seen[le] = step_now;
                if (sl >= 0) slot_stamp[sl] = static_cast<int64_t>(step_now);
            }
        }
        uint32_t we = lfu_meta[1] + local_routes;
        if (reset_window > 0u && we >= reset_window) do_halve = true;
        if (do_halve) {
            for (uint32_t le = 0u; le < num_local_experts; ++le) {
                s_f_arr[le] >>= 1;
            }
            we >>= 1;
        }
        lfu_meta[1] = we;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            uint32_t f = (s_f_arr[le] > 65535u) ? 65535u : s_f_arr[le];
            s_f_arr[le] = f;
            freq_table[le] = static_cast<uint16_t>(f);
        }

        // 3. Collect empty slots in [0..eff_slots-1]
        uint32_t n_empty = 0u;
        for (uint32_t s = 0u; s < eff_slots; ++s) {
            if (slot_to_expert[s] < 0) s_empty_slots[n_empty++] = static_cast<int32_t>(s);
        }

        // 4. Uncapped single-copy refill while n_empty > 0, then up to max_promote TinyLFU swaps
        uint32_t n_prom = 0u;
        uint32_t n_evict = 0u;
        for (uint32_t s = 0u; s < eff_slots; ++s) s_vic_taken[s] = 0u;
        for (uint32_t le = 0u; le < num_local_experts; ++le) s_cand_taken[le] = 0u;

        const uint32_t loop_cap = n_empty + max_promote;
        for (uint32_t m = 0u; m < loop_cap && n_prom < num_local_experts; ++m) {
            if (n_empty == 0u && n_evict >= max_promote) break;
            uint64_t best_ck = 0ull;
            int32_t best_e = -1;
            for (uint32_t le = 0u; le < num_local_experts; ++le) {
                if (s_cand_taken[le] || s_counts[le] == 0u) continue;
                if (expert_to_slot[le] >= 0) continue;
                uint32_t req_f = (n_empty > 0u) ? 1u : admit_threshold;
                if (s_f_arr[le] < req_f) continue;
                if (n_empty == 0u && cooldown_steps > 0u && (step_now - cooldown[le]) < cooldown_steps) continue;
                uint32_t census_inv = (MAX_LOCAL_EXPERTS - 1u) - le;
                uint64_t ck = (static_cast<uint64_t>(s_f_arr[le]) << 40) |
                              (static_cast<uint64_t>(s_counts[le] & 0xFFFFu) << 24) |
                              (static_cast<uint64_t>(census_inv) << 8) |
                              static_cast<uint64_t>(le + 1u);
                if (ck > best_ck) {
                    best_ck = ck;
                    best_e = static_cast<int32_t>(le);
                }
            }
            if (best_e < 0) break;
            s_cand_taken[best_e] = 1u;

            int32_t dst_slot = -1;
            if (n_empty > 0u) {
                dst_slot = s_empty_slots[--n_empty];
            } else {
                uint64_t best_vk = ~0ull;
                int32_t best_vs = -1;
                for (uint32_t s = 0u; s < eff_slots; ++s) {
                    if (s_vic_taken[s]) continue;
                    int32_t ve = slot_to_expert[s];
                    if (ve < 0 || static_cast<uint32_t>(ve) >= num_local_experts) continue;
                    if (s_counts[ve] > 0u) continue;
                    if (min_tenure > 0u && (step_now - slot_born[s]) < min_tenure) continue;
                    uint32_t census_inv = (MAX_LOCAL_EXPERTS - 1u) - static_cast<uint32_t>(ve);
                    uint64_t vk = (static_cast<uint64_t>(s_f_arr[ve]) << 44) |
                                  (static_cast<uint64_t>(last_seen[ve] & 0x7FFFFFFFu) << 13) |
                                  static_cast<uint64_t>(census_inv);
                    if (vk < best_vk) {
                        best_vk = vk;
                        best_vs = static_cast<int32_t>(s);
                    }
                }
                if (best_vs < 0) break;
                int32_t ve = slot_to_expert[best_vs];
                uint32_t cf = s_f_arr[best_e];
                uint32_t vf = s_f_arr[ve];
                if (cf < vf) break;
                if (cf == vf && last_seen[ve] + 2u >= step_now) continue;

                s_vic_taken[best_vs] = 1u;
                if (expert_to_slot[ve] == best_vs) expert_to_slot[ve] = -1;
                cooldown[ve] = step_now;
                dst_slot = best_vs;
                n_evict++;
            }

            expert_to_slot[best_e] = dst_slot;
            slot_to_expert[dst_slot] = best_e;
            slot_stamp[dst_slot] = static_cast<int64_t>(step_now);
            slot_born[dst_slot] = step_now;
            last_seen[best_e] = step_now;
            promote_src[n_prom] = best_e;
            promote_dst[n_prom] = dst_slot;
            n_prom++;
        }
        lfu_meta[3] = (eff_slots < num_local_experts || n_empty > 0u) ? 1u : 0u;
        num_promote_out[0] = static_cast<int32_t>(n_prom);
    }
    __syncthreads();
    ep_pdl_launch_dependents();
}

// ============================================================================
// 5. Optional Parallax Async TinyLFU (k_spare >= 1) + Fallback Decode LRU
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void ep_parallax_lfu_plan(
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
    __shared__ uint32_t s_f_arr[MAX_LOCAL_EXPERTS];
    __shared__ int32_t  s_spares[MAX_LOCAL_EXPERTS];
    __shared__ uint8_t  s_vic_taken[MAX_LOCAL_EXPERTS];
    __shared__ uint8_t  s_cand_taken[MAX_LOCAL_EXPERTS];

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

    if (layer_epoch != nullptr) {
        ep_atom_inc_acq_rel_u32(layer_epoch);
        asm volatile("fence.sc.gpu;" ::: "memory");
    }

    const uint32_t eff_slots = ep_clamp_eff_slots(active_slots_ptr, max_slots);
    const uint32_t eff_k_spare = (k_spare < eff_slots) ? k_spare : 0u;
    uint32_t step_now = lfu_meta[0] + 1u;
    lfu_meta[0] = step_now;
    lfu_meta[2] = eff_slots;
    lfu_meta[3] = 1u;

    for (uint32_t s = eff_slots; s < max_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
        }
        slot_to_expert[s] = -1;
        slot_stamp[s] = 0;
        slot_born[s] = 0u;
    }

    uint32_t local_routes = 0u;
    bool do_halve = false;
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
        s_f_arr[le] = f;
        if (c > 0u) {
            last_seen[le] = step_now;
            if (sl >= 0) slot_stamp[sl] = static_cast<int64_t>(step_now);
        }
    }
    uint32_t we = lfu_meta[1] + local_routes;
    if (reset_window > 0u && we >= reset_window) do_halve = true;
    if (do_halve) {
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            s_f_arr[le] >>= 1;
        }
        we >>= 1;
    }
    lfu_meta[1] = we;
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        uint32_t f = (s_f_arr[le] > 65535u) ? 65535u : s_f_arr[le];
        s_f_arr[le] = f;
        freq_table[le] = static_cast<uint16_t>(f);
    }

    uint32_t n_spares = 0u;
    for (uint32_t s = 0u; s < eff_slots; ++s) {
        if (slot_to_expert[s] < 0) s_spares[n_spares++] = static_cast<int32_t>(s);
    }
    while (n_spares < eff_k_spare) {
        uint64_t best_vk = ~0ull;
        int32_t best_s = -1;
        for (uint32_t s = 0u; s < eff_slots; ++s) {
            int32_t ve = slot_to_expert[s];
            if (ve < 0 || static_cast<uint32_t>(ve) >= num_local_experts) continue;
            if (s_counts[ve] > 0u) continue;
            uint32_t census_inv = (MAX_LOCAL_EXPERTS - 1u) - static_cast<uint32_t>(ve);
            uint64_t vk = (static_cast<uint64_t>(s_f_arr[ve]) << 44) |
                          (static_cast<uint64_t>(last_seen[ve] & 0x7FFFFFFFu) << 13) |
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
        s_spares[n_spares++] = best_s;
    }

    uint32_t n_prom = 0u;
    const uint32_t cap = (max_promote < n_spares) ? max_promote : n_spares;
    for (uint32_t s = 0u; s < eff_slots; ++s) s_vic_taken[s] = 0u;
    for (uint32_t le = 0u; le < num_local_experts; ++le) s_cand_taken[le] = 0u;
    uint32_t extra_empty = (n_spares > eff_k_spare) ? (n_spares - eff_k_spare) : 0u;

    for (uint32_t m = 0u; m < cap; ++m) {
        uint64_t best_ck = 0ull;
        int32_t best_e = -1;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            if (s_cand_taken[le] || s_counts[le] == 0u) continue;
            if (expert_to_slot[le] >= 0) continue;
            uint32_t req_f = (extra_empty > 0u) ? 1u : admit_threshold;
            if (s_f_arr[le] < req_f) continue;
            if (extra_empty == 0u && cooldown_steps > 0u && (step_now - cooldown[le]) < cooldown_steps) continue;
            uint32_t census_inv = (MAX_LOCAL_EXPERTS - 1u) - le;
            uint64_t ck = (static_cast<uint64_t>(s_f_arr[le]) << 40) |
                          (static_cast<uint64_t>(s_counts[le] & 0xFFFFu) << 24) |
                          (static_cast<uint64_t>(census_inv) << 8) |
                          static_cast<uint64_t>(le + 1u);
            if (ck > best_ck) {
                best_ck = ck;
                best_e = static_cast<int32_t>(le);
            }
        }
        if (best_e < 0) break;
        s_cand_taken[best_e] = 1u;

        int32_t dst_slot = s_spares[m];
        if (extra_empty > 0u) {
            extra_empty--;
            promote_src[n_prom] = best_e;
            promote_dst[n_prom] = dst_slot;
            promote_vic_e[n_prom] = -1;
            promote_vic_s[n_prom] = -1;
            n_prom++;
            continue;
        }

        uint64_t best_vk = ~0ull;
        int32_t best_vs = -1;
        for (uint32_t s = 0u; s < eff_slots; ++s) {
            if (s_vic_taken[s]) continue;
            int32_t ve = slot_to_expert[s];
            if (ve < 0 || static_cast<uint32_t>(ve) >= num_local_experts) continue;
            if (s_counts[ve] > 0u) continue;
            if (min_tenure > 0u && (step_now - slot_born[s]) < min_tenure) continue;
            uint32_t census_inv = (MAX_LOCAL_EXPERTS - 1u) - static_cast<uint32_t>(ve);
            uint64_t vk = (static_cast<uint64_t>(s_f_arr[ve]) << 44) |
                          (static_cast<uint64_t>(last_seen[ve] & 0x7FFFFFFFu) << 13) |
                          static_cast<uint64_t>(census_inv);
            if (vk < best_vk) {
                best_vk = vk;
                best_vs = static_cast<int32_t>(s);
            }
        }
        if (best_vs < 0) break;
        int32_t ve = slot_to_expert[best_vs];
        uint32_t cf = s_f_arr[best_e];
        uint32_t vf = s_f_arr[ve];
        if (cf < vf) break;
        if (cf == vf && last_seen[ve] + 2u >= step_now) continue;

        s_vic_taken[best_vs] = 1u;
        promote_src[n_prom] = best_e;
        promote_dst[n_prom] = dst_slot;
        promote_vic_e[n_prom] = ve;
        promote_vic_s[n_prom] = best_vs;
        n_prom++;
    }
    ep_st_rel_u32(num_promote_out, n_prom);
}

extern "C" __global__ __launch_bounds__(32, 1) void ep_parallax_layer_exit(
    uint32_t* __restrict__ layer_epoch
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u && layer_epoch != nullptr) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        ep_atom_inc_acq_rel_u32(layer_epoch);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ep_parallax_async_sm_copy_cs(
    const uint4* __restrict__ host_W_packed,
    uint4* __restrict__ vram_W_packed,
    const int32_t* __restrict__ promote_src,
    const int32_t* __restrict__ promote_dst,
    const uint32_t* __restrict__ num_promote_ptr,
    uint64_t u4_per_expert
) {
    const uint32_t n_prom = ep_ld_acq_u32(num_promote_ptr);
    if (n_prom == 0u) return;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint32_t m = 0u; m < n_prom; ++m) {
        const int32_t src_e = promote_src[m];
        const int32_t dst_s = promote_dst[m];
        if (src_e < 0 || dst_s < 0) continue;
        const uint4* src = host_W_packed + static_cast<uint64_t>(src_e) * u4_per_expert;
        uint4* dst       = vram_W_packed + static_cast<uint64_t>(dst_s) * u4_per_expert;
        uint64_t i = tid;
        for (; i + 3ull * stride < u4_per_expert; i += 4ull * stride) {
            uint4 v0 = ep_ld_cs_u4(src + i);
            uint4 v1 = ep_ld_cs_u4(src + i + stride);
            uint4 v2 = ep_ld_cs_u4(src + i + 2ull * stride);
            uint4 v3 = ep_ld_cs_u4(src + i + 3ull * stride);
            ep_st_cs_u4(dst + i, v0);
            ep_st_cs_u4(dst + i + stride, v1);
            ep_st_cs_u4(dst + i + 2ull * stride, v2);
            ep_st_cs_u4(dst + i + 3ull * stride, v3);
        }
        for (; i < u4_per_expert; i += stride) {
            ep_st_cs_u4(dst + i, ep_ld_cs_u4(src + i));
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 1) void ep_parallax_dekker_commit(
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

    const uint32_t n_prom = ep_ld_acq_u32(num_promote_ptr);
    if (n_prom == 0u) return;

    const uint32_t eff_slots = ep_clamp_eff_slots(active_slots_ptr, max_slots);
    const uint32_t step_now = lfu_meta[0];

    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    for (uint32_t m = 0u; m < n_prom; ++m) {
        const int32_t e_in = promote_src[m];
        const int32_t dst_s = promote_dst[m];
        const int32_t vic_e = promote_vic_e[m];
        if (dst_s < 0 || static_cast<uint32_t>(dst_s) >= eff_slots) continue;
        if (e_in < 0 || static_cast<uint32_t>(e_in) >= num_local_experts) continue;
        if (vic_e >= 0 && static_cast<uint32_t>(vic_e) < num_local_experts) {
            ep_st_rel_s32(expert_to_slot + vic_e, -1);
            cooldown[vic_e] = step_now;
        }
        ep_st_rel_s32(expert_to_slot + e_in, dst_s);
    }

    asm volatile("fence.sc.gpu;" ::: "memory");
    if (layer_epoch != nullptr) {
        uint32_t ep = ep_ld_acq_u32(layer_epoch);
        if (ep & 1u) {
            uint32_t cur = ep;
            while (cur == ep) {
                asm volatile("nanosleep.u32 32;");
                cur = ep_ld_rlx_u32(layer_epoch);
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
    ep_st_rel_u32(num_promote_ptr, 0u);
}

extern "C" __global__ __launch_bounds__(256, 2) void ep_decode_lru_plan(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ valid_tokens_ptr,
    const int32_t* __restrict__ global_to_local,
    const int32_t* __restrict__ active_slots_ptr,
    int32_t* __restrict__ expert_to_slot,
    int32_t* __restrict__ slot_to_expert,
    int64_t* __restrict__ slot_stamp,
    int64_t* __restrict__ lru_clock,
    int32_t* __restrict__ miss_cold_idx,
    int32_t* __restrict__ miss_dst_slot,
    uint32_t* __restrict__ num_misses_out,
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t static_hot,
    uint32_t max_slots,
    int32_t allow_evict
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t eff_slots = ep_clamp_eff_slots(active_slots_ptr, max_slots);
    const bool maybe_all_vram = (eff_slots >= num_local_experts);
    int local_missing = 0;
    if (maybe_all_vram && tid < num_local_experts) {
        const int32_t sl = expert_to_slot[tid];
        if (sl < 0 || static_cast<uint32_t>(sl) >= eff_slots ||
            slot_to_expert[sl] != static_cast<int32_t>(tid)) {
            local_missing = 1;
        }
    }
    if (maybe_all_vram && !__syncthreads_or(local_missing)) {
        if (tid == 0u) num_misses_out[0] = 0u;
        return;
    }

    __shared__ uint32_t sm_hit[MAX_LOCAL_EXPERTS];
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

    if (tid != 0u) return;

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

    for (uint32_t le = static_hot; le < num_local_experts; ++le) {
        if (!sm_hit[le]) continue;
        int32_t slot = expert_to_slot[le];
        if (slot >= static_cast<int32_t>(static_hot) && static_cast<uint32_t>(slot) < eff_slots) {
            slot_stamp[slot] = clk;
        }
    }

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
                if (ts >= clk) continue;
                if (allow_evict == 2 && ts > 0) continue;
                if (ts == 0) {
                    best_s = static_cast<int32_t>(s);
                    best_ts = 0;
                    break;
                }
                int32_t oe = slot_to_expert[s];
                if (ts < best_ts || (ts == best_ts && oe > best_old_e)) {
                    best_ts = ts;
                    best_old_e = oe;
                    best_s = static_cast<int32_t>(s);
                }
            }
            if (best_s < 0) break;

            int32_t old_e = slot_to_expert[best_s];
            if (old_e >= static_cast<int32_t>(static_hot) && static_cast<uint32_t>(old_e) < num_local_experts) {
                expert_to_slot[old_e] = -1;
            }
            expert_to_slot[le] = best_s;
            slot_to_expert[best_s] = static_cast<int32_t>(le);
            if (best_ts == 0) {
                slot_stamp[best_s] = clk + static_cast<int64_t>(num_local_experts - le);
                n_cold_fill++;
            } else {
                slot_stamp[best_s] = clk;
            }
            // host_W_packed is [num_local_experts, slot_bytes]; index directly by local expert id `le`.
            miss_cold_idx[n_miss] = static_cast<int32_t>(le);
            miss_dst_slot[n_miss] = best_s;
            n_miss++;
        }
    }
    if (n_cold_fill > 0u) {
        lru_clock[0] = clk + static_cast<int64_t>(num_local_experts);
    }
    num_misses_out[0] = n_miss;
}

extern "C" __global__ __launch_bounds__(256, 2) void ep_decode_lru_gather(
    const uint4* __restrict__ host_W_packed,
    uint4* __restrict__ vram_W_packed,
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
        // miss_cold_idx[m] holds the full local expert index `le` into host_W_packed[E_local, slot_bytes].
        const uint4* src = host_W_packed + static_cast<uint64_t>(miss_cold_idx[m]) * u4_per_expert + base;
        uint4* dst       = vram_W_packed + static_cast<uint64_t>(miss_dst_slot[m]) * u4_per_expert + base;

        if (base + CHUNK_U4 <= u4_per_expert) {
            uint4 v0 = ep_ld_cs_u4(src + tid +   0u);
            uint4 v1 = ep_ld_cs_u4(src + tid + 256u);
            uint4 v2 = ep_ld_cs_u4(src + tid + 512u);
            uint4 v3 = ep_ld_cs_u4(src + tid + 768u);
            ep_st_cs_u4(dst + tid +   0u, v0);
            ep_st_cs_u4(dst + tid + 256u, v1);
            ep_st_cs_u4(dst + tid + 512u, v2);
            ep_st_cs_u4(dst + tid + 768u, v3);
        } else {
            const uint64_t rem = u4_per_expert - base;
            for (uint64_t off = tid; off < rem; off += 256ull) {
                ep_st_cs_u4(dst + off, ep_ld_cs_u4(src + off));
            }
        }
    }
}
