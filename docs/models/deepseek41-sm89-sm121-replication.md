# DeepSeek-V4.1-Flash-1214 Build, Replication & Attribution Guide (`SM89 TP8` & `SM121 TP4`)

**Release Tag:** `ds41-1214-sm89-sm121-v2` (branch `ds41-sm89-sm121-20261221`)

This guide documents how to build, export, serve, and verify the lossless
`DeepSeek-V4.1-Flash-1214` optimization stack across two hardware targets from
the same unified codebase:

1. **8× NVIDIA RTX 4090 D 48 GB (`SM89 TP8`, PCIe Gen4)** — Pure Leviathan
   maximal-coupling speculation + `FLARE_SM89_SHARED_MXFP8_HEAD=1` + exact
   Leviathan `POINT_MASS_PROPOSAL` Copy-Drafting (`W=16/32/64`) + Packed Burst
   Prefill + bundled 32-layer BF16 Vision ALWAYS ON + optional dual-alias
   WARMIND subspace steering + `2 MiB MAP_HUGETLB` RAM KV + NVMe/Optane
   persistent L3 KV.
2. **4× NVIDIA DGX Spark (`GB10 SM121 TP4`, switched `200 GbE` RoCEv2)** —
   Same Pure Leviathan + Copy-Drafting + Packed Burst Prefill + Vision ALWAYS
   ON + dual-alias steering stack, **plus** opt-in Stage-1 LocalSpark
   `GlobalKVTap` + distilled MTP (`--global-kv-tap-checkpoint`), export-time
   L3-MSE MXFP4 drafter (`mxfp4-shared` / `mxfp4`), 48-SM `FusedRouterTopK`,
   paced TMA L2 prefetch, and sub-page `512 B` `O_DIRECT` + `5 ms` APST
   keepalive + `mlock` Disk Engram (`VmSwap == 0 B` across all 4 ranks).

---

## 1. Companion Repositories & Pinned Release Tags

All three repositories share the identical release tag
**`ds41-1214-sm89-sm121-v2`** (and branch **`ds41-sm89-sm121-20261221`**):

| Repository | Role | Tag / Branch | Base Upstream |
|---|---|---|---|
| [`hughmadden/flashinfer`](https://github.com/hughmadden/flashinfer/tree/ds41-sm89-sm121-20261221) | `b12x` Ada (`SM89`) & GB10 (`SM121`) kernels (W4A8 MoE `standard` pack guard, CTA-masked BF16 LM head, FP32 coarse MXFP8 TC-GEMV, 48-SM `FusedRouterTopK`, Ring1D/Hier4x2 PCIe collectives) | `ds41-1214-sm89-sm121-v2` (`7bcbb7827`) | `local-inference-lab/flashinfer @ 99b0b71dd` |
| [`hughmadden/hyperflare-inference`](https://github.com/hughmadden/hyperflare-inference/tree/ds41-sm89-sm121-20261221) | Native Rust `flare` / `helios` / `selene` / `eos` runtime + Python `ignition` / `flare_heliopause` (`512 B` `O_DIRECT` + `5 ms` APST keepalive + `read_batch=8` + `mlock` Disk Engram, 4-gram & OpenAI `prediction` copy-drafting scheduler, `FLARE_COPY_GATE_DEFER_ACTIVE_PCT` zero-tax gate, shutdown drain) | `ds41-1214-sm89-sm121-v2` (`f50195b89`) | `NVIDIA/hyperflare-inference @ 651d2b764` |
| [`hughmadden/hyperflare-recipes`](https://github.com/hughmadden/hyperflare-recipes/tree/ds41-sm89-sm121-20261221) | Unified `deepseek41` recipe (default-off SM89 + opt-in Wave 4A `--global-kv-tap-checkpoint` superset, decoupled exact Leviathan `POINT_MASS_PROPOSAL` copy-only `T > 0` verification with 5-word FP32 recovery, L3-MSE MXFP4 drafter, packed burst prefill `B > 1` CED, SM89 W4A8 fail-closed pack guard) | `ds41-1214-sm89-sm121-v2` | `local-inference-lab/hyperflare-recipes @ 5031dcdad` |

---

## 2. Host OS, Driver & Hardware Preparation

### A. 8× RTX 4090 D 48 GB (`SM89 TP8`, x86\_64)
- **Driver / CUDA:** CUDA 13.x toolchain with open kernel modules supporting
  `2 MiB MAP_HUGETLB` compound-page `cudaHostRegister`
  ([`aikitoria/open-gpu-kernel-modules`](https://github.com/aikitoria/open-gpu-kernel-modules)).
- **PCIe & GPU settings:** `RmSetPCIERelaxedOrdering=2`, PCIe ACS OFF, Resizable
  BAR ON, ECC OFF, swap disabled (`swapoff -a`).
- **2 MiB HugeTLB pool:** Pre-allocate `163840` 2 MiB pages (`320 GiB`) to back
  both the `188.8 GiB` RAM Engram table and a `128 GiB` (`113.6 GiB` active
  slab) RAM KV tier without regular-page fragmentation:
  ```bash
  sudo sysctl -w vm.nr_hugepages=163840
  ```
- **PCIe DMA topology env vars:** Adjust `B12X_PCIE_DMA_RING_ORDER` and
  `B12X_PCIE_DMA_TWIN_PAIRS` to match your host's physical PCIe switch pairs.
  The dual-root 8-GPU topology used in our benchmarks is shown in Section 5A.

### B. 4× NVIDIA DGX Spark (`GB10 SM121 TP4`, aarch64, `200 GbE` RoCEv2)
- **Unified Memory (UMA) hugepages MUST be zero:**
  ```bash
  sudo sysctl -w vm.nr_hugepages=0
  ```
- **CPU idle latency:** Disable deep `cpuidle` LPI states (`LPI-1,2,3` OFF, WFI
  only) across all 4 nodes to eliminate wake-latency jitter on RoCEv2 collectives.
- **Lossless RoCEv2 fabric:** Switched `200 GbE` RoCEv2 with Priority-3 PFC
  (`traffic_class=106`, `--roce-switch-only`).
  > **Warning:** Never run `mstlink`, `mlxlink`, `mlxconfig`, or `mstflint` on
  > DGX Spark (GB10) hosts — use `ethtool`, `rdma`, or `sysfs` instead.
- **Memory lock & NVMe L3:** Grant `--cap-add=IPC_LOCK` and `--ulimit memlock=-1`
  so Helios pins the `8.51 GiB` Disk Engram `RowCache` via `mlock` with zero
  swap (`VmSwap == 0 B`), and provide `192–256 GiB/rank` of local NVMe for
  persistent L3 prefix cache.

---

## 3. Building the Stack from Source

Clone all three repositories at the pinned tag:

```bash
mkdir -p flare-ds41-build && cd flare-ds41-build

git clone --branch ds41-1214-sm89-sm121-v2 --depth 1 \
  https://github.com/hughmadden/flashinfer.git
git clone --branch ds41-1214-sm89-sm121-v2 --depth 1 \
  https://github.com/hughmadden/hyperflare-inference.git
git clone --branch ds41-1214-sm89-sm121-v2 --depth 1 \
  https://github.com/hughmadden/hyperflare-recipes.git
```

### 3.1 Build Native `flare` Runtime & `flare_heliopause` Extension

Inside your CUDA 13.x container or host build environment (Rust toolchain +
`maturin` + Python 3.12 + PyTorch):

```bash
cd hyperflare-inference

# On SM89 (x86_64 PCIe):
cargo build --release -p flare

# On SM121 (aarch64 DGX Spark over RoCEv2):
# cargo build --release -p flare --features roce

# Build and install Python extension (flare_heliopause) and ignition:
pip install --no-build-isolation --no-deps ./heliopause
pip install --no-build-isolation --no-deps -e ./ignition
```

The native serving binary is emitted at `target/release/flare`.

### 3.2 Install `flashinfer` (`b12x`) and `hyperflare-recipes`

```bash
pip install --no-build-isolation --no-deps -e ./flashinfer
pip install --no-build-isolation --no-deps -e ./hyperflare-recipes
```

Verify imports and tests before exporting:

```bash
python3 -c 'import flashinfer, ignition, hyperflare_recipes; print("OK")'
python3 -m pytest hyperflare-recipes/tests/recipes/test_deepseek41_wave3_copy_gumbel_cfmlp_ced.py \
                  hyperflare-recipes/tests/recipes/test_deepseek41_global_kv_tap.py
```

---

## 4. Model Weights & Optional Sidecars

1. **Base Model (Required — includes bundled 32-layer BF16 Vision & DSpark MTP):**
   ```bash
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
     --local-dir ./weights/DeepSeek-V4.1-Flash-1214
   ```
2. **Optional Dual-Alias Steering Sidecar (Stock `0.0` + WARMIND `1.0`):**
   ```bash
   hf download jcartu/WARMIND-1214-Steering-Sidecar \
     --local-dir ./weights/warmind-1214
   ```
3. **Stage-1 LocalSpark `GlobalKVTap` + Distilled MTP Weights (Recommended on SM121; Opt-In on SM89):**
   - Source checkpoint: [`brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE`](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE)
     (branch `gb202`, pinned commit `fd61330db9663c027c82c19da7f3bbd8cb89b7c1`,
     code in [`brandonmmusic-max/LocalSpark`](https://github.com/brandonmmusic-max/LocalSpark)).
   - The `GlobalKVTap` loader expects a canonical directory containing:
     - `global_kv_tap.safetensors` (`7` `mtp.2.global_kv_tap.*` tensors: 6 BF16 + FP32 `attn_sink`)
     - `mtp_merged.safetensors` (`13` LoRA-merged FP8-E4M3 MTP linears with `32×32` `float8_e8m0fnu` `.scale` keys + trained `mtp.2.confidence_head.proj.weight` + `mtp.2.markov_head.{embed,head}.weight`)
     - `global_kv_tap_config.json` (tap geometry and provenance)
   - Because `97.8%` of `misc.safetensors` consists of frozen base weights, only
     the `~460 MiB` Stage-1 trained delta needs to be extracted from the TP4
     rank shards via HTTP Range requests and unsharded into the canonical
     directory passed to `--global-kv-tap-checkpoint`.

---

## 5. Exporting & Serving the Championship Configurations

> **Why `--coupled-gumbel-speculation`, `--certified-lm-head`, and `--confidence-mlp-path` are omitted on both Championship builds:**
> 3-way silicon bisecting proved that at `DeepSeek-V4.1-Flash`'s fixed `T=1.0`:
> - `--coupled-gumbel-speculation` (`Td=0.8` sharpening + suboptimal Gumbel-max coupling) cuts speculative acceptance by `-4..10 pp` (`-16%` MAL) relative to optimal Leviathan maximal coupling (`1 - TV(p, q)`).
> - `--certified-lm-head` disables `FLARE_SM89_SHARED_MXFP8_HEAD=1` (`-612k` GPU KV on SM89 and full BF16 LM-head fallback above `M=16` at `C=4/8`) and cannot prune tiles at `T=1.0` without Gumbel coupling.
> - `--confidence-mlp-path` (`cfmlp_wave12.bin`) over-prunes `d4..d7` draft depths on code/long-context workloads.
> - In this release, `--copy-drafting` is cleanly decoupled from Coupled Gumbel: `copy-speculative1x{16,32,64}` runs exact Sun-et-al. Leviathan `POINT_MASS_PROPOSAL=True` block verification (with 5-word FP32 target-supported recovery) at `T=1.0`, while all neural rounds (`W=1..8`) stay on pure optimal Leviathan.

### 5A. 8× RTX 4090 D 48 GB (`SM89 TP8`)

#### Export (`ignition export`)
```bash
export HF_HUB_OFFLINE=1
export CUDA_DEVICE_MAX_CONNECTIONS=32
export B12X_ONESHOT_HIER4X2_QUANT=int7
export B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES=40960
export B12X_PCIE_DMA_TWIN_PAIRS=0:7,1:4,2:6,3:5          # match your PCIe switch pairs
export B12X_PCIE_DMA_RING_ORDER=0,3,1,2,7,4,6,5          # match your PCIe ring order
export B12X_PCIE_DMA_FP8=i4_ring
export B12X_PCIE_DMA_FUSED_WAIT=0
export B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES=1048576
export B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES=0
export B12X_SM89_MOE_PREFILL_THRESHOLD=256
export B12X_SM89_W13D_SPLITK=auto
export B12X_SM89_DSA_FUSED_RESIDENCY2=1
export B12X_SM89_DSA_F16_MMA=1
export B12X_SM89_MOE_PREFILL_BN96=0
export B12X_SM89_MOE_PREFILL_FUSED_CAST=0
export FLARE_SM89_EMBED_A2A=auto
export FLARE_SM89_P2P_KV_GATHER=sync
export FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR=1
export FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS=64
export FLARE_SM89_PACKED_PROPOSAL_CAP=auto
export FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS=auto
export FLARE_SM89_FFN_SHARED_PREQUANT=auto
export FLARE_SM89_SHARED_MXFP8_HEAD=1
export FLARE_EXPORT_RECORD_TEMPLATE=1

python3 -m hyperflare_recipes.cli export ./weights/DeepSeek-V4.1-Flash-1214 \
  --repo-id deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --config ./flare-sm89.toml \
  --gpus 0-7 \
  --max-concurrency 32 \
  --image-concurrency 4 \
  --prefill-chunk-size 8192 \
  --expert-scale-compression csf \
  --mla-compute-mode auto \
  --mtp-draft-tokens 7 \
  --speculative-token-capacity 128 \
  --speculative-graph-budget 64 \
  --vocabulary-parallel-sampling \
  --markov-head-quantization fp8 \
  --draft-head-quantization mxfp8 \
  --steering-sidecar ./weights/warmind-1214/warmind-1214-steering.safetensors \
  --row-shard-prefill \
  --row-shard-attention \
  --copy-drafting \
  --packed-prefill \
  --compile-workers 24 \
  --_export-destination ./cores/ds41-sm89-champ
```

*(Note: Omit `--steering-sidecar` if you only need Stock `steering_scale=0.0`. Add `--global-kv-tap-checkpoint ./weights/localspark-stage1-canonical` if you specifically want Stage-1 `GlobalKVTap` on SM89 — it boosts single-stream long-context prose `MAL` at a `+0.5–0.7 ms/round` BF16 tap cost.)*

#### Serve (`flare run`)
```bash
export HF_HUB_OFFLINE=1
export CUDA_DEVICE_MAX_CONNECTIONS=32
export FLARE_HOST_HUGETLB=1
export FLARE_COPY_GATE_DEFER_ACTIVE_PCT=25
export B12X_PCIE_DMA_RING_ORDER=0,3,1,2,7,4,6,5
export B12X_PCIE_DMA_TWIN_PAIRS=0:7,1:4,2:6,3:5
export B12X_PCIE_DMA_FP8=i4_ring
export B12X_PCIE_DMA_FUSED_WAIT=0
export B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES=1048576
export B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES=0

./target/release/flare run ./cores/ds41-sm89-champ/model.safetensors \
  --offline --verify-weights \
  --config ./flare-sm89.toml \
  --publisher-keys ./publisher.json \
  --trust-store ./trust.toml \
  --gpus 0,1,2,3,4,5,6,7 \
  --host 127.0.0.1 --port 8000 --no-advertise \
  --model-alias DeepSeek-V4.1-Flash-1214=steering_scale=0.0 \
  --model-alias DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0 \
  --max-concurrency 32 \
  --memory-limit=-2GiB \
  --kv-cache-limit memory \
  --kv-cache-extend off \
  --scheduler-policy balanced \
  --embedding-table-storage ram \
  --mtp-draft-tokens 7 \
  --prefix-cache-memory 128GiB \
  --lossless-kv-compression off \
  --prefix-cache-disk ./kv-cache-sm89 \
  --prefix-cache-disk-limit 512GiB \
  --prefix-cache-drain-on-shutdown=on \
  --prefix-cache-max-age 168h \
  --bypass-performance-check
```

---

### 5B. 4× NVIDIA DGX Spark (`GB10 SM121 TP4`, Switched `200 GbE` RoCEv2)

#### Export (`rank0` + `rank1..3` join)
Ensure `vm.nr_hugepages=0` on all 4 nodes and set `RENDEZVOUS=<rank0-roce-ip>:29630`.

On **rank 0**:
```bash
python3 -m hyperflare_recipes.cli export ./weights/DeepSeek-V4.1-Flash-1214 \
  --config ./flare-sm121.toml \
  --ranks 4 \
  --rendezvous "${RENDEZVOUS}" \
  --gpus 0 \
  --image-concurrency 4 \
  --repo-id deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --max-concurrency 32 \
  --prefill-chunk-size 8192 \
  --mtp-draft-tokens 7 \
  --speculative-token-capacity 256 \
  --speculative-graph-budget 80 \
  --steering-sidecar ./weights/warmind-1214/warmind-1214-steering.safetensors \
  --expert-scale-compression csf \
  --mla-compute-mode bf16 \
  --draft-body-quantization mxfp4-shared \
  --draft-head-quantization mxfp4 \
  --markov-head-quantization fp8 \
  --global-kv-tap-checkpoint ./weights/localspark-stage1-canonical \
  --copy-drafting \
  --packed-prefill \
  --row-shard-prefill \
  --row-shard-attention \
  --vocabulary-parallel-sampling \
  --verbose
```

On **ranks 1, 2, 3** (`RANK=1|2|3`):
```bash
python3 -m hyperflare_recipes.cli join "${RENDEZVOUS}" \
  --config ./flare-sm121.toml \
  --rank "${RANK}" \
  --ranks 4 \
  --gpu 0
```

#### Serve (all 4 nodes with `--cap-add=IPC_LOCK --ulimit memlock=-1`)
```bash
./target/release/flare run ./cores-champ/.../model.safetensors \
  --offline --verify-weights \
  --config ./flare-sm121.toml \
  --publisher-keys ./publisher.json \
  --trust-store ./trust.toml \
  --ranks 4 --rank "${RANK}" --rendezvous "${RENDEZVOUS}" \
  --gpus 0 --roce-switch-only \
  --host 127.0.0.1 --port 8000 --no-advertise \
  --model-alias DeepSeek-V4.1-Flash-1214=steering_scale=0.0 \
  --model-alias DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0 \
  --max-concurrency 32 \
  --memory-limit=-8GiB \
  --kv-cache-limit memory \
  --kv-cache-extend off \
  --scheduler-policy balanced \
  --embedding-table-storage disk \
  --embedding-table-resident-scales \
  --embedding-table-cache-size 8GiB \
  --mtp-draft-tokens 7 \
  --mtp-adaptive-verification \
  --prefix-cache-memory 0 \
  --lossless-kv-compression off \
  --prefix-cache-disk ./kv-cache-sm121 \
  --prefix-cache-disk-limit 192GiB \
  --prefix-cache-drain-on-shutdown=on \
  --bypass-performance-check
```

---

## 6. Post-Build Verification Checklist

1. **Contract & graph inspection:**
   ```bash
   ./target/release/flare inspect --all \
     --publisher-keys ./publisher.json --trust-store ./trust.toml \
     ./cores/ds41-sm89-champ/model.safetensors
   ```
   Confirm:
   - `copy-speculative1x{16,32,64}` report `copy_only: true`, `stochastic_exact: true`.
   - All neural speculative graphs (`W=1..8`) report `copy_only: false`, `stochastic_exact: false`.
   - Vision slots active (`4`, zero `VISION=auto serves text only` log lines).
   - Kernel stack size `<= 128 B` (SM89) / `<= 32 B` (SM121), `VmSwap == 0 kB`.
2. **API smoke checks (always use `stream: true` for chat generation):**
   - `GET /health` -> `{"status":"ok"}` and `GET /v1/models` lists both aliases (`input_modalities: ["text", "image"]`).
   - Verify all 5 `reasoning_effort` levels (`none`, `low`, `high`, `xhigh`, `max`): `none` emits `0` reasoning tokens, and reasoning scales cleanly across `low`..`max`.
   - Verify prefix cache reuse (`usage.prompt_tokens_details.cached_tokens > 95%` on Turn 2) and strict `0%` cross-alias bleed (`Stock` -> `Uncensored`).
   - Verify streaming OpenAI `tool_calls` (`finish_reason: "tool_calls"` + valid JSON arguments) and multimodal image input.

---

## 7. Measured Headline Results (`thinking` / `high` / `T=1.0`, Vision ON)

| Metric | **8× RTX 4090 D 48 GB (`SM89 TP8`)** | **4× DGX Spark GB10 (`SM121 TP4`)** |
|---|---|---|
| **Cold Prefill (`16k / 128k / 300k` Code)** | `31.6k / 43.1k / 43.0k tok/s` | `10.2k / 11.6k / 11.5k tok/s` (`+15.7%..+109%` vs baseline) |
| **Warm `300k` Prefill (`+4k / +16k` Δ)** | `15.7k (+7.9%) / 29.9k (+7.7%) tok/s` | `6.1k (+26.6%) / 9.6k (+29.4%) tok/s` |
| **Packed Burst Prefill (Item 5c)** | `15,394 tok/s` (`w1024 C=16`) | `7,711 tok/s` (`w512 C=8`) |
| **`300k` Cold-Restart NVMe Reload** | **`711.7 ms`** (`99.9993%`, `0` CRC) | **`919.4 ms`** (`4.23×` faster, `0` CRC) + `75.1 tok/s` post-reload `GlobalKVTap` |
| **Decode `300k` Code (`C=1 / C=4 / C=8`)** | `376.7 (+4k) / 418.1 (+16k)` · `873.4` (`C=4`) · **`1,166.6 (+4k)` / `1,178.6` srv (`1,230.9` act, `+16k` `C=8`)** | `88.4 (+4k) / 90.4 (+16k)` · `167.6` (`C=4`) · **`235.7` srv / `245.7` act (`31.0/req`, `+4k` `C=8`)** |
| **Decode `300k` Prose (`C=1 / C=8`)** | `422.7 (+4k, +15.2%)` · `932.9` srv (`1,104.0` act, `C=8`) | `78.5 (+4k) / 90.5 (+16k, +15.4%)` · `196.3` srv (`222.8` act, `C=8`) |
| **Pure-Leviathan Copy-Drafting (`T=1.0`)** | **`2,086.9 tok/s`** (`exact_prediction` @ `W=64`, `0` CJK) | **`332.1` prompt (`1.79×`) / `546.9` greedy (`2048/2048` parity) / `550.8 tok/s` (`T=0.7`)** |
| **Secondary Synthetic `LIL` Ref (`512` tok)** | Code `532.8` (`3×` peak `638.6`) · Prose `355.7` | Code `3×` peak `108.4` · `C=4` `212.4` · `C=8` `264.4` |
| **Live KV Capacity** | **`4,587,520` GPU** (`15× 300k`) + **`112–113.6 GiB` HugeTLB RAM** + **`512 GiB` NVMe** | **`24.77–24.96M` UMA GPU** (`83× 300k`) + **`768 GiB` NVMe L3** + `512.01 B/read` Disk Engram |
| **Quality / KLD / Hygiene** | KLD `r2` `0.00919` prefix PASS · `22/24` quality (`4/4` causal) · `48/48` Vision + `8/8` Tools · `VmSwap=0` · `+0` Xids | `MAL 2.481 / 2.473` (`+11.7%`) · `0/0` bidirectional iso · `48/48` Vision + `8/8` Tools · `18/18` cells `0` CJK · `VmSwap=0 B` all 4 ranks · `+0` Xids |

*(Note on zero-tax offload verification: On both Championship builds, physical eviction/CRC counters were `0` and `16k` Code step time shifted by `+0.003 ms/round` (`+0.041%`) on SM89, while single-draw `T=1.0` token throughput fell just outside the strict `2%` automated gate [`0.9703×` SM89 native, `0.9713×` SM121 native vs. `1.069×` PASS on SM121 `withdisk`]. Multi-draw fixed-seed / `T=0` step-time zero-tax verification remains an open follow-up.)*

---

## 8. Attribution & External Repository Inspirations

This release builds directly on upstream open-source work and community
research. Every external project whose algorithms, kernels, weights, or systems
techniques were integrated or adapted is credited below:

| External Project / Author | Repository / Checkpoint | Contributions Integrated or Adapted |
|---|---|---|
| **DeepSeek-AI** | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Base 275B/active-10B MoE weights, bundled 32-layer BF16 Vision encoder, bundled `DeepSeek-Dspark` MTP drafter, and chat template assets. |
| **NVIDIA HyperFlare Team** | [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) | Core Ignition export pipeline, Helios Rust serving runtime, Selene multi-tier prefix cache, Eos OS/storage primitives, and upstream PRs (`#1125`, `#1129`, `#1142`, `#1147`, `#1193`, `#1201`, `#1207`, `#1241`, `#1247`). |
| **Local Inference Lab & Contributors** | [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) & [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer) | Upstream `deepseek41` recipe, `b12x` SM89 & SM121 CUDA/Triton kernels (W4A8 MoE, Ring1D/Hier4x2 PCIe collectives, compressed sparse MLA), SM121 RoCE paced TMA L2 prefetch (`f81cedd2`), generalized packed prefill, and upstream PRs (`#547`, `#558`, `#559`, `#560`, `#571`, `#585`, `#609`, `#614`, `#617`, `#618`, `#620`, `#621`, `#622`). |
| **Bonelli Systems (Pico v2)** | [`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) | Lossless optimization inspirations ported across Items 1–5: sub-page `512 B` `O_DIRECT` + `5 ms` APST keepalive + `read_batch=8` + `mlock` Disk Engram; Cauchy-Schwarz CTA-masked Certified LM Head (`TensorCoreGemvKernel` + FP32 coarse MXFP8 TC-GEMV); export-time L3-MSE MXFP4 drafter (`mxfp4-shared`/`mxfp4`); coupled Gumbel-max noise & `CF_MLP` confidence head; 4-gram prompt-lookup & OpenAI `prediction` copy-drafting; 48-SM `FusedRouterTopK` and packed burst prefill (`B > 1` CED). |
| **Brandon M. Music / LocalSpark** *(compute donated by **Lambda Labs**)* | [`brandonmmusic-max/LocalSpark`](https://github.com/brandonmmusic-max/LocalSpark) & [`brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE`](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-LocalSpark-FLARE) | Stage-1 `GlobalKVTap` cross-attention bridge into frozen target Layer-20 MLA KV cache + distilled MTP backbone (`--global-kv-tap-checkpoint`), inspired by NVIDIA NVLabs SoloSpec and distilled on 8× H100 SXM5 compute donated by Lambda Labs. |
| **`jcartu`** | [`jcartu/WARMIND-1214-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar) | `flare-runtime-steering-v1` subspace steering sidecar enabling zero-bleed dual-alias Stock (`0.0`) + Uncensored (`1.0`) serving from a single core. |
| **`aikitoria`** | [`aikitoria/open-gpu-kernel-modules`](https://github.com/aikitoria/open-gpu-kernel-modules) | `2 MiB MAP_HUGETLB` compound-page `cudaHostRegister` (`nv_get_compound_order`) fast path for high-capacity host RAM Engram & KV slabs. |
| **Speculative Decoding Foundations** | Leviathan et al. (2023); Sun et al. (2024) *Block Verification* | Mathematical basis for decoupling exact `POINT_MASS_PROPOSAL=True` Leviathan copy-only `T > 0` verification (`W=16/32/64`) with 5-word FP32 target-supported recovery from Coupled Gumbel. |
