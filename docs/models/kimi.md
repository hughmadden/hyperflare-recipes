# Kimi K3 and K3.1 Pro recipes

The original K3 and K3.1 Pro checkpoints are 93-layer decoders combining
KDA, latent attention, AttnRes, latent SiTU MXFP4 experts (compressed CSF
scales during loading), and the MoonViT vision encoder (65,536 patches per active feature window, multi-window chunked
prefill). Both bundle project-code segmented XTML templates
(`hyperflare_recipes/recipes/{kimi3,kimi31}/assets/chat_template.jinja`) with
reasoning always enabled and effort defaulting to `max` (`low`, `high`, `max`).
On Linux 16-rank exports, set `ulimit -Sn 65536` in the export shell.

## `kimi3` (`kimi-k3-mxfp4-csf`, `kimi-k3`, `kimi-k3-dspark`)

- **Checkpoints (TP16, 1,048,576-token context, 128-token pages,
  `SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1)`):**
  - `kimi-k3-mxfp4-csf`: local `/data/models/Kimi-K3-MXFP4-CSF` (1,388.6 GiB
    stored / 1,396.0 GiB device).
  - `kimi-k3`: `moonshotai/Kimi-K3@2496450e` (1,453.7 GiB stored / 1,396.0 GiB
    device; compresses native MXFP4 block scales at load).
  - `kimi-k3-dspark`: local `/data/kimi-k3-dspark` (embedded `dspark/` draft).
- **Speculation:** `RedHatAI/Kimi-K3-speculator.dspark@38a88101` (or embedded
  `dspark/`), 5 causal Qwen3 layers with 2,048-token BF16 KV windows tapping
  AttnRes mixtures before layers 24/48/72/88/92, defaulting to 7 drafts (128-row
  packed cap, 64-graph budget, adaptive verification without the draft's
  confidence head).
- **Flags (`Kimi3Parameters`):** `--online-mxfp8` converts KDA inputs/gates/out,
  MLA latent/gate/Q/O, shared experts, MoE latent up/down, and DSpark
  context/attention/MLP projections (keeping BF16 activations and retaining
  checkpoint precision for batched K/V, routers, dense layer 0, embeddings,
  vocab head, and MoonViT). Also accepts `--enable-offload`,
  `--row-shard-prefill`, `--expert-scale-compression`, `--no-context-parallel`,
  `--no-stream-overlap`, and `--native-dense-activations`.

## `kimi31` (`kimi-k3.1-pro`)

- **Checkpoint and topology:** `moonshotai/Kimi-K3.1-Pro@d9e99b07` (1,454.0 GiB
  stored / 1,401.9 GiB device, TP8 or TP16 on one host, 1,048,576-token context,
  128-token local pages = 2,048 global tokens at DCP16,
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1)`). Combines 69 KDA
  and 24 sparse latent-attention layers (unrotated index Q/K with `rms_norm_eps=1e-5`,
  power-of-two query scales, `max(absmax, 1e-4)/448` FP32 key scales). Supports
  `ignition bench kimi-k3.1-pro`.
- **Context parallelism and sparse candidate exchange:** Supports hybrid
  decode context parallelism (`--dcp-size 4|8|16`). With compiled forwards,
  speculation, and `--autotune-effort default|audit`, single-request
  decode/verification benchmarks replicated vs owner-selected candidate
  exchanges (logged under `candidate_compositions`), and 4-row verification on
  DCP16 also benchmarks direct rank-local KV selection over PCIe when FlashInfer
  exposes an eligible channel. At `--prefill-chunk-size 4096`, prefill stages
  owner-encoded latent/index history locally (`576 MiB` latent + `132 MiB` index
  invocation-local tensors at 1M context), distributes index queries, and
  benchmarks peer-visible candidate folding (`2 MiB`/rank per 128-query slice)
  vs all-rank gather; `--prefill-chunk-size 2048` processes 128-query slices
  using a `144 MiB` selected-record workspace (`tests/recipes/test_kimi_prefill_histories.py`).
- **Online MXFP8 scopes:** `--online-mxfp8` converts only fused target KDA
  inputs by default (keeping sparse indexer BF16 even when enabled). Pass
  `--online-mxfp8-scope all` (with DFlash2 or GQA DSpark) to convert all
  eligible target and draft projections (attention, shared experts, MoE latents,
  draft QKV/context).
- **Speculative methods (all require 16 ranks):**
  - **Default (`Inferact/Kimi-K3.1-Pro-DSpark-preview@6a2ef20a`):** 5-layer
    causal full-context MLA tapping residual block sums after layers
    75/79/83/87/91 (interleaved YaRN factor 32, theta 1,000,000, explicit
    `attn_factor` canceling rotary gain to `1.0`), 1,152-byte BF16 latent
    records, rank-512 Markov head. Rejects `--draft-body-quantization` and
    `--draft-head-quantization`. Kimi K3's Red Hat draft is incompatible.
  - **`--speculative-method dspark` (`Inferact/Kimi-K3.1-Pro-DSpark@e4e6e626`):**
    5-layer GQA draft with 2,048-token sliding windows; supports
    `--draft-head-quantization nvfp4|mxfp8` and `--markov-head-quantization fp8`
    (replicates row-scaled transition matrix on each rank to avoid per-step
    vocab exchanges at concurrency 1).
  - **`--speculative-method dflash2` (`RadixArk/Kimi-K3.1-Dflash2-Preview@ea257b38`):**
    AttnRes feature taps, grouped block convolutions, block-causal MLA over an
    FP8 accepted-context ring; supports `--draft-body-quantization mxfp8`
    (independent of `--online-mxfp8`) and `--draft-head-quantization nvfp4|mxfp8`.
    Qualified at component/draft-body level (`tools/kimi31_draft_probe.py`);
    complete speculative rounds and serving remain open in
    [docs/TODO.txt](../TODO.txt).
- **Other flags:** `--enable-offload`, `--row-shard-prefill`,
  `--expert-scale-compression`, `--no-stream-overlap`,
  `--native-dense-activations`.

## K3.1 Pro EXLR8 on two groups of eight Ada GPUs

This recipe uses the K1.5 bundle described by
[kimi-fast](https://github.com/knapcio/kimi-fast). Its routed experts
use PMUL1X-F16 codes. The loader partitions whole 128-channel transform
units across eight ranks. Dense tensors retain their checkpoint byte
ranges. Both groups load the MoonViT tower and projector.

The first group runs the embedding and layers 0 through 47. The second
runs layers 48 through 92, the output head and the sampler. Each group
uses eight tensor-parallel ranks and shards the attention context eight
ways. The link carries the residual blocks and running sum in BF16.
The sender can reuse one buffer across prompt sizes because its readback
finishes before the next graph writes that buffer. A decode also receives
the token sampled by the final group for the same request slot.

Use the `sm89-kimi31-k1p5` branches of
[FlashInfer](https://github.com/hughmadden/flashinfer/tree/sm89-kimi31-k1p5)
and [Hyperflare Inference](https://github.com/hughmadden/hyperflare-inference/tree/sm89-kimi31-k1p5)
with this recipe. Build the native components against the same source
used to prepare the cores. The paired executor commits a single target
sample per slot. Use plain decoding for the two-group export.

### Prepare each range

Point `TARGET`, `VISION` and `DRAFT` to local checkpoint directories.

| Variable | Checkpoint and revision | Required content |
| --- | --- | --- |
| `TARGET` | `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5@d288406ea82891c593f8e69715c07fc46824b096` | Checksums, manifest, configuration, tokenizer assets, vocabulary, dense files and expert files for the selected range |
| `VISION` | `moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16` | Matching configuration and shards 95 and 96 |
| `DRAFT` | `firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5@bc80f50e01b19c61a1d625f1ebdaaadeab2e5920` | The final range checks the draft configuration and weights while preparing the snapshot. The export below leaves the draft inactive. |

Set `STAGE=front` on the first group and `STAGE=back` on the final group.
Choose an unused `SNAPSHOT` directory for each range. Keep the source directories
in place while using the snapshot. The converter writes indexed dense
tensors and links the expert, tokenizer and vision files. It verifies
the source hashes before creating the finished directory.

```sh
python -m hyperflare_recipes.recipes.kimi31.exlr8_snapshot \
  --stage "$STAGE" --target "$TARGET" --vision "$VISION" \
  --draft "$DRAFT" --output "$SNAPSHOT"
python -m hyperflare_recipes.cli export "$SNAPSHOT" \
  --repo-id "local/kimi31-k15-$STAGE" --gpus 0-7 --dcp-size 8 \
  --no-mtp --max-concurrency 32 --image-concurrency 1 \
  --prefill-chunk-size 2048 --autotune-effort off --compile-workers 12 --no-compile
```

### Check the pair

Inspect each signed core. Check the layer range, active slots, vision
features and graph capacities. Follow the
[two-group launch procedure](https://github.com/hughmadden/hyperflare-inference/blob/sm89-kimi31-k1p5/docs/layer-pipeline.md)
to exchange peer identities and start the listener before the HTTP
service. Set equal KV token limits on both groups. Each token occupies a
page position on both, so the smaller group limits the pair. This
configuration uses 1,024-token pages.

The two-group path has served text and image inputs on two sets of eight
48 GiB SM89 GPUs with 32 slots and a 2,048-token prefill chunk. Check
sampling and prefix reuse with a completed assistant turn before measuring
concurrent follow-ups. Compare cold numerical results at the same graph
sizes. Different chunk boundaries can change the scores.

### Sparse attention on long prompts

A paired SM89 EXLR8 export with eight context shards and a 2,048-token
prompt graph processes top-2,048 attention in slices of 128 queries.
For one chronological prompt, the rank can gather the visible history
once and reuse it across slices. The 180 MiB workspace holds up to
327,680 records of 576 bytes each. Beyond that capacity, each slice
gathers its selected records. This workspace does not extend the KV
cache or the model context.

The effective history capacity enters both the forward cache and the
continuation identity. Export both stages together and pin their
reciprocal identities. Preserve the previous pair for rollback.
A change in workspace size can affect how the graph allocator packs
other buffers. Inspect the exported memory map and measure free memory
with the vision tower resident before sizing the KV cache.

On two groups of eight 48 GiB SM89 GPUs, four cold starts compared
144 and 180 MiB in opposite orders with the same 32 slots and
4,194,304 device KV positions. With the larger workspace, mean time
to the first generated token fell from 300.5 to 243.2 seconds on
300,139 tokens and from 389.1 to 299.5 seconds on 340,137 tokens.
On both prompts the exports generated identical 64-token reasoning
sequences before reaching the output limit. These probes measured
latency to the first reasoning token. They do not establish answer
quality or a speedup beyond the workspace boundary.
