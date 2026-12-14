# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gated sparse MLA over globally selected interleaved FP8 latent records."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from b12x.attention import dense_mla
from b12x.preparation import make_fixed_contract
try:
    from b12x.comm.peer_record_gather import posted_dedup_stage_records, prepare_posted_kernels
except ImportError:
    posted_dedup_stage_records = None
    prepare_posted_kernels = None

from hyperflare_recipes.components.collectives import ConcurrentAllGather, PreparedAllGather
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter
from hyperflare_recipes.components.dense_mla import PreparedDenseMLA
from hyperflare_recipes.components.peer_record_gather import PreparedPeerRecordGather
from hyperflare_recipes.components.interleaved_history import PreparedInterleavedHistory
from hyperflare_recipes.components.prefill_record_stage import PreparedPrefillRecordStage
from hyperflare_recipes.components.published_candidates import (
    _posted_program_key,
    declare_posted_plan,
    ensure_posted_kernels_prepared,
    validate_rank_arg,
)
from hyperflare_recipes.recipes.kimi3.attention import (
    FP8,
    MLAProjectionOutput,
    PreparedMLAProjection,
    quantize_absorbed_with_rope,
)
from hyperflare_recipes.recipes.kimi3.dcp import ContextShards

from .dcp import RECORD_BYTES, TOPK, selection_slots, write_records
from .indexer import PreparedDSAIndexer, SharedBuffers
from ignition.preparation.tuning import register_finalizer


class _AttentionStage(NamedTuple):
    quantized: torch.Tensor | None
    gathered: torch.Tensor | None
    partial: torch.Tensor | None
    lse: torch.Tensor | None
    selected: torch.Tensor | None
    selected_scores: torch.Tensor | None
    owners: torch.Tensor
    slots: torch.Tensor
    counts: torch.Tensor
    index: tuple | None


class _AttentionResult(NamedTuple):
    output: torch.Tensor
    projected: MLAProjectionOutput
    attended: torch.Tensor
    last_stage: _AttentionStage


def _record_slab_layout(mode, metadata, bounds, context, *, history, chronological):
    reuse = mode == "prefill" and history is None and metadata.starts.numel() == 1 and len(bounds) > 1
    selected = max(end - start for start, end in bounds) * TOPK
    prefix = context.prefill_prefix_records if reuse and chronological else 0
    return reuse, max(selected, prefix)


def _record_pages(visible_end, capacity, logical_ids, selected_pages):
    # The stage kernel writes by logical position through the inclusive
    # capacity limit and by row and selection index for longer prefixes.
    return torch.where(visible_end <= capacity, logical_ids.clamp_min(0), selected_pages)


_DEDUP_STAGE_KERNELS = (
    "dedup_begin",
    "dedup_claim_and_prefix_pages",
    "dedup_count_blocks",
    "dedup_scan_and_check_overflow",
    "dedup_reclaim_on_reset",
    "dedup_bucket_count_owners",
    "dedup_scan_owner_offsets",
    "dedup_commit_bucketed_tokens",
    "dedup_remap_pages",
    "posted_stage_records",
)


@dataclass(frozen=True, kw_only=True)
class PostedDedupPlan:
    """Fixed-contract query metadata for posted cross-slice dedup record staging."""

    world: int
    page_size: int
    slab_rows: int
    max_rows: int
    max_kv_tokens: int
    stage_chunk_records: int
    program_key: str = ""

    def __post_init__(self):
        if not self.program_key:
            object.__setattr__(self, "program_key", _posted_program_key())


_DEDUP_CONTRACT = make_fixed_contract(
    component_id="flare.posted_dedup_stage",
    query_type=PostedDedupPlan,
    backend="posted",
)


class _PostedDedupStage:
    """Posted-write prefix and cross-slice deduplicating prefill stage."""

    def __init__(self, cache, *, peer_bases, rank, world, page_size, slab_rows,
                 max_rows, max_kv_tokens, layout, dedup_buffers=None, skip_prepare=False,
                 stage=None, expected_rank=None, session=None, name=None):
        del skip_prepare
        if posted_dedup_stage_records is None:
            raise RuntimeError("b12x posted dedup stage is unavailable in installed flashinfer")
        self.cache = cache
        self.peer_bases = peer_bases
        self.rank = validate_rank_arg(rank, int(world), cache.device, expected_rank=expected_rank)
        self.page_size = int(page_size)
        self.slab_rows = int(slab_rows)
        self.layout = layout
        self.stage = stage
        num_blocks = (max_rows * TOPK + 511) // 512
        # Dedup state spans graph capture and replay; never back it by a declaration arena.
        if dedup_buffers is None or "__arena__" in dedup_buffers.values:
            dedup_buffers = SharedBuffers({}, cache.device, prefix="dsa_dedup.")
        self.cache_map = dedup_buffers.buffer("cache_map", (max_kv_tokens,), torch.int64)
        self.winner_pos = dedup_buffers.buffer("winner_pos", (max_kv_tokens,), torch.int64)
        self.dedup_ctrl = dedup_buffers.buffer("ctrl", (64,), torch.int32)
        self.block_counts = dedup_buffers.buffer("block_counts", (num_blocks,), torch.int32)
        self.block_owner_counts = dedup_buffers.buffer("block_owner_counts", (num_blocks * world,), torch.int32)
        self.new_tokens = dedup_buffers.buffer("new_tokens", (max_rows * TOPK,), torch.int32)
        self.declared_pages = dedup_buffers.buffer("declared_pages", (max_rows, TOPK), torch.int32)
        self._standalone_states = {}
        program_key = _posted_program_key()
        stage_chunk = int(getattr(layout, "record_stage_chunk_records", 0))
        query = PostedDedupPlan(
            world=int(world),
            page_size=self.page_size,
            slab_rows=self.slab_rows,
            max_rows=int(max_rows),
            max_kv_tokens=int(max_kv_tokens),
            stage_chunk_records=stage_chunk,
            program_key=program_key,
        )
        self.posted_plan = declare_posted_plan(
            contract=_DEDUP_CONTRACT,
            query=query,
            invocation={
                "world": int(world),
                "page_size": self.page_size,
                "slab_rows": self.slab_rows,
                "max_rows": int(max_rows),
                "max_kv_tokens": int(max_kv_tokens),
                "stage_chunk_records": stage_chunk,
                "program_key": program_key,
            },
            device=cache.device,
            required_kernels=_DEDUP_STAGE_KERNELS,
            session=session,
            name=name,
            prepare_fn=lambda dev: prepare_posted_kernels(dev),
        )

    def __call__(self, table, visible_end, tokens, counts, record_slab, out_pages, *, first, dependencies=()):
        ensure_posted_kernels_prepared(
            self.posted_plan,
            self._standalone_states,
            self.cache,
            record_slab,
            required_kernels=_DEDUP_STAGE_KERNELS,
            prepare_fn=lambda dev: prepare_posted_kernels(dev),
        )
        posted_dedup_stage_records(
            self.cache,
            table,
            tokens,
            counts,
            visible_end,
            record_slab,
            out_pages,
            self.peer_bases,
            dedup_ctrl=self.dedup_ctrl,
            cache_map=self.cache_map,
            winner_pos=self.winner_pos,
            block_counts=self.block_counts,
            block_owner_counts=self.block_owner_counts,
            new_tokens=self.new_tokens,
            rank=self.rank,
            layout=self.layout,
            page_size=self.page_size,
            capacity=self.slab_rows,
            first=first,
            record_bytes=RECORD_BYTES,
            stage=self.stage,
            dependencies=dependencies,
        )
        return record_slab, out_pages


class PreparedDSA(PreparedMLAProjection):
    """Kimi latent projections with per-token global top-2048 sparse attention.

    Decode and verification gather absorbed query heads and combine local selected-record
    partials by their LSE. Single-request prefill keeps local heads and reuses staged
    logical records whenever its visible history fits in the attention workspace.
    """

    def __init__(self, weights, source, metadata, cache, *, index_cache, eps, mode, session, name, workspace,
                 buffers, latents=None, coordinator=None, context=None, peers=None, chunk_rows=None):
        if mode not in ("decode", "verify", "prefill"):
            raise ValueError("Kimi K3.1 sparse attention requires decode, verify, or prefill")
        super().__init__(weights, source, metadata, cache, eps=eps, mode=mode, session=session, name=name,
            workspace=workspace, buffers=buffers, latents=latents, coordinator=coordinator,
            context=context, peers=peers, chunk_rows=chunk_rows)
        self.shards = ContextShards() if context is None else context.shards
        if self.shards.world not in (4, 8, 16):
            raise ValueError("Kimi K3.1 sparse attention requires DCP4, DCP8, or DCP16 context ranks")
        if index_cache.shape[0] != 2 * cache.shape[0]:
            raise ValueError("Kimi sparse index cache requires two 64-record subpages per latent page")
        self.indexer = PreparedDSAIndexer(weights, source, self.query_norm, metadata, index_cache, self.shards,
            context=context, eps=eps, mode=mode, session=session, name=name + ".index", workspace=workspace,
            buffers=buffers.setdefault("index", {}), latent_cache=cache)
        self.slots = self.buffer("cache_slots", dtype=torch.int64)
        self.mode = mode
        self.chronological = source.is_cuda and torch.cuda.get_device_capability(source.device) == (8, 9)
        self.history = None
        if mode == "prefill" and source.shape[0] >= 2560:
            if context.staging is None or context.staged_records is None or metadata.starts.numel() != 1:
                raise ValueError("large sparse prefill requires fixed staging for one request's history")
            history_storage = SharedBuffers(buffers.setdefault("history", {}), source.device)
            self.history_end = history_storage.buffer("end", (1,), torch.int64)
            self.history_records = context.staged_records
            self.history = PreparedInterleavedHistory(cache, metadata.page_table[0], self.history_end,
                self.shards.index, context.staging.tensor.view(-1, RECORD_BYTES), context.staging.addresses,
                self.history_records, context.stage_signals, runtime=context.stage_runtime,
                session=session, coordinator=coordinator, name=name + ".history")
        self.reuse_records, self.slab_rows = _record_slab_layout(
            mode, metadata, self.indexer.bounds, context, history=self.history, chronological=self.chronological)
        self.parts = {}
        storage = SharedBuffers(buffers.setdefault("selected_attention", {}), source.device)
        heads = self.absorbed.shape[1]
        common = dict(device=source.device, kv_dtype=FP8, page_size=1, use_cuda_graph=True,
                      partial_dtype=torch.float32)
        constants = context.attention_constants
        cache_records = cache.view(-1, 1, RECORD_BYTES)
        for start, end in self.indexer.bounds:
            rows = end - start
            if rows in self.parts:
                continue
            selector = None if self.indexer.sharded is not None else self.indexer.selections[rows]
            owners = storage.buffer("owners", (rows, TOPK), torch.int32)
            slots = storage.buffer("slots", (rows, TOPK), torch.int32)
            counts = storage.buffer("counts", (rows,), torch.int32)
            starts, pages = constants.starts[:rows + 1], constants.pages[:rows]
            part = dict(selector=selector, owners=owners, slots=slots, counts=counts, starts=starts, pages=pages)
            tuning = getattr(context, "selection_tuning", None)
            if (mode in ("decode", "verify") and 1 <= rows <= 64 and self.shards.world in (4, 8, 16)
                    and not self.chronological and tuning is not None and selector is not None
                    and tuning.supports_local_slots_rows(rows)):
                from .local_slots import PreparedLocalSlots

                choice = PreparedLocalSlots(selector.local, selector.scores, metadata.positions[start:end],
                    metadata.token_page_table[start:end], owners, slots, counts, cache_pages=cache.shape[0],
                    context=context, session=session, name=name + ".local_slots")
                tuning.register_slots(choice, selector.merge)
                part["local_slots"] = choice
            if mode == "prefill":
                if peers is None or peers.shape != (self.shards.world,):
                    raise ValueError("Kimi sparse prefill requires every rank's latent-cache address")
                if self.reuse_records:
                    declared = storage.buffer("record_slab", (self.slab_rows, RECORD_BYTES), FP8)
                    published = None if context is None else getattr(context, "published_candidates", None)
                    pub_layout = None if published is None else getattr(published, "layout", None)
                    max_bound_rows = max(b_end - b_start for b_start, b_end in self.indexer.bounds)
                    max_kv_tokens = max(
                        self.slab_rows,
                        metadata.page_table.shape[1] * cache.shape[1] * self.shards.world,
                    )
                    use_posted_dedup = (
                        self.chronological
                        and cache.is_cuda
                        and posted_dedup_stage_records is not None
                        and pub_layout is not None
                        and max_kv_tokens <= 4_194_304
                        and max_bound_rows * TOPK <= self.slab_rows
                    )
                    if use_posted_dedup:
                        persistent_values = getattr(published, "_dedup_state_buffers", None)
                        if persistent_values is None:
                            persistent_values = {}
                            try:
                                published._dedup_state_buffers = persistent_values
                            except AttributeError:
                                pass
                        dedup_buffers = SharedBuffers(persistent_values, cache.device, prefix="dsa_dedup.")
                        published_rank = getattr(published, "rank", None)
                        if published_rank is not None and int(published_rank) != int(self.shards.rank):
                            raise ValueError(
                                f"Published storage rank={int(published_rank)} does not match shard rank={int(self.shards.rank)}"
                            )
                        expected_rank = self.shards.rank if published_rank is None else published_rank
                        part["posted_stage"] = _PostedDedupStage(
                            cache,
                            peer_bases=published.pages.addresses,
                            rank=self.shards.index,
                            world=self.shards.world,
                            page_size=cache.shape[1],
                            slab_rows=self.slab_rows,
                            max_rows=max_bound_rows,
                            max_kv_tokens=max_kv_tokens,
                            layout=pub_layout,
                            dedup_buffers=dedup_buffers,
                            stage=published.pages.tensor,
                            expected_rank=expected_rank,
                            session=session,
                            name=f"{name}.posted_stage{start}",
                        )
                        declared_pages = part["posted_stage"].declared_pages[:rows]
                    else:
                        part["stage"] = PreparedPrefillRecordStage(peers, cache, metadata.page_table[0], owners,
                            slots, counts, declared, session=session, name=f"{name}.stage{start}")
                        declared_pages = pages
                    record_view = declared.view(-1, 1, RECORD_BYTES)
                elif self.history is not None:
                    # Interleaved history already materializes every visible record in local HBM;
                    # attend directly through the global slot page table without gathering copies.
                    record_view = self.history_records.view(-1, 1, RECORD_BYTES)
                    declared_pages = slots
                else:
                    selected = storage.buffer("records", (rows, TOPK, RECORD_BYTES), FP8)
                    part["gather"] = PreparedPeerRecordGather(
                        peers, owners, slots, counts, selected,
                        peer_records=cache.shape[0] * cache.shape[1],
                        session=session, name=f"{name}.records{start}")
                    record_view = selected.view(-1, 1, RECORD_BYTES)
                    declared_pages = pages
                caps = dense_mla.Caps(mode="decode", q_dtype=torch.bfloat16, num_q_heads=heads,
                    max_total_q=rows, max_batch=rows, max_cache_tokens=TOPK, max_page_table_width=TOPK,
                    num_cache_pages=record_view.shape[0], **common)
                part["attention"] = PreparedDenseMLA(self.absorbed[start:end], record_view,
                    self.attended[start:end], declared_pages, counts, starts, caps=caps, scale=192 ** -.5,
                    session=session, name=f"{name}.attention{start}", workspace=workspace,
                    kv_scale=constants.scale, q_scale=constants.scale)
            else:
                total = heads * self.shards.world
                quantized = storage.buffer("query", (rows, heads, RECORD_BYTES), FP8)
                gathered = storage.buffer("gathered_query", (rows, total, RECORD_BYTES), FP8)
                partial = storage.buffer("partial", (rows, total, 512), torch.bfloat16)
                lse = storage.buffer("lse", (rows, total), torch.float32)
                part.update(quantized=quantized, gathered=gathered, partial=partial, lse=lse)
                part["gather"] = PreparedAllGather(quantized.view(rows, -1), gathered.view(rows, -1),
                    runtime=context.heads, session=session, coordinator=context.coordinator,
                    name=name + ".gather_heads")
                caps = dense_mla.Caps(mode="decode", q_dtype=FP8, num_q_heads=total,
                    max_total_q=rows, max_batch=rows, max_cache_tokens=TOPK, max_page_table_width=TOPK,
                    num_cache_pages=cache.shape[0] * cache.shape[1], **common)
                part["attention"] = PreparedDenseMLA(gathered, cache_records, partial,
                    slots, counts, starts, caps=caps, scale=192 ** -.5, session=session,
                    name=name + ".attention", workspace=workspace, lse=lse,
                    kv_scale=constants.scale, q_scale=constants.scale)
                lse_threads = 128 if self.shards.world in (4, 8) else 512
                lse_blocks = 64 if self.shards.world in (4, 8) else 8
                part["combine"] = PreparedLseReduceScatter(partial, lse, self.attended,
                    runtime=context.heads, session=session, coordinator=context.coordinator, name=name + ".combine",
                    threads=lse_threads, block_limit=lse_blocks)
            self.parts[rows] = part
        self.query_overlap = None
        if mode in ("decode", "verify") and len(self.parts) == 1 and workspace is not None and workspace.overlap:
            part, = self.parts.values()
            q_rows = self.absorbed.shape[0]
            # Both candidate transports consume the joined query before reusing the channel.
            part["gather"].dependencies.append(cache)
            part["selector"].merge.dependencies.append(part["gather"].output)
            send = storage.buffer("query_send", (q_rows, heads * RECORD_BYTES), FP8)
            self.query_overlap = ConcurrentAllGather(part["gather"], workspace=workspace, session=session,
                                                     parallel_plans=self.indexer.local_plans, send_buffer=send)

        self.functional(session=session)
        if self.history is not None:
            self.history.functional()
        for part in self.parts.values():
            if "gather" in part:
                part["gather"].functional(session=session)
            if mode == "prefill":
                part["attention"].functional(session=session, cache=None)
            else:
                part["attention"].functional(session=session)
                part["combine"].functional(session=session)
        if self.query_overlap is not None:
            self.query_overlap.functional(session=session)
        register_finalizer(session, self._release_dsa_examples)

    def _release_dsa_examples(self):
        self.slots = self.history_end = self.history_records = None
        for part in self.parts.values():
            for name in ("owners", "slots", "counts", "quantized", "gathered", "partial", "lse"):
                part.pop(name, None)

    def __call__(self, source, metadata=None, *, shared_index=None):
        return self._run(source, metadata, shared_index=shared_index, observe_selection=False).output

    def run_core(self, source, local, metadata, *, shared_index=None):
        """Run latent gather, sparse selection, and MLA core without the output projection."""
        result = self._run(source, metadata, shared_index=shared_index, observe_selection=False,
                           local=local, run_finish=False)
        return result.attended, result.projected.gate

    def _run(self, source, metadata, *, shared_index=None, observe_selection=True, local=None, run_finish=True):
        """Keep the full selected-ID list when a caller observes the sparse-attention stages."""
        if metadata is None:
            raise ValueError("sparse MLA execution requires invocation metadata")
        fuse_quant = self.mode != "prefill" and not observe_selection
        projected = (self.project(source, metadata, skip_tail_copy=fuse_quant) if local is None
                     else self.project_from_local(local, metadata, skip_tail_copy=fuse_quant))
        slots = (self.shards.token_slots(metadata.positions, metadata.token_page_table)
                 if shared_index is None else shared_index.slots)
        write_records(projected.latent, slots, self.cache.view(-1, RECORD_BYTES))
        pending = None
        if self.query_overlap is not None:
            quantized = (quantize_absorbed_with_rope(projected.absorbed, projected.rope)
                         if projected.rope is not None
                         else projected.absorbed.float().clamp(-448., 448.).to(FP8))
            pending = self.query_overlap.start(quantized.view(source.shape[0], -1), dependencies=(self.cache,))
        fuse_raw_weights = self.mode != "prefill" and not observe_selection and self.indexer.sharded is None
        query, weights = (self.indexer.project(source, projected.query_norm, metadata,
                                               scale_weights=not fuse_raw_weights)
                          if shared_index is None else
                          self.indexer.project(source, projected.query_norm, metadata, slots=slots,
                                               scale_weights=not fuse_raw_weights))
        selected_all = None if self.indexer.sharded is None else self.indexer.sharded(query, weights, metadata)
        history = None
        if self.history is not None or self.reuse_records:
            visible_end = (metadata.starts + metadata.lengths) * (metadata.lengths > 0)
        if self.history is not None:
            history = self.history(metadata.page_table[0], visible_end)
        if self.reuse_records:
            record_slab = torch.empty((self.slab_rows, RECORD_BYTES), dtype=FP8, device=source.device)
        single_bound = len(self.indexer.bounds) == 1
        attended = None if single_bound else torch.empty(
            (source.shape[0], self.heads, 512), dtype=source.dtype, device=source.device)
        for start, end in self.indexer.bounds:
            rows = end - start
            part = self.parts[rows]
            positions, tables = metadata.positions[start:end], metadata.token_page_table[start:end]
            gathered = partial = lse = index = selected_scores = None
            if self.mode == "prefill":
                quantized = None
            direct = part.get("local_slots")
            if direct is not None and direct.enabled and not observe_selection:
                ids, scores, *_ = part["selector"].score_local(query[start:end], weights[start:end],
                    positions, tables, shared_index=shared_index, raw_weights=fuse_raw_weights)
                if pending is not None:
                    gathered = self.query_overlap.finish(pending, scores)
                owners, slots, counts = direct(ids, scores, positions, tables,
                    dependencies=(self.cache,) if gathered is None else (self.cache, gathered))
                selected = None
            elif selected_all is not None:
                selected = selected_all[start:end]
            else:
                selector = part["selector"]
                index = (selector.prepare_local_result(query[start:end], weights[start:end], positions, tables,
                                                       raw_weights=fuse_raw_weights)
                         if shared_index is None else
                         selector.prepare_local_result(query[start:end], weights[start:end], positions, tables,
                                                       shared_index=shared_index, raw_weights=fuse_raw_weights))
                packed = index[0]
                if pending is not None:
                    gathered = self.query_overlap.finish(pending, packed)
                selected, selected_scores = selector.exchange_result(packed, positions,
                    dependencies=() if gathered is None else (gathered,))
            if selected is not None:
                owners = torch.empty((rows, TOPK), dtype=torch.int32, device=source.device)
                slots = torch.empty_like(owners)
                counts = torch.empty((rows,), dtype=torch.int32, device=source.device)
                selection_slots(selected, positions, tables, owners, slots, counts, self.shards,
                    self.cache.shape[0], local=self.mode != "prefill", global_records=history is not None,
                    logical_ids=self.reuse_records, chronological=self.chronological,
                    dense_prefix=self.chronological)
            if self.mode == "prefill":
                attention_deps = ()
                if self.reuse_records:
                    posted = part.get("posted_stage")
                    if posted is not None:
                        pages = posted.declared_pages[:rows]
                        records, pages = posted(
                            metadata.page_table[0], visible_end, owners, counts, record_slab, pages,
                            first=start == 0, dependencies=(self.cache,),
                        )
                    else:
                        records = part["stage"](metadata.page_table[0], visible_end, owners, slots, counts,
                                                record_slab, first=start == 0)
                        pages = _record_pages(visible_end, self.slab_rows, owners, part["pages"])
                elif history is not None:
                    records = history
                    pages = slots.clamp_min(0)
                    attention_deps = (self.history.completed,)
                else:
                    records = part["gather"](owners, slots, counts)
                    pages = part["pages"]
                output = part["attention"](projected.absorbed[start:end],
                    cache=records.view(-1, 1, RECORD_BYTES), page_table=pages,
                    lengths=counts, starts=part["starts"], dependencies=attention_deps)
            else:
                if gathered is None:
                    quantized = (quantize_absorbed_with_rope(projected.absorbed[start:end], projected.rope[start:end])
                                 if projected.rope is not None
                                 else projected.absorbed[start:end].float().clamp(-448., 448.).to(FP8))
                    gathered = part["gather"](quantized.view(rows, -1), dependencies=(self.cache,))
                partial, lse = part["attention"](gathered.view(rows, self.heads * self.shards.world, RECORD_BYTES),
                    page_table=slots, lengths=counts, starts=part["starts"])
                output = part["combine"](partial, lse)
            if single_bound:
                attended = output
            else:
                attended[start:end].copy_(output)
        if self.reuse_records:
            # Observation consumers receive the owner rank for every compacted physical slot.
            owners = torch.where(owners >= 0, owners % self.shards.world, -1)
        last_stage = _AttentionStage(quantized, gathered, partial, lse, selected,
            selected_scores, owners, slots, counts, index)
        output = self.finish(attended, projected) if run_finish else None
        return _AttentionResult(output, projected, attended, last_stage)
