# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen target verification and shared DFlash2 proposals."""

from hyperflare_recipes.components.dflash2_preparation import DFlash2Preparation
from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords

from .config import PAGE_TOKENS
from .decoder import PreparedDecoder


class SpeculativePreparation(DFlash2Preparation):
    def __init__(self, weights, pool, requests, inputs, scratch, *, completion, frame, sequence,
                 session, workspace, verification_width=8, study_width=None,
                 row_buckets=None, trellis_cache=None, trellis_workspace=None,
                 valid_vocabulary=None, runtime=None, vocabulary_runtime=None,
                 coordinator=None, gather_runtime=None, result_runtime=None,
                 shortlist_runtime=None):
        width = verification_width if study_width is None else study_width
        self.records = GDNLayerRecords.allocate(
            (i for i, kind in enumerate(weights.config.layers) if kind == "linear_attention"),
            requests.capacity,
            pool.backing.device,
            key_heads=weights.config.text.get("linear_num_key_heads", 16),
            value_heads=weights.config.text.get("linear_num_value_heads", 48),
            width=width,
        )

        def decoder(weights, tables, scratch, metadata, pool, *, runtime, **kwargs):
            return PreparedDecoder(
                weights,
                scratch,
                metadata,
                pool,
                records=self.records,
                runtime=runtime,
                row_buckets=row_buckets,
                trellis_cache=trellis_cache,
                trellis_workspace=trellis_workspace,
                **kwargs,
            )

        super().__init__(weights, pool, requests, inputs, scratch, decoder=decoder,
            embedding=weights.tree.embed_tokens.weight,
            head=weights.head if weights.draft_head is None else weights.draft_head,
            page_tokens=PAGE_TOKENS, completion=completion, frame=frame, sequence=sequence,
            session=session, workspace=workspace,
            verification_width=verification_width, study_width=study_width,
            runtime=runtime, vocabulary_runtime=vocabulary_runtime, coordinator=coordinator,
            gather_runtime=gather_runtime, result_runtime=result_runtime,
            shortlist_runtime=shortlist_runtime, valid_vocabulary=valid_vocabulary,
            head_activation_mode="auto",
            block_proposal_broadcast=True, shortlist_only=True,
        )

    def release_examples(self):
        super().release_examples()
        self.records = None
