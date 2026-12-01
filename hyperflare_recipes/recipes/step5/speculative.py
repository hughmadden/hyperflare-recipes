# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Step-5 causal predictors bound to shared stochastic speculative rounds."""

from functools import partial

from hyperflare_recipes.components.causal_draft import PreparedCausalDraftRound

from .config import PAGE_TOKENS
from .decoder import PreparedDecoder
from .mtp import PreparedAcceptedContext, PreparedProposals


class PreparedRound(PreparedCausalDraftRound):
    def __init__(self, owner, batch, width, name, *, joined_pool=None):
        def context(weights, metadata, pool, **kwargs):
            return PreparedAcceptedContext(weights, metadata, pool)

        super().__init__(owner, batch, width, name,
            decoder_factory=partial(PreparedDecoder, return_embedded=True, dcp=getattr(owner, "dcp", None)),
            context_factory=context,
            proposal_factory=partial(PreparedProposals, joined_pool=joined_pool),
            page_tokens=getattr(owner, "page_tokens", PAGE_TOKENS))
