# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-Flash continuation transitions (init, restore, snapshot) with rank agreement."""

from __future__ import annotations

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.maintenance import PreparedMaintenance as StateMaintenance
from ignition.components.state_transfer import PreparedStateTransfer


class PreparedMaintenance:
    """Coordinate rank-validated init/restore/snapshot across Ling-3.3-Flash's 63 KDA + 9 CSA pool."""

    def __init__(
        self,
        mode: str,
        requests,
        pool,
        commands,
        inputs,
        records,
        frame,
        sequence,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        capacity: int = 4,
        admission_buffers=None,
        draft_state: bool = True,
        page_tokens: int = 256,
    ):
        self.pool = pool
        self.commands = commands
        self.tables = inputs.page_tables
        self.requests = requests
        self.state_rows = inputs.request_state_rows
        self.page_tokens = int(page_tokens)
        self.excluded_regions = (
            ()
            if draft_state
            else tuple(r.name for r in pool.layout.regions if r.name.startswith("draft"))
        )

        transfer = self._transfer()
        if mode == "snapshot":
            slots, epochs, count = inputs.row_slot_ids, inputs.row_generations, inputs.live_rows
        elif admission_buffers is not None:
            slots = admission_buffers.admission_slots
            epochs = admission_buffers.admission_generations
            count = admission_buffers.admission_count
        else:
            raise ValueError("Ling-3.3-Flash init and restore require request admission buffers")

        self.state = StateMaintenance(
            mode,
            requests,
            transfer,
            slots,
            epochs,
            count,
            records,
            frame,
            sequence,
            world_size=1 if runtime is None else runtime.world_size,
            capacity=capacity,
            admission_buffers=admission_buffers,
        )
        self.state.prepare()
        self.validation = PreparedAllReduce(
            self.state.validation_input,
            self.state.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        self.state.functional()
        self.validation.functional(session=session)

    def _transfer(self) -> PreparedStateTransfer:
        return PreparedStateTransfer(
            self.pool,
            self.commands,
            self.tables,
            pages=self.pool.partial_pages(),
            page_tokens=self.page_tokens,
            state_rows=self.state_rows,
            requests=self.requests,
            excluded_regions=self.excluded_regions,
        )

    def rebind_pages(self, pages) -> None:
        del pages
        self.state.transfer = self._transfer()
        self.state.transfer.prepare()

    def __call__(self) -> None:
        validation, admission_errors = self.state.validate()
        self.state.apply(self.validation(validation), admission_errors=admission_errors)
