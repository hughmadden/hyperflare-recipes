# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lossless expansion of square-block UE8M0 scales into native MXFP8 rows."""

import torch

from hyperflare_recipes.components.sm89 import is_sm89
from hyperflare_recipes.components.weights import DirectWeightLoader, _aligned_range
from ignition.preparation.persistent import persistent_cat, persistent_empty


class BlockFP8WeightLoader(DirectWeightLoader):
    @property
    def block_size(self):
        shape = self.config.quantization["weight_block_size"]
        if shape not in ([32, 32], [128, 128]):
            raise ValueError("native FP8 loading requires square block-32 or block-128 scales")
        return shape[0]

    def load_linear_group(
        self, prefixes, *, row_ranges=None, column_range=None, pad=False, temporary=False, k_alignment=128
    ):
        """Pack aligned checkpoint slices, optionally zero-padding beyond their source extents."""
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else row_ranges
        parts = [
            self._dense_blocks(
                prefix,
                rows=rows,
                columns=column_range,
                pad=pad,
                temporary=temporary or len(prefixes) > 1,
                k_alignment=k_alignment,
            )
            for prefix, rows in zip(prefixes, ranges, strict=True)
        ]
        return self._pack_blocks(parts, dim=0, temporary=temporary, k_alignment=k_alignment)

    def load_linear_columns(self, prefix, column_ranges, *, rows=None):
        """Gather aligned input-column ranges without changing checkpoint values or scales."""
        column_ranges = tuple(column_ranges)
        parts = [self._dense_blocks(prefix, rows=rows, columns=columns, temporary=len(column_ranges) > 1)
                 for columns in column_ranges]
        if not parts:
            raise ValueError("a projection requires at least one input-column range")
        return self._pack_blocks(parts, dim=1)

    def _pack_blocks(self, parts, *, dim, temporary=False, k_alignment=128):
        self._session.flush()
        if is_sm89(self.device):
            from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
            from b12x.quantization.mxfp8 import MXFP8Rows

            # SM89 dense GEMM reads unpadded 32-aligned FP8 weights and linear UE8M0 scale rows
            # directly, avoiding SM120 K128 tail padding and duplicate 6D MMA scale storage.
            concatenate = torch.cat if temporary else persistent_cat
            values = concatenate([p[0] for p in parts], dim=dim) if len(parts) > 1 else parts[0][0]
            scale_rows = concatenate(
                [
                    p[1].repeat_interleave(self.block_size, dim=0).repeat_interleave(self.block_size // 32, dim=1)
                    for p in parts
                ],
                dim=dim,
            ).view(torch.float8_e8m0fnu).unsqueeze(0)
            rows, cols = values.shape
            padded_cols = cols
            if k_alignment == 64 and cols % 64 != 0:
                padded_cols = ((cols + 63) // 64) * 64
                padded_values = (torch.empty if temporary else persistent_empty)(
                    (rows, padded_cols), dtype=values.dtype, device=self.device
                )
                padded_values[:, :cols].copy_(values)
                padded_values[:, cols:].zero_()
                padded_scales = (torch.empty if temporary else persistent_empty)(
                    (1, rows, padded_cols // 32), dtype=torch.uint8, device=self.device
                )
                padded_scales[:, :, : cols // 32].copy_(scale_rows.view(torch.uint8))
                padded_scales[:, :, cols // 32 :].fill_(127)
                values = padded_values
                scale_rows = padded_scales.view(torch.float8_e8m0fnu)
            return MXFP8LinearWeight(
                MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_rows),
                cols,
                padded_cols,
                rows,
            )
        from b12x.gemm.blockscaled import pack_weight

        columns = sum(part[0].shape[1] for part in parts) if dim == 1 else parts[0][0].shape[1]
        concatenate = torch.cat if temporary or columns % k_alignment else persistent_cat
        values = concatenate([p[0] for p in parts], dim=dim) if len(parts) > 1 else parts[0][0]
        scales = concatenate(
            [
                p[1].repeat_interleave(self.block_size, dim=0).repeat_interleave(self.block_size // 32, dim=1)
                for p in parts
            ], dim=dim,
        )
        options = {} if temporary else {"allocate": persistent_empty}
        if k_alignment != 128:
            options["k_alignment"] = k_alignment
        return pack_weight(values, scales, recipe="mxfp8", **options)

    def _dense_blocks(self, prefix, *, rows=None, columns=None, pad=False, temporary=True, k_alignment=128):
        self._require_open()
        weight, scale = self._sources[f"{prefix}.weight"], self._sources[f"{prefix}.scale"]
        block = self.block_size
        if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
            raise ValueError(f"{prefix}: expected native FP8 dense weights")
        n, k = weight.shape
        if scale.dtype != torch.float8_e8m0fnu or scale.shape != (
            (n + block - 1) // block,
            (k + block - 1) // block,
        ):
            raise ValueError(f"{prefix}: expected UE8M0 scales for {block}-by-{block} blocks")
        r0, r1 = _aligned_range(rows, max(n, rows[1]) if pad and rows else n, block)
        c0, c1 = _aligned_range(columns, max(k, columns[1]) if pad and columns else k, block)
        sm89 = is_sm89(self.device)
        allocate = torch.empty if temporary or (not sm89 and (c1 - c0) % k_alignment) else persistent_empty
        values = allocate((r1 - r0, c1 - c0), dtype=weight.dtype, device=self.device)
        scales = torch.empty(((r1 - r0) // block, (c1 - c0) // block), dtype=torch.uint8, device=self.device)
        nr, nc = max(0, min(r1, n) - r0), max(0, min(c1, k) - c0)
        if nr != r1 - r0 or nc != c1 - c0:
            values.zero_()
            scales.fill_(127)
        if nr and nc:
            sr, sc = -(-nr // block), -(-nc // block)
            self._copy(values[:nr, :nc], weight[r0:r0 + nr, c0:c0 + nc])
            self._copy(scales[:sr, :sc], scale[r0 // block:r0 // block + sr,
                                             c0 // block:c0 // block + sc].view(torch.uint8))
        return values, scales

    def load_attention_output(self, prefix, groups, *, pad=False):
        from b12x.gemm import wo_projection

        a, sa = self._dense_blocks(prefix + ".wo_a", rows=groups, pad=pad, temporary=False)
        b, sb = self._dense_blocks(prefix + ".wo_b", columns=groups, pad=pad, temporary=False)
        self._session.flush()
        c = self.config.text
        num_groups = (groups[1] - groups[0]) // c["o_lora_rank"]
        group_width = c["num_attention_heads"] * c["head_dim"] // c["o_groups"]
        rank = c["o_lora_rank"]
        hidden = c["hidden_size"]
        if is_sm89(self.device):
            from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows, WOProjectionMXFP8Weights

            def _expand_scales(raw_scales, target_shape):
                expanded = raw_scales.repeat_interleave(self.block_size, dim=0).repeat_interleave(
                    self.block_size // 32, dim=1
                )
                storage = persistent_empty(expanded.shape, dtype=torch.uint8, device=self.device)
                storage.copy_(expanded)
                return storage.view(torch.float8_e8m0fnu).view(target_shape)

            a_values = a if num_groups == 1 else a.view(num_groups, rank, group_width).permute(1, 2, 0)
            a_scales = _expand_scales(sa, (num_groups, rank, group_width // 32))
            b_scales = _expand_scales(sb, (1, hidden, num_groups * rank // 32))
            return WOProjectionMXFP8Weights(
                wo_a=MXFP8Rows(values=a_values, scale_rows=a_scales, scale_mma=a_scales),
                wo_b=MXFP8Rows(values=b, scale_rows=b_scales, scale_mma=b_scales),
                groups=num_groups,
                group_width=group_width,
                rank=rank,
                hidden=hidden,
                sfb_k_replicated=self.block_size == 128,
            )
        return wo_projection.pack_weights(
            a,
            sa.view(torch.float8_e8m0fnu),
            b,
            sb.view(torch.float8_e8m0fnu),
            groups=num_groups,
            group_width=group_width,
            rank=rank,
            hidden=hidden,
            block_size=(self.block_size, self.block_size),
            allocate=persistent_empty,
        )
