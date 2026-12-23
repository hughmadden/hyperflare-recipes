# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-address mutable sparse token-logit bias table (Lexotomy).

Applies up to ``MAX_LEXOTOMY`` additive logit biases directly to the target
vocabulary logits before sampling while respecting tensor-parallel vocabulary
sharding (only global token IDs within ``[vocab_offset, vocab_offset + local_vocab)``
modify this rank's shard). When ``obs_lexotomy_count[0] == 0``, the kernel exits
immediately without reading or writing logits, preserving 0-ULP parity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.overlay_spec import (
    LEXOTOMY_BIASES_BUFFER,
    LEXOTOMY_COUNT_BUFFER,
    LEXOTOMY_IDS_BUFFER,
    MAX_LEXOTOMY,
    _check_nonbool_int,
    estimate_lexotomy_bytes,
)


@dataclass(frozen=True)
class LexotomyBuffers:
    """Fixed-address mutable GPU buffers for sparse token-logit biasing."""

    obs_lexotomy_count: torch.Tensor
    obs_lexotomy_ids: torch.Tensor
    obs_lexotomy_biases: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device | str,
        *,
        persistent: bool = False,
    ) -> LexotomyBuffers:
        """Allocate inactive fixed-address Lexotomy buffers."""
        dev = torch.device(device)
        if persistent:
            from ignition.preparation.persistent import persistent_zeros

            def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                return persistent_zeros(shape, dtype, dev)
        else:
            def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                return torch.zeros(shape, dtype=dtype, device=dev)

        count = zeros((1,), torch.int32)
        ids = zeros((MAX_LEXOTOMY,), torch.int32)
        ids.fill_(-1)
        biases = zeros((MAX_LEXOTOMY,), torch.float32)
        return cls(
            obs_lexotomy_count=count,
            obs_lexotomy_ids=ids,
            obs_lexotomy_biases=biases,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        """Return all named fixed-address device tensors for prepared-model registration."""
        return {
            LEXOTOMY_COUNT_BUFFER: self.obs_lexotomy_count,
            LEXOTOMY_IDS_BUFFER: self.obs_lexotomy_ids,
            LEXOTOMY_BIASES_BUFFER: self.obs_lexotomy_biases,
        }

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.buffers().values())

    def clear(self) -> None:
        """Disable all logit biases (0-ULP)."""
        self.obs_lexotomy_count.zero_()
        self.obs_lexotomy_ids.fill_(-1)
        self.obs_lexotomy_biases.zero_()

    def set_rules(self, rules: list[tuple[int, float]] | tuple[tuple[int, float], ...]) -> None:
        """Populate ``(global_token_id, bias)`` rules atomically into the table."""
        if len(rules) > MAX_LEXOTOMY:
            raise ValueError(f"Lexotomy supports at most {MAX_LEXOTOMY} rules, got {len(rules)}")
        dev = self.obs_lexotomy_count.device
        self.obs_lexotomy_count.zero_()
        self.obs_lexotomy_ids.fill_(-1)
        self.obs_lexotomy_biases.zero_()
        if not rules:
            return
        ids = torch.tensor([_check_nonbool_int(tid, "token_id") for tid, _ in rules], dtype=torch.int32, device=dev)
        biases = torch.tensor([float(bias) for _, bias in rules], dtype=torch.float32, device=dev)
        if not bool(torch.isfinite(biases).all()):
            raise ValueError("Lexotomy biases must be finite")
        n = len(rules)
        self.obs_lexotomy_ids[:n].copy_(ids)
        self.obs_lexotomy_biases[:n].copy_(biases)
        self.obs_lexotomy_count[0] = n


@triton.jit
def _lexotomy_f32_kernel(
    CountPtr,
    IdsPtr,
    BiasesPtr,
    BoundsPtr,
    LogitsPtr,
    logits_row_stride,
    vocab_offset,
    local_valid_end,
    LOCAL_VOCAB: tl.constexpr,
    MAX_RULES: tl.constexpr,
    BLOCK_I: tl.constexpr,
    HAS_BOUNDS_TENSOR: tl.constexpr,
):
    count = tl.load(CountPtr).to(tl.int32)
    if count <= 0:
        return
    if HAS_BOUNDS_TENSOR:
        v_off = tl.load(BoundsPtr + 0).to(tl.int32)
        v_end = tl.minimum(tl.load(BoundsPtr + 1).to(tl.int32), v_off + LOCAL_VOCAB)
    else:
        v_off = tl.cast(vocab_offset, tl.int32)
        v_end = tl.minimum(tl.cast(local_valid_end, tl.int32), v_off + LOCAL_VOCAB)
    n = tl.minimum(count, MAX_RULES)
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int32)
    offs = block * BLOCK_I + tl.arange(0, BLOCK_I)
    in_rules = offs < n
    tid = tl.load(IdsPtr + offs, mask=in_rules, other=-1).to(tl.int32)
    bias = tl.load(BiasesPtr + offs, mask=in_rules, other=0.0).to(tl.float32)
    in_shard = in_rules & (tid >= v_off) & (tid < v_end) & (bias != 0.0)
    local_col = (tid - v_off).to(tl.int64)
    tl.atomic_add(LogitsPtr + row * logits_row_stride + local_col, bias, mask=in_shard)


@triton.jit
def _lexotomy_generic_kernel(
    CountPtr,
    IdsPtr,
    BiasesPtr,
    BoundsPtr,
    LogitsPtr,
    logits_row_stride,
    vocab_offset,
    local_valid_end,
    LOCAL_VOCAB: tl.constexpr,
    MAX_RULES: tl.constexpr,
    HAS_BOUNDS_TENSOR: tl.constexpr,
):
    count = tl.load(CountPtr).to(tl.int32)
    if count <= 0:
        return
    if HAS_BOUNDS_TENSOR:
        v_off = tl.load(BoundsPtr + 0).to(tl.int32)
        v_end = tl.minimum(tl.load(BoundsPtr + 1).to(tl.int32), v_off + LOCAL_VOCAB)
    else:
        v_off = tl.cast(vocab_offset, tl.int32)
        v_end = tl.minimum(tl.cast(local_valid_end, tl.int32), v_off + LOCAL_VOCAB)
    n = tl.minimum(count, MAX_RULES)
    row = tl.program_id(0).to(tl.int64)
    row_base = LogitsPtr + row * logits_row_stride
    for i in range(0, MAX_RULES):
        if i < n:
            tid = tl.load(IdsPtr + i).to(tl.int32)
            bias = tl.load(BiasesPtr + i).to(tl.float32)
            if tid >= v_off and tid < v_end and bias != 0.0:
                ptr = row_base + (tid - v_off).to(tl.int64)
                cur = tl.load(ptr).to(tl.float32)
                tl.store(ptr, (cur + bias).to(LogitsPtr.dtype.element_ty))


def apply_lexotomy(
    logits: torch.Tensor,
    lexotomy: LexotomyBuffers,
    *,
    vocab_offset: int = 0,
    vocab_size: int | None = None,
    vocab_bounds: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply in-place sparse additive logit biases to ``logits [M, local_vocab]``."""
    if logits.ndim != 2 or logits.stride(1) != 1:
        raise ValueError("apply_lexotomy expects 2D logits [M, local_vocab] with unit inner stride")
    if logits.device != lexotomy.obs_lexotomy_count.device:
        raise ValueError("logits and Lexotomy buffers must reside on the same device")
    rows, local_vocab = logits.shape
    if vocab_bounds is not None:
        if (
            vocab_bounds.ndim != 1
            or vocab_bounds.numel() < 2
            or vocab_bounds.stride(0) != 1
            or vocab_bounds.dtype != torch.int32
            or vocab_bounds.device != logits.device
        ):
            raise ValueError(
                f"vocab_bounds must be contiguous int32[>=2] on {logits.device}, "
                f"got {vocab_bounds.dtype}{tuple(vocab_bounds.shape)} on {vocab_bounds.device}"
            )
        offset = 0
        local_valid_end = local_vocab
    else:
        offset = _check_nonbool_int(vocab_offset, "vocab_offset")
        if offset < 0:
            raise ValueError(f"vocab_offset must be non-negative, got {offset}")
        local_valid_end = offset + local_vocab
        if vocab_size is not None:
            v_size = _check_nonbool_int(vocab_size, "vocab_size")
            if v_size < 1:
                raise ValueError(f"vocab_size must be positive, got {v_size}")
            local_valid_end = min(local_valid_end, v_size)
        if local_valid_end <= offset:
            return logits
    if rows == 0 or local_vocab == 0:
        return logits

    if logits.device.type != "cuda":
        count = int(lexotomy.obs_lexotomy_count[0].item())
        if count <= 0:
            return logits
        if vocab_bounds is not None:
            offset = int(vocab_bounds[0].item())
            local_valid_end = min(int(vocab_bounds[1].item()), offset + local_vocab)
        n = min(count, MAX_LEXOTOMY)
        ids = lexotomy.obs_lexotomy_ids[:n]
        biases = lexotomy.obs_lexotomy_biases[:n]
        for i in range(n):
            tid = int(ids[i].item())
            bias = float(biases[i].item())
            if offset <= tid < local_valid_end and bias != 0.0:
                col = tid - offset
                logits[:, col].copy_((logits[:, col].float() + bias).to(logits.dtype))
        return logits

    has_bounds = vocab_bounds is not None
    bounds_ptr = vocab_bounds if has_bounds else lexotomy.obs_lexotomy_count
    if logits.dtype == torch.float32:
        block_i = 64
        torch.library.wrap_triton(_lexotomy_f32_kernel)[(rows, triton.cdiv(MAX_LEXOTOMY, block_i))](
            lexotomy.obs_lexotomy_count,
            lexotomy.obs_lexotomy_ids,
            lexotomy.obs_lexotomy_biases,
            bounds_ptr,
            logits,
            logits.stride(0),
            offset,
            local_valid_end,
            LOCAL_VOCAB=local_vocab,
            MAX_RULES=MAX_LEXOTOMY,
            BLOCK_I=block_i,
            HAS_BOUNDS_TENSOR=has_bounds,
            num_warps=2,
        )
    else:
        torch.library.wrap_triton(_lexotomy_generic_kernel)[(rows,)](
            lexotomy.obs_lexotomy_count,
            lexotomy.obs_lexotomy_ids,
            lexotomy.obs_lexotomy_biases,
            bounds_ptr,
            logits,
            logits.stride(0),
            offset,
            local_valid_end,
            LOCAL_VOCAB=local_vocab,
            MAX_RULES=MAX_LEXOTOMY,
            HAS_BOUNDS_TENSOR=has_bounds,
            num_warps=1,
        )
    return logits
