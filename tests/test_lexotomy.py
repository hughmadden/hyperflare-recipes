# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for fixed-address sparse token-logit bias table (Lexotomy)."""

from __future__ import annotations

import os

import pytest
import torch
import triton

from hyperflare_recipes.components.lexotomy import (
    LEXOTOMY_BIASES_BUFFER,
    LEXOTOMY_COUNT_BUFFER,
    LEXOTOMY_IDS_BUFFER,
    MAX_LEXOTOMY,
    LexotomyBuffers,
    apply_lexotomy,
    estimate_lexotomy_bytes,
)
from hyperflare_recipes.components.parallel import TensorParallelShard


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.uint32)
    return t.contiguous().view(torch.uint16)


def test_lexotomy_buffer_layout_and_validation():
    bufs = LexotomyBuffers.allocate("cpu")
    assert bufs.nbytes == estimate_lexotomy_bytes()
    named = bufs.buffers()
    assert set(named.keys()) == {LEXOTOMY_COUNT_BUFFER, LEXOTOMY_IDS_BUFFER, LEXOTOMY_BIASES_BUFFER}
    assert named[LEXOTOMY_COUNT_BUFFER].shape == (1,)
    assert named[LEXOTOMY_IDS_BUFFER].shape == (MAX_LEXOTOMY,)
    assert named[LEXOTOMY_BIASES_BUFFER].shape == (MAX_LEXOTOMY,)
    assert int(named[LEXOTOMY_COUNT_BUFFER][0].item()) == 0

    with pytest.raises(ValueError, match="at most"):
        bufs.set_rules([(i, 1.0) for i in range(MAX_LEXOTOMY + 1)])
    with pytest.raises(ValueError, match="finite"):
        bufs.set_rules([(5, float("nan"))])
    with pytest.raises(ValueError, match="finite"):
        bufs.set_rules([(5, float("inf"))])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lexotomy_zero_ulp_when_inactive_or_out_of_shard(dtype: torch.dtype):
    bufs = LexotomyBuffers.allocate("cpu")
    gen = torch.Generator().manual_seed(7)
    logits = torch.randn((4, 256), generator=gen, dtype=dtype)
    bits = _bits(logits).clone()
    bits[0, 0] = 0x80000000 if dtype == torch.float32 else 0x8000  # -0.0
    bits[1, 3] = 0x7FC00005 if dtype == torch.float32 else 0x7FC5  # NaN payload
    logits = bits.view(dtype)

    # Count == 0 -> 0-ULP.
    out = logits.clone()
    apply_lexotomy(out, bufs, vocab_offset=0, vocab_size=129280)
    assert torch.equal(_bits(out), bits)

    # Rules only outside this shard [256, 512) or zero-bias inside shard -> 0-ULP.
    bufs.set_rules([(10, -50.0), (512, 12.0), (300, 0.0)])
    out_sharded = logits.clone()
    apply_lexotomy(out_sharded, bufs, vocab_offset=256, vocab_size=129280)
    assert torch.equal(_bits(out_sharded), bits)

    bufs.clear()
    assert int(bufs.obs_lexotomy_count[0].item()) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lexotomy_exact_bias_application_and_duplicates(dtype: torch.dtype):
    bufs = LexotomyBuffers.allocate("cpu")
    gen = torch.Generator().manual_seed(19)
    logits = torch.randn((3, 512), generator=gen, dtype=dtype)
    rules = [(0, -100.0), (42, 3.25), (42, -1.0), (511, 7.5)]
    bufs.set_rules(rules)

    out = logits.clone()
    apply_lexotomy(out, bufs, vocab_offset=0, vocab_size=512)

    ref = logits.clone()
    for tid, bias in rules:
        ref[:, tid] = (ref[:, tid].float() + bias).to(dtype)
    assert torch.equal(_bits(out), _bits(ref))


@pytest.mark.parametrize("world_size", [4, 8])
def test_lexotomy_tp_vocabulary_sharding_parity(world_size: int):
    """Sharded application across TP4/TP8 ranks matches full 129280-vocab reference identically."""
    vocab_size = 129280
    bufs = LexotomyBuffers.allocate("cpu")
    gen = torch.Generator().manual_seed(808 + world_size)
    # Place rules across every rank's shard boundary, including near the end of vocab 129279 and padded tail.
    rules = [
        (0, -25.0),
        (1, 5.5),
        (16159, -3.0),
        (16160, 4.25),
        (32319, -8.0),
        (32320, 2.0),
        (64639, -12.5),
        (96959, 6.75),
        (129279, -99.0),
        (129280, 50.0),  # out-of-vocab padding column must NEVER be modified
    ]
    bufs.set_rules(rules)

    full_logits = torch.randn((2, vocab_size), generator=gen, dtype=torch.float32)
    ref_full = full_logits.clone()
    apply_lexotomy(ref_full, bufs, vocab_offset=0, vocab_size=vocab_size)

    reconstructed = []
    for rank in range(world_size):
        start, end = TensorParallelShard(rank, world_size).padded_partition(vocab_size, alignment=64)
        local_width = end - start
        shard_logits = torch.zeros((2, local_width), dtype=torch.float32)
        valid = min(end, vocab_size) - start
        if valid > 0:
            shard_logits[:, :valid].copy_(full_logits[:, start : start + valid])
        pad_sentinel = shard_logits[:, valid:].clone()
        apply_lexotomy(shard_logits, bufs, vocab_offset=start, vocab_size=vocab_size)
        if local_width > valid:
            # Padded tail columns >= vocab_size stay untouched (0-ULP).
            assert torch.equal(_bits(shard_logits[:, valid:]), _bits(pad_sentinel))
        if valid > 0:
            reconstructed.append(shard_logits[:, :valid])

    joined = torch.cat(reconstructed, dim=1)
    assert joined.shape == ref_full.shape
    assert torch.equal(_bits(joined), _bits(ref_full))


def test_lexotomy_max_rules_boundary():
    bufs = LexotomyBuffers.allocate("cpu")
    rules = [(i, 0.5) for i in range(MAX_LEXOTOMY)]
    bufs.set_rules(rules)
    logits = torch.zeros((2, MAX_LEXOTOMY + 16), dtype=torch.float32)
    apply_lexotomy(logits, bufs, vocab_offset=0, vocab_size=MAX_LEXOTOMY + 16)
    assert bool((logits[:, :MAX_LEXOTOMY] == 0.5).all())
    assert bool((logits[:, MAX_LEXOTOMY:] == 0.0).all())


@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lexotomy_vocab_bounds_tensor_parity_and_validation(world_size: int, dtype: torch.dtype):
    """Persistent int32[2] vocab_bounds matches full vocab reference, preserves 0-ULP idle/tail, and validates."""
    vocab_size = 129280
    bufs = LexotomyBuffers.allocate("cpu")
    gen = torch.Generator().manual_seed(909 + world_size + (0 if dtype == torch.float32 else 100))
    rules = [
        (0, -25.0),
        (1, 5.5),
        (16159, -3.0),
        (16160, 4.25),
        (32319, -8.0),
        (32320, 2.0),
        (64639, -12.5),
        (96959, 6.75),
        (129279, -99.0),
        (129280, 50.0),  # out-of-vocab padding column must NEVER be modified
    ]
    full_logits = torch.randn((2, vocab_size), generator=gen, dtype=dtype)

    # Inactive (count == 0) with vocab_bounds -> strict 0-ULP including -0.0 & NaN payload sentinels.
    idle_logits = full_logits[:, :128].clone()
    idle_bits = _bits(idle_logits).clone()
    idle_bits[0, 0] = 0x80000000 if dtype == torch.float32 else 0x8000
    idle_bits[1, 3] = 0x7FC00005 if dtype == torch.float32 else 0x7FC5
    idle_logits = idle_bits.view(dtype)
    idle_out = idle_logits.clone()
    apply_lexotomy(idle_out, bufs, vocab_bounds=torch.tensor([0, 128], dtype=torch.int32))
    assert torch.equal(_bits(idle_out), idle_bits)

    # Active sharded parity across TP4 / TP8 using vocab_bounds tensor.
    bufs.set_rules(rules)
    ref_full = full_logits.clone()
    apply_lexotomy(ref_full, bufs, vocab_offset=0, vocab_size=vocab_size)

    reconstructed = []
    for rank in range(world_size):
        start, end = TensorParallelShard(rank, world_size).padded_partition(vocab_size, alignment=64)
        local_width = end - start
        valid_end = min(end, vocab_size)
        valid = max(valid_end - start, 0)
        shard_logits = torch.zeros((2, local_width), dtype=dtype)
        if valid > 0:
            shard_logits[:, :valid].copy_(full_logits[:, start : start + valid])
        pad_sentinel = shard_logits[:, valid:].clone()
        bounds = torch.tensor([start, valid_end], dtype=torch.int32)
        apply_lexotomy(shard_logits, bufs, vocab_bounds=bounds)
        if local_width > valid:
            assert torch.equal(_bits(shard_logits[:, valid:]), _bits(pad_sentinel))
        if valid > 0:
            reconstructed.append(shard_logits[:, :valid])

    joined = torch.cat(reconstructed, dim=1)
    assert joined.shape == ref_full.shape
    assert torch.equal(_bits(joined), _bits(ref_full))

    # Validation checks on vocab_bounds.
    if world_size == 4 and dtype == torch.float32:
        sample = torch.zeros((2, 64), dtype=torch.float32)
        with pytest.raises(ValueError, match="vocab_bounds"):
            apply_lexotomy(sample, bufs, vocab_bounds=torch.tensor([0], dtype=torch.int32))
        with pytest.raises(ValueError, match="vocab_bounds"):
            apply_lexotomy(sample, bufs, vocab_bounds=torch.tensor([[0, 64]], dtype=torch.int32))
        with pytest.raises(ValueError, match="vocab_bounds"):
            apply_lexotomy(sample, bufs, vocab_bounds=torch.tensor([0, 64], dtype=torch.int64))
        with pytest.raises(ValueError, match="vocab_bounds"):
            apply_lexotomy(sample, bufs, vocab_bounds=torch.tensor([0, 1, 64, 2], dtype=torch.int32)[::2])


def test_prepared_decoder_lexotomy_uses_persistent_vocab_bounds_tensor():
    """PreparedDecoder stores rank-local vocab shard bounds in a persistent int32[2] tensor, not a Python int."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.deepseek41.decoder import PreparedDecoder

    assert not hasattr(PreparedDecoder, "_lexotomy_vocab_offset")
    assert hasattr(PreparedDecoder, "_lexotomy_vocab_bounds")

    # Exercise _prepare_head's lexotomy bounds computation across TP4 ranks without CUDA.
    import hyperflare_recipes.recipes.deepseek41.decoder as dec_mod

    class _DummyVocabProj:
        def __init__(self, *args, **kwargs):
            self.output = args[3]

        def functional(self, **kwargs):
            return self

    orig_proj = dec_mod.PreparedVocabularyProjection
    dec_mod.PreparedVocabularyProjection = _DummyVocabProj
    try:
        for rank in range(4):
            dec = PreparedDecoder.__new__(PreparedDecoder)
            dec.lexotomy = LexotomyBuffers.allocate("cpu")
            dec._compact_logits_requested = False
            dec.compact_logits = False
            dec.output_metadata = SimpleNamespace(token_ids=torch.zeros((2,), dtype=torch.int64))
            dec.scratch = SimpleNamespace(
                hidden=torch.zeros((2, 16), dtype=torch.bfloat16),
                local_logits=torch.zeros((2, 64), dtype=torch.float32),
                logits=torch.zeros((2, 64), dtype=torch.float32),
            )
            dec.weights = SimpleNamespace(
                shard=TensorParallelShard(rank, 4),
                head=torch.zeros((64, 16), dtype=torch.bfloat16),
            )
            dec._prepare_head(
                vocabulary_parallel=True,
                vocabulary_runtime=None,
                coordinator=None,
                session=None,
                name="test",
            )
            assert not hasattr(dec, "_lexotomy_vocab_offset")
            assert isinstance(dec._lexotomy_vocab_bounds, torch.Tensor)
            assert dec._lexotomy_vocab_bounds.dtype == torch.int32
            assert tuple(dec._lexotomy_vocab_bounds.shape) == (2,)
            exp_start, exp_end = TensorParallelShard(rank, 4).padded_partition(129280, alignment=64)
            assert dec._lexotomy_vocab_bounds.tolist() == [exp_start, min(exp_end, 129280)]
    finally:
        dec_mod.PreparedVocabularyProjection = orig_proj


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")
@pytest.mark.parametrize("use_bounds_tensor", [False, True])
def test_lexotomy_triton_kernels_interpret_parity(use_bounds_tensor: bool):
    """Execute _lexotomy_f32_kernel and _lexotomy_generic_kernel on CPU via TRITON_INTERPRET=1."""
    from hyperflare_recipes.components.lexotomy import _lexotomy_f32_kernel, _lexotomy_generic_kernel

    bufs = LexotomyBuffers.allocate("cpu")
    bufs.set_rules([(10, -5.0), (130, 3.25), (130, 0.75), (255, 1.5), (256, 9.0), (260, 9.0)])
    bounds = torch.tensor([128, 256], dtype=torch.int32)
    bounds_ptr = bounds if use_bounds_tensor else bufs.obs_lexotomy_count
    off_arg = 0 if use_bounds_tensor else 128
    end_arg = 128 if use_bounds_tensor else 256

    # FP32 shard covering [128, 256).
    gen = torch.Generator().manual_seed(130)
    base_f32 = torch.randn((2, 128), generator=gen, dtype=torch.float32)
    ref_f32 = base_f32.clone()
    if use_bounds_tensor:
        apply_lexotomy(ref_f32, bufs, vocab_bounds=bounds)
    else:
        apply_lexotomy(ref_f32, bufs, vocab_offset=128, vocab_size=256)
    tri_f32 = base_f32.clone()
    _lexotomy_f32_kernel[(2, triton.cdiv(MAX_LEXOTOMY, 64))](
        bufs.obs_lexotomy_count,
        bufs.obs_lexotomy_ids,
        bufs.obs_lexotomy_biases,
        bounds_ptr,
        tri_f32,
        tri_f32.stride(0),
        off_arg,
        end_arg,
        LOCAL_VOCAB=128,
        MAX_RULES=MAX_LEXOTOMY,
        BLOCK_I=64,
        HAS_BOUNDS_TENSOR=use_bounds_tensor,
    )
    assert torch.equal(_bits(tri_f32), _bits(ref_f32))

    # BF16 shard covering [128, 256). Unmodified columns are 0-ULP bit-exact; modified
    # tokens 130 (col 2) and 255 (col 127) match within 1 BF16 ULP under Triton CPU interpreter.
    base_bf16 = base_f32.to(torch.bfloat16)
    ref_bf16 = base_bf16.clone()
    if use_bounds_tensor:
        apply_lexotomy(ref_bf16, bufs, vocab_bounds=bounds)
    else:
        apply_lexotomy(ref_bf16, bufs, vocab_offset=128, vocab_size=256)
    tri_bf16 = base_bf16.clone()
    _lexotomy_generic_kernel[(2,)](
        bufs.obs_lexotomy_count,
        bufs.obs_lexotomy_ids,
        bufs.obs_lexotomy_biases,
        bounds_ptr,
        tri_bf16,
        tri_bf16.stride(0),
        off_arg,
        end_arg,
        LOCAL_VOCAB=128,
        MAX_RULES=MAX_LEXOTOMY,
        HAS_BOUNDS_TENSOR=use_bounds_tensor,
    )
    assert torch.equal(_bits(tri_bf16[:, :2]), _bits(base_bf16[:, :2]))
    assert torch.equal(_bits(tri_bf16[:, 3:127]), _bits(base_bf16[:, 3:127]))
    assert torch.allclose(tri_bf16[:, 2].float(), ref_bf16[:, 2].float(), atol=5e-2, rtol=1e-2)
    assert torch.allclose(tri_bf16[:, 127].float(), ref_bf16[:, 127].float(), atol=5e-2, rtol=1e-2)
