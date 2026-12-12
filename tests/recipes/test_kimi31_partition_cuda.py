# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare split and unsplit attention residual entry, including BF16 addition."""

import pytest
import torch

from ignition.components.sampling import DeviceRequestState
from hyperflare_recipes.recipes.kimi3.residual import ResidualStream, ADD
from hyperflare_recipes.recipes.kimi31.partition import Boundary


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("split,prefix", [(48, ""), (4, "probe-")])
@pytest.mark.parametrize("mode,rows,tokens", [("decode", 1, 1), ("decode", 8, 8), ("prefill", 1, 256), ("prefill", 1, 2048)])
def test_attention_residual_handoff(split, prefix, mode, rows, tokens):
    torch.manual_seed(71)
    name = mode + str(tokens)
    device, dtype, hidden, size = torch.device("cuda"), torch.bfloat16, 7168, 12
    requests = DeviceRequestState.allocate(device, vocab_size=1024, capacity=8)
    a, b = {}, {}

    def boundary(stage, buffers):
        config = {"attn_res_block_size": size, "hidden_size": hidden,
                  "quantization_config": {"quant_method": "exlr8", "stage": prefix + stage}}
        return Boundary.allocate(config, buffers, name, mode, rows, tokens, requests)

    send, receive = boundary("front", a), boundary("back", b)
    assert (send.first_layer, receive.first_layer) == (0, split)
    assert send.bindings(name)[0] == (("pipeline_pending",) if mode == "decode" else ())
    assert receive.bindings(name) == (("pipeline_in_" + name,), ())
    out, = send.bindings(name)[1]
    assert out.rank_zero_only
    dst = b["pipeline_in_" + name]
    src = a[out.buffer_name]
    assert src.shape == dst.shape == (rows, (tokens // rows) * (send.blocks + 1) * hidden)
    assert src.dtype == dst.dtype == torch.bfloat16
    committed = -(-split // size)
    blocks = torch.randn(tokens, committed + 1, hidden, device=device, dtype=dtype)
    running = torch.randn(tokens, hidden, device=device, dtype=dtype)
    delta = torch.randn_like(running)
    send.publish(running, blocks, delta)
    dst.copy_(src)
    received = torch.zeros_like(blocks)
    receive.receive_blocks(received)
    baseline = ResidualStream(running.clone(), blocks.clone(), torch.empty_like(delta))
    split_result = ResidualStream(torch.zeros_like(running), received, torch.empty_like(delta))
    options = dict(sources=committed, write=committed if split % size == 0 else -1,
                   score=torch.randn(hidden, device=device) / hidden ** 0.5, norm=torch.randn_like(running[0]),
                   eps=1e-5, output_eps=1e-5)
    expected = baseline.mix(delta, ADD, **options)
    actual = split_result.mix(*receive.residual_input(), **options)
    saved = committed + int(options["write"] >= 0)
    for lhs, rhs in ((actual, expected), (split_result.prefix, baseline.prefix),
                     (split_result.blocks[:, :saved], baseline.blocks[:, :saved])):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
