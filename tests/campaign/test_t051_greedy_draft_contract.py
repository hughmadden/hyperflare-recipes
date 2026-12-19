# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T051 / DSF-B051: greedy (temperature <= 0) speculative draft proposals.

The greedy defect lives in Triton kernels, so the portable regression lives in
two CPU source-contract tests that verify the temperature <= 0 branch semantics
the kernels must implement.  A GPU-only functional test from upstream #438 is
kept below under the standard FLARE_RUN_CUDA_TESTS gate.
"""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path

import pytest

TEMP_NAMES = {"temperature", "temp", "safe_temp", "Params", "params_base", "parameters"}


def _vocabulary_tree():
    import hyperflare_recipes.components.vocabulary_sampling as vs

    source = Path(vs.__file__).read_text(encoding="utf-8")
    return ast.parse(source), source


def _functions(tree):
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _mentions_temp(node):
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id in TEMP_NAMES:
            return True
        if isinstance(child, ast.Attribute) and child.attr == "parameters":
            return True
    return False


def _is_temp_positive(node):
    """Return True when the subtree contains ``<temperature> > 0``."""
    for child in ast.walk(node):
        if not isinstance(child, ast.Compare):
            continue
        if not _mentions_temp(child.left):
            continue
        if not any(isinstance(op, ast.Gt) for op in child.ops):
            continue
        for comparator in child.comparators:
            if isinstance(comparator, ast.Constant) and comparator.value == 0:
                return True
    return False


def _temp_guard_names(function):
    names = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and _is_temp_positive(node.value):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


def _is_not_sample_test(test):
    return (
        isinstance(test, ast.UnaryOp)
        and isinstance(test.op, ast.Not)
        and isinstance(test.operand, ast.Name)
        and test.operand.id == "SAMPLE"
    )


def _noise_guards(function):
    """Return whether each ``_token_noise`` call is dominated by a temp > 0 guard."""
    guard_names = _temp_guard_names(function)
    results = []

    def guarded(test, guards):
        if _is_temp_positive(test):
            return True
        return any(
            _is_temp_positive(inner)
            or any(isinstance(n, ast.Name) and n.id in guard_names for n in ast.walk(inner))
            for inner in (*guards, test)
        )

    def visit(node, guards):
        if isinstance(node, ast.If):
            for child in node.body:
                visit(child, (*guards, node.test))
            for child in node.orelse:
                visit(child, guards)
            return
        if isinstance(node, ast.IfExp):
            for child in (node.body,):
                visit(child, (*guards, node.test))
            visit(node.orelse, guards)
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_token_noise"
        ):
            results.append(any(guarded(g, ()) for g in guards))
            return
        for child in ast.iter_child_nodes(node):
            visit(child, guards)

    for statement in function.body:
        visit(statement, ())
    return results


def _parents(function):
    parent = {}
    for node in ast.walk(function):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    return parent


def _unguarded_temp_positive(function):
    """True when a temp > 0 branch is not nested under a target-only ``if not SAMPLE``."""
    parents = _parents(function)
    for node in ast.walk(function):
        if not isinstance(node, ast.Compare) or not _is_temp_positive(node):
            continue
        current = node
        target_only = False
        while current in parents:
            current = parents[current]
            if isinstance(current, ast.If) and _is_not_sample_test(current.test):
                target_only = True
                break
        if not target_only:
            return True
    return False


def _assigns_temp_one_hot_q(function, target_name):
    for node in ast.walk(function):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if not any(isinstance(t, ast.Name) and t.id == target_name for t in targets):
            continue
        value = node.value
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "where"
            and value.args
            and _is_temp_positive(value.args[0])
        ):
            return True
    return False


def test_t051a_greedy_noise_is_gated_on_positive_temperature():
    tree, _ = _vocabulary_tree()
    functions = _functions(tree)
    for name in (
        "_score_tiles",
        "_score_tiles_markov_batched",
        "_score_tiles_markov_batched_t",
    ):
        guards = _noise_guards(functions[name])
        assert guards, f"{name} must still emit _token_noise for stochastic rows"
        assert all(guards), (
            f"{name} adds _token_noise without a temperature > 0 guard; "
            "greedy (temperature <= 0) draft tokens are Gumbel-perturbed instead of argmax"
        )


def test_t051b_greedy_one_hot_and_shard_mass_for_targets_and_proposals():
    tree, _ = _vocabulary_tree()
    functions = _functions(tree)
    for name in ("_finish_distribution", "_finish_distribution_batched", "_finalize_distribution_stats"):
        assert _unguarded_temp_positive(functions[name]), (
            f"{name} only applies temperature <= 0 one-hot/local_mass to targets "
            "(under 'if not SAMPLE'); greedy proposals still emit softmax Q"
        )
    assert _unguarded_temp_positive(functions["_extract_and_stage_markov"]), (
        "_extract_and_stage_markov must overwrite proposal local_mass with owning-shard "
        "indicator for temperature <= 0"
    )
    for name in ("_selected_records_deferred", "_correction_tiles_deferred"):
        assert _assigns_temp_one_hot_q(functions[name], "q_prob"), (
            f"{name} must reconstruct greedy one-hot Q from the draft winner token"
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="GPU greedy draft regression requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
def test_t051c_greedy_draft_single_request_gpu():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    import triton

    from ignition.components.sampling import RUNNING, DeviceRequestState
    from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN
    from hyperflare_recipes.components.vocabulary_sampling import (
        NORM_STATS_WORDS,
        PreparedVocabularySoftmax,
    )

    device = torch.device("cuda")
    batch, depth, vocab = 1, 1, 1024
    blocks = triton.cdiv(vocab, 256)
    gen = torch.Generator().manual_seed(4510)
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.status.fill_(RUNNING)
    state.generation.fill_(7)
    state.seed.fill_(101)
    state.parameters.copy_(torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(-1)
    slots = torch.zeros((batch,), device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 7, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    logits = (torch.randn((batch, depth, vocab), generator=gen) * 0.25).to(device, torch.bfloat16)
    logits[0, 0, :] = -1.0
    logits[0, 0, [3, 259, 515]] = 1.5
    pending = torch.tensor([11], device=device, dtype=torch.int64)
    tokens = torch.zeros((batch, depth), device=device, dtype=torch.int64)
    probabilities = torch.empty((batch, depth, vocab), device=device, dtype=torch.float32)
    valid = torch.empty((batch, depth), device=device, dtype=torch.bool)
    confidence = torch.empty((batch, depth), device=device, dtype=torch.float32)
    tile_masses = torch.empty((batch, depth, blocks), device=device, dtype=torch.float32)
    seeds = torch.tensor([101 ^ DRAFT_RNG_DOMAIN], device=device, dtype=torch.int64)
    offsets = torch.tensor([17], device=device, dtype=torch.int64)
    op = PreparedVocabularySoftmax(
        logits, probabilities, valid, state, slots, epochs, live, tokens,
        start=0, runtime=None, session=None, coordinator=None, name="t051.greedy",
        pending=pending, seeds=seeds, offsets=offsets, tokens=tokens,
        tile_masses=tile_masses, confidence=confidence,
    )
    op.prepare()
    for seed_val, offset_val in ((101, 17), (987654321, 2**32 + 99)):
        seeds.fill_(seed_val ^ DRAFT_RNG_DOMAIN)
        offsets.fill_(offset_val)
        probabilities.fill_(float("nan"))
        tokens.fill_(-1)
        valid.fill_(False)
        tile_masses.fill_(float("nan"))
        op()
        assert valid.all()
        assert torch.equal(tokens, torch.zeros_like(tokens)) or int(tokens[0, 0]) == 3
        assert int(tokens[0, 0]) == 3
        expected_q = torch.zeros((batch, depth, vocab), device=device, dtype=torch.float32)
        expected_q[0, 0, 3] = 1.0
        assert torch.equal(probabilities, expected_q)
        expected_masses = expected_q.view(batch, depth, blocks, 256).sum(dim=-1)
        assert torch.equal(tile_masses, expected_masses)
