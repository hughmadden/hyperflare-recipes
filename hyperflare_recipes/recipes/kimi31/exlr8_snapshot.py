# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a local, indexed K3.1 snapshot from an EXLR8 v4 bundle.

The original dense files repeat tensor names between layers. Give retained
BF16 and FP32 tensors their canonical names and copy their byte ranges intact.
Keep packed experts as file references. Bind the original vision encoder and
projector and, for the final stage, the matching window draft. No network or
checkpoint-supplied Python module is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct

SOURCE = "moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
MANIFEST = "manifests/exlr8-manifest-k1p5.json"
SUMS_SHA = "9d075448e393ed0664a9b4237f759ded46a76c4dca407a4b52c54baddbc99b96"
DRAFT_CONFIG = "9f1317c5767d909b7a558a28e67b0ae418e512925eb26ca9c615217283bbb9c0"
DRAFT_WEIGHTS = "e625cbaa5e77233196205e3541ba7e2d83ec56fa7210b0d9831b13402c498cff"
VISION = {
    "model-00095-of-000096.safetensors": "db95f23534af1cb3b09d321d632b87f2103865fda2e96734c83379d80c114cfe",
    "model-00096-of-000096.safetensors": "1912e9c59d01fe3962cab478be9c7546482b35ce2c19bea63dc990ee0fdcd4c2",
}
# Twelve layers per attention residual block. The split assigns twelve DSA
# layers to each stage and keeps every DSpark auxiliary input on the last.
STAGES = {
    "front": (0, 48), "back": (48, 93), "full": (0, 93), "probe": (0, 4),
    "probe-front": (0, 4), "probe-back": (4, 8), "probe-full": (0, 8),
}
SEND_STAGES = {"front", "probe-front"}
RECEIVE_STAGES = {"back", "probe-back"}
WIDTHS = {"U8": 1, "I8": 1, "U64": 8, "I64": 8, "BF16": 2, "F32": 4, "F16": 2}


def verified(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"{path.name} failed its SHA-256 check")
    return path


def validate_manifest(value):
    if (value.get("format"), value.get("version"), value.get("source"), value.get("name")) != (
            "exlr8-v4-manifest", "1", SOURCE, "k1p5"):
        raise ValueError("expected K3.1 EXLR8 v4 K1.5 from the pinned BF16 base")
    if value.get("requires") != {"trellis": ["k1p5 pmul1x-f16", "k2 pmul1x-f16"], "stores": [], "mixing": "none"}:
        raise ValueError("unsupported EXLR8 codebook or mixed storage")
    layers = value["layers"]
    if set(layers) != {str(i) for i in range(1, 93)}:
        raise ValueError("expected all 92 routed layers")
    expected = {"gate": [[1.5] * 24] * 896, "up": [[1.5] * 24] * 896, "down": [1.5] * 896,
                "shared": {"gate": [2] * 48, "up": [2] * 48, "down": 2}}
    for key, layer in layers.items():
        if layer != expected:
            raise ValueError(f"nonuniform EXLR8 layout in layer {key}")


def tensor_ranges(path):
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        length, = struct.unpack("<Q", f.read(8))
        if not 0 < length <= min(16 << 20, size - 8):
            raise ValueError(f"invalid header length in {path.name}")
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    cursor = 0
    for name, item in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        start, end = item["data_offsets"]
        if (start != cursor or end < start or end > size - 8 - length
                or any(type(v) is not int or v < 0 for v in item["shape"])
                or end - start != math.prod(item["shape"]) * WIDTHS[item["dtype"]]):
            raise ValueError(f"invalid range for {name} in {path.name}")
        cursor = end
        yield name, item, 8 + length + start, end - start
    if cursor != size - 8 - length:
        raise ValueError(f"trailing bytes in {path.name}")


def dense_name(name, layer):
    if name.startswith("__pad.") or name.endswith((".record", ".checksum")):
        return None
    if name.endswith(".bf16"):
        name = name[:-5] + ".weight"
    if layer is not None:
        return f"language_model.model.layers.{layer}.{name}"
    if name == "lm_head.weight":
        return "language_model.lm_head.weight"
    return "language_model.model." + name


def rewrap(source, destination, layer):
    header, ranges, size = {}, [], 0
    for name, item, offset, nbytes in tensor_ranges(source):
        key = dense_name(name, layer)
        if key is None:
            continue
        if key in header or item["dtype"] not in ("BF16", "F32"):
            raise ValueError(f"unexpected dense entry {key}")
        header[key] = {**item, "data_offsets": [size, size + nbytes]}
        ranges.append((offset, nbytes))
        size += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with source.open("rb") as src, destination.open("xb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw)
        for offset, nbytes in ranges:
            src.seek(offset)
            while nbytes:
                chunk = src.read(min(nbytes, 8 << 20))
                if not chunk:
                    raise EOFError(source.name)
                out.write(chunk)
                nbytes -= len(chunk)
    return header, size


def stage_config(raw, stage, checksum):
    first, stop = STAGES[stage]
    config = json.loads(json.dumps(raw))
    c = config["text_config"]
    if (config["architectures"], c["num_hidden_layers"], c["attn_res_block_size"],
            c["num_experts"], c["num_experts_per_token"], c["first_k_dense_replace"]) != (
            ["KimiK31ForConditionalGeneration"], 93, 12, 896, 16, 1):
        raise ValueError("unexpected Kimi K3.1 architecture")
    c["quantization_config"] = {
        "quant_method": "exlr8", "format": "pmul1x-f16", "manifest_sha256": checksum,
        "bundle_sha256": SUMS_SHA, "stage": stage, "first_layer": first,
    }
    for group, field in (("linear_attn_config", "kda_layers"), ("linear_attn_config", "full_attn_layers"),
                         ("dsa_config", "dsa_layers")):
        c[group][field] = [i - first for i in c[group][field] if first < i <= stop]
    c["num_hidden_layers"] = stop - first
    c["first_k_dense_replace"] = int(first == 0)
    return config


def _write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2)
        f.write("\n")


def _link(src, dst):
    dst.symlink_to(os.path.relpath(src.resolve(strict=True), dst.parent))


def prepare_snapshot(target, vision, draft, output, stage):
    first, stop = STAGES[stage]
    sums = verified(target / "SHA256SUMS", SUMS_SHA)
    hashes = {name: digest for digest, name in (line.split(maxsplit=1) for line in sums.read_text().splitlines())}
    metadata = verified(target / MANIFEST, hashes[MANIFEST])
    validate_manifest(json.loads(metadata.read_text()))
    raw = json.loads(verified(target / "config.json", hashes["config.json"]).read_text())
    config = stage_config(raw, stage, hashes[MANIFEST])
    if (vision / "config.json").read_bytes() != (target / "config.json").read_bytes():
        raise ValueError("the supplied projector and tower belong to a different model")
    if output.exists():
        raise FileExistsError(output)
    tmp = output.with_name(f"{output.name}.building-{os.getpid()}")
    tmp.mkdir(mode=0o700, parents=True)
    by_name, byte_count = {}, 0
    (tmp / "experts").mkdir()
    _link(metadata, tmp / "exlr8-manifest.json")
    _link(sums, tmp / "SHA256SUMS")
    for name in ("tokenizer.json", "tokenizer_config.json", "tiktoken.model", "preprocessor_config.json", "generation_config.json"):
        _link(verified(target / name, hashes[name]), tmp / name)
    for name, digest in VISION.items():
        path = verified(vision / name, digest)
        _link(path, tmp / name)
        for key, _, _, size in tensor_ranges(path):
            if key in by_name or not key.startswith(("vision_tower.", "mm_projector.")):
                raise ValueError(f"unexpected vision tensor {key}")
            by_name[key] = name
            byte_count += size
    if len(by_name) != 168:
        raise ValueError("expected 165 vision and three projector tensors")
    if stop == 93:
        spec = json.loads(verified(draft / "config.json", DRAFT_CONFIG).read_text())
        taps = spec["aux_hidden_state_layer_ids"]
        if taps != [76, 80, 84, 88, 92] or min(taps) <= first:
            raise ValueError("the draft must take all five inputs from the final stage")
        spec["aux_hidden_state_layer_ids"] = [i - first for i in taps]
        (tmp / "dspark").mkdir()
        _write_json(tmp / "dspark/config.json", spec)
        _link(verified(draft / "model.safetensors", DRAFT_WEIGHTS), tmp / "dspark/model.safetensors")
    packed = 0
    for index in [None, *range(first, stop)]:
        name = "exlr8-vocab.safetensors" if index is None else f"exlr8-dense-{index:03}.safetensors"
        rel = f"dense/{name}"
        header, size = rewrap(verified(target / rel, hashes[rel]), tmp / name, None if index is None else index - first)
        if by_name.keys() & header.keys():
            raise ValueError("duplicate dense keys")
        by_name.update(dict.fromkeys(header, name))
        byte_count += size
        if index:
            for suffix in ("index", "k1p5", "k2"):
                rel = f"experts/exlr8-layer-{index:03}.{suffix}.safetensors"
                path = verified(target / rel, hashes[rel])
                _link(path, tmp / rel)
                packed += path.stat().st_size
        print(name, "dense and vision bytes", byte_count, "packed bytes", packed, flush=True)
    _write_json(tmp / "model.safetensors.index.json", {"weight_map": by_name, "metadata": {"total_size": byte_count}})
    _write_json(tmp / "exlr8-size.json", {"dense_bytes": byte_count, "packed_bytes": packed, "stage": stage})
    _write_json(tmp / "config.json", config)
    tmp.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("target", "vision", "draft", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    prepare_snapshot(**vars(parser.parse_args()))
