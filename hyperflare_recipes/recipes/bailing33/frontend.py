# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Annotate the bundled Ling-3.3-Flash Bailing V3 chat template for Helios."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ignition.preparation.frontend import verified_text_asset

ASSETS = Path(__file__).with_name("assets")
PATCH_PATH = ASSETS / "chat_template.patch.json"


def annotate_bailing_template(source: bytes, patch_path: Path = PATCH_PATH) -> dict[str, str]:
    """Apply the verified Bailing V3 template patch without bundling upstream source text.

    1. Validates ``source`` against the pinned upstream SHA-256.
    2. Applies the exact replacement on line 37 so ``<|vision_end|>`` is followed by ``\\n``
       (matching ``BailingMM2Processor._expand_image_tokens`` pre-tokenizer BPE boundaries and
       3D MRoPE coordinates bit-for-bit on single- and multi-image prompts).
    3. Inserts ``{%- mark -%}`` after every closed turn terminator ``<|role_end|>`` so Helios's
       template compiler accepts turn-boundary marking.
    4. Validates the patched bytes against ``result_sha256`` and returns an inline verified asset.
    """
    patch = json.loads(patch_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(source).hexdigest()
    if digest != patch["source_sha256"]:
        raise ValueError(
            f"checkpoint chat template does not match {patch_path}: its SHA-256 is {digest}, "
            f"and the patch applies to {patch['source_sha256']}"
        )

    patched = source
    for entry in sorted(patch.get("replacements", ()), key=lambda item: item["offset"], reverse=True):
        offset = entry["offset"]
        old_bytes = entry["old"].encode("utf-8")
        new_bytes = entry["new"].encode("utf-8")
        if type(offset) is not int or patched[offset : offset + len(old_bytes)] != old_bytes:
            raise ValueError(f"invalid template replacement at offset {offset!r} in {patch_path}")
        patched = patched[:offset] + new_bytes + patched[offset + len(old_bytes) :]

    parts: list[bytes] = []
    previous = 0
    for offset in patch["insertions"]:
        if type(offset) is not int or not previous <= offset <= len(patched):
            raise ValueError(f"invalid template insertion offset {offset!r} in {patch_path}")
        parts.extend((patched[previous:offset], b"{%- mark -%}"))
        previous = offset
    contents = b"".join((*parts, patched[previous:]))

    result_digest = hashlib.sha256(contents).hexdigest()
    if result_digest != patch["result_sha256"]:
        raise ValueError(
            f"patched chat template digest {result_digest} does not match {patch['result_sha256']} in {patch_path}"
        )
    return verified_text_asset(contents.decode("utf-8"))


def chat_template_asset(snapshot: str | Path) -> dict[str, str]:
    """Return the verified, turn-marked Bailing V3 chat template asset for a checkpoint snapshot."""
    source = (Path(snapshot) / "chat_template.jinja").read_bytes()
    return annotate_bailing_template(source)
