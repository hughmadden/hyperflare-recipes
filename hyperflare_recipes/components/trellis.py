# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Dense EXL3 Trellis weight storage, 128-aligned slicing, and prepared execution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from ignition.preparation.persistent import persistent_cat, persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container

__all__ = [
    "EXL3LinearWeight",
    "EXL3MultiLinearWeight",
    "EXL3_MCG_SENTINEL",
    "EXL3_MUL1_SENTINEL",
    "PreparedTrellisLinear",
    "TrellisWorkspace",
    "load_exl3_linear_weight",
]

EXL3_MUL1_SENTINEL = 0x83DCD12D
EXL3_MCG_SENTINEL = 0xCBAC1FED
EXL3_HADAMARD_BLOCK_SIZE = 128
EXL3_TILE_SIZE = 16
EXL3_SUPPORTED_BITS = (2, 3, 4, 5, 6)
EXL3_CODEBOOKS = ("mul1", "mcg")
_EXL3_SENTINELS = {"mul1": EXL3_MUL1_SENTINEL, "mcg": EXL3_MCG_SENTINEL}
_TRELLIS_SCRATCH_ALIGNMENT = 16
_TRELLIS_BLOCK_ROWS = (8, 16, 32, 48, 64)
# SM120 default for device-less geometry calculations; callers target SM121 explicitly.
_DEFAULT_TRELLIS_SM_COUNT = 188
_TRELLIS_PLANS: dict[int, tuple["PreparedTrellisLinear", int]] = {}


def _require_aligned_slice(start: int, length: int, limit: int, name: str) -> None:
    if type(start) is not int or type(length) is not int:
        raise ValueError(f"{name} slice bounds must be integers")
    if start < 0 or length <= 0 or start + length > limit:
        raise ValueError(f"{name} slice ({start}, {length}) lies outside extent {limit}")
    if start % EXL3_HADAMARD_BLOCK_SIZE:
        raise ValueError(
            f"{name} slice start={start} must align to the {EXL3_HADAMARD_BLOCK_SIZE}-channel Hadamard block"
        )
    if length % EXL3_HADAMARD_BLOCK_SIZE:
        raise ValueError(
            f"{name} slice length={length} must align to the {EXL3_HADAMARD_BLOCK_SIZE}-channel Hadamard block"
        )


def _copy_tensor_provenance(source: torch.Tensor, destination: torch.Tensor) -> None:
    try:
        from ignition.preparation import provenance

        recorded = provenance.lookup(source)
        if recorded is None or provenance.lookup(destination) is not None:
            return
        provenance.record_sources(
            destination,
            recorded["sources"],
            packing=recorded["packing"],
            statistics_domain=recorded["statistics_domain"],
            packing_parameters=recorded.get("packing_parameters"),
        )
    except Exception:
        pass


def _record_merged_provenance(
    destination: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    axis: int,
) -> None:
    try:
        from ignition.preparation import provenance

        if provenance.lookup(destination) is not None:
            return
        merged = []
        for tensor in sources:
            recorded = provenance.lookup(tensor)
            if recorded is None:
                return
            for entry in recorded["sources"]:
                item = dict(entry)
                item["concatenation_axis"] = axis
                merged.append(item)
        if not merged:
            return
        provenance.record_sources(
            destination,
            merged,
            packing=str(destination.dtype).removeprefix("torch."),
            concatenation_axis=axis,
            statistics_domain="tensor",
        )
    except Exception:
        pass


def _exact_float16_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    if (
        left.shape != right.shape
        or left.dtype != right.dtype
        or left.device != right.device
    ):
        return False
    return torch.equal(
        left.contiguous().view(torch.int16),
        right.contiguous().view(torch.int16),
    )


@weight_container(("trellis", "suh", "svh"))
@dataclass(frozen=True)
class EXL3LinearWeight:
    """One dense EXL3 linear layer in checkpoint-native Hadamard-trellis form.

    ``trellis`` has shape ``[K // 16, N // 16, 16 * bits]`` in int16; ``suh``
    and ``svh`` are the FP16 per-input and per-output Hadamard scale vectors.
    """

    trellis: torch.Tensor
    suh: torch.Tensor
    svh: torch.Tensor
    bits: int
    codebook: str
    in_features: int
    out_features: int

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits not in EXL3_SUPPORTED_BITS:
            raise ValueError(
                f"EXL3 linear bits must be one of {EXL3_SUPPORTED_BITS}, got {self.bits!r}"
            )
        codebook = (
            self.codebook.strip().lower()
            if isinstance(self.codebook, str)
            else None
        )
        if codebook not in EXL3_CODEBOOKS:
            raise ValueError(
                f"EXL3 linear codebook must be one of {EXL3_CODEBOOKS}, got {self.codebook!r}"
            )
        if codebook != self.codebook:
            object.__setattr__(self, "codebook", codebook)
        if (
            type(self.in_features) is not int
            or type(self.out_features) is not int
            or self.in_features <= 0
            or self.out_features <= 0
            or self.in_features % EXL3_HADAMARD_BLOCK_SIZE
            or self.out_features % EXL3_HADAMARD_BLOCK_SIZE
        ):
            raise ValueError(
                "EXL3 linear input and output features must be positive multiples of "
                f"{EXL3_HADAMARD_BLOCK_SIZE}, got {self.in_features} x {self.out_features}"
            )
        if not isinstance(self.trellis, torch.Tensor) or self.trellis.dtype != torch.int16:
            raise TypeError("EXL3 linear trellis must be a torch.int16 tensor")
        expected_shape = (
            self.in_features // EXL3_TILE_SIZE,
            self.out_features // EXL3_TILE_SIZE,
            EXL3_TILE_SIZE * self.bits,
        )
        if tuple(self.trellis.shape) != expected_shape:
            raise ValueError(
                f"EXL3 linear trellis shape must be {expected_shape}, got {tuple(self.trellis.shape)}"
            )
        for name, scale, width in (
            ("suh", self.suh, self.in_features),
            ("svh", self.svh, self.out_features),
        ):
            if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float16:
                raise TypeError(f"EXL3 linear {name} must be a torch.float16 tensor")
            if tuple(scale.shape) != (width,):
                raise ValueError(
                    f"EXL3 linear {name} shape must be {(width,)}, got {tuple(scale.shape)}"
                )
            if scale.device != self.trellis.device:
                raise ValueError(
                    f"EXL3 linear {name} device {scale.device} differs from trellis device {self.trellis.device}"
                )

    def slice_out(self, start: int, length: int) -> EXL3LinearWeight:
        """Select ``length`` output rows starting at a 128-aligned ``start``."""
        _require_aligned_slice(start, length, self.out_features, "output")
        tile_start = start // EXL3_TILE_SIZE
        tile_stop = (start + length) // EXL3_TILE_SIZE
        return type(self)(
            trellis=self.trellis[:, tile_start:tile_stop, :].contiguous(),
            suh=self.suh,
            svh=self.svh[start : start + length].contiguous(),
            bits=self.bits,
            codebook=self.codebook,
            in_features=self.in_features,
            out_features=length,
        )

    def slice_in(self, start: int, length: int) -> EXL3LinearWeight:
        """Select ``length`` input channels starting at a 128-aligned ``start``."""
        _require_aligned_slice(start, length, self.in_features, "input")
        tile_start = start // EXL3_TILE_SIZE
        tile_stop = (start + length) // EXL3_TILE_SIZE
        return type(self)(
            trellis=self.trellis[tile_start:tile_stop, :, :].contiguous(),
            suh=self.suh[start : start + length].contiguous(),
            svh=self.svh,
            bits=self.bits,
            codebook=self.codebook,
            in_features=length,
            out_features=self.out_features,
        )

    def to_persistent(self) -> EXL3LinearWeight:
        """Copy a temporary EXL3 weight into persistent core storage preserving provenance."""
        trellis = persistent_copy(self.trellis)
        suh = persistent_copy(self.suh)
        svh = persistent_copy(self.svh)
        _copy_tensor_provenance(self.trellis, trellis)
        _copy_tensor_provenance(self.suh, suh)
        _copy_tensor_provenance(self.svh, svh)
        return type(self)(
            trellis=trellis,
            suh=suh,
            svh=svh,
            bits=self.bits,
            codebook=self.codebook,
            in_features=self.in_features,
            out_features=self.out_features,
        )

    @classmethod
    def concat_out_same_suh(cls, parts: Sequence[EXL3LinearWeight]) -> EXL3LinearWeight:
        """Concatenate output slices that share one input Hadamard scale vector.

        This is exact because each 128-channel Hadamard output block is
        independent; it assembles Quokka TP slices of ``in_proj_qkv`` without
        touching the source trellis tiles.
        """
        parts = tuple(parts)
        if not parts:
            raise ValueError("EXL3 output concatenation requires at least one weight")
        if any(not isinstance(part, cls) for part in parts):
            raise TypeError("EXL3 output concatenation requires EXL3LinearWeight parts")
        first = parts[0]
        for part in parts[1:]:
            if part.in_features != first.in_features:
                raise ValueError(
                    "EXL3 output concatenation requires identical in_features, "
                    f"got {part.in_features} and {first.in_features}"
                )
            if part.bits != first.bits:
                raise ValueError(
                    "EXL3 output concatenation requires identical bitrates, "
                    f"got K{part.bits} and K{first.bits}"
                )
            if part.codebook != first.codebook:
                raise ValueError(
                    "EXL3 output concatenation requires identical codebooks, "
                    f"got {part.codebook!r} and {first.codebook!r}"
                )
            if not _exact_float16_equal(part.suh, first.suh):
                raise ValueError(
                    "EXL3 output concatenation requires identical suh scale vectors"
                )
        if len(parts) == 1:
            return first
        trellis = persistent_cat(tuple(part.trellis for part in parts), dim=1)
        svh = persistent_cat(tuple(part.svh for part in parts), dim=0)
        return cls(
            trellis=trellis,
            suh=first.suh,
            svh=svh,
            bits=first.bits,
            codebook=first.codebook,
            in_features=first.in_features,
            out_features=sum(part.out_features for part in parts),
        )


@weight_container(("trellis", "suh", "svh"))
@dataclass(frozen=True)
class EXL3MultiLinearWeight:
    """Rate-tied sibling EXL3 projections sharing one concatenated-N Trellis GEMM.

    ``trellis`` has shape ``[K // 16, sum(N_s) // 16, 16 * bits]`` (int16),
    ``suh`` is 1D ``[S * K]`` (fp16, concatenated along axis 0 so core
    provenance reconstructs directly from 1D checkpoint ``.suh`` tensors), and
    ``svh`` is 1D ``[sum(N_s)]`` (fp16).
    """

    trellis: torch.Tensor
    suh: torch.Tensor
    svh: torch.Tensor
    bits: int
    codebook: str
    in_features: int
    out_features: int
    multi_a_n_bounds: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits not in EXL3_SUPPORTED_BITS:
            raise ValueError(
                f"EXL3 multi-linear bits must be one of {EXL3_SUPPORTED_BITS}, got {self.bits!r}"
            )
        codebook = (
            self.codebook.strip().lower()
            if isinstance(self.codebook, str)
            else None
        )
        if codebook not in EXL3_CODEBOOKS:
            raise ValueError(
                f"EXL3 multi-linear codebook must be one of {EXL3_CODEBOOKS}, got {self.codebook!r}"
            )
        if codebook != self.codebook:
            object.__setattr__(self, "codebook", codebook)
        if (
            type(self.in_features) is not int
            or type(self.out_features) is not int
            or self.in_features <= 0
            or self.out_features <= 0
            or self.in_features % EXL3_HADAMARD_BLOCK_SIZE
            or self.out_features % EXL3_HADAMARD_BLOCK_SIZE
        ):
            raise ValueError(
                "EXL3 multi-linear input and output features must be positive multiples of "
                f"{EXL3_HADAMARD_BLOCK_SIZE}, got {self.in_features} x {self.out_features}"
            )
        bounds = tuple(self.multi_a_n_bounds)
        if len(bounds) not in (1, 2):
            raise ValueError(
                f"EXL3 multi-linear requires 2 or 3 sibling projections (1 or 2 bounds), got {bounds!r}"
            )
        prev = 0
        for bound in bounds:
            if (
                type(bound) is not int
                or not (prev < bound < self.out_features)
                or bound % EXL3_HADAMARD_BLOCK_SIZE
            ):
                raise ValueError(
                    "EXL3 multi-linear bounds must be strictly increasing positive multiples of "
                    f"{EXL3_HADAMARD_BLOCK_SIZE} below {self.out_features}, got {bounds!r}"
                )
            prev = bound
        if bounds != self.multi_a_n_bounds:
            object.__setattr__(self, "multi_a_n_bounds", bounds)
        if not isinstance(self.trellis, torch.Tensor) or self.trellis.dtype != torch.int16:
            raise TypeError("EXL3 multi-linear trellis must be a torch.int16 tensor")
        expected_shape = (
            self.in_features // EXL3_TILE_SIZE,
            self.out_features // EXL3_TILE_SIZE,
            EXL3_TILE_SIZE * self.bits,
        )
        if tuple(self.trellis.shape) != expected_shape:
            raise ValueError(
                f"EXL3 multi-linear trellis shape must be {expected_shape}, got {tuple(self.trellis.shape)}"
            )
        count = len(bounds) + 1
        for name, scale, width in (
            ("suh", self.suh, count * self.in_features),
            ("svh", self.svh, self.out_features),
        ):
            if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float16:
                raise TypeError(f"EXL3 multi-linear {name} must be a torch.float16 tensor")
            if tuple(scale.shape) != (width,):
                raise ValueError(
                    f"EXL3 multi-linear {name} shape must be {(width,)}, got {tuple(scale.shape)}"
                )
            if scale.device != self.trellis.device:
                raise ValueError(
                    f"EXL3 multi-linear {name} device {scale.device} differs from trellis device {self.trellis.device}"
                )

    @property
    def multi_a_count(self) -> int:
        return len(self.multi_a_n_bounds) + 1

    @property
    def split_widths(self) -> tuple[int, ...]:
        edges = (0, *self.multi_a_n_bounds, self.out_features)
        return tuple(edges[i + 1] - edges[i] for i in range(len(edges) - 1))

    @property
    def suh_2d(self) -> torch.Tensor:
        return self.suh.view(self.multi_a_count, self.in_features)

    @classmethod
    def from_siblings(cls, parts: Sequence[EXL3LinearWeight]) -> EXL3MultiLinearWeight:
        """Fuse 2 or 3 rate-tied sibling EXL3 projections sharing one input ``x``."""
        parts = tuple(parts)
        if len(parts) not in (2, 3):
            raise ValueError(f"EXL3 multi-linear fusion requires 2 or 3 siblings, got {len(parts)}")
        if any(not isinstance(part, EXL3LinearWeight) for part in parts):
            raise TypeError("EXL3 multi-linear fusion requires EXL3LinearWeight siblings")
        first = parts[0]
        for part in parts[1:]:
            if part.in_features != first.in_features:
                raise ValueError(
                    "EXL3 multi-linear fusion requires identical in_features, "
                    f"got {part.in_features} and {first.in_features}"
                )
            if part.bits != first.bits:
                raise ValueError(
                    "EXL3 multi-linear fusion requires identical bitrates, "
                    f"got K{part.bits} and K{first.bits}"
                )
            if part.codebook != first.codebook:
                raise ValueError(
                    "EXL3 multi-linear fusion requires identical codebooks, "
                    f"got {part.codebook!r} and {first.codebook!r}"
                )
            if part.trellis.device != first.trellis.device:
                raise ValueError("EXL3 multi-linear fusion requires siblings on one device")
        bounds: list[int] = []
        running = 0
        for part in parts[:-1]:
            running += part.out_features
            bounds.append(running)
        total_out = running + parts[-1].out_features
        trellis = persistent_cat(tuple(part.trellis for part in parts), dim=1)
        suh = persistent_cat(tuple(part.suh for part in parts), dim=0)
        svh = persistent_cat(tuple(part.svh for part in parts), dim=0)
        _record_merged_provenance(trellis, tuple(part.trellis for part in parts), axis=1)
        _record_merged_provenance(suh, tuple(part.suh for part in parts), axis=0)
        _record_merged_provenance(svh, tuple(part.svh for part in parts), axis=0)
        return cls(
            trellis=trellis,
            suh=suh,
            svh=svh,
            bits=first.bits,
            codebook=first.codebook,
            in_features=first.in_features,
            out_features=total_out,
            multi_a_n_bounds=tuple(bounds),
        )

    def slice_siblings(self, start_index: int, end_index: int) -> EXL3LinearWeight | EXL3MultiLinearWeight:
        """Extract a contiguous subset of siblings ``[start_index, end_index)``."""
        count = self.multi_a_count
        if (
            type(start_index) is not int
            or type(end_index) is not int
            or not (0 <= start_index < end_index <= count)
        ):
            raise ValueError(
                f"invalid sibling slice [{start_index}, {end_index}) for {count} siblings"
            )
        if start_index == 0 and end_index == count:
            return self
        edges = (0, *self.multi_a_n_bounds, self.out_features)
        col_start, col_stop = edges[start_index], edges[end_index]
        tile_start, tile_stop = col_start // EXL3_TILE_SIZE, col_stop // EXL3_TILE_SIZE
        trellis = persistent_copy(self.trellis[:, tile_start:tile_stop, :].contiguous())
        suh = persistent_copy(
            self.suh[start_index * self.in_features : end_index * self.in_features].contiguous()
        )
        svh = persistent_copy(self.svh[col_start:col_stop].contiguous())
        try:
            from ignition.preparation import provenance
        except ImportError:
            provenance = None
        if provenance is not None:
            for src_t, dst_t, axis in (
                (self.trellis, trellis, 1),
                (self.suh, suh, 0),
                (self.svh, svh, 0),
            ):
                rec = provenance.lookup(src_t)
                if rec is None:
                    continue
                if len(rec["sources"]) != count:
                    raise ValueError(
                        f"EXL3MultiLinearWeight.slice_siblings requires one provenance source "
                        f"per sibling ({count}), got {len(rec['sources'])} on axis {axis}"
                    )
                sub_sources = rec["sources"][start_index:end_index]
                provenance.record_sources(
                    dst_t,
                    sub_sources,
                    packing=rec["packing"],
                    concatenation_axis=axis,
                    statistics_domain=rec["statistics_domain"],
                )
        selected = end_index - start_index
        if selected == 1:
            return EXL3LinearWeight(
                trellis=trellis,
                suh=suh,
                svh=svh,
                bits=self.bits,
                codebook=self.codebook,
                in_features=self.in_features,
                out_features=col_stop - col_start,
            )
        sub_bounds = tuple(edges[i] - col_start for i in range(start_index + 1, end_index))
        return EXL3MultiLinearWeight(
            trellis=trellis,
            suh=suh,
            svh=svh,
            bits=self.bits,
            codebook=self.codebook,
            in_features=self.in_features,
            out_features=col_stop - col_start,
            multi_a_n_bounds=sub_bounds,
        )


def _source_map(loader):
    sources = getattr(loader, "_sources", None)
    if isinstance(sources, dict):
        return sources
    manifest = getattr(loader, "manifest", None)
    tensors = getattr(manifest, "tensors", None)
    if isinstance(tensors, dict):
        return tensors
    return None


def _has_source(loader, key: str) -> bool | None:
    sources = _source_map(loader)
    if sources is None:
        return None
    return key in sources


def _source_tensor(loader, key: str) -> torch.Tensor | None:
    sources = getattr(loader, "_sources", None)
    if isinstance(sources, dict):
        value = sources.get(key)
        return value if isinstance(value, torch.Tensor) else None
    return None


def _tile_geometry_from_tensor(tensor: torch.Tensor, name: str) -> tuple[int, int, int, int]:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a tensor source")
    if tensor.ndim != 3:
        raise ValueError(f"{name}: expected 3D trellis, got shape {tuple(tensor.shape)}")
    if tensor.dtype == torch.int16:
        words_per_bit = EXL3_TILE_SIZE
    elif tensor.dtype == torch.int32:
        words_per_bit = EXL3_TILE_SIZE // 2
    else:
        raise TypeError(
            f"{name}: expected int16 or byte-identical int32 trellis, got {tensor.dtype}"
        )
    tile_words = int(tensor.shape[-1])
    if tile_words <= 0 or tile_words % words_per_bit:
        raise ValueError(
            f"{name}: invalid tile width {tile_words} for {tensor.dtype}"
        )
    bits = tile_words // words_per_bit
    if bits not in EXL3_SUPPORTED_BITS:
        raise ValueError(
            f"{name}: expected EXL3 bitrate one of {EXL3_SUPPORTED_BITS}, got K{bits}"
        )
    k_tiles, n_tiles = int(tensor.shape[0]), int(tensor.shape[1])
    in_features = k_tiles * EXL3_TILE_SIZE
    out_features = n_tiles * EXL3_TILE_SIZE
    if (
        in_features <= 0
        or out_features <= 0
        or in_features % EXL3_HADAMARD_BLOCK_SIZE
        or out_features % EXL3_HADAMARD_BLOCK_SIZE
    ):
        raise ValueError(
            f"{name}: EXL3 trellis requires 128-aligned K and N, got K={in_features} N={out_features}"
        )
    return bits, in_features, out_features, EXL3_TILE_SIZE * bits


def _as_int16_trellis(
    tensor: torch.Tensor,
    *,
    bits: int,
    expected_shape: tuple[int, int, int],
    name: str,
) -> torch.Tensor:
    if tensor.dtype == torch.int32:
        tensor = tensor.contiguous().view(torch.int16)
    elif tensor.dtype != torch.int16:
        raise TypeError(f"{name}: expected int16 or byte-identical int32 trellis, got {tensor.dtype}")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"{name}: expected int16 trellis shape {expected_shape}, got {tuple(tensor.shape)}"
        )
    return tensor.contiguous()


def _parse_slice_pair(value, *, name: str) -> tuple[int, int]:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(type(item) is not int for item in value)
    ):
        raise ValueError(f"{name} must be a (start, length) integer pair, got {value!r}")
    start, length = value
    if start < 0 or length <= 0:
        raise ValueError(f"{name} must have nonnegative start and positive length, got {value!r}")
    return start, length


def _validate_marker(
    loader,
    key_prefix: str,
) -> str:
    has_mul1 = _has_source(loader, f"{key_prefix}.mul1")
    has_mcg = _has_source(loader, f"{key_prefix}.mcg")
    if has_mul1 and has_mcg:
        raise ValueError(f"{key_prefix}: EXL3 weight declares both .mul1 and .mcg sentinels")
    if has_mul1 is not None:
        if not has_mul1 and not has_mcg:
            raise ValueError(
                f"{key_prefix}: missing EXL3 codebook sentinel (.mul1 or .mcg)"
            )
        marker_name = "mul1" if has_mul1 else "mcg"
        marker = _load_tensors(loader, (f"{key_prefix}.{marker_name}",), (None,), temporary=True)[0]
    else:
        markers = []
        for candidate in ("mul1", "mcg"):
            try:
                marker = _load_tensors(loader, (f"{key_prefix}.{candidate}",), (None,), temporary=True)[0]
            except (KeyError, FileNotFoundError):
                continue
            markers.append((candidate, marker))
        if len(markers) != 1:
            raise ValueError(
                f"{key_prefix}: expected exactly one EXL3 codebook sentinel (.mul1 or .mcg)"
            )
        marker_name, marker = markers[0]
    if (
        not isinstance(marker, torch.Tensor)
        or marker.numel() != 1
        or marker.dtype not in (torch.int32, torch.uint32, torch.int64)
    ):
        raise ValueError(
            f"{key_prefix}.{marker_name}: expected scalar integer sentinel, "
            f"got {getattr(marker, 'dtype', type(marker).__name__)}"
        )
    actual = int(marker.item()) & 0xFFFFFFFF
    expected = _EXL3_SENTINELS[marker_name]
    if actual != expected:
        raise ValueError(
            f"{key_prefix}.{marker_name}: expected EXL3 {marker_name.upper()} sentinel "
            f"{expected:#010x}, got {actual:#010x}"
        )
    return marker_name


def _supports_temporary_kwarg(fn) -> bool:
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if "temporary" in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _load_tensors(loader, names, extents, *, temporary: bool = False):
    if len(names) == 1 and not isinstance(names, tuple):
        names = (names,)
        extents = (extents,)
    if hasattr(loader, "load_tensors"):
        kwargs = {}
        if not all(extent is None for extent in extents):
            kwargs["extents"] = tuple(extents)
        if temporary and _supports_temporary_kwarg(loader.load_tensors):
            kwargs["temporary"] = True
        return tuple(loader.load_tensors(tuple(names), **kwargs))
    use_temp = temporary and _supports_temporary_kwarg(loader.load_tensor)
    if not all(extent is None for extent in extents):
        result = []
        for name, extent in zip(names, extents, strict=True):
            kwargs = {"extent": extent}
            if use_temp:
                kwargs["temporary"] = True
            result.append(loader.load_tensor(name, **kwargs))
        return tuple(result)
    result = []
    for name in names:
        if use_temp:
            result.append(loader.load_tensor(name, temporary=True))
        else:
            result.append(loader.load_tensor(name))
    return tuple(result)


def _record_single_provenance(loader, tensor, source_key, source_shape, extent):
    if source_shape is None:
        return
    try:
        from ignition.preparation import provenance

        if provenance.lookup(tensor) is not None:
            return
        provenance.record(
            tensor,
            tensor_name=source_key,
            ranges=provenance.ranges_of(extent, source_shape),
            packing=str(tensor.dtype).removeprefix("torch."),
        )
    except Exception:
        # Provenance is optional for standalone component tests without an active core.
        pass


def load_exl3_linear_weight(
    loader,
    key_prefix: str,
    *,
    out_slice: tuple[int, int] | None = None,
    in_slice: tuple[int, int] | None = None,
    multi_out_slices: Sequence[tuple[int, int]] | None = None,
    temporary: bool = False,
) -> EXL3LinearWeight:
    """Load one dense EXL3 linear projection from ``loader`` on its device.

    Accepts ``out_slice`` / ``in_slice`` (128-aligned output or input windows)
    or ``multi_out_slices`` for disjoint output windows sharing one input
    vector, such as Quokka ``in_proj_qkv`` TP slices ``[Q_r, K_r, V_r]``.
    """
    if not isinstance(key_prefix, str) or not key_prefix:
        raise ValueError("EXL3 weight key prefix must be a nonempty string")
    if sum(value is not None for value in (out_slice, in_slice, multi_out_slices)) > 1:
        raise ValueError(
            "EXL3 loading accepts only one of out_slice, in_slice, or multi_out_slices"
        )
    multi = None
    if multi_out_slices is not None:
        if isinstance(multi_out_slices, (str, bytes)):
            raise ValueError("multi_out_slices must be a sequence of (start, length) pairs")
        multi = tuple(_parse_slice_pair(item, name="multi_out_slices") for item in multi_out_slices)
        if not multi:
            raise ValueError("multi_out_slices must contain at least one slice")
    out_pair = None if out_slice is None else _parse_slice_pair(out_slice, name="out_slice")
    in_pair = None if in_slice is None else _parse_slice_pair(in_slice, name="in_slice")

    trellis_key = f"{key_prefix}.trellis"
    suh_key = f"{key_prefix}.suh"
    svh_key = f"{key_prefix}.svh"
    sources = _source_map(loader)
    if sources is not None:
        missing = [
            key
            for key in (trellis_key, suh_key, svh_key)
            if key not in sources
        ]
        if missing:
            raise ValueError(f"{key_prefix}: missing EXL3 tensor(s): {', '.join(missing)}")
    codebook = _validate_marker(loader, key_prefix)

    trellis_source = _source_tensor(loader, trellis_key)
    if trellis_source is None:
        # Generic loader path: materialize full tensors, infer geometry, then
        # apply the same aligned slice operations.
        trellis, suh, svh = _load_tensors(
            loader, (trellis_key, suh_key, svh_key), (None, None, None), temporary=temporary
        )
        bits, in_features, out_features, _ = _tile_geometry_from_tensor(trellis, trellis_key)
        trellis = _as_int16_trellis(
            trellis,
            bits=bits,
            expected_shape=(
                in_features // EXL3_TILE_SIZE,
                out_features // EXL3_TILE_SIZE,
                EXL3_TILE_SIZE * bits,
            ),
            name=f"{trellis_key}.trellis",
        )
        weight = EXL3LinearWeight(
            trellis=trellis,
            suh=suh.contiguous(),
            svh=svh.contiguous(),
            bits=bits,
            codebook=codebook,
            in_features=in_features,
            out_features=out_features,
        )
        if out_pair is not None:
            weight = weight.slice_out(*out_pair)
        elif in_pair is not None:
            weight = weight.slice_in(*in_pair)
        elif multi is not None:
            weight = EXL3LinearWeight.concat_out_same_suh(
                [weight.slice_out(start, length) for start, length in multi]
            )
        return weight

    suh_source = _source_tensor(loader, suh_key)
    svh_source = _source_tensor(loader, svh_key)
    if suh_source is None or svh_source is None:
        raise ValueError(
            f"{key_prefix}: EXL3 source metadata must expose trellis, suh, and svh tensors"
        )
    bits, in_features, out_features, tile_words = _tile_geometry_from_tensor(
        trellis_source, f"{trellis_key}.trellis"
    )
    if suh_source.dtype != torch.float16 or tuple(suh_source.shape) != (in_features,):
        raise ValueError(
            f"{key_prefix}.suh: expected fp16[{in_features}], got "
            f"{suh_source.dtype} {tuple(suh_source.shape)}"
        )
    if svh_source.dtype != torch.float16 or tuple(svh_source.shape) != (out_features,):
        raise ValueError(
            f"{key_prefix}.svh: expected fp16[{out_features}], got "
            f"{svh_source.dtype} {tuple(svh_source.shape)}"
        )
    if out_pair is not None:
        _require_aligned_slice(out_pair[0], out_pair[1], out_features, "output")
    if in_pair is not None:
        _require_aligned_slice(in_pair[0], in_pair[1], in_features, "input")
    if multi is not None:
        for start, length in multi:
            _require_aligned_slice(start, length, out_features, "output")
        ordered = sorted(multi)
        for (_, prev_end), (next_start, _) in zip(
            [(s, s + l) for s, l in ordered], ordered[1:]
        ):
            if next_start < prev_end:
                raise ValueError("multi_out_slices slices must not overlap")

    source_trellis_shape = tuple(trellis_source.shape)
    if multi is not None:
        names = []
        extents = []
        for start, length in multi:
            names.append(trellis_key)
            extents.append(
                (
                    slice(None),
                    slice(start // EXL3_TILE_SIZE, (start + length) // EXL3_TILE_SIZE),
                    slice(None),
                )
            )
        for start, length in multi:
            names.append(svh_key)
            extents.append((slice(start, start + length),))
        names.append(suh_key)
        extents.append(None)
        loaded = _load_tensors(loader, tuple(names), tuple(extents), temporary=temporary)
        count = len(multi)
        trellis_parts = []
        svh_parts = []
        for index, (start, length) in enumerate(multi):
            part = loaded[index]
            trellis_parts.append(
                _as_int16_trellis(
                    part,
                    bits=bits,
                    expected_shape=(
                        in_features // EXL3_TILE_SIZE,
                        length // EXL3_TILE_SIZE,
                        tile_words,
                    ),
                    name=f"{trellis_key}.trellis",
                )
            )
            svh_part = loaded[count + index]
            if svh_part.dtype != torch.float16 or tuple(svh_part.shape) != (length,):
                raise ValueError(
                    f"{key_prefix}.svh: expected fp16[{length}] slice, got "
                    f"{svh_part.dtype} {tuple(svh_part.shape)}"
                )
            svh_parts.append(svh_part.contiguous())
        suh = loaded[-1]
        if suh.dtype != torch.float16 or tuple(suh.shape) != (in_features,):
            raise ValueError(
                f"{key_prefix}.suh: expected fp16[{in_features}], got "
                f"{suh.dtype} {tuple(suh.shape)}"
            )
        if len(multi) == 1:
            trellis = trellis_parts[0]
            svh = svh_parts[0]
        elif temporary:
            trellis = torch.cat(tuple(trellis_parts), dim=1)
            svh = torch.cat(tuple(svh_parts), dim=0)
        else:
            trellis = persistent_cat(tuple(trellis_parts), dim=1)
            svh = persistent_cat(tuple(svh_parts), dim=0)
        try:
            from ignition.preparation import provenance

            if provenance.lookup(trellis) is None:
                provenance.record_sources(
                    trellis,
                    [
                        dict(
                            tensor=trellis_key,
                            ranges=(
                                (0, in_features // EXL3_TILE_SIZE),
                                (start // EXL3_TILE_SIZE, (start + length) // EXL3_TILE_SIZE),
                                (0, source_trellis_shape[-1]),
                            ),
                        )
                        for start, length in multi
                    ],
                    packing=str(trellis.dtype).removeprefix("torch."),
                    concatenation_axis=1,
                    statistics_domain="tensor",
                )
            if len(multi) > 1 and provenance.lookup(svh) is None:
                provenance.record_sources(
                    svh,
                    [dict(tensor=svh_key, ranges=((start, start + length),)) for start, length in multi],
                    packing=str(svh.dtype).removeprefix("torch."),
                    concatenation_axis=0,
                    statistics_domain="tensor",
                )
        except Exception:
            pass
        return EXL3LinearWeight(
            trellis=trellis,
            suh=suh.contiguous(),
            svh=svh.contiguous(),
            bits=bits,
            codebook=codebook,
            in_features=in_features,
            out_features=sum(length for _, length in multi),
        )

    trellis_extent = None
    suh_extent = None
    svh_extent = None
    result_in = in_features
    result_out = out_features
    if out_pair is not None:
        start, length = out_pair
        trellis_extent = (
            slice(None),
            slice(start // EXL3_TILE_SIZE, (start + length) // EXL3_TILE_SIZE),
            slice(None),
        )
        svh_extent = (slice(start, start + length),)
        result_out = length
    elif in_pair is not None:
        start, length = in_pair
        trellis_extent = (
            slice(start // EXL3_TILE_SIZE, (start + length) // EXL3_TILE_SIZE),
            slice(None),
            slice(None),
        )
        suh_extent = (slice(start, start + length),)
        result_in = length
    trellis_loaded, suh_loaded, svh_loaded = _load_tensors(
        loader,
        (trellis_key, suh_key, svh_key),
        (trellis_extent, suh_extent, svh_extent),
        temporary=temporary,
    )
    trellis = _as_int16_trellis(
        trellis_loaded,
        bits=bits,
        expected_shape=(
            result_in // EXL3_TILE_SIZE,
            result_out // EXL3_TILE_SIZE,
            tile_words,
        ),
        name=f"{trellis_key}.trellis",
    )
    if suh_loaded.dtype != torch.float16 or tuple(suh_loaded.shape) != (result_in,):
        raise ValueError(
            f"{key_prefix}.suh: expected fp16[{result_in}], got "
            f"{suh_loaded.dtype} {tuple(suh_loaded.shape)}"
        )
    if svh_loaded.dtype != torch.float16 or tuple(svh_loaded.shape) != (result_out,):
        raise ValueError(
            f"{key_prefix}.svh: expected fp16[{result_out}], got "
            f"{svh_loaded.dtype} {tuple(svh_loaded.shape)}"
        )
    suh = suh_loaded.contiguous()
    svh = svh_loaded.contiguous()
    _record_single_provenance(
        loader, trellis, trellis_key, source_trellis_shape, trellis_extent
    )
    return EXL3LinearWeight(
        trellis=trellis,
        suh=suh,
        svh=svh,
        bits=bits,
        codebook=codebook,
        in_features=result_in,
        out_features=result_out,
    )


def _is_current_stream_capturing() -> bool:
    try:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _resolved_hadamard_supports_mixed(hadamard_128) -> bool:
    if hadamard_128 is None:
        try:
            from b12x.gemm import trellis_linear

            native = getattr(trellis_linear, "hadamard_128", None)
            return bool(getattr(native, "supports_mixed_dtype", False))
        except Exception:
            return False
    candidate = (
        hadamard_128
        if callable(hadamard_128)
        else getattr(hadamard_128, "had_r_128", None)
    )
    return bool(getattr(candidate, "supports_mixed_dtype", False))


def _resolve_trellis_sm_count(device: torch.device, sm_count: int | None) -> int:
    """Resolve the target SM count used to size the shared Trellis c_tmp buffer."""
    if sm_count is not None:
        if type(sm_count) is not int or sm_count <= 0:
            raise ValueError(f"Trellis workspace sm_count must be a positive integer, got {sm_count!r}")
        return sm_count
    if device.type == "cuda":
        try:
            return int(torch.cuda.get_device_properties(device).multi_processor_count)
        except Exception as error:
            if torch.cuda.is_available():
                raise RuntimeError(
                    f"cannot query CUDA SM count for Trellis workspace device {device}"
                ) from error
    return _DEFAULT_TRELLIS_SM_COUNT


def _require_scratch_alignment(tensor: torch.Tensor, name: str) -> None:
    if getattr(tensor, "fake_mode", None) is not None:
        return
    if tensor.data_ptr() % _TRELLIS_SCRATCH_ALIGNMENT:
        raise RuntimeError(
            f"{name} is not {_TRELLIS_SCRATCH_ALIGNMENT}-byte aligned"
        )


def _trellis_c_tmp_elements(out_features: int, max_rows: int, sm_count: int) -> int:
    """Maximum b12x c_tmp FP32 element count over every legal dense Trellis block_rows.

    Matches ``b12x.moe._shared.kernels.w4a16.kernel.launch_geometry.packed_gemm_scratch_elements``
    for the dense Trellis ``packed`` weight layout: ``min(N * ceil(M/B) * B,
    4 * SM * B * 256)`` floats, doubled for the M8 schedule.
    """
    if (
        type(out_features) is not int
        or type(max_rows) is not int
        or type(sm_count) is not int
        or out_features <= 0
        or max_rows <= 0
        or sm_count < 0
    ):
        raise ValueError(
            "Trellis c_tmp geometry requires positive integer N/M and nonnegative SM count"
        )
    elements = 1
    for block_rows in _TRELLIS_BLOCK_ROWS:
        route_slots = ((max_rows + block_rows - 1) // block_rows) * block_rows
        candidate = min(
            out_features * route_slots,
            4 * sm_count * block_rows * 256,
        )
        if block_rows == 8:
            candidate *= 2
        elements = max(elements, candidate)
    return elements


@torch.library.custom_op(
    "flare::trellis_linear_run",
    mutates_args=(
        "rotated",
        "gemm_output",
        "c_tmp",
        "output",
        "input_f16",
        "rotated_f16",
        "gemm_output_f16",
        "output_f16",
    ),
)
def _trellis_linear_run(
    x: torch.Tensor,
    rotated: torch.Tensor | None,
    gemm_output: torch.Tensor,
    c_tmp: torch.Tensor,
    output: torch.Tensor,
    input_f16: torch.Tensor | None,
    rotated_f16: torch.Tensor | None,
    gemm_output_f16: torch.Tensor | None,
    output_f16: torch.Tensor | None,
    handle: int,
) -> None:
    """Run one prepared dense EXL3 Trellis plan through caller-owned scratch."""
    entry = _TRELLIS_PLANS.get(handle)
    if entry is None:
        raise RuntimeError(f"trellis plan handle {handle} does not name a live prepared plan")
    owner, rows = entry
    owner._run_native(
        rows,
        x,
        rotated=rotated,
        gemm_output=gemm_output,
        c_tmp=c_tmp,
        output=output,
        input_f16=input_f16,
        rotated_f16=rotated_f16,
        gemm_output_f16=gemm_output_f16,
        output_f16=output_f16,
    )


def _validate_trellis_fake_common(
    x,
    rotated,
    gemm_output,
    c_tmp,
    input_f16,
    rotated_f16,
    gemm_output_f16,
    output_f16,
    op_name: str,
):
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError(f"{op_name} input must be a rank-2 tensor")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"{op_name} supports bf16 or fp16 activations, got {x.dtype}")
    rows, in_features = int(x.shape[0]), int(x.shape[1])
    if rows <= 0 or in_features <= 0:
        raise ValueError(f"{op_name} input requires positive row and column extents")
    if not x.is_contiguous():
        raise ValueError(f"{op_name} input must be contiguous")
    if not isinstance(gemm_output, torch.Tensor) or gemm_output.ndim != 2:
        raise ValueError(f"{op_name} gemm_output must be a rank-2 tensor")
    gemm_out_features = int(gemm_output.shape[1])
    compute_dtype = gemm_output.dtype
    if compute_dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(
            f"{op_name} compute scratch supports bf16 or fp16, got {compute_dtype}"
        )
    if (
        gemm_output.device != x.device
        or tuple(gemm_output.shape) != (rows, gemm_out_features)
        or gemm_out_features <= 0
        or not gemm_output.is_contiguous()
    ):
        raise ValueError(
            f"{op_name} gemm_output must be contiguous {compute_dtype} {(rows, gemm_out_features)} on {x.device}"
        )
    if rotated is not None:
        if (
            not isinstance(rotated, torch.Tensor)
            or rotated.ndim != 2
            or rotated.device != x.device
            or rotated.dtype != compute_dtype
            or int(rotated.shape[1]) != in_features
            or int(rotated.shape[0]) not in (rows, 2 * rows, 3 * rows)
            or not rotated.is_contiguous()
        ):
            raise ValueError(
                f"{op_name} rotated must be contiguous {compute_dtype} [S*{rows}, {in_features}] (S in 1..3) on {x.device}"
            )
    if (
        not isinstance(c_tmp, torch.Tensor)
        or c_tmp.ndim != 1
        or c_tmp.numel() < 1
        or c_tmp.dtype != torch.float32
        or c_tmp.device != x.device
        or not c_tmp.is_contiguous()
    ):
        raise ValueError(
            f"{op_name} c_tmp must be a nonempty contiguous float32 vector on {x.device}"
        )
    for name, tensor, shape in (
        ("input_f16", input_f16, (rows, in_features)),
        ("rotated_f16", rotated_f16, (rows, in_features)),
        ("gemm_output_f16", gemm_output_f16, (rows, gemm_out_features)),
        ("output_f16", output_f16, (rows, gemm_out_features)),
    ):
        if tensor is None:
            continue
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != x.device
            or tensor.dtype != torch.float16
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{op_name} {name} must be contiguous float16 {shape} on {x.device}"
            )
    return rows, in_features, gemm_out_features, compute_dtype


@_trellis_linear_run.register_fake
def _fake_trellis_linear_run(
    x,
    rotated,
    gemm_output,
    c_tmp,
    output,
    input_f16,
    rotated_f16,
    gemm_output_f16,
    output_f16,
    handle,
):
    rows, _in_features, gemm_out_features, _compute_dtype = _validate_trellis_fake_common(
        x, rotated, gemm_output, c_tmp, input_f16, rotated_f16, gemm_output_f16, output_f16,
        "trellis_linear_run",
    )
    if (
        not isinstance(output, torch.Tensor)
        or output.ndim != 2
        or output.device != x.device
        or output.dtype not in (torch.bfloat16, torch.float16)
        or int(output.shape[0]) != rows
        or int(output.shape[1]) not in (gemm_out_features, gemm_out_features // 2)
        or int(output.shape[1]) <= 0
        or not output.is_contiguous()
    ):
        raise ValueError(
            f"trellis_linear_run output must be contiguous bf16/fp16 [{rows}, {gemm_out_features} or {gemm_out_features // 2}] on {x.device}"
        )
    return None


@torch.library.custom_op(
    "flare::trellis_linear_run_split2",
    mutates_args=("rotated", "gemm_output", "c_tmp", "output0", "output1"),
)
def _trellis_linear_run_split2(
    x: torch.Tensor,
    rotated: torch.Tensor,
    gemm_output: torch.Tensor,
    c_tmp: torch.Tensor,
    output0: torch.Tensor,
    output1: torch.Tensor,
    handle: int,
) -> None:
    entry = _TRELLIS_PLANS.get(handle)
    if entry is None:
        raise RuntimeError(f"trellis plan handle {handle} does not name a live prepared plan")
    owner, rows = entry
    owner._run_native(
        rows,
        x,
        rotated=rotated,
        gemm_output=gemm_output,
        c_tmp=c_tmp,
        output=(output0, output1),
    )


@_trellis_linear_run_split2.register_fake
def _fake_trellis_linear_run_split2(x, rotated, gemm_output, c_tmp, output0, output1, handle):
    rows, _in_features, gemm_out_features, _compute_dtype = _validate_trellis_fake_common(
        x, rotated, gemm_output, c_tmp, None, None, None, None, "trellis_linear_run_split2"
    )
    total = 0
    for idx, out in enumerate((output0, output1)):
        if (
            not isinstance(out, torch.Tensor)
            or out.ndim != 2
            or out.device != x.device
            or out.dtype != x.dtype
            or int(out.shape[0]) != rows
            or int(out.shape[1]) <= 0
            or not out.is_contiguous()
        ):
            raise ValueError(f"trellis_linear_run_split2 output{idx} must be contiguous {x.dtype} on {x.device}")
        total += int(out.shape[1])
    if total != gemm_out_features:
        raise ValueError(
            f"trellis_linear_run_split2 output widths sum to {total}, expected {gemm_out_features}"
        )
    return None


@torch.library.custom_op(
    "flare::trellis_linear_run_split3",
    mutates_args=("rotated", "gemm_output", "c_tmp", "output0", "output1", "output2"),
)
def _trellis_linear_run_split3(
    x: torch.Tensor,
    rotated: torch.Tensor,
    gemm_output: torch.Tensor,
    c_tmp: torch.Tensor,
    output0: torch.Tensor,
    output1: torch.Tensor,
    output2: torch.Tensor,
    handle: int,
) -> None:
    entry = _TRELLIS_PLANS.get(handle)
    if entry is None:
        raise RuntimeError(f"trellis plan handle {handle} does not name a live prepared plan")
    owner, rows = entry
    owner._run_native(
        rows,
        x,
        rotated=rotated,
        gemm_output=gemm_output,
        c_tmp=c_tmp,
        output=(output0, output1, output2),
    )


@_trellis_linear_run_split3.register_fake
def _fake_trellis_linear_run_split3(
    x, rotated, gemm_output, c_tmp, output0, output1, output2, handle
):
    rows, _in_features, gemm_out_features, _compute_dtype = _validate_trellis_fake_common(
        x, rotated, gemm_output, c_tmp, None, None, None, None, "trellis_linear_run_split3"
    )
    total = 0
    for idx, out in enumerate((output0, output1, output2)):
        if (
            not isinstance(out, torch.Tensor)
            or out.ndim != 2
            or out.device != x.device
            or out.dtype != x.dtype
            or int(out.shape[0]) != rows
            or int(out.shape[1]) <= 0
            or not out.is_contiguous()
        ):
            raise ValueError(f"trellis_linear_run_split3 output{idx} must be contiguous {x.dtype} on {x.device}")
        total += int(out.shape[1])
    if total != gemm_out_features:
        raise ValueError(
            f"trellis_linear_run_split3 output widths sum to {total}, expected {gemm_out_features}"
        )
    return None


class PreparedTrellisLinear:
    """Prepared dense EXL3 linear (single-A or multi-A) with CUDA-graph-safe scratch.

    Each row count in ``row_buckets`` gets its own b12x plan. Supports flat
    single-A, multi-A flat (e.g. GDN ``in_proj_qkvz``), multi-A split
    (e.g. FullAttn ``qkv_proj`` -> ``(qg, k, v)``), multi-A fused SwiGLU+pre-Hadamard
    (``post_mode="swiglu_pre"``), and ``skip_input_hadamard=True`` (MLP ``down_proj``).
    """

    def __init__(
        self,
        weight: EXL3LinearWeight | EXL3MultiLinearWeight,
        *,
        row_buckets: Sequence[int],
        params_dtype: torch.dtype = torch.bfloat16,
        input_dtype: torch.dtype | None = None,
        output_dtype: torch.dtype | None = None,
        hadamard_128=None,
        chunk_size: int | None = None,
        workspace: TrellisWorkspace | None = None,
        session=None,
        name: str | None = None,
        post_mode: str = "flat",
        skip_input_hadamard: bool = False,
        suh_down: torch.Tensor | None = None,
    ):
        if not isinstance(weight, (EXL3LinearWeight, EXL3MultiLinearWeight)):
            raise TypeError(
                "PreparedTrellisLinear requires an EXL3LinearWeight or EXL3MultiLinearWeight"
            )
        if post_mode not in ("flat", "split", "swiglu_pre"):
            raise ValueError(
                f"PreparedTrellisLinear post_mode must be flat, split, or swiglu_pre; got {post_mode!r}"
            )
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"PreparedTrellisLinear supports bf16 or fp16, got {params_dtype}"
            )
        is_multi = isinstance(weight, EXL3MultiLinearWeight)
        self.multi_a_n_bounds = weight.multi_a_n_bounds if is_multi else ()
        self.multi_a_count = weight.multi_a_count if is_multi else 1
        self.post_mode = post_mode
        self.skip_input_hadamard = bool(skip_input_hadamard)
        if self.skip_input_hadamard and self.multi_a_n_bounds:
            raise ValueError("skip_input_hadamard cannot be combined with multi_a_n_bounds")
        if self.post_mode == "split":
            if not self.multi_a_n_bounds:
                raise ValueError("post_mode='split' requires an EXL3MultiLinearWeight")
            if self.skip_input_hadamard:
                raise ValueError("post_mode='split' cannot be combined with skip_input_hadamard")
        if self.post_mode == "swiglu_pre":
            if len(self.multi_a_n_bounds) != 1 or self.multi_a_n_bounds[0] != weight.out_features // 2:
                raise ValueError(
                    "post_mode='swiglu_pre' requires a 2-sibling equal-width EXL3MultiLinearWeight"
                )
            if suh_down is None:
                raise ValueError("post_mode='swiglu_pre' requires suh_down")
        elif suh_down is not None:
            raise ValueError("suh_down is only valid when post_mode='swiglu_pre'")

        resolved_input_dtype = params_dtype if input_dtype is None else input_dtype
        if resolved_input_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"PreparedTrellisLinear input_dtype supports bf16 or fp16, got {resolved_input_dtype}"
            )
        if self.skip_input_hadamard and resolved_input_dtype != params_dtype:
            raise ValueError(
                "PreparedTrellisLinear with skip_input_hadamard=True requires input_dtype == params_dtype"
            )
        if output_dtype is None:
            resolved_output_dtype = params_dtype if post_mode == "swiglu_pre" else resolved_input_dtype
        else:
            resolved_output_dtype = output_dtype
        if resolved_output_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"PreparedTrellisLinear output_dtype supports bf16 or fp16, got {resolved_output_dtype}"
            )
        if isinstance(row_buckets, (str, bytes)):
            raise ValueError("row_buckets must be a sequence of positive integers")
        buckets = []
        for value in row_buckets:
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"row_buckets must contain positive integers, got {value!r}"
                )
            buckets.append(value)
        if not buckets:
            raise ValueError("PreparedTrellisLinear requires at least one row bucket")
        normalized = tuple(sorted(set(buckets)))
        if chunk_size is not None:
            if type(chunk_size) is not int or chunk_size <= 0:
                raise ValueError("chunk_size must be a positive integer")
        self.weight = weight
        self.params_dtype = params_dtype
        self.input_dtype = resolved_input_dtype
        self.output_dtype = resolved_output_dtype
        self.hadamard_128 = hadamard_128
        self.row_buckets = normalized
        self.in_features = weight.in_features
        self.out_features = weight.out_features
        self.logical_out_features = (
            weight.out_features // 2 if post_mode == "swiglu_pre" else weight.out_features
        )
        self.split_widths = weight.split_widths if post_mode == "split" else ()
        self.device = weight.trellis.device
        self.supports_mixed_dtype = _resolved_hadamard_supports_mixed(hadamard_128)
        if (
            self.input_dtype != self.params_dtype or self.output_dtype != self.params_dtype
        ) and not self.supports_mixed_dtype:
            raise ValueError(
                f"PreparedTrellisLinear mixed dtypes (in={self.input_dtype}, "
                f"compute={self.params_dtype}, out={self.output_dtype}) require mixed-dtype Hadamard support"
            )
        if (self.multi_a_n_bounds or self.skip_input_hadamard or self.post_mode != "flat") and not self.supports_mixed_dtype:
            raise ValueError(
                "PreparedTrellisLinear multi-A / split / swiglu_pre / skip_input_hadamard require native b12x Hadamard support"
            )
        plan_buckets = list(normalized)
        if chunk_size is not None and chunk_size not in normalized:
            plan_buckets.append(chunk_size)
        plan_buckets = tuple(sorted(set(plan_buckets)))
        self.chunk_size = (
            normalized[-1]
            if chunk_size is None
            else chunk_size
        )
        if self.chunk_size not in plan_buckets:
            plan_buckets = tuple(sorted((*plan_buckets, self.chunk_size)))
        self._capacity = max(plan_buckets)

        self._flags = self._workspace_flags(
            params_dtype, self.supports_mixed_dtype, skip_input_hadamard=self.skip_input_hadamard
        )
        from b12x.gemm import trellis_linear

        self.workspace = workspace
        if workspace is not None:
            if not isinstance(workspace, TrellisWorkspace):
                raise TypeError("PreparedTrellisLinear workspace must be a TrellisWorkspace")
            if workspace.device != self.device:
                raise ValueError("PreparedTrellisLinear workspace device differs from the weight device")
            if workspace.params_dtype != params_dtype:
                raise ValueError("PreparedTrellisLinear workspace dtype differs from params_dtype")
            if workspace.mixed != self.supports_mixed_dtype:
                raise ValueError("PreparedTrellisLinear workspace transform mode differs from the prepared transform")
            if self._capacity > workspace.capacity:
                raise ValueError(
                    f"PreparedTrellisLinear scratch capacity {self._capacity} exceeds shared workspace capacity "
                    f"{workspace.capacity}"
                )
            if (self.in_features, self.out_features) not in workspace.geometries:
                raise ValueError(
                    "PreparedTrellisLinear geometry "
                    f"{(self.in_features, self.out_features)} is not covered by the shared workspace"
                )
            if self.multi_a_count > workspace.multi_a_geometries[(self.in_features, self.out_features)]:
                raise ValueError(
                    f"PreparedTrellisLinear multi_a_count={self.multi_a_count} exceeds shared workspace coverage"
                )
            required_ctmp = _trellis_c_tmp_elements(
                self.out_features, self._capacity, workspace.sm_count
            )
            if workspace.c_tmp is None or workspace.c_tmp.numel() < required_ctmp:
                raise ValueError(
                    "PreparedTrellisLinear shared workspace c_tmp buffer is smaller than the "
                    f"{required_ctmp}-element reduction required for M={self._capacity}"
                )
            self.rotated_compute = self.gemm_output = None
            self.input_f16 = self.rotated_f16 = None
            self.gemm_output_f16 = self.output_f16 = None
            self._output = None
            self._c_tmp = None
        else:
            self._allocate_buffers()
        self._workspace_views: dict[int, dict[str, torch.Tensor]] = (
            {
                rows: workspace.buffers(
                    rows, self.in_features, self.out_features, multi_a_count=self.multi_a_count
                )
                for rows in plan_buckets
            }
            if workspace is not None
            else {}
        )
        suh_arg = weight.suh_2d if is_multi else weight.suh
        prepare_kwargs = dict(codebook=weight.codebook, params_dtype=params_dtype)
        if suh_down is not None:
            prepare_kwargs["suh_down"] = suh_down
        self.prepared_weight = trellis_linear.prepare_weight(
            weight.trellis,
            suh_arg,
            weight.svh,
            **prepare_kwargs,
        )
        self.plans: dict[int, object] = {}
        for rows in plan_buckets:
            self.plans[rows] = self._declare_plan(rows)
        requests = []
        from b12x.preparation import PreparedCall

        mode_tag = f"{self.post_mode}.skip{int(self.skip_input_hadamard)}"
        if name:
            base_name = f"{name}.{mode_tag}"
        elif session is not None:
            idx = getattr(session, "_trellis_anon_index", 0)
            setattr(session, "_trellis_anon_index", idx + 1)
            base_name = f"trellis_linear.{idx}.{mode_tag}"
        else:
            base_name = f"trellis_linear.{mode_tag}"
        if session is not None:
            from ignition.preparation.tuning import RecordedPreparationSession, declare

            recorded_session = isinstance(session, RecordedPreparationSession)
            noop_prepare = lambda _state: PreparedCall(run=lambda: None)

            for rows, plan in self.plans.items():
                def make_call(rows_count: int, *, use_benchmark_resource: bool):
                    def make_io():
                        bx = torch.zeros(
                            (rows_count, self.in_features),
                            dtype=self.input_dtype,
                            device=self.device,
                        )
                        if self.post_mode == "split":
                            bout = tuple(
                                torch.empty(
                                    (rows_count, width),
                                    dtype=self.output_dtype,
                                    device=self.device,
                                )
                                for width in self.split_widths
                            )
                        else:
                            bout = torch.empty(
                                (rows_count, self.logical_out_features),
                                dtype=self.output_dtype,
                                device=self.device,
                            )
                        return bx, bout

                    def call_factory(state):
                        if use_benchmark_resource and hasattr(session, "benchmark_resource"):
                            res_key = (
                                "trellis_bench_io",
                                rows_count,
                                self.in_features,
                                self.logical_out_features,
                                self.split_widths,
                                self.input_dtype,
                                self.output_dtype,
                            )
                            x, out = session.benchmark_resource(res_key, make_io)
                        else:
                            x, out = make_io()
                        owners = (x, *out) if self.post_mode == "split" else (x, out)
                        primary_out = out[0] if self.post_mode == "split" else out
                        if self.workspace is not None:
                            views = self.workspace.buffers(
                                rows_count,
                                self.in_features,
                                self.out_features,
                                multi_a_count=self.multi_a_count,
                            )
                            ws_kwargs = {
                                "output": out,
                                "gemm_output": views["gemm_output"],
                            }
                            if self._flags["rotated_compute"]:
                                ws_kwargs["rotated_compute"] = views["rotated_compute"]
                            for flag_name in (
                                "input_f16",
                                "rotated_f16",
                                "gemm_output_f16",
                                "output_f16",
                            ):
                                if self._flags[flag_name]:
                                    ws_kwargs[flag_name] = views[flag_name]
                        else:
                            ws_kwargs = {
                                "output": out,
                                "gemm_output": self.gemm_output[:rows_count],
                            }
                            if self._flags["rotated_compute"]:
                                ws_kwargs["rotated_compute"] = self.rotated_compute[
                                    : self.multi_a_count * rows_count
                                ]
                            for flag_name in (
                                "input_f16",
                                "rotated_f16",
                                "gemm_output_f16",
                                "output_f16",
                            ):
                                if self._flags[flag_name]:
                                    ws_kwargs[flag_name] = getattr(self, flag_name)[:rows_count]
                        return PreparedCall(
                            run=lambda: state.run(x, **ws_kwargs),
                            produce=lambda: x.zero_(),
                            output=primary_out,
                            priming_owners=owners,
                        )

                    return call_factory

                requests.append(
                    plan.request(
                        name=f"{base_name}.m{rows}",
                        prepare_call=(
                            noop_prepare
                            if recorded_session
                            else make_call(rows, use_benchmark_resource=False)
                        ),
                        benchmark_call=make_call(rows, use_benchmark_resource=True),
                    )
                )
            if requests:
                declare(session, tuple(requests))
        else:
            for rows, plan in self.plans.items():
                requests.append(
                    plan.request(
                        name=f"{base_name}.m{rows}",
                        prepare_call=lambda _state: PreparedCall(run=lambda: None),
                    )
                )
            if requests:
                from b12x.preparation import prepare_default

                for request in requests:
                    prepare_default(request)

    @staticmethod
    def _workspace_flags(
        params_dtype: torch.dtype, mixed: bool, *, skip_input_hadamard: bool = False
    ) -> dict[str, bool]:
        if mixed:
            return {
                "rotated_compute": not skip_input_hadamard,
                "gemm_output": True,
                "input_f16": False,
                "rotated_f16": False,
                "gemm_output_f16": False,
                "output_f16": False,
            }
        return {
            "rotated_compute": not skip_input_hadamard,
            "gemm_output": True,
            "input_f16": params_dtype != torch.float16,
            "rotated_f16": True,
            "gemm_output_f16": params_dtype != torch.float16,
            "output_f16": params_dtype != torch.float16,
        }

    def _allocate_buffers(self) -> None:
        device = self.device
        capacity = self._capacity
        dtype = self.params_dtype
        self.rotated_compute = (
            persistent_empty((self.multi_a_count * capacity, self.in_features), dtype, device)
            if self._flags["rotated_compute"]
            else None
        )
        self.gemm_output = persistent_empty(
            (capacity, self.out_features), dtype, device
        )
        self.input_f16 = (
            persistent_empty((capacity, self.in_features), torch.float16, device)
            if self._flags["input_f16"]
            else None
        )
        self.rotated_f16 = (
            persistent_empty((capacity, self.in_features), torch.float16, device)
            if self._flags["rotated_f16"]
            else None
        )
        self.gemm_output_f16 = (
            persistent_empty((capacity, self.out_features), torch.float16, device)
            if self._flags["gemm_output_f16"]
            else None
        )
        self.output_f16 = (
            persistent_empty((capacity, self.out_features), torch.float16, device)
            if self._flags["output_f16"]
            else None
        )
        if self.post_mode == "split":
            self._output = tuple(
                persistent_empty((capacity, width), self.output_dtype, device)
                for width in self.split_widths
            )
        else:
            self._output = persistent_empty(
                (capacity, self.logical_out_features), self.output_dtype, device
            )
        sm_count = _resolve_trellis_sm_count(device, None)
        self._c_tmp_elements = _trellis_c_tmp_elements(
            self.out_features, capacity, sm_count
        )
        self._c_tmp = persistent_empty(
            (self._c_tmp_elements,),
            torch.float32,
            device,
            alignment=_TRELLIS_SCRATCH_ALIGNMENT,
        )
        _require_scratch_alignment(self._c_tmp, "Trellis c_tmp buffer")

    def _plan_c_tmp(self) -> torch.Tensor:
        if self.workspace is not None:
            return self.workspace.c_tmp
        return self._c_tmp

    def _declare_plan(self, rows: int):
        from b12x.gemm import trellis_linear

        c_tmp = self._plan_c_tmp()
        extra_kwargs = {}
        if self.multi_a_n_bounds:
            extra_kwargs["multi_a_n_bounds"] = self.multi_a_n_bounds
        if self.skip_input_hadamard:
            extra_kwargs["skip_input_hadamard"] = True
        if self.post_mode != "flat":
            extra_kwargs["post_mode"] = self.post_mode
        if self.output_dtype != self.input_dtype:
            extra_kwargs["output_dtype"] = self.output_dtype
        query = trellis_linear.query_from_weight(
            self.prepared_weight,
            max_rows=rows,
            input_dtype=self.input_dtype,
            output_mode="provided",
            c_tmp_mode="provided",
            hadamard_128=self.hadamard_128,
            gemm_output_provided=self._flags["gemm_output"],
            input_f16_provided=self._flags["input_f16"],
            rotated_f16_provided=self._flags["rotated_f16"],
            rotated_compute_provided=self._flags["rotated_compute"],
            gemm_output_f16_provided=self._flags["gemm_output_f16"],
            output_f16_provided=self._flags["output_f16"],
            **extra_kwargs,
        )
        plan = trellis_linear.plan(
            query,
            weight=self.prepared_weight,
            c_tmp=c_tmp,
            hadamard_128=self.hadamard_128,
        )
        handle = plan.handle
        if type(handle) is not int or handle <= 0:
            raise TypeError("prepared Trellis plan must expose a positive integer handle")
        _TRELLIS_PLANS[handle] = (self, rows)
        return plan

    def _prepare_on_demand(self, rows: int):
        from b12x.preparation import PreparedCall, prepare_default

        if rows > self._capacity:
            raise ValueError(
                f"cannot prepare on-demand row bucket {rows} above scratch capacity {self._capacity}"
            )
        plan = self._declare_plan(rows)
        self.plans[rows] = plan
        request = plan.request(
            name=f"trellis_linear.{id(self):x}.m{rows}",
            prepare_call=lambda _state: PreparedCall(run=lambda: None),
        )
        prepare_default(request)
        return plan

    def _run_native(
        self,
        rows: int,
        x: torch.Tensor,
        *,
        rotated: torch.Tensor | None,
        gemm_output: torch.Tensor,
        c_tmp: torch.Tensor,
        output: torch.Tensor | tuple[torch.Tensor, ...],
        input_f16: torch.Tensor | None = None,
        rotated_f16: torch.Tensor | None = None,
        gemm_output_f16: torch.Tensor | None = None,
        output_f16: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        from b12x.gemm import trellis_linear

        expected_ctmp = self._plan_c_tmp()
        if (
            c_tmp.device != expected_ctmp.device
            or c_tmp.dtype != expected_ctmp.dtype
            or c_tmp.ndim != 1
            or not c_tmp.is_contiguous()
            or c_tmp.numel() != expected_ctmp.numel()
            or c_tmp.data_ptr() != expected_ctmp.data_ptr()
        ):
            raise ValueError(
                "Trellis plan c_tmp must match the prepared shared reduction buffer "
                "(address, extent, dtype, and device)"
            )
        plan = self.plans[rows]
        kwargs = {
            "output": output,
            "gemm_output": gemm_output,
        }
        if self._flags["rotated_compute"]:
            if rotated is None:
                raise ValueError("Trellis plan requires the prepared rotated_compute workspace")
            kwargs["rotated_compute"] = rotated
        elif rotated is not None:
            raise ValueError("Trellis plan with skip_input_hadamard does not accept rotated_compute")
        for name, value in (
            ("input_f16", input_f16),
            ("rotated_f16", rotated_f16),
            ("gemm_output_f16", gemm_output_f16),
            ("output_f16", output_f16),
        ):
            if self._flags[name]:
                if value is None:
                    raise ValueError(f"Trellis plan requires the prepared {name} workspace")
                kwargs[name] = value
            elif value is not None:
                raise ValueError(f"Trellis plan does not declare the {name} workspace")
        trellis_linear.run(x, plan=plan, **kwargs)
        return output

    def _run_plan(
        self,
        rows: int,
        x: torch.Tensor,
        output: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if self.workspace is not None:
            views = self._workspace_views.get(rows)
            if views is None:
                views = self.workspace.buffers(
                    rows, self.in_features, self.out_features, multi_a_count=self.multi_a_count
                )
                self._workspace_views[rows] = views
            source = views
            c_tmp = views.get("c_tmp", self.workspace.c_tmp)
        else:
            source = None
            c_tmp = self._c_tmp

        def scratch(name: str):
            if source is not None:
                return source[name]
            buf = getattr(self, name)
            if name == "rotated_compute":
                return buf[: self.multi_a_count * rows]
            return buf[:rows]

        rotated = scratch("rotated_compute") if self._flags["rotated_compute"] else None
        gemm_out = source["gemm_output"] if source is not None else self.gemm_output[:rows]
        if self.post_mode == "split":
            assert isinstance(output, tuple)
            if len(output) == 2:
                _trellis_linear_run_split2(
                    x, rotated, gemm_out, c_tmp, output[0], output[1], self.plans[rows].handle
                )
            elif len(output) == 3:
                _trellis_linear_run_split3(
                    x,
                    rotated,
                    gemm_out,
                    c_tmp,
                    output[0],
                    output[1],
                    output[2],
                    self.plans[rows].handle,
                )
            else:
                raise ValueError(f"unsupported split arity {len(output)}")
            return output

        _trellis_linear_run(
            x,
            rotated,
            gemm_out,
            c_tmp,
            output,
            scratch("input_f16") if self._flags["input_f16"] else None,
            scratch("rotated_f16") if self._flags["rotated_f16"] else None,
            scratch("gemm_output_f16") if self._flags["gemm_output_f16"] else None,
            scratch("output_f16") if self._flags["output_f16"] else None,
            self.plans[rows].handle,
        )
        return output

    def _run_chunked(
        self,
        x: torch.Tensor,
        output: torch.Tensor | tuple[torch.Tensor, ...] | None,
        *,
        allow_prepare: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        m = x.shape[0]
        if output is None:
            if _is_current_stream_capturing():
                raise RuntimeError(
                    "PreparedTrellisLinear cannot allocate an output during CUDA graph capture"
                )
            if self.post_mode == "split":
                destination = tuple(
                    torch.empty((m, width), dtype=self.output_dtype, device=x.device)
                    for width in self.split_widths
                )
            else:
                destination = torch.empty(
                    (m, self.logical_out_features), dtype=self.output_dtype, device=x.device
                )
        else:
            destination = output
        offset = 0
        while offset < m:
            remaining = m - offset
            if remaining in self.plans:
                size = remaining
            else:
                planned = [rows for rows in self.plans if rows <= remaining]
                if planned:
                    size = max(planned)
                elif remaining > self._capacity:
                    size = min(self.chunk_size, self._capacity)
                else:
                    size = remaining
            if size not in self.plans:
                if not allow_prepare:
                    raise RuntimeError(
                        f"PreparedTrellisLinear has no prepared plan for M={size} "
                        f"needed to chunk M={m}; row_buckets={self.row_buckets}"
                    )
                self._prepare_on_demand(size)
            chunk_dest = (
                tuple(part[offset : offset + size] for part in destination)
                if self.post_mode == "split"
                else destination[offset : offset + size]
            )
            self._run_plan(size, x[offset : offset + size], chunk_dest)
            offset += size
        return destination

    def __call__(
        self,
        x: torch.Tensor,
        *,
        output: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if not isinstance(x, torch.Tensor) or x.ndim != 2:
            raise ValueError("PreparedTrellisLinear input must be a rank-2 tensor")
        m, k = int(x.shape[0]), int(x.shape[1])
        if m <= 0:
            raise ValueError("PreparedTrellisLinear input requires a positive row count")
        if k != self.in_features:
            raise ValueError(
                f"PreparedTrellisLinear expects K={self.in_features}, got {k}"
            )
        if x.dtype != self.input_dtype:
            raise ValueError(
                f"PreparedTrellisLinear expects input dtype {self.input_dtype}, got {x.dtype}"
            )
        if x.device != self.device:
            raise ValueError(
                f"PreparedTrellisLinear input device {x.device} differs from weight device {self.device}"
            )
        if not x.is_contiguous():
            raise ValueError("PreparedTrellisLinear input must be contiguous")
        if output is not None:
            if self.post_mode == "split":
                if (
                    not isinstance(output, tuple)
                    or len(output) != len(self.split_widths)
                    or any(
                        not isinstance(part, torch.Tensor)
                        or tuple(part.shape) != (m, width)
                        or part.dtype != self.output_dtype
                        or part.device != x.device
                        or not part.is_contiguous()
                        for part, width in zip(output, self.split_widths, strict=True)
                    )
                ):
                    raise ValueError(
                        "PreparedTrellisLinear split output must be a tuple of contiguous tensors "
                        f"matching widths {self.split_widths} {self.output_dtype} on {x.device}"
                    )
            elif (
                not isinstance(output, torch.Tensor)
                or tuple(output.shape) != (m, self.logical_out_features)
                or output.dtype != self.output_dtype
                or output.device != x.device
                or not output.is_contiguous()
            ):
                raise ValueError(
                    "PreparedTrellisLinear output must be contiguous matching "
                    f"[{m}, {self.logical_out_features}] {self.output_dtype} on {x.device}"
                )
        if output is None and self.workspace is not None:
            raise RuntimeError(
                "PreparedTrellisLinear with a shared workspace requires a caller-provided output tensor"
            )
        if m not in self.plans:
            capturing = _is_current_stream_capturing()
            if m > self._capacity:
                return self._run_chunked(
                    x, output, allow_prepare=not capturing
                )
            if capturing:
                raise RuntimeError(
                    f"PreparedTrellisLinear has no prepared plan for M={m}; "
                    f"row_buckets={self.row_buckets}"
                )
            self._prepare_on_demand(m)
        if output is None:
            destination = (
                tuple(part[:m] for part in self._output)
                if self.post_mode == "split"
                else self._output[:m]
            )
        else:
            destination = output
        return self._run_plan(m, x, destination)


def _align_scratch(value: int) -> int:
    return (value + _TRELLIS_SCRATCH_ALIGNMENT - 1) // _TRELLIS_SCRATCH_ALIGNMENT * _TRELLIS_SCRATCH_ALIGNMENT


def _normalize_trellis_geometries(geometries) -> dict[tuple[int, int], int]:
    coverage: dict[tuple[int, int], int] = {}
    for geometry in geometries:
        if not isinstance(geometry, (tuple, list)) or len(geometry) not in (2, 3):
            raise ValueError(
                f"Trellis workspace geometry must be a (K, N) or (K, N, multi_a_count) tuple, got {geometry!r}"
            )
        if len(geometry) == 2:
            in_features, out_features = geometry
            multi_a_count = 1
        else:
            in_features, out_features, multi_a_count = geometry
        if (
            type(in_features) is not int
            or type(out_features) is not int
            or type(multi_a_count) is not int
            or in_features <= 0
            or out_features <= 0
            or multi_a_count not in (1, 2, 3)
        ):
            raise ValueError(
                "Trellis workspace geometry requires positive integer K, N and multi_a_count in (1, 2, 3), "
                f"got {geometry!r}"
            )
        pair = (in_features, out_features)
        coverage[pair] = max(coverage.get(pair, 0), multi_a_count)
    if not coverage:
        raise ValueError("Trellis workspace requires at least one projection geometry")
    return coverage


def _scratch_layout(
    rows: int,
    in_features: int,
    out_features: int,
    *,
    flags: dict[str, bool],
    params_dtype: torch.dtype,
    multi_a_count: int = 1,
) -> tuple[tuple[tuple[str, int, tuple[int, int], torch.dtype], ...], int]:
    entries: list[tuple[str, int, tuple[int, int], torch.dtype]] = []
    offset = 0

    def add(name: str, row_count: int, width: int, dtype: torch.dtype) -> None:
        nonlocal offset
        start = offset
        offset = _align_scratch(start + row_count * width * dtype.itemsize)
        entries.append((name, start, (row_count, width), dtype))

    add("rotated_compute", multi_a_count * rows, in_features, params_dtype)
    add("gemm_output", rows, out_features, params_dtype)
    if flags["input_f16"]:
        add("input_f16", rows, in_features, torch.float16)
    if flags["rotated_f16"]:
        add("rotated_f16", rows, in_features, torch.float16)
    if flags["gemm_output_f16"]:
        add("gemm_output_f16", rows, out_features, torch.float16)
    if flags["output_f16"]:
        add("output_f16", rows, out_features, torch.float16)
    return tuple(entries), offset


class TrellisWorkspace:
    """Shared transient scratch for serialized dense EXL3 projections.

    One persistent byte buffer covers the largest per-projection transform
    envelope at ``capacity`` rows (including multi-A rotated A slices) and one
    16-byte-aligned FP32 reduction buffer covers the largest b12x ``c_tmp``
    requirement across every covered geometry and legal dense Trellis launch
    geometry.
    """

    def __init__(
        self,
        geometries,
        *,
        capacity: int,
        row_buckets=None,
        params_dtype: torch.dtype = torch.bfloat16,
        hadamard_128=None,
        mixed: bool | None = None,
        device=None,
        sm_count: int | None = None,
    ):
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"Trellis workspace supports bf16 or fp16, got {params_dtype}")
        if type(capacity) is not int or capacity <= 0:
            raise ValueError(f"Trellis workspace capacity must be a positive integer, got {capacity!r}")
        if device is None:
            raise ValueError("Trellis workspace requires a target device")
        rows = [capacity]
        if row_buckets is not None:
            if isinstance(row_buckets, (str, bytes)):
                raise ValueError("Trellis workspace row_buckets must be a sequence of positive integers")
            for value in row_buckets:
                if type(value) is not int or value <= 0:
                    raise ValueError(
                        f"Trellis workspace row_buckets must contain positive integers, got {value!r}"
                    )
                rows.append(value)
        self.row_buckets = tuple(sorted(set(rows)))
        self.multi_a_geometries = _normalize_trellis_geometries(geometries)
        self.geometries = frozenset(self.multi_a_geometries.keys())
        self.capacity = capacity
        self.params_dtype = params_dtype
        self.mixed = (
            _resolved_hadamard_supports_mixed(hadamard_128)
            if mixed is None
            else bool(mixed)
        )
        self.flags = PreparedTrellisLinear._workspace_flags(params_dtype, self.mixed)
        self.device = torch.device(device)
        self.sm_count = _resolve_trellis_sm_count(self.device, sm_count)
        self.transform_nbytes = max(
            _scratch_layout(
                capacity,
                in_features,
                out_features,
                flags=self.flags,
                params_dtype=params_dtype,
                multi_a_count=multi_a_count,
            )[1]
            for (in_features, out_features), multi_a_count in self.multi_a_geometries.items()
        )
        self.c_tmp_elements = max(
            _trellis_c_tmp_elements(out_features, max_rows, self.sm_count)
            for out_features in {out_features for _, out_features in self.geometries}
            for max_rows in self.row_buckets
        )
        self.c_tmp_nbytes = self.c_tmp_elements * torch.float32.itemsize
        self.nbytes = self.transform_nbytes + self.c_tmp_nbytes
        self.buffer = (
            persistent_empty(
                (self.transform_nbytes,),
                torch.uint8,
                self.device,
                alignment=_TRELLIS_SCRATCH_ALIGNMENT,
            )
            if self.transform_nbytes
            else None
        )
        if self.buffer is not None:
            _require_scratch_alignment(self.buffer, "Trellis workspace buffer")
        self.c_tmp = persistent_empty(
            (self.c_tmp_elements,),
            torch.float32,
            self.device,
            alignment=_TRELLIS_SCRATCH_ALIGNMENT,
        )
        _require_scratch_alignment(self.c_tmp, "Trellis workspace c_tmp buffer")

    @classmethod
    def from_weights(
        cls,
        weights,
        *,
        capacity: int,
        row_buckets=None,
        device=None,
        params_dtype: torch.dtype = torch.bfloat16,
        hadamard_128=None,
        mixed: bool | None = None,
        sm_count: int | None = None,
    ) -> "TrellisWorkspace":
        items = tuple(weights)
        if not items or any(
            not isinstance(weight, (EXL3LinearWeight, EXL3MultiLinearWeight)) for weight in items
        ):
            raise TypeError(
                "TrellisWorkspace.from_weights requires EXL3LinearWeight or EXL3MultiLinearWeight projections"
            )
        if device is None:
            device = items[0].trellis.device
        geoms = []
        for weight in items:
            if isinstance(weight, EXL3MultiLinearWeight):
                geoms.append((weight.in_features, weight.out_features, weight.multi_a_count))
                # Also cover sliced (k, v) subset for cache_only FullAttention when 3 siblings are fused.
                if weight.multi_a_count == 3:
                    kv_width = weight.split_widths[1] + weight.split_widths[2]
                    geoms.append((weight.in_features, kv_width, 2))
            else:
                geoms.append((weight.in_features, weight.out_features, 1))
        return cls(
            tuple(geoms),
            capacity=capacity,
            row_buckets=row_buckets,
            params_dtype=params_dtype,
            hadamard_128=hadamard_128,
            mixed=mixed,
            device=device,
            sm_count=sm_count,
        )

    @classmethod
    def required_bytes(
        cls,
        geometries,
        *,
        capacity: int,
        row_buckets=None,
        params_dtype: torch.dtype = torch.bfloat16,
        hadamard_128=None,
        mixed: bool | None = None,
        sm_count: int | None = None,
    ) -> int:
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"Trellis workspace supports bf16 or fp16, got {params_dtype}")
        if type(capacity) is not int or capacity <= 0:
            raise ValueError(f"Trellis workspace capacity must be a positive integer, got {capacity!r}")
        resolved_mixed = (
            _resolved_hadamard_supports_mixed(hadamard_128)
            if mixed is None
            else bool(mixed)
        )
        flags = PreparedTrellisLinear._workspace_flags(params_dtype, resolved_mixed)
        coverage = _normalize_trellis_geometries(geometries)
        rows = [capacity]
        if row_buckets is not None:
            if isinstance(row_buckets, (str, bytes)):
                raise ValueError("Trellis workspace row_buckets must be a sequence of positive integers")
            for value in row_buckets:
                if type(value) is not int or value <= 0:
                    raise ValueError(
                        f"Trellis workspace row_buckets must contain positive integers, got {value!r}"
                    )
                rows.append(value)
        resolved_sm_count = (
            _DEFAULT_TRELLIS_SM_COUNT
            if sm_count is None
            else _resolve_trellis_sm_count(torch.device("cpu"), sm_count)
        )
        transform_nbytes = max(
            _scratch_layout(
                capacity,
                in_features,
                out_features,
                flags=flags,
                params_dtype=params_dtype,
                multi_a_count=multi_a_count,
            )[1]
            for (in_features, out_features), multi_a_count in coverage.items()
        )
        c_tmp_elements = max(
            _trellis_c_tmp_elements(out_features, max_rows, resolved_sm_count)
            for out_features in {out_features for _, out_features in coverage}
            for max_rows in rows
        )
        return transform_nbytes + c_tmp_elements * torch.float32.itemsize

    def buffers(
        self,
        rows: int,
        in_features: int,
        out_features: int,
        *,
        multi_a_count: int = 1,
    ) -> dict[str, torch.Tensor]:
        if type(rows) is not int or not 0 < rows <= self.capacity:
            raise ValueError(
                f"Trellis workspace rows must lie in (0, {self.capacity}], got {rows!r}"
            )
        if (in_features, out_features) not in self.geometries:
            raise ValueError(
                f"Trellis workspace does not cover geometry {(in_features, out_features)}"
            )
        max_multi = self.multi_a_geometries[(in_features, out_features)]
        if type(multi_a_count) is not int or not 1 <= multi_a_count <= max_multi:
            raise ValueError(
                f"Trellis workspace multi_a_count={multi_a_count} exceeds coverage {max_multi} for {(in_features, out_features)}"
            )
        entries, total = _scratch_layout(
            rows,
            in_features,
            out_features,
            flags=self.flags,
            params_dtype=self.params_dtype,
            multi_a_count=multi_a_count,
        )
        if total > self.transform_nbytes or self.buffer is None:
            raise RuntimeError("Trellis workspace buffer is smaller than its layout")
        views = {}
        for name, start, shape, dtype in entries:
            nbytes = shape[0] * shape[1] * dtype.itemsize
            views[name] = self.buffer[start : start + nbytes].view(dtype).view(shape)
        views["c_tmp"] = self.c_tmp
        return views
