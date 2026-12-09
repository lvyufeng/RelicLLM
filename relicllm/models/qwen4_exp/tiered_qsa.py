"""Request-owned, append-only QSA storage and bounded exact selection.

A cache owns one sequence on one QSA layer and one TP rank. The worker owns its
lifetime and serialization; no lanes share writable pages. Normally K/V is BF16
in a pageable anonymous host arena with an optional CUDA shadow. An opt-in
SM75 FP8 cache can instead reserve its complete request on the device and
materialize host rows only when explicitly requested.
Completed index keys stay on the compute device at the model's 16-bit precision
and are widened to FP32 only in the score tile. Only an incomplete
four-token group's raw keys are retained. Neither rewind nor CUDA graph replay
is part of this cache's contract.
"""

from __future__ import annotations

import math
import mmap
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch

from relicllm.models.qwen4_exp.config import Qwen4ExpTextConfig


_INT32_MAX = torch.iinfo(torch.int32).max
_ID_MASK = (1 << 32) - 1
_PREFILL_STAGE_MIN_ROWS = 1024
_PREFILL_STAGE_LIMIT = "POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB"
_INDEX_REUSE_ENV = "POCKETLLM_QWEN4_QSA_REUSE_INDEX_PAGES"
_MAX_INDEX_REUSE_ROWS = 1024
_DEVICE_KV_LIMIT_ENV = "POCKETLLM_QWEN4_DEVICE_KV_MIB"
KV_FP8_ENV = "POCKETLLM_QWEN4_KV_FP8"
KV_GPU_ONLY_ENV = "POCKETLLM_QWEN4_KV_GPU_ONLY"
_E4M3FN_MAX = 448.0


def _pack_fp8_kv(values: torch.Tensor) -> torch.Tensor:
    """Quantize with unit scale, round to nearest-even, and return raw E4M3FN bytes.

    Clamp first to get finite saturation (including infinities) on both CPU and
    CUDA. The clamp and cast preserve NaNs as NaNs, rather than clamping them.
    """
    return values.clamp(-_E4M3FN_MAX, _E4M3FN_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


def _unpack_fp8_kv(codes: torch.Tensor) -> torch.Tensor:
    """Decode the E4M3FN representation into BF16; never cast the byte values."""
    return codes.view(torch.float8_e4m3fn).to(torch.bfloat16)


def _read_prefill_stage_limit() -> int:
    try:
        mib = int(os.environ.get(_PREFILL_STAGE_LIMIT, "0"))
    except ValueError:
        mib = -1
    if mib < 0:
        raise ValueError(f"{_PREFILL_STAGE_LIMIT} must be a nonnegative integer")
    return mib << 20


def _read_device_kv_limit() -> int:
    raw = os.environ.get(_DEVICE_KV_LIMIT_ENV, "64")
    try:
        mib = float(raw)
    except ValueError:
        mib = -1.0
    size = mib * (1 << 20)
    if not math.isfinite(size) or size < 0:
        raise ValueError(f"{_DEVICE_KV_LIMIT_ENV} must be a finite nonnegative MiB count")
    return int(size)


def _read_gpu_only() -> bool:
    raw = os.environ.get(KV_GPU_ONLY_ENV, "0")
    if raw not in ("", "0", "1"):
        raise ValueError(f"{KV_GPU_ONLY_ENV} must be 0 or 1")
    return raw == "1"


def _is_sm75(device: torch.device) -> bool:
    return device.type == "cuda" and not torch.version.hip and torch.cuda.get_device_capability(device) == (7, 5)


@dataclass(frozen=True)
class TieredQSALaunch:
    """QSA cache options resolved before worker threads allocate any request arenas."""

    fp8_kv: bool
    device_kv_limit_bytes: int
    prefill_stage_limit_bytes: int
    reuse_index_pages: bool
    gpu_only: bool = False

    def __post_init__(self) -> None:
        if type(self.gpu_only) is not bool or (self.gpu_only and not self.fp8_kv):
            raise ValueError(f"{KV_GPU_ONLY_ENV}=1 requires E4M3 KV (kv_cache_dtype=fp8 or fp8_e4m3)")

    @classmethod
    def from_env(cls, *, fp8_kv: bool) -> TieredQSALaunch:
        return cls(fp8_kv, _read_device_kv_limit(), _read_prefill_stage_limit(),
                   os.environ.get(_INDEX_REUSE_ENV, "0") == "1", gpu_only=_read_gpu_only())


def _score_priorities(
    scores: torch.Tensor, ids: torch.Tensor, full_counts: torch.Tensor,
) -> torch.Tensor:
    """Integer order of nonnegative FP32 score, then lower absolute group ID.

    ReLU per head and the subsequent sum make the score nonnegative. Nonnegative
    IEEE FP32 bit patterns are monotonic as integer bits; the low word complements
    the position. Adding +0 canonicalizes -0. As with Torch topk, NaN (if present)
    ranks above numeric scores; all NaNs use the same score bits.
    Future groups use a negative sentinel, outside every valid packed priority.
    """
    bits = (scores + 0.0).view(torch.int32).to(torch.int64) & _INT32_MAX
    bits.masked_fill_(torch.isnan(scores), _INT32_MAX)
    priorities = (bits << 32) | (_ID_MASK - ids)
    return priorities.masked_fill_(ids >= full_counts[:, None], -1)


@dataclass
class _IndexTile:
    """Short-lived selection state for one unchanged score GEMM shape."""

    query: torch.Tensor
    ends: torch.Tensor
    full_counts: torch.Tensor
    num_heads: int
    groups: int
    keep: int
    winners: torch.Tensor | None = None


@dataclass(frozen=True)
class StagedQSASelection:
    """A resident K/V bank with query-local (relative or absolute) row IDs."""

    _kv: torch.Tensor
    _ids: torch.Tensor
    _query_tile_rows: int
    _absolute_ids: bool = False

    def unique_rows(self) -> int:
        """Number of distinct rows in a sparse staging union, excluding padding."""
        if self._absolute_ids:
            raise ValueError("a prefill prefix is not a sparse union")
        return self._kv.shape[0] - 1

    def rows(self, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize only a bounded query tile, including its zero padding."""
        if not 0 <= start < end <= self._ids.shape[0] or end - start > self._query_tile_rows:
            raise ValueError("tiered QSA selected K/V materialization exceeds query_tile_rows")
        ids = self._ids[start:end]
        gather = ids.clamp_min(0) if self._absolute_ids else ids
        staged = self._kv.index_select(0, gather.reshape(-1)).reshape(
            *ids.shape, *self._kv.shape[1:]
        )
        if self._absolute_ids:
            staged.masked_fill_((ids < 0)[..., None, None, None], 0)
        return staged[:, :, 0], staged[:, :, 1]

    def bank(self) -> torch.Tensor:
        """The staged K/V bank this selection indexes, shaped ``[rows, 2, kv_heads, head_dim]``.

        Exposed so a caller can evaluate the whole tile against the bank once instead of
        materializing a gathered copy per query row. Row 0 is the zero row that negative
        positions point at, so an index of ``clamp_min(0)`` is always in range.
        """
        return self._kv

    def ids(self) -> torch.Tensor:
        """The per-query-row bank indices, ``[rows, sel_width]``, negative at padding."""
        return self._ids

    def indexed(self) -> tuple[torch.Tensor, torch.Tensor]:
        """In-range bank offsets and a validity mask, for a caller that indexes the bank itself.

        The two staging paths encode padding differently, and mixing them up is what makes a
        kernel assert rather than raise. A sparse union remaps its unique positions to bank
        rows ``1..U`` and sends padding to the zero row ``0``, so zero *is* padding and a valid
        offset is always at least one. A resident prefill prefix keeps absolute cache positions
        with padding negative, so position zero is a real row and only the sign marks padding.
        Both are normalised here, once, instead of at each call site.
        """
        if self._absolute_ids:
            return self._ids.clamp_min(0), self._ids >= 0
        return self._ids, self._ids > 0

    def is_prefix(self) -> bool:
        """True when the ids are absolute cache positions rather than bank-local offsets."""
        return self._absolute_ids


class TieredQSACache:
    """One request's QSA layer, with first-touch host K/V and lazy index pages.

    ``page_size`` bounds host writes in tokens; ``index_tile_groups`` counts
    four-token groups and bounds the keys widened in a score tile.
    ``score_tile_rows`` bounds simultaneous index queries; ``query_tile_rows``
    independently bounds selected-K/V staging and sparse attention workspace.
    CPU float32 is accepted for small reference tests, but host K/V is still BF16.
    ``launch`` selects a request's fixed QSA settings, including optional E4M3FN
    with unit K/V scales. Low-level callers without ``launch`` still take
    ``POCKETLLM_QWEN4_KV_FP8=1`` from the environment on CUDA. In FP8 mode the
    BF16 host tier stores decoded FP8 values even after shadow eviction; index
    keys and selection retain model precision. With ``POCKETLLM_QWEN4_KV_GPU_ONLY=1``,
    SM75 requests whose entire FP8 capacity fits the device budget may skip
    the host arena entirely; once admitted their device allocation is never
    evicted. Larger requests retain the mirrored policy.
    A nonzero ``prefill_stage_limit_bytes`` (or ``POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB``)
    permits a temporary single-layer prefix copy only when wide prefill benefits.
    """

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        max_seq_len: int,
        device: torch.device | str,
        dtype: torch.dtype,
        *,
        num_kv_heads: int | None = None,
        page_size: int = 1024,
        index_tile_groups: int = 16_384,
        query_tile_rows: int = 4,
        score_tile_rows: int = 32,
        prefill_stage_limit_bytes: int | None = None,
        reuse_index_pages: bool | None = None,
        launch: TieredQSALaunch | None = None,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        elif self.device.type == "cpu":
            self.device = torch.device("cpu")
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("tiered QSA supports CPU reference and CUDA devices")
        if dtype not in (torch.bfloat16, torch.float16) and not (
            dtype is torch.float32 and self.device.type == "cpu"
        ):
            raise ValueError("tiered QSA needs BF16/FP16 model data (or a CPU FP32 reference)")
        if config.indexer_compress_ratio != 4 or config.indexer_kv_heads != 1:
            raise ValueError("tiered QSA requires groups of four tokens and one index key head")
        self.capacity = max_seq_len
        self.dtype = dtype
        self.num_kv_heads = config.num_key_value_heads if num_kv_heads is None else num_kv_heads
        self.head_dim = config.head_dim
        self.index_head_dim = config.indexer_head_dim
        self.ratio = config.indexer_compress_ratio
        self.page_size = page_size
        self.index_tile_groups = index_tile_groups
        self.query_tile_rows = query_tile_rows
        self.score_tile_rows = score_tile_rows
        if launch is not None:
            if reuse_index_pages is not None or prefill_stage_limit_bytes is not None:
                raise ValueError("tiered QSA launch options cannot be mixed with per-cache overrides")
            if launch.fp8_kv and self.device.type != "cuda":
                raise ValueError("explicit FP8 KV requires a CUDA cache")
            self._fp8_kv = launch.fp8_kv
            gpu_only_requested = launch.gpu_only
            self._device_budget = launch.device_kv_limit_bytes
            self.prefill_stage_limit_bytes = launch.prefill_stage_limit_bytes
            self.reuse_index_pages = launch.reuse_index_pages
        else:
            self._fp8_kv = self.device.type == "cuda" and os.environ.get(KV_FP8_ENV, "0") == "1"
            gpu_only_requested = _read_gpu_only()
            self._device_budget = _read_device_kv_limit()
            self.prefill_stage_limit_bytes = (
                _read_prefill_stage_limit() if prefill_stage_limit_bytes is None else prefill_stage_limit_bytes
            )
            self.reuse_index_pages = (os.environ.get(_INDEX_REUSE_ENV, "0") == "1"
                                      if reuse_index_pages is None else reuse_index_pages)
        if type(self.reuse_index_pages) is not bool:
            raise ValueError("tiered QSA reuse_index_pages must be a bool")
        if type(self.prefill_stage_limit_bytes) is not int or self.prefill_stage_limit_bytes < 0:
            raise ValueError("tiered QSA prefill_stage_limit_bytes must be a nonnegative integer")
        for name in (
            "capacity", "num_kv_heads", "head_dim", "index_head_dim", "page_size",
            "index_tile_groups", "query_tile_rows", "score_tile_rows",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"tiered QSA {name} must be a positive integer")
        if self.capacity > torch.iinfo(torch.int32).max - self.ratio:
            raise ValueError("tiered QSA capacity exceeds the supported int32 position range")
        # Admission uses the *full request limit*, not the first append's end.
        # Check capacity before the device query so over-budget lanes are ordinary mirrors.
        self._try_gpu_only = (
            gpu_only_requested and self._fp8_kv
            and self.capacity * 2 * self.num_kv_heads * self.head_dim <= self._device_budget
            and _is_sm75(self.device)
        )
        self._gpu_only = False
        if self.device.type == "cuda":
            self._check_score_precision()
        self._length = 0
        self._released = False
        self._host_mapping: mmap.mmap | None = None
        self._host_kv: torch.Tensor | None = None
        # On the mirrored path this is an optional shadow. On the GPU-only
        # path it is the authoritative allocation for the entire request.
        self._device_kv: torch.Tensor | None = None
        self._device_rows = 0
        self._device_kv_dtype = torch.uint8 if self._fp8_kv else torch.bfloat16
        self._kv_has_nan = False
        self._index_pages: list[torch.Tensor] = []
        self._raw_tail: torch.Tensor | None = None
        self._copied = dict.fromkeys((
            "h2d_kv_bytes", "h2d_index_bytes", "d2h_kv_bytes", "d2h_index_bytes",
            "staged_unique_rows", "stage_calls", "scored_group_pairs",
            "prefill_prefix_calls", "prefill_prefix_h2d_bytes", "prefill_prefix_ooms",
        ), 0)

    def _check_score_precision(self) -> None:
        # Turing has no TF32 tensor cores, but opt-in CUDA environments on newer cards may
        # have enabled reduced-precision FP32 GEMMs. Refuse rather than mutate global flags.
        matmul = torch.backends.cuda.matmul
        precision = getattr(matmul, "fp32_precision", None)
        reduced = precision not in (None, "none", "ieee") or (
            precision in (None, "none") and matmul.allow_tf32
        )
        if reduced:
            raise ValueError("tiered QSA exact scores require IEEE FP32 CUDA matmul (disable TF32)")

    @property
    def length(self) -> int:
        return self._length

    @property
    def released(self) -> bool:
        return self._released

    @property
    def complete_groups(self) -> int:
        return self._length // self.ratio

    @property
    def raw_tail_rows(self) -> int:
        return 0 if self._raw_tail is None else self._raw_tail.shape[0]

    @property
    def gpu_only(self) -> bool:
        """Whether this layer has committed to exclusively device-resident FP8 K/V."""
        return self._gpu_only

    @property
    def host_kv_bytes(self) -> int:
        """Committed BF16 rows in the host arena, excluding transient staging."""
        return self.length * self.num_kv_heads * self.head_dim * 4 if self._host_kv is not None else 0

    @property
    def host_kv_mapped_bytes(self) -> int:
        return 0 if self._host_mapping is None else len(self._host_mapping)

    @property
    def device_kv_bytes(self) -> int:
        """Actual device K/V allocation, including unwritten reserved rows."""
        return 0 if self._device_kv is None else self._device_kv.nbytes

    @property
    def device_kv_logical_bytes(self) -> int:
        """Committed K/V bytes that still reside on the device."""
        if self._device_kv is None:
            return 0
        return self.length * 2 * self.num_kv_heads * self.head_dim * self._device_kv.element_size()

    @property
    def index_bytes(self) -> int:
        allocated = min(len(self._index_pages) * self.index_tile_groups, self.capacity // self.ratio)
        element_size = 4 if self.dtype is torch.float32 else 2
        return (allocated + self.raw_tail_rows) * self.index_head_dim * element_size

    def stats(self) -> dict[str, int]:
        """Rank-local live allocation and cumulative reference-transport counters.

        Transfer counters count explicit cross-device tensor payloads (including
        the staging zero row), not PCIe bus traffic or allocator overhead. The
        score counter includes candidates computed before causal masking. The
        owner can snapshot counts before release or read them after the arenas drop.
        ``host_kv_bytes`` reports live rows, not OS RSS; ``host_kv_mapped_bytes``
        is the virtual address reservation. Neither includes temporary host gathers.
        ``device_kv_bytes`` counts allocated storage (including spare rows) and
        ``device_kv_logical_bytes`` counts only the live device prefix. ``kv_pages``
        counts logical write pages, regardless of where they are stored.
        """
        return {
            "capacity": self.capacity,
            "length": self.length,
            "host_kv_bytes": self.host_kv_bytes,
            "host_kv_mapped_bytes": self.host_kv_mapped_bytes,
            "device_kv_bytes": self.device_kv_bytes,
            "device_kv_logical_bytes": self.device_kv_logical_bytes,
            "gpu_only": int(self.gpu_only),
            "index_bytes": self.index_bytes,
            "kv_pages": (self.length + self.page_size - 1) // self.page_size,
            "index_pages": len(self._index_pages),
            "raw_tail_rows": self.raw_tail_rows,
            **self._copied,
        }

    def _drop_kv_storage(self) -> None:
        # frombuffer retains the mmap owner. Let it close when the last view drops instead
        # of explicitly unmapping through an exception traceback that still holds a view.
        self._host_kv = None
        self._host_mapping = None
        self._device_kv = None
        self._device_rows = 0
        self._gpu_only = False
        self._kv_has_nan = False

    def release(self) -> None:
        """Drop owned buffers; reuse requires a fresh cache, not a rewind."""
        self._drop_kv_storage()
        self._index_pages.clear()
        self._raw_tail = None
        self._length = 0
        self._released = True

    def _require_live(self) -> None:
        if self._released:
            raise RuntimeError("tiered QSA cache has been released")

    def validate_append(self, past_len: int, rows: int) -> int:
        """Check the append position and return the new length without mutation."""
        self._require_live()
        if type(past_len) is not int or past_len != self.length:
            raise ValueError(f"tiered QSA append at {past_len!r} must start at {self.length}")
        if type(rows) is not int or rows < 1 or past_len + rows > self.capacity:
            raise ValueError(f"tiered QSA span ({past_len}, {rows}) exceeds capacity {self.capacity}")
        return past_len + rows

    def _host_arena(self) -> torch.Tensor:
        if self.gpu_only:
            raise RuntimeError("GPU-only QSA has no host arena; use gather_host_kv for selected rows")
        if self._host_kv is not None:
            return self._host_kv
        shape = (self.capacity, 2, self.num_kv_heads, self.head_dim)
        size = math.prod(shape) * 2  # BF16.
        # ACCESS_WRITE on POSIX defaults to a shared anonymous mapping; use private anonymous
        # pages so this capacity does not consume a shared-memory mount or rely on file I/O.
        if hasattr(mmap, "MAP_ANONYMOUS"):
            mapping = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        else:
            mapping = mmap.mmap(-1, size, access=mmap.ACCESS_WRITE)
        try:
            tensor = torch.frombuffer(mapping, dtype=torch.bfloat16).view(shape)
        except Exception:
            mapping.close()
            raise
        self._host_mapping, self._host_kv = mapping, tensor
        return tensor

    def _store_groups(
        self,
        grouped: torch.Tensor,
        first_group: int,
        pool_keys: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> int:
        """Pool and write only the newly completed groups in this append."""
        cursor = 0
        while cursor < grouped.shape[0]:
            page_no, page_offset = divmod(first_group, self.index_tile_groups)
            if page_no == len(self._index_pages):
                groups = min(
                    self.index_tile_groups,
                    self.capacity // self.ratio - page_no * self.index_tile_groups,
                )
                self._index_pages.append(torch.empty(
                    groups, self.index_head_dim, device=self.device, dtype=self.dtype
                ))
            page = self._index_pages[page_no]
            count = min(grouped.shape[0] - cursor, page.shape[0] - page_offset)
            starts = torch.arange(first_group, first_group + count, device=self.device) * self.ratio
            values = pool_keys(grouped[cursor : cursor + count].unsqueeze(0), starts)
            if (values.shape != (1, count, self.index_head_dim) or values.dtype != self.dtype
                    or values.device != self.device):
                raise ValueError("tiered QSA pooling must return model-precision keys on the cache device")
            page[page_offset : page_offset + count].copy_(values[0])
            cursor += count
            first_group += count
        return first_group

    def _append_index(
        self,
        raw: torch.Tensor,
        pool_keys: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor | None:
        first = self.complete_groups
        offset = 0
        if self._raw_tail is not None:
            offset = min(raw.shape[0], self.ratio - self.raw_tail_rows)
            joined = torch.cat((self._raw_tail, raw[:offset]), dim=0)
            if joined.shape[0] < self.ratio:
                return joined
            first = self._store_groups(joined.unsqueeze(0), first, pool_keys)
        groups = (raw.shape[0] - offset) // self.ratio
        end = offset + groups * self.ratio
        if groups:
            self._store_groups(raw[offset:end].unflatten(0, (groups, self.ratio)), first, pool_keys)
        # A view would keep the entire projected key tile alive for at most three rows.
        return raw[end:].clone() if end < raw.shape[0] else None

    @torch.no_grad()
    def append(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        raw_index_keys: torch.Tensor,
        *,
        past_len: int,
        pool_keys: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        """Append K/V `[1, kv_heads, tokens, head_dim]` and raw index keys `[1, tokens, dim]`.

        ``pool_keys([1, groups, 4, dim], absolute_starts)`` must implement the
        model's mean/normalization/RoPE rounding and return `[1, groups, dim]`.
        Mirrored caches copy only the supplied new rows to host. A device-only
        cache writes the same FP8 codes in place without a host read.
        """
        if key.ndim != 4:
            raise ValueError("tiered QSA keys must have shape [1, kv_heads, tokens, head_dim]")
        rows = key.shape[2]
        end = self.validate_append(past_len, rows)
        expected = (1, self.num_kv_heads, rows, self.head_dim)
        if key.shape != expected or value.shape != expected:
            raise ValueError(f"tiered QSA K/V must both have shape {expected}")
        if raw_index_keys.shape != (1, rows, self.index_head_dim):
            raise ValueError("tiered QSA received an incompatible raw index key shape")
        if any(t.device != self.device or t.dtype != self.dtype for t in (key, value, raw_index_keys)):
            raise ValueError("tiered QSA append data must use the cache's device and model dtype")
        before_index = len(self._index_pages)
        had_committed_storage = self._host_kv is not None or self.gpu_only
        was_try_gpu_only = self._try_gpu_only
        try:
            tail = self._append_index(raw_index_keys[0], pool_keys)
            if self._reserve_full_device_kv():
                self._append_device_kv(key, value, past_len)
                # The reader handles NaNs in the stored E4M3 bytes. Do not
                # inspect them here, even on the first append.
                kv_has_nan = False
            else:
                kv_has_nan = self._append_host_kv(key, value, past_len)
        except Exception:
            # Existing storage was only written in its unused suffix. Drop a
            # failed first reservation, but never drop an admitted prefix.
            if not had_committed_storage:
                self._drop_kv_storage()
                self._try_gpu_only = was_try_gpu_only
            del self._index_pages[before_index:]
            raise
        self._raw_tail = tail
        self._kv_has_nan = kv_has_nan
        self._length = end

    def _reserve_full_device_kv(self) -> bool:
        if self.gpu_only:
            return True
        if not self._try_gpu_only:
            return False
        assert self.length == 0 and self._device_kv is None and self._host_kv is None
        try:
            bank = torch.empty(
                (self.capacity, 2, self.num_kv_heads, self.head_dim), dtype=torch.uint8, device=self.device,
            )
        except torch.cuda.OutOfMemoryError:
            # This decision is safe only before any row is committed. From
            # here on the request uses the regular host-authoritative policy.
            self._try_gpu_only = False
            self._device_rows = -1  # Do not retry a smaller optional shadow under memory pressure.
            return False
        self._device_kv = bank
        self._device_rows = self.capacity
        self._gpu_only = True
        return True

    def _kv_pages(self, key: torch.Tensor, value: torch.Tensor, past_len: int):
        for offset in range(0, key.shape[2], self.page_size):
            stop = min(key.shape[2], offset + self.page_size)
            yield past_len + offset, past_len + stop, torch.stack((
                key[0, :, offset:stop].transpose(0, 1),
                value[0, :, offset:stop].transpose(0, 1),
            ), dim=1)

    def _append_device_kv(self, key: torch.Tensor, value: torch.Tensor, past_len: int) -> None:
        assert self.gpu_only and self._device_kv is not None
        for start, stop, values in self._kv_pages(key, value, past_len):
            self._device_kv[start:stop].copy_(_pack_fp8_kv(values))

    def _reserve_device_rows(self, end: int) -> None:
        """Grow the device shadow to cover ``end`` rows, or leave it absent past its budget.

        Doubling keeps the copy count logarithmic in the span while the budget caps the
        reservation. Past the budget the shadow is dropped for good rather than thrashing:
        the host path then serves the rest of this request, which is what it was written for.
        """
        if self.gpu_only:
            raise RuntimeError("the authoritative FP8 device cache cannot be resized or evicted")
        if self.device.type != "cuda" or self._device_rows < 0:
            return
        row_bytes = 2 * self.num_kv_heads * self.head_dim * (1 if self._fp8_kv else 2)
        limit = min(self._device_budget // row_bytes, self.capacity)
        if end > limit:
            self._device_kv = None
            self._device_rows = -1
            return
        want = max(self._device_rows, 1024)
        while want < end:
            want *= 2
        want = min(want, limit)
        if self._device_kv is None or self._device_rows < want:
            grown = torch.empty(
                (want, 2, self.num_kv_heads, self.head_dim), dtype=self._device_kv_dtype, device=self.device
            )
            if self._device_kv is not None:
                grown[: self.length].copy_(self._device_kv[: self.length])
            self._device_kv = grown
        self._device_rows = want

    def _append_host_kv(self, key: torch.Tensor, value: torch.Tensor, past_len: int) -> bool:
        """Write new host and optional shadow pages, returning whether the prefix has NaN."""
        arena = self._host_arena()
        self._reserve_device_rows(past_len + key.shape[2])
        has_nan = self._kv_has_nan
        # Quantize from the model dtype, not a preliminary BF16 copy of FP16 inputs.
        for start, stop, on_device in self._kv_pages(key, value, past_len):
            if self._fp8_kv:
                codes = _pack_fp8_kv(on_device)
                if self._device_kv is not None:
                    self._device_kv[start:stop].copy_(codes)
                # Transfer the codes once and decode those same codes on the host.
                # Do this even after shadow eviction, so new and old rows agree.
                packed = codes.cpu()
                host_values = _unpack_fp8_kv(packed)
                if not has_nan and self._device_kv is not None:
                    # The paged reader only accepts finite data. Inspect the already
                    # copied host page rather than introducing another CUDA sync.
                    has_nan = bool(host_values.isnan().any())
            else:
                on_device = on_device.to(torch.bfloat16)
                if self._device_kv is not None:
                    self._device_kv[start:stop].copy_(on_device)
                packed = host_values = on_device.cpu()
            arena[start:stop].copy_(host_values)
            if self.device.type == "cuda":
                self._copied["d2h_kv_bytes"] += packed.nbytes
        return has_nan

    def _require_kv_prefix(self) -> None:
        self._require_live()
        if self.length and (
            (self.gpu_only and (self._device_kv is None or self._device_rows != self.capacity))
            or (not self.gpu_only and self._host_kv is None)
        ):
            raise RuntimeError("tiered QSA has committed positions but no authoritative K/V")

    @torch.no_grad()
    def gather_host_kv(self, positions: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        """Materialize requested live rows as BF16 on CPU, without creating a mirror.

        ``positions`` must be a one-dimensional CPU int32/int64 list of live
        positions, with padding already removed. Optional ``out`` lets the caller
        reuse staged storage. A device-only cache downloads only the requested
        codes and decodes them on the host, preserving NaNs and signed zeros.
        """
        self._require_kv_prefix()
        if (positions.device.type != "cpu" or positions.ndim != 1 or positions.layout != torch.strided
                or positions.dtype not in (torch.int32, torch.int64)):
            raise ValueError("tiered QSA host gather needs one-dimensional CPU integer positions")
        rows = positions.numel()
        if rows:
            low, high = torch.aminmax(positions)
            if int(low) < 0 or int(high) >= self.length:
                raise IndexError("tiered QSA host gather refers to unwritten K/V")
        shape = (rows, 2, self.num_kv_heads, self.head_dim)
        if out is not None and (out.shape != shape or out.dtype is not torch.bfloat16
                                or out.device.type != "cpu" or not out.is_contiguous()):
            raise ValueError("tiered QSA host gather output must be contiguous CPU BF16 with matching shape")
        if not rows:
            return out if out is not None else torch.empty(shape, dtype=torch.bfloat16, device="cpu")
        if not self.gpu_only:
            return torch.index_select(self._host_kv, 0, positions, out=out) if out is not None else (
                self._host_kv.index_select(0, positions)
            )
        ids = positions.contiguous().to(self.device)
        if self.device.type == "cuda":
            self._copied["h2d_index_bytes"] += ids.nbytes
        codes = self._device_kv.index_select(0, ids).cpu()
        if self.device.type == "cuda":
            self._copied["d2h_kv_bytes"] += codes.nbytes
        decoded = _unpack_fp8_kv(codes)
        return decoded if out is None else out.copy_(decoded)

    def _validate_selection(self, queries: torch.Tensor, past_len: int, budget: int) -> None:
        self._require_live()
        if (queries.ndim != 3 or queries.shape[-1] != self.index_head_dim
                or queries.device != self.device or queries.dtype != self.dtype or queries.shape[1] == 0):
            raise ValueError("tiered QSA index queries must be [rows, heads, dim] in the cache dtype/device")
        if type(past_len) is not int or past_len < 0 or past_len + queries.shape[0] > self.length:
            raise ValueError("tiered QSA index queries must refer to appended positions")
        if type(budget) is not int or budget < self.ratio or budget % self.ratio:
            raise ValueError("tiered QSA index budget must be a positive multiple of four")

    def _positions(self, past_len: int, rows: int) -> torch.Tensor:
        return torch.arange(past_len + 1, past_len + rows + 1, device=self.device, dtype=torch.int32)

    def _chronological(self, ends: torch.Tensor, width: int) -> torch.Tensor:
        positions = torch.arange(width, device=self.device, dtype=torch.int32)
        return positions.expand(ends.numel(), -1).masked_fill(positions >= ends[:, None], -1)

    def _index_tile(self, queries: torch.Tensor, past_len: int, budget: int) -> _IndexTile:
        rows, num_heads, _ = queries.shape
        ends = self._positions(past_len, rows)
        groups = (past_len + rows) // self.ratio
        q = queries.float().reshape(rows * num_heads, self.index_head_dim).t()
        return _IndexTile(q, ends, ends // self.ratio, num_heads, groups, min(budget // self.ratio, groups))

    def _score_index_page(self, tile: _IndexTile, page: torch.Tensor, ids: torch.Tensor) -> None:
        rows, count = tile.ends.numel(), page.shape[0]
        scores = (page @ tile.query).reshape(count, rows, tile.num_heads)
        scores = scores.relu_().sum(dim=-1).t() / math.sqrt(self.index_head_dim)
        self._copied["scored_group_pairs"] += rows * count
        candidates = _score_priorities(scores, ids, tile.full_counts)
        if tile.winners is not None:
            candidates = torch.cat((tile.winners, candidates), dim=1)
        tile.winners = candidates.topk(min(tile.keep, candidates.shape[1]), dim=1, sorted=False).values

    def _finish_index_tile(self, tile: _IndexTile, budget: int) -> torch.Tensor:
        assert tile.winners is not None
        # Only the final K winners need sorting. Every live priority is unique within a row.
        priorities = tile.winners.sort(dim=1, descending=True).values
        group_ids = (_ID_MASK - (priorities & _ID_MASK)).to(torch.int32)
        group_offsets = torch.arange(self.ratio, device=self.device, dtype=torch.int32)
        complete = group_ids[:, :, None] * self.ratio + group_offsets
        complete.masked_fill_(priorities[:, :, None] < 0, -1)
        tail = tile.full_counts[:, None] * self.ratio + group_offsets[:-1]
        tail.masked_fill_(tail >= tile.ends[:, None], -1)
        selected = torch.cat((complete.flatten(1), tail), dim=1)
        chronological = self._chronological(tile.ends, selected.shape[1])
        return torch.where(tile.ends[:, None] <= budget, chronological, selected)

    @torch.no_grad()
    def select(self, queries: torch.Tensor, *, past_len: int, budget: int) -> torch.Tensor:
        """Select every causal tile's exact FP32 top-k, with lower IDs winning ties.

        Queries are normalized and rotated `[rows, index_heads, dim]`. The result
        also includes the incomplete causal group, padded with `-1` as needed.
        Within-budget rows see the complete visible prefix in chronological order.
        """
        self._validate_selection(queries, past_len, budget)
        rows = queries.shape[0]
        if not 0 < rows <= self.score_tile_rows:
            raise ValueError("tiered QSA index query tile exceeds score_tile_rows")
        last = past_len + rows
        if last <= budget:
            return self._chronological(self._positions(past_len, rows), last)
        if self.device.type == "cuda":
            self._check_score_precision()
        with torch.autocast(device_type=self.device.type, enabled=False):
            tile = self._index_tile(queries, past_len, budget)
            for start in range(0, tile.groups, self.index_tile_groups):
                count = min(self.index_tile_groups, tile.groups - start)
                page = self._index_pages[start // self.index_tile_groups]
                ids = torch.arange(start, start + count, device=self.device, dtype=torch.int64)
                self._score_index_page(tile, page[:count].float(), ids)
        return self._finish_index_tile(tile, budget)

    @torch.no_grad()
    def select_span(
        self, queries: torch.Tensor, *, past_len: int, budget: int,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        """Yield `(begin, end, selected)` for the same score tiles as `select`.

        With reuse enabled, traverse pages outermost for a bounded group of query
        tiles. Each GEMM still sees the same causal page prefix, query shape,
        operand precision and strides. Only the widened page is shared; every
        tile independently merges exactly the same per-page candidates.
        """
        self._validate_selection(queries, past_len, budget)
        rows = queries.shape[0]
        if rows <= 0:
            raise ValueError("tiered QSA index span must not be empty")
        stride = self.score_tile_rows
        block_rows = (_MAX_INDEX_REUSE_ROWS // stride) * stride
        if not self.reuse_index_pages or rows <= stride or block_rows <= stride or past_len + rows <= budget:
            for begin in range(0, rows, stride):
                end = min(begin + stride, rows)
                yield begin, end, self.select(queries[begin:end], past_len=past_len + begin, budget=budget)
            return
        if self.device.type == "cuda":
            self._check_score_precision()
        for block in range(0, rows, block_rows):
            block_end = min(block + block_rows, rows)
            tiles = []
            with torch.autocast(device_type=self.device.type, enabled=False):
                for begin in range(block, block_end, stride):
                    end = min(begin + stride, block_end)
                    tile = (self._index_tile(queries[begin:end], past_len + begin, budget)
                            if past_len + end > budget else None)
                    tiles.append((begin, end, tile))
                max_groups = max((tile.groups for _, _, tile in tiles if tile is not None), default=0)
                for start in range(0, max_groups, self.index_tile_groups):
                    count = min(self.index_tile_groups, max_groups - start)
                    page = self._index_pages[start // self.index_tile_groups][:count].float()
                    ids = torch.arange(start, start + count, device=self.device, dtype=torch.int64)
                    for _, _, tile in tiles:
                        if tile is not None and tile.groups > start:
                            visible = min(count, tile.groups - start)
                            self._score_index_page(tile, page[:visible], ids[:visible])
                    del page, ids
            # Do not hold autocast state across yields. The consumer keeps staging
            # the same score tiles in the same order as the non-reuse path.
            for begin, end, tile in tiles:
                selected = (self._finish_index_tile(tile, budget) if tile is not None else
                            self._chronological(self._positions(past_len + begin, end - begin), past_len + end))
                yield begin, end, selected

    def resident_prefill_kv(self) -> torch.Tensor | None:
        """View the live resident prefix [rows, 2, kv_heads, head_dim].

        The dtype is BF16 or raw uint8 E4M3FN with unit K/V scales. Mirrored
        FP8 keeps the finite-only guard. When ``gpu_only`` is true, there is
        no host scan: the caller must ask the paged reader to preserve NaNs.
        """
        self._require_live()
        if self._device_kv is None or self.length > self._device_rows or self._kv_has_nan:
            return None
        return self._device_kv[: self.length]

    def resident_index_prefix(self) -> torch.Tensor | None:
        """View all completed index groups if they fit in one GPU page."""
        self._require_live()
        groups = self.complete_groups
        if self.device.type != "cuda" or groups == 0 or len(self._index_pages) != 1:
            return None
        return self._index_pages[0][:groups]

    @torch.no_grad()
    def select_prefill(
        self, queries: torch.Tensor, *, past_len: int, budget: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack the original causal selections for a resident paged attention launch.

        Keep the score tile shapes, tie breaking and per-row selection order used by
        ``select_span``. Only the padding changes: indices use one fixed width, with
        an explicit live count per row so the attention kernel can skip trailing tiles.
        """
        self._validate_selection(queries, past_len, budget)
        rows = queries.shape[0]
        if rows <= 0:
            raise ValueError("tiered QSA prefill span must not be empty")
        positions = self._positions(past_len, rows)
        end = past_len + rows
        if end <= budget:
            return self._chronological(positions, end), positions
        selected = torch.full((rows, budget + self.ratio - 1), -1, dtype=torch.int32, device=self.device)
        for begin, stop, tile in self.select_span(queries, past_len=past_len, budget=budget):
            selected[begin:stop, :tile.shape[1]].copy_(tile)
        counts = torch.where(positions <= budget, positions, budget + positions % self.ratio)
        return selected, counts

    def can_stage_prefill_prefix(self, rows: int, *, budget: int) -> bool:
        """Cheap structural gate before sampling the cost of sparse staging."""
        return (self._host_kv is not None and self.length > budget and rows >= _PREFILL_STAGE_MIN_ROWS
                and self.host_kv_bytes <= self.prefill_stage_limit_bytes)

    @torch.no_grad()
    def stage_prefill_prefix(self) -> torch.Tensor | None:
        """One contiguous live layer history under the configured cap, or ``None``.

        The caller holds this only during a single prefill lane/layer and never
        updates it. On CUDA it is a temporary copy; host remains authoritative.
        A copy allocation failure leaves the selected-only path available.
        """
        self._require_live()
        if self._host_kv is None or self.host_kv_bytes > self.prefill_stage_limit_bytes:
            return None
        try:
            # CUDA .to is blocking on this pageable source. Keep CPU tests copy-free.
            prefix = self._host_kv[: self.length].to(self.device)
        except torch.cuda.OutOfMemoryError:
            self._copied["prefill_prefix_ooms"] += 1
            return None
        self._copied["prefill_prefix_calls"] += 1
        if self.device.type == "cuda":
            self._copied["prefill_prefix_h2d_bytes"] += self.host_kv_bytes
            self._copied["h2d_kv_bytes"] += self.host_kv_bytes
        return prefix

    def bind_prefill_selection(self, prefix: torch.Tensor, selected: torch.Tensor) -> StagedQSASelection:
        """Bind already validated causal selection IDs to a resident prefix."""
        self._require_live()
        return StagedQSASelection(prefix, selected, self.query_tile_rows, _absolute_ids=True)

    def stage(self, selected: torch.Tensor, *, budget: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather and materialize one bounded attention tile on the compute device."""
        if selected.ndim != 2 or not 0 < selected.shape[0] <= self.query_tile_rows:
            raise ValueError("tiered QSA staging needs a bounded attention query tile")
        return self.stage_union(selected, budget=budget).rows(0, selected.shape[0])

    @torch.no_grad()
    def stage_union(self, selected: torch.Tensor, *, budget: int) -> StagedQSASelection:
        """Copy the sorted unique rows of one score tile, never its history.

        The returned offsets restore selection order, including repeats, for
        each subsequent attention tile. Negative positions map to an explicit
        zero row and never read a live cache position.
        """
        self._require_live()
        if (type(budget) is not int or budget < self.ratio or budget % self.ratio
                or selected.ndim != 2 or not 0 < selected.shape[0] <= self.score_tile_rows
                or not 0 < selected.shape[1] <= budget + self.ratio - 1
                or selected.dtype not in (torch.int32, torch.int64) or selected.device != self.device):
            raise ValueError("tiered QSA staging needs a bounded integer selection tile on the cache device")
        if self._device_kv is not None and self.length <= self._device_rows:
            return self._stage_union_resident(selected)
        if self.gpu_only:
            raise RuntimeError("the authoritative FP8 device cache is missing")
        flat = selected.cpu().reshape(-1)
        if self.device.type == "cuda":
            self._copied["d2h_index_bytes"] += flat.numel() * flat.element_size()
        if int(flat.max()) >= self.length:
            raise IndexError("tiered QSA selection refers to unwritten K/V")
        valid = flat >= 0
        positions, inverse = torch.unique(flat[valid], sorted=True, return_inverse=True)
        gathered = torch.empty((positions.numel() + 1, 2, self.num_kv_heads, self.head_dim),
                               dtype=torch.bfloat16, device="cpu")
        gathered[0].zero_()
        if positions.numel():
            assert self._host_kv is not None
            torch.index_select(self._host_kv, 0, positions, out=gathered[1:])
        remap = torch.zeros_like(flat)
        remap[valid] = inverse.to(flat.dtype) + 1
        on_device, remapped = gathered.to(self.device), remap.to(self.device)
        if self.device.type == "cuda":
            self._copied["h2d_kv_bytes"] += gathered.numel() * gathered.element_size()
            self._copied["h2d_index_bytes"] += remap.numel() * remap.element_size()
        self._copied["staged_unique_rows"] += positions.numel()
        self._copied["stage_calls"] += 1
        return StagedQSASelection(on_device, remapped.reshape(selected.shape), self.query_tile_rows)

    def _stage_union_resident(self, selected: torch.Tensor) -> StagedQSASelection:
        """``stage_union`` with the gather, the dedup and the remap all on the device.

        The host path copies the whole selection to the CPU to run ``unique`` and build the
        inverse, then copies the gathered K/V page back up: one full round trip and two
        implicit synchronize points per score tile, which is what the phase profile reports as
        ``qsa_stage``. With the K/V shadow resident there is nothing to copy the data for, so
        ``unique`` runs on the device and the gather is a device-to-device ``index_select``.

        The bounds check that used to run on the host becomes an async device assert: the
        selection is produced by this same cache's indexer and bounded by construction, so the
        check exists to catch a caller bug, not to steer control flow, and it must not cost a
        synchronize on the hot path.
        """
        flat = selected.reshape(-1)
        valid = flat >= 0
        # Deduplicate by sorting the selection. A dense mark-and-scan was tried here instead --
        # `seen[flat[valid]] = True`, a prefix sum, then `rank[flat[valid]]` -- on the theory
        # that it avoids a comparison sort over 65,536 ids. It measured 14.32 ms against this
        # sort's 9.26 ms, because it costs two full scatter/gather passes over the selection
        # plus `nonzero` and `cumsum`, and the sort is the cheaper of the two.
        positions, inverse = torch.unique(flat[valid], sorted=True, return_inverse=True)
        remap = torch.zeros_like(flat)
        remap[valid] = inverse.to(flat.dtype) + 1
        if positions.numel():
            torch._assert_async(
                positions[-1] < self.length, "tiered QSA selection refers to unwritten K/V"
            )
        gathered = torch.zeros(
            (positions.numel() + 1, 2, self.num_kv_heads, self.head_dim),
            dtype=torch.bfloat16, device=self.device,
        )
        if positions.numel():
            values = self._device_kv.index_select(0, positions)
            gathered[1:] = _unpack_fp8_kv(values) if self._fp8_kv else values
        self._copied["staged_unique_rows"] += positions.numel()
        self._copied["stage_calls"] += 1
        return StagedQSASelection(gathered, remap.view(selected.shape), self.query_tile_rows)
