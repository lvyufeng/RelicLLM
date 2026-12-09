"""Opt-in pinned-host PLE lookup for the formal SM75 TP2 prefill path.

The original HostNGramTable keeps the checkpoint views for decode. This
wrapper additionally pins one vocabulary half on each rank; its CUDA view
maps host storage, not a second device table. This eager path has no shared
writable ID/output buffers and does not support CUDA graph capture.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .layers import NGramHasher
    from .weights import HostNGramTable


_NGRAM_SHARDS = 128
_MIN_ROWS = 64
_MAX_ROWS = 4096


def _sm75_device(device: torch.device | str) -> torch.device:
    device = torch.device(device)
    if device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("pinned Qwen4 PLE prefill requires NVIDIA CUDA SM75")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (7, 5):
        raise ValueError("pinned Qwen4 PLE prefill requires NVIDIA CUDA SM75")
    return device


@dataclass(eq=False, repr=False, slots=True)
class PendingPLEPrefill:
    """One lookup and its stream dependencies, owned by the caller."""

    _owner: PinnedPLEPrefill
    _inputs: tuple[torch.Tensor, ...]
    _ids: torch.Tensor
    _codes: torch.Tensor
    _ready: torch.cuda.Event
    _consumed: bool = field(default=False, init=False)


class PinnedPLEPrefill:
    """Hash on the caller stream, gather local byte rows on a side stream.

    Construct only in the opted-in serving worker. An unavailable mapped
    allocation is an error, not a fallback. ``all_reduce`` must sum signed
    bytes over this TP pair and return a tensor ready on the caller stream.
    As with other TP collectives, the caller orders ``finish`` calls across ranks.
    """

    @torch.no_grad()
    def __init__(
        self,
        table: HostNGramTable,
        hasher: NGramHasher,
        *,
        rank: int,
        world_size: int,
        device: torch.device | str,
        all_reduce: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        if type(world_size) is not int or world_size != 2 or type(rank) is not int or rank not in (0, 1):
            raise ValueError("pinned Qwen4 PLE prefill requires TP2 with rank 0 or 1")
        if not callable(all_reduce):
            raise ValueError("pinned Qwen4 PLE prefill requires a TP2 SUM collective")
        if table.dtype is not torch.float16:
            raise ValueError("pinned Qwen4 PLE prefill requires FP16 model data")
        device = _sm75_device(device)
        table_device = torch.device(table.device)
        if table_device.type != device.type or table_device.index not in (None, device.index):
            raise ValueError("pinned Qwen4 PLE table and lookup device must agree")

        shards = table.shards
        if len(shards) != _NGRAM_SHARDS or shards[0].ndim != 2 or not all(shards[0].shape):
            raise ValueError("pinned Qwen4 PLE requires 128 nonempty, equal-size FP8 shards")
        shape = shards[0].shape
        if any(s.shape != shape or s.device.type != "cpu" or s.dtype is not torch.float8_e4m3fn
               or s.layout != torch.strided or not s.is_contiguous() for s in shards):
            raise ValueError("pinned Qwen4 PLE requires contiguous CPU E4M3FN shards of the same shape")
        rows_per_shard, head_dim = shape
        total_rows = len(shards) * rows_per_shard
        scale = table.scale
        if (not isinstance(scale, torch.Tensor) or scale.numel() != 1 or scale.layout != torch.strided
                or not scale.is_floating_point() or scale.device != device):
            raise ValueError("pinned Qwen4 PLE requires a shared floating-point scalar scale on the lookup device")

        ctx_len = hasher.ngram_size - 1
        heads_per_ngram = hasher.heads_per_ngram
        if (ctx_len < 1 or type(heads_per_ngram) is not int or heads_per_ngram < 1
                or type(hasher.eos_token_id) is not int or not 0 <= hasher.eos_token_id < (1 << 63)):
            raise ValueError("pinned Qwen4 PLE has invalid n-gram geometry or EOS token")
        heads = ctx_len * heads_per_ngram
        params = (hasher.layer_multipliers, hasher.head_vocab_sizes, hasher.head_offsets)
        if any(p.shape != (length,) or p.dtype is not torch.int64 or p.device.type != "cpu"
               or p.layout != torch.strided for p, length in zip(params, (ctx_len + 1, heads, heads), strict=True)):
            raise ValueError("pinned Qwen4 PLE needs CPU int64 hash parameters matching the n-gram geometry")
        end = 0
        for size, offset in zip(params[1].tolist(), params[2].tolist(), strict=True):
            if size <= 0 or offset != end:
                raise ValueError("pinned Qwen4 PLE hash partitions must be contiguous and nonempty")
            end += size
        if end > total_rows or hasher.padded_vocab_size != total_rows:
            raise ValueError("pinned Qwen4 PLE hash layout does not match the sharded table")

        try:
            from relic_core.kernels.qwen4_ple_sm75 import cuda_pinned_u8_view, ple_lookup_pinned, ple_ngram_ids
        except ImportError as exc:
            raise RuntimeError("pinned Qwen4 PLE prefill requires the SM75 PLE ops from relic-core") from exc

        shards_per_rank = len(shards) // world_size
        rows_per_rank = shards_per_rank * rows_per_shard
        first_shard = rank * shards_per_rank
        with torch.cuda.device(device):
            try:
                pinned = torch.empty((rows_per_rank, head_dim), dtype=torch.uint8, device="cpu", pin_memory=True)
                mapped = cuda_pinned_u8_view(pinned, device)
            except (MemoryError, RuntimeError, OSError, ValueError) as exc:
                raise RuntimeError(
                    f"cannot allocate/map {rows_per_rank * head_dim:,} pinned PLE bytes for TP rank {rank}; "
                    "disable POCKETLLM_QWEN4_PLE_UVA_PREFILL or free pinned host memory"
                ) from exc
            # Exactly 64 whole checkpoint shards form this rank's interval.
            # Never concatenate the table or read the other half of the rows.
            for local in range(shards_per_rank):
                dst = pinned.narrow(0, local * rows_per_shard, rows_per_shard)
                dst.copy_(shards[first_shard + local].view(torch.uint8))
            # Startup-only blocking copies make the hash vectors available to
            # any subsequent caller stream. The original CPU hasher is unchanged.
            self._hash_params = tuple(p.contiguous().to(device) for p in params)
            self._side_stream = torch.cuda.Stream(device=device)

        self._pid = os.getpid()
        self._device = device
        self._pinned = pinned
        self._mapped = mapped
        self._vocab_start = rank * rows_per_rank
        self._vocab_end = max(self._vocab_start, min(self._vocab_start + rows_per_rank, end))
        self._ctx_len = ctx_len
        self._heads_per_ngram = heads_per_ngram
        self._heads = heads
        self._head_dim = head_dim
        self._eos_token_id = hasher.eos_token_id
        self._scale = scale.reshape(())
        self._all_reduce = all_reduce
        self._hash = ple_ngram_ids
        self._lookup = ple_lookup_pinned

    @property
    def pinned_bytes(self) -> int:
        """Rank-local table bytes (10,240,229,376 for the pinned checkpoint)."""
        return self._pinned.nbytes

    def _require_process(self) -> None:
        if os.getpid() != self._pid:
            raise RuntimeError("pinned Qwen4 PLE cannot be used after fork; build it in the CUDA worker")

    @torch.inference_mode()
    def start(self, histories: Sequence[torch.Tensor], spans: Sequence[int]) -> PendingPLEPrefill:
        """Prefetch one 64–4096-row lane; the last ``spans[0]`` IDs are current.

        A history is ``[1, predecessors + span]`` on CPU or the lookup device.
        Keep the immediate n-gram context, left-padding it with EOS if short.
        CUDA history producers must be ordered on the caller stream.
        """
        self._require_process()
        if len(histories) != 1 or len(spans) != 1:
            raise ValueError("pinned Qwen4 PLE prefill needs exactly one lane")
        rows = spans[0]
        if type(rows) is not int or not _MIN_ROWS <= rows <= _MAX_ROWS:
            raise ValueError("pinned Qwen4 PLE prefill needs a 64–4096-token span")
        history = histories[0]
        if (not isinstance(history, torch.Tensor) or history.ndim != 2 or history.shape[0] != 1
                or history.shape[1] < rows or history.dtype not in (torch.int32, torch.int64)
                or history.layout != torch.strided or (history.device.type != "cpu" and history.device != self._device)):
            raise ValueError("pinned Qwen4 PLE needs one CPU or rank-local CUDA integer history covering the span")
        previous = min(self._ctx_len, history.shape[1] - rows)
        suffix = history[:, -(rows + previous):]
        with torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("pinned Qwen4 PLE prefill is an eager-only path")
            current = torch.cuda.current_stream(self._device)
            inputs = []
            if history.device.type == "cpu":
                # A fresh pinned token buffer avoids a blocking pageable H2D
                # transfer or overwriting an in-flight upload. Do not stage K/V
                # or any PLE table rows here.
                host = torch.empty(suffix.shape, dtype=torch.int64, device="cpu", pin_memory=True)
                host.copy_(suffix)
                tokens = host.to(self._device, non_blocking=True)
                inputs.append(host)
            else:
                history.record_stream(current)
                tokens = suffix.to(dtype=torch.int64).contiguous()
            input_ids = tokens[0, previous:]
            if previous == self._ctx_len:
                context = tokens[:, :previous]
            else:
                context = torch.full((1, self._ctx_len), self._eos_token_id, dtype=torch.int64, device=self._device)
                if previous:
                    context[:, -previous:].copy_(tokens[:, :previous])
            query_start_loc = torch.arange(0, 2 * rows, rows, dtype=torch.int32, device=self._device)
            for param in self._hash_params:
                param.record_stream(current)
            ids = self._hash(input_ids, query_start_loc, context, *self._hash_params,
                             self._eos_token_id, self._heads_per_ngram)

            ready = torch.cuda.Event()
            self._side_stream.wait_stream(current)
            ids.record_stream(self._side_stream)
            with torch.cuda.stream(self._side_stream):
                # Core records the mapped host allocation on the lookup
                # stream too, so dropping the handle cannot invalidate a read.
                codes = self._lookup(self._mapped, ids, self._vocab_start, self._vocab_end)
                ready.record(self._side_stream)
        return PendingPLEPrefill(self, (*inputs, tokens, context, query_start_loc), ids, codes, ready)

    @torch.inference_mode()
    def finish(self, pending: PendingPLEPrefill) -> torch.Tensor:
        """Join just this lookup and return ``[1, rows, heads * head_dim]`` FP16."""
        self._require_process()
        if not isinstance(pending, PendingPLEPrefill) or pending._owner is not self:
            raise ValueError("pinned Qwen4 PLE pending lookup belongs to another owner")
        if pending._consumed:
            raise RuntimeError("pinned Qwen4 PLE pending lookup was already consumed")
        with torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("pinned Qwen4 PLE prefill is an eager-only path")
            current = torch.cuda.current_stream(self._device)
            current.wait_event(pending._ready)
            pending._codes.record_stream(current)
            pending._consumed = True
            # An owned row carries arbitrary raw bytes; other ranks have zero.
            # SUM transports the bits; it is not FP8 addition.
            reduced = self._all_reduce(pending._codes.view(torch.int8))
            if (not isinstance(reduced, torch.Tensor) or reduced.shape != pending._codes.shape
                    or reduced.device != self._device or reduced.dtype is not torch.int8 or not reduced.is_contiguous()):
                raise RuntimeError("pinned Qwen4 PLE TP SUM must return matching contiguous signed bytes")
            # The image casts both operands to FP16 before the multiply.
            self._scale.record_stream(current)
            embeddings = reduced.view(torch.float8_e4m3fn).to(torch.float16)
            embeddings.mul_(self._scale.to(torch.float16))
        return embeddings.view(1, pending._ids.shape[0], self._heads * self._head_dim)
