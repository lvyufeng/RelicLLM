"""Bounded, selection-order K/V staging for single-query QSA decode lanes."""

from __future__ import annotations

from collections.abc import Sequence
from threading import Lock

import torch

from .tiered_qsa import TieredQSACache


class TieredQSADecodeStager:
    """Coalesce staging for up to four independent caches on one rank.

    Pass the `[1, S]` IDs from `TieredQSACache.select`, whose nonnegative IDs
    are unique within each lane. This property is trusted, not rediscovered by
    sorting. Negative slots are zero; they never read any row of the history.
    Lane widths need not match. Output is BF16 regardless of model dtype.

    On CUDA, calls are serialized and use blocking copies on the caller's
    current stream. The caller owns the cache state and stream dependencies
    (selection and append must have completed or be ordered on that stream).
    Device-only lanes fetch just their selected FP8 rows on demand, without
    creating a host arena. The two reusable pinned buffers are unchanged;
    callers get independent device backing on every call. No graph capture.
    A rank may reuse one stager across all layers with the same geometry.

    At most `max_lanes * (budget + 3)` rows of scratch are reserved, independent
    of history length. Pinned bytes are bounded by that row count times
    `(8 + 4 * num_kv_heads * head_dim)`, including the largest ID dtype. Only
    the used rows cross the link. CPU reference calls do not allocate pinned
    storage or count any cross-device payloads.
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        num_kv_heads: int,
        head_dim: int,
        budget: int,
        max_lanes: int = 4,
    ) -> None:
        device = torch.device(device)
        if device.type not in {"cuda", "cpu"}:
            raise ValueError("QSA decode staging needs CPU or CUDA")
        if type(max_lanes) is not int or not 1 <= max_lanes <= 4:
            raise ValueError("QSA decode staging needs one to four configured lanes")
        if type(budget) is not int or budget < 4 or budget % 4:
            raise ValueError("QSA decode staging budget must be a positive multiple of four")
        if any(type(dim) is not int or dim < 1 for dim in (num_kv_heads, head_dim)):
            raise ValueError("QSA decode staging needs positive KV head dimensions")
        if device.type == "cpu":
            device = torch.device("cpu")
        elif device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self._row_shape = (2, num_kv_heads, head_dim)
        self._kv_row_bytes = 4 * num_kv_heads * head_dim  # BF16 key and value.
        self._max_lanes = max_lanes
        self._max_width = budget + 3
        self._max_rows = max_lanes * self._max_width
        self._host_ids: torch.Tensor | None = None
        self._host_kv: torch.Tensor | None = None
        self._lock = Lock()

    def _validate_metadata(
        self, caches: Sequence[TieredQSACache], selections: Sequence[torch.Tensor],
    ) -> tuple[int, ...]:
        """Check the entire batch using only metadata, before any buffer writes."""
        lanes = len(caches)
        if not 1 <= lanes <= self._max_lanes or len(selections) != lanes or len({id(c) for c in caches}) != lanes:
            raise ValueError("QSA decode staging needs one selection per distinct cache, within the lane limit")
        widths = []
        for cache, ids in zip(caches, selections):
            if not isinstance(cache, TieredQSACache):
                raise ValueError("QSA decode staging needs tiered QSA caches")
            cache._require_kv_prefix()
            if (cache.device != self.device or cache.ratio != 4
                    or (2, cache.num_kv_heads, cache.head_dim) != self._row_shape):
                raise ValueError("QSA decode cache does not match the staging geometry or device")
            if (not isinstance(ids, torch.Tensor) or ids.layout != torch.strided
                    or ids.device != self.device or ids.dtype not in (torch.int32, torch.int64)
                    or ids.ndim != 2 or ids.shape[0] != 1 or not 0 < ids.shape[1] <= self._max_width):
                raise ValueError("QSA decode staging needs a bounded [1, S] integer selection on the cache device")
            widths.append(ids.shape[1])
        return tuple(widths)

    def _download_ids(self, selections: Sequence[torch.Tensor]) -> torch.Tensor:
        # `cat` promotes mixed int32/int64 inputs, still sending one contiguous payload.
        packed = (selections[0][0].contiguous() if len(selections) == 1
                  else torch.cat(tuple(ids[0] for ids in selections)))
        if self.device.type == "cpu":
            return packed
        if self._host_ids is None:
            # Allow reuse both inside and outside the caller's inference-mode context.
            with torch.inference_mode(False):
                self._host_ids = torch.empty(self._max_rows, dtype=torch.int64, device="cpu", pin_memory=True)
        cpu_ids = self._host_ids.view(packed.dtype)[:packed.numel()]
        cpu_ids.copy_(packed, non_blocking=False)
        return cpu_ids

    @staticmethod
    def _valid_runs(ids: torch.Tensor, history: int) -> list[tuple[int, int]]:
        # Validate bounds in a single CPU reduction before reading K/V. The
        # normal one-query selection needs at most one gather (only tail padding).
        low, high = torch.aminmax(ids)
        if int(high) >= history:
            raise IndexError("tiered QSA decode selection refers to unwritten K/V")
        if int(high) < 0:
            return []
        if int(low) >= 0:
            return [(0, ids.numel())]
        valid = ids.ge(0)
        # False sentinels make each transition pair the bounds of a valid run.
        valid = torch.nn.functional.pad(valid, (1, 1), value=False)
        breaks = torch.nonzero(valid[1:] != valid[:-1]).flatten().tolist()
        return list(zip(breaks[::2], breaks[1::2]))

    @staticmethod
    def _gather(cache: TieredQSACache, ids: torch.Tensor, runs: list[tuple[int, int]], out: torch.Tensor) -> int:
        if cache.gpu_only:
            # Gather the validated IDs in one transfer per cache, not one per
            # valid run or one per whole-history page. No negative slot reads K/V.
            if not runs:
                out.zero_()
                return 0
            if len(runs) == 1:
                begin, end = runs[0]
                out[:begin].zero_()
                out[end:].zero_()
                cache.gather_host_kv(ids[begin:end], out=out[begin:end])
                return end - begin
            valid = ids.ge(0)
            gathered = cache.gather_host_kv(ids[valid])
            out.zero_()
            out[valid] = gathered
            return gathered.shape[0]
        valid = offset = 0
        for begin, end in runs:
            if offset < begin:
                out[offset:begin].zero_()
            # Keep absolute IDs and gather into the final layout. There is no
            # unique-row bank, inverse mapping or device-side re-gather.
            torch.index_select(cache._host_kv, 0, ids[begin:end], out=out[begin:end])
            valid += end - begin
            offset = end
        if offset < out.shape[0]:
            out[offset:].zero_()
        return valid

    @torch.no_grad()
    def stage(
        self, caches: Sequence[TieredQSACache], selections: Sequence[torch.Tensor],
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Return per-lane `(key, value)` in `[1, S, H, D]` selection order.

        Validate all lanes and their selected positions before gathering K/V.
        The completion counters describe successful stages. Transfer stats
        count actual payloads, including padding in the final BF16 upload but
        never in the on-demand FP8 downloads.
        """
        with self._lock:
            widths = self._validate_metadata(caches, selections)
            cpu_ids = self._download_ids(selections)
            id_rows = cpu_ids.split(widths)
            count = cpu_ids.numel()
            cuda = self.device.type == "cuda"
            if cuda:
                for cache, width in zip(caches, widths):
                    cache._copied["d2h_index_bytes"] += width * cpu_ids.element_size()
            runs = [self._valid_runs(ids, cache.length) for cache, ids in zip(caches, id_rows)]
            if cuda:
                if self._host_kv is None:
                    with torch.inference_mode(False):
                        self._host_kv = torch.empty(
                            (self._max_rows, *self._row_shape), dtype=torch.bfloat16, device="cpu", pin_memory=True,
                        )
                packed = self._host_kv[:count]
            else:
                packed = torch.empty((count, *self._row_shape), dtype=torch.bfloat16, device="cpu")
            gathered = [self._gather(cache, ids, intervals, out) for cache, ids, intervals, out in
                        zip(caches, id_rows, runs, packed.split(widths))]
            on_device = packed.to(self.device, non_blocking=False) if cuda else packed
            # Narrow first, then add the one-query dimension: its stride must
            # match the corresponding lane's old materializer, not the batch.
            result = []
            for row in on_device.split(widths):
                lane = row.unsqueeze(0)
                result.append((lane[:, :, 0], lane[:, :, 1]))
            for cache, width, valid in zip(caches, widths, gathered):
                cache._copied["staged_unique_rows"] += valid
                cache._copied["stage_calls"] += 1
                if cuda:
                    cache._copied["h2d_kv_bytes"] += width * self._kv_row_bytes
            return tuple(result)
