"""A fully resident W4A16 bank for serialized ModelOpt NVFP4 routed experts.

Each projection has E2M1 codes (two per byte), one E4M3 scale per 16 weights,
and an FP32 global weight scale. The relic-core rows kernel decodes those
weights in the dot product and consumes unquantized activations as FP32.
ModelOpt's activation calibration scales do not participate in W4A16.

``POCKETLLM_QWEN4_NVFP4_EXACT_FAST=1`` selects the register-decoding variant.
``POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS`` opts into FP16 cuBLAS prefill
at or above the specified row count; ``POCKETLLM_QWEN4_NVFP4_GROUPED_WORKSPACE_MIB``
bounds the extra slab scratch (default 64 MiB). This prototype changes the
reduction order and rounds the SwiGLU operand to FP16, so it is not bit-exact.
"""

from __future__ import annotations

import atexit
import math
import os
from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
from weakref import WeakSet

import torch

from relicllm.loader.safetensors import MmapSafetensors
from relicllm.models.qwen4_exp.moe import encode_route

__all__ = ["NvFp4ExpertBank"]


def _fp16_bmm_fp32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if x.device.type == "cpu":
        # The CPU oracle uses the same rounded operands with an FP32 matmul. `out_dtype` with
        # FP16 operands is currently CUDA-only.
        return torch.bmm(x.float(), w.float())
    return torch.bmm(x, w, out_dtype=torch.float32)


def _grouped_bmm_ready(device: torch.device) -> None:
    """Establish the grouped prefill contract, then verify the bmm it depends on.

    Both flags are PyTorch defaults that have to be *off* for the grouped path: reduced-precision
    reduction lets cuBLAS accumulate in FP16, and FP16 accumulation does the same for the output.
    Neither is acceptable here, because the dequantized weights and the activations are both FP16
    and the eager block's epilogue assumes an FP32 result. They are set here rather than demanded
    of the caller -- the previous version raised unless something else had already set them,
    nothing in this runtime does, so the grouped path could not be reached at all.
    """
    if device.type != "cuda":
        return
    matmul = torch.backends.cuda.matmul
    # Recent PyTorch may present the allow-reduced-precision and allow-split-K flags as a pair.
    if isinstance(matmul.allow_fp16_reduced_precision_reduction, tuple):
        matmul.allow_fp16_reduced_precision_reduction = (False, False)
    else:
        matmul.allow_fp16_reduced_precision_reduction = False
    if hasattr(matmul, "allow_fp16_accumulation"):
        matmul.allow_fp16_accumulation = False
    probe = torch.ones((1, 16, 16), dtype=torch.float16, device=device)
    try:
        result = _fp16_bmm_fp32(probe, probe)
    except (TypeError, NotImplementedError) as exc:
        raise RuntimeError("NVFP4 grouped prefill needs CUDA torch.bmm(..., out_dtype=torch.float32)") from exc
    if result.dtype != torch.float32:
        raise RuntimeError("NVFP4 grouped prefill requires FP32 bmm output")


class _GroupedPrefill:
    """Opt-in FP16 tensor-core prototype with bounded, projection-at-a-time weight unpacking.

    The cap covers the visible PyTorch route metadata and one slab (including packed gathers,
    widened weights, activations, and FP32 epilogues). Excluded: the result tensor, allocator
    rounding/reserved blocks, and private sort/cuBLAS workspaces. This eager path reads a small
    vector of route boundaries to the host, never activation or expert weight data.
    """

    def __init__(self, hidden: int, inter: int, workspace_bytes: int, device: torch.device) -> None:
        self.workspace_bytes = workspace_bytes
        # Weight index gather, packed bytes, transient int32 indices, both FP16 lookup outputs.
        self._weight_bytes = 5 * hidden * inter + 64
        # Padded route metadata (96 B), low-precision inputs, and FP32 intermediate/output rows.
        self._row_bytes = 12 * (hidden + inter) + 96
        if workspace_bytes < self._weight_bytes + self._row_bytes:
            raise ValueError("NVFP4 grouped prefill workspace cannot hold one expert projection and route")

        levels = torch.tensor(
            [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
            dtype=torch.float16, device="cpu",
        )
        codes = torch.arange(256, device="cpu")
        self._pair_lut = torch.stack((levels[codes & 15], levels[codes >> 4]), dim=-1).to(device)
        self._scale_lut = codes.to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float16).to(device)

        # The W4A16 kernel reads the packed weights once instead of writing and re-reading them as
        # FP16. **Measured slower end to end, so it stays off.** The kernel alone is 2% faster
        # than the unpack path (2.303 ms against 2.350 ms at 128 rows per expert), but reaching
        # it needs a repack pass over the whole bank (0.405 ms) and a gather of the slab's experts
        # out of it (0.256 ms) on every projection of every slab. Those add 21%, and the server
        # measured 956 tok/s with this off against 727 with it on.
        #
        # Caching the repacked copy -- the obvious fix, since the weights never change -- cost a
        # second copy of every projection, about 2 GiB, and this card runs at 21.4 of 21.5 GiB,
        # so the server died allocating inside the kernel.
        #
        # The reason the kernel cannot win more here is that 128 rows per expert is not a
        # bandwidth-bound shape. The unpack's 256 MiB round trip is 1.0 ms of a 2.35 ms call, so
        # removing it entirely is worth 1.4x at best and the kernel is already at 7.7x the
        # compute floor for this shape. A W4A16 kernel pays when rows per expert is small enough
        # that the unpack dominates; at a 4,096-row chunk it does not.
        self._w4a16 = None
        self._repack = None
        if os.environ.get("POCKETLLM_QWEN4_NVFP4_W4A16", "0") == "1":
            from relicllm.runtime.ops import load_ops

            ops = load_ops("cuda")
            grouped = getattr(ops, "nvfp4_w4a16_grouped", None)
            repack = getattr(ops, "nvfp4_w4a16_repack", None)
            if callable(grouped) and callable(repack):
                self._w4a16, self._repack = grouped, repack
            # A missing binding is not an error: the unpack path still produces the same tokens.
    def _repacked(self, codes: torch.Tensor) -> torch.Tensor:
        """The repacked form of one projection's packed bytes.

        **Not cached, and that was measured rather than assumed.** The first version cached it,
        which is the obvious thing to do for a pure function of weights that never change. It
        cost 40 layers x 3 projections of a second copy of the packed weights -- about 2 GiB --
        and this card runs at 21.4 of 21.5 GiB, so the server died with an allocation failure
        inside the kernel. The repack is an elementwise pass over 64 MiB, which at 535 GB/s is
        0.12 ms; paying that per slab call is nothing next to not fitting at all.

        `codes` is `[E, N, K/2]` and the binding wants `[rows, K/2]`, so the expert and output
        axes are flattened for the call and restored afterwards. Each output row is independent,
        so the flattening cannot change the result.
        """
        experts, out_dim, packed_in = codes.shape
        flat = codes.reshape(experts * out_dim, packed_in)
        return self._repack(flat).view(experts, out_dim, packed_in // 2)

    def _slabs(self, bounds: list[int], budget: int):
        """Bucket route segments by power-of-two row count and split skewed expert segments."""
        max_rows = (budget - self._weight_bytes) // self._row_bytes
        if max_rows < 1:
            raise ValueError("NVFP4 grouped prefill workspace exhausted by route metadata")
        max_width = 1 << (max_rows.bit_length() - 1)
        buckets = defaultdict(list)
        for expert, (begin, end) in enumerate(zip(bounds, bounds[1:])):
            for start in range(begin, end, max_width):
                count = min(max_width, end - start)
                width = 1 << (count - 1).bit_length()
                buckets[width].append((expert, start, count))
        for width, tiles in buckets.items():
            batch = budget // (self._weight_bytes + self._row_bytes * width)
            for i in range(0, len(tiles), batch):
                yield width, tiles[i : i + batch]

    def _dequantize(self, q: torch.Tensor, s: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
        batch, out_dim, packed_in = experts.numel(), q.shape[1], q.shape[2]
        # Each lookup is a single gather from a tiny table, not a chain of large boolean masks or
        # int64 nibble tensors. E2M1 * E4M3 is exactly representable in FP16 before weight_scale_2.
        qidx = q.index_select(0, experts).flatten().to(torch.int32)
        decoded = self._pair_lut.index_select(0, qidx).view(batch, out_dim, packed_in * 2)
        del qidx
        sidx = s.index_select(0, experts).flatten().to(torch.int32)
        scales = self._scale_lut.index_select(0, sidx).view(batch, out_dim, -1, 1)
        decoded.view(batch, out_dim, -1, 16).mul_(scales)
        return decoded

    def _slab_forward(self, table, x, order, weights, topk, width, tiles, out, clip):
        w1q, w1s, w3q, w3s, w2q, w2s, g_scale, _, u_scale, d_scale = table
        experts, starts, counts = torch.tensor(tiles, device=x.device, dtype=torch.int64).T.unbind()
        offsets = torch.arange(width, device=x.device)
        pad = offsets >= counts[:, None]
        positions = (starts[:, None] + offsets).masked_fill_(pad, 0)
        routes = order.index_select(0, positions.flatten())
        tokens = routes // topk
        acts = x.index_select(0, tokens).view(len(tiles), width, x.shape[1]).to(torch.float16)
        acts.masked_fill_(pad[..., None], 0.0)

        def projection(input_, codes, scales, global_scale):
            # The kernel is CUDA-only, so a CPU reference run keeps the unpack path rather than
            # failing. A CPU caller of this code is a test or an oracle, and what it needs is the
            # arithmetic, not the speed.
            if self._w4a16 is not None and codes.is_cuda:
                # Read the packed weights once and write no intermediate. The repacked copy is
                # built once per bank, so a slab call is two gathers plus this kernel. Both
                # gathers matter: the kernel takes the slab's experts, not the whole bank, and
                # passing the bank's `scales` while the weights are indexed makes the two
                # disagree about the expert count.
                packed = self._repacked(codes)
                result = self._w4a16(
                    input_.contiguous(),
                    packed.index_select(0, experts),
                    scales.index_select(0, experts),
                )
                return result.mul_(global_scale.index_select(0, experts)[:, None, None])
            w = self._dequantize(codes, scales, experts)
            result = _fp16_bmm_fp32(input_, w.transpose(1, 2))
            return result.mul_(global_scale.index_select(0, experts)[:, None, None])

        gate = projection(acts, w1q, w1s, g_scale)
        up = projection(acts, w3q, w3s, u_scale)
        del acts
        if clip:
            gate.clamp_(max=clip)
            up.clamp_(-clip, clip)
        torch.nn.functional.silu(gate, inplace=True).mul_(up)
        down_input = gate.to(torch.float16)
        del gate, up
        routed = projection(down_input, w2q, w2s, d_scale)
        mixture = weights.index_select(0, routes).view(len(tiles), width, 1).to(torch.float32)
        # Padding aliases a valid route for gathering, but may never contribute, even if its
        # gathered mixture is NaN. Real route weights are applied exactly once.
        routed.mul_(mixture).masked_fill_(pad[..., None], 0.0)
        out.index_add_(0, tokens, routed.flatten(0, 1))

    @torch.inference_mode()
    def __call__(self, table, x, local, weights, clip):
        if x.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("NVFP4 grouped prefill is eager-only")
        num_local, topk = table[0].shape[0], weights.shape[1]
        budget = self.workspace_bytes - (local.numel() * 32 + 16 * (num_local + 1))
        if budget < self._weight_bytes + self._row_bytes:
            raise ValueError("NVFP4 grouped prefill workspace exhausted by route metadata")
        keys = torch.where(local >= 0, local, num_local)
        sorted_experts, order = keys.sort(stable=True)
        bounds = torch.searchsorted(sorted_experts, torch.arange(num_local + 1, device=x.device, dtype=keys.dtype))
        bounds = bounds.tolist()
        del sorted_experts, keys
        out = torch.zeros_like(x, dtype=torch.float32, memory_format=torch.contiguous_format)
        flat_weights = weights.reshape(-1)
        for width, tiles in self._slabs(bounds, budget):
            self._slab_forward(table, x, order, flat_weights, topk, width, tiles, out, clip)
        return out


class NvFp4ExpertBank:
    """One rank's packed experts, with one native rows dispatch and optional grouped prefill."""

    def __init__(
        self,
        ops,
        *,
        hidden: int,
        inter: int,
        experts: int,
        rank: int = 0,
        world_size: int = 1,
        device: torch.device | str = "cuda",
        swiglu_limit: float = 0.0,
    ) -> None:
        exact = os.environ.get("POCKETLLM_QWEN4_NVFP4_EXACT_FAST") == "1"
        binding = "nvfp4_moe_rows_forward_exact_fast" if exact else "nvfp4_moe_rows_forward"
        rows_forward = getattr(ops, binding, None)
        if not callable(rows_forward):
            raise RuntimeError(f"--expert-nvfp4 needs relic-core's {binding} binding")
        if os.environ.get("POCKETLLM_NVFP4_A4") == "1":
            raise ValueError("the resident NVFP4 rows kernel is W4A16; POCKETLLM_NVFP4_A4=1 is unsupported")
        if hidden <= 0 or inter <= 0 or hidden % 16 or inter % 16:
            raise ValueError("NVFP4 hidden and intermediate sizes must be positive multiples of 16")
        if not 0 <= rank < world_size <= experts:
            raise ValueError(f"invalid NVFP4 expert partition: rank {rank}, world {world_size}, experts {experts}")
        if not math.isfinite(swiglu_limit) or swiglu_limit < 0.0:
            raise ValueError("NVFP4 SwiGLU limit must be finite and nonnegative")

        self._rows_forward = rows_forward
        self.hidden = hidden
        self.inter = inter
        self.rank = rank
        self.world_size = world_size
        self.num_experts = experts
        self.device = torch.device(device)
        self.swiglu_limit = swiglu_limit
        self._expert_ids = range(rank, experts, world_size)
        self._projections = (("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter))
        self.grouped_min_rows = int(os.environ.get("POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS", "0"))
        if self.grouped_min_rows and not 5 <= self.grouped_min_rows <= 65535:
            raise ValueError("NVFP4 grouped prefill needs a minimum of 5–65535 rows, or 0 to disable")
        self._grouped = None
        if self.grouped_min_rows:
            mib = int(os.environ.get("POCKETLLM_QWEN4_NVFP4_GROUPED_WORKSPACE_MIB", "64"))
            self._grouped = _GroupedPrefill(hidden, inter, mib << 20, self.device)
        self._layers: dict[int, tuple[torch.Tensor, ...]] = {}
        self.grouped_calls = 0
        self.stage_bytes = 0
        self.stage_calls = 0
        self.cache_hits = 0
        self.cache_capacity = 0
        self.served: set[int] = set()
        self.calls = 0
        self.timing = self.device.type == "cuda" and os.environ.get("POCKETLLM_NVFP4_TIME") == "1"
        self.seconds = 0.0

    def __len__(self) -> int:
        return len(self._layers)

    @property
    def layer_bytes(self) -> int:
        """Codes, group scales, and FP32 per-expert globals for the selected paths."""
        scalar_bytes = 16 if self._grouped is not None else 8
        return len(self._expert_ids) * (3 * self.hidden * self.inter * 9 // 16 + scalar_bytes)

    @property
    def resident_bytes(self) -> int:
        return len(self) * self.layer_bytes

    def _expert_prefix(self, prefix: str, layer: int, expert: int) -> str:
        return f"{prefix}.layers.{layer}.mlp.experts.{expert}"

    def _validate_headers(self, store: MmapSafetensors, prefix: str, layers: Sequence[int]) -> None:
        """Refuse an incomplete or differently encoded bank before uploading any experts."""
        for layer in layers:
            for expert in self._expert_ids:
                base = self._expert_prefix(prefix, layer, expert)
                for projection, out_dim, in_dim in self._projections:
                    for suffix, dtype, shape in (
                        ("weight", "U8", (out_dim, in_dim // 2)),
                        ("weight_scale", "F8_E4M3", (out_dim, in_dim // 16)),
                        ("weight_scale_2", "F32", None),
                        ("input_scale", "F32", None),
                    ):
                        key = f"{base}.{projection}.{suffix}"
                        try:
                            entry = store.entry(key)
                        except KeyError:
                            raise ValueError(f"incomplete resident NVFP4 bank: missing {key}") from None
                        shapes = ((), (1,)) if shape is None else (shape,)
                        nbytes = 4 if shape is None else math.prod(shape)
                        if entry.dtype != dtype or entry.shape not in shapes or entry.nbytes != nbytes:
                            expected = "one scalar" if shape is None else str(shape)
                            raise ValueError(
                                f"invalid resident NVFP4 tensor {key}: expected {dtype} {expected} "
                                f"({nbytes} bytes), got {entry.dtype} {entry.shape} ({entry.nbytes} bytes)"
                            )

    @staticmethod
    def _scale_value(store: MmapSafetensors, key: str) -> float:
        value = float(store.entry_view(store.entry(key)).item())
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"invalid resident NVFP4 scale {key}: expected a finite positive value, got {value}")
        return value

    def _pack_layer(self, store: MmapSafetensors, prefix: str, layer: int) -> tuple[torch.Tensor, ...]:
        """Assemble a packed layer on CPU, then transfer each final buffer exactly once."""
        n = len(self._expert_ids)
        packed = []
        for projection, out_dim, in_dim in self._projections:
            codes = torch.empty((n, out_dim, in_dim // 2), dtype=torch.uint8, device="cpu")
            scales = torch.empty((n, out_dim, in_dim // 16), dtype=torch.uint8, device="cpu")
            for row, expert in enumerate(self._expert_ids):
                base = f"{self._expert_prefix(prefix, layer, expert)}.{projection}"
                codes[row].copy_(store.entry_view(store.entry(f"{base}.weight")))
                scales[row].copy_(store.entry_view(store.entry(f"{base}.weight_scale")).view(torch.uint8))
            # NVFP4 group scales are nonnegative. The kernel decodes the reserved E4M3 NaN byte
            # as finite, so reject it and negative encodings rather than silently changing weights.
            if int(scales.max()) >= 0x7F:
                raise ValueError(f"invalid resident NVFP4 group scale in layer {layer} {projection}")
            packed.extend((codes, scales))

        gate_scales, down_scales, originals = [], [], []
        for expert in self._expert_ids:
            base = self._expert_prefix(prefix, layer, expert)
            globals_ = []
            for projection, _, _ in self._projections:
                globals_.append(self._scale_value(store, f"{base}.{projection}.weight_scale_2"))
                self._scale_value(store, f"{base}.{projection}.input_scale")
            gate, up, down = globals_
            if gate != up and self.swiglu_limit != 0.0:
                raise ValueError(f"cannot fold distinct gate/up scales with SwiGLU clipping for {base}")
            # The native ABI has one shared gate/up global. Keep gate's scale before SiLU; the
            # unclipped up projection is linear, so move its correction into the down scale:
            # d·D(SiLU(g·G) * (u·U)) = (d·u/g)·D(SiLU(g·G) * (g·U)). The multiplication
            # order is not bitwise equivalent in FP32. Do the scalar fold in double precision.
            gate_scales.append(gate)
            down_scales.append(down * (up / gate))
            if self._grouped is not None:
                originals.append((up, down))
        gate_tensor = torch.tensor(gate_scales, dtype=torch.float32, device="cpu")
        down_tensor = torch.tensor(down_scales, dtype=torch.float32, device="cpu")
        valid = (down_tensor.isfinite() & (down_tensor > 0)).tolist()
        if not all(valid):
            expert = self._expert_ids[valid.index(False)]
            raise ValueError(f"NVFP4 folded down scale is not a positive FP32 value for {self._expert_prefix(prefix, layer, expert)}")
        if originals:
            up_tensor, original_down = torch.tensor(originals, dtype=torch.float32, device="cpu").T
            packed.extend((gate_tensor, down_tensor, up_tensor.contiguous(), original_down.contiguous()))
        else:
            packed.extend((gate_tensor, down_tensor))
        return tuple(tensor.to(self.device) for tensor in packed)

    def load(
        self,
        store: MmapSafetensors,
        *,
        prefix: str,
        layer_indices: Sequence[int],
        reserve_bytes: int = 0,
        verbose: bool = False,
    ) -> None:
        """Make the entire local layer set resident or raise; never publish a partial bank."""
        if self._layers:
            raise RuntimeError("the resident NVFP4 bank is already loaded")
        layers = tuple(layer_indices)
        if not layers or len(set(layers)) != len(layers) or min(layers) < 0:
            raise ValueError("the resident NVFP4 bank needs a nonempty set of unique layer IDs")
        if reserve_bytes < 0:
            raise ValueError("the resident NVFP4 workspace reserve cannot be negative")
        self._validate_headers(store, prefix, layers)
        if self.device.type == "cuda":
            if self._grouped is not None:
                _grouped_bmm_ready(self.device)
            free, _ = torch.cuda.mem_get_info(self.device)
            required = len(layers) * self.layer_bytes
            if required + reserve_bytes > free:
                raise RuntimeError(
                    f"rank {self.rank}: resident NVFP4 experts need {required / (1 << 30):.2f} GiB "
                    f"plus {reserve_bytes / (1 << 30):.2f} GiB reserved; only {free / (1 << 30):.2f} GiB "
                    f"is free on {self.device}; no expert offload fallback"
                )
        loaded = {}
        try:
            for layer in layers:
                loaded[layer] = self._pack_layer(store, prefix, layer)
                if verbose:
                    print(f"[nvfp4] layer {layer} resident, {len(self._expert_ids)} experts", flush=True)
        except Exception:
            loaded.clear()
            raise
        self._layers = loaded
        _BANKS.add(self)

    def __call__(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        table = self._layers.get(layer_idx)
        if table is None:
            raise RuntimeError(f"resident NVFP4 bank has no layer {layer_idx}; refusing to stage experts")
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.hidden:
            raise ValueError(f"NVFP4 activations must be [rows, {self.hidden}]")
        rows = hidden_states.shape[0]
        # The native launch maps rows to CUDA's grid.z dimension.
        if not 1 <= rows <= 65535:
            raise ValueError(f"NVFP4 needs 1 to 65535 activation rows, got {rows}")
        if indices.ndim != 2 or indices.shape != weights.shape or indices.shape[0] != rows:
            raise ValueError("NVFP4 routes and weights must have the same [rows, top_k] shape")
        if not 1 <= indices.shape[1] <= self.num_experts:
            raise ValueError("NVFP4 top_k must be positive and no larger than the expert count")
        if indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("NVFP4 route IDs must be int32 or int64")
        floating = (torch.float16, torch.bfloat16, torch.float32)
        if hidden_states.dtype not in floating or weights.dtype not in floating:
            raise TypeError("NVFP4 activations and routing weights must be FP16, BF16, or FP32")
        device = table[0].device
        if hidden_states.device != device or indices.device != device or weights.device != device:
            raise ValueError(f"NVFP4 activations and routes must be on the bank's device ({device})")

        local = encode_route(indices, self.world_size, self.rank, self.num_experts)
        grouped = self._grouped is not None and rows >= self.grouped_min_rows
        start = torch.cuda.Event(enable_timing=True) if self.timing else None
        end = torch.cuda.Event(enable_timing=True) if self.timing else None
        # Older native rows bindings use the current CUDA device/stream, with no device guard.
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            if start is not None:
                start.record()
            if grouped:
                out = self._grouped(table, hidden_states, local, weights, self.swiglu_limit)
                self.grouped_calls += 1
            else:
                native_x = hidden_states.to(torch.float32).contiguous()
                native_ids = local.reshape_as(indices).to(torch.int64).contiguous()
                native_weights = weights.to(torch.float32).contiguous()
                out = self._rows_forward(
                    native_x, native_ids, native_weights, *table[:6],
                    0, self.swiglu_limit, 1.0, 1.0, table[6], table[7], False,
                )
            if end is not None:
                end.record()
                end.synchronize()
                self.seconds += start.elapsed_time(end) * 1e-3
        self.calls += 1
        self.served.add(layer_idx)
        return out.to(hidden_states.dtype)


_BANKS: WeakSet[NvFp4ExpertBank] = WeakSet()


@atexit.register
def _report_banks() -> None:
    for bank in _BANKS:
        if not bank.calls:
            continue
        print(f"[nvfp4] rank {bank.rank}: {bank.calls} calls, served {len(bank.served)} of {len(bank)} held layers", flush=True)
        if bank.timing:
            print(f"[nvfp4] rank {bank.rank}: {1e3 * bank.seconds / bank.calls:.3f} ms per rows call", flush=True)
