"""Experimental SM75 ModelOpt expert bank using TP2 intermediate sharding.

Unlike the resident rows bank, both ranks hold all 256 expert IDs. Each rank
owns half of the intermediate channels and produces a routed-only contribution
that the model combines with its shared expert before the existing TP sum.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import os

import torch

from relicllm.loader.safetensors import MmapSafetensors

_QWEN4_GEOMETRY = (2048, 512, 256)  # Hidden width, full intermediate width, experts.
_MAX_GLOBAL = torch.finfo(torch.float32).max / 128  # Marlin compensates its scale encoding by 128.
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _marlin_ops(device: torch.device):
    if device.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(device) != (7, 5):
        raise ValueError("the Qwen4 Marlin expert bank requires a CUDA SM75 device")
    try:
        from relic_core.kernels.qwen4_marlin_sm75 import nvfp4_moe_forward, prepare_nvfp4_moe
    except ImportError as exc:
        raise RuntimeError("the Qwen4 Marlin expert bank needs relic-core's optional SM75 Marlin module") from exc
    return prepare_nvfp4_moe, nvfp4_moe_forward


class MarlinNvFp4ExpertBank:
    """One packed shard per layer for the exact Qwen4-35B NVFP4 TP2 geometry.

    Pass the checkpoint's **full** intermediate width as ``inter``. There is no
    expert map, staging fallback, or collective inside this bank. Forward uses
    the reference FP16 activation/epilogue path: input activations are cast to
    FP16, route weights to FP32 without renormalization, and the local result
    is cast back to the activation dtype before the caller's shared/TP sum.
    This does not promise the native rows bank's numerical results.
    """

    def __init__(
        self,
        *,
        hidden: int,
        inter: int,
        experts: int,
        rank: int,
        world_size: int,
        device: torch.device | str,
        swiglu_limit: float = 0.0,
    ) -> None:
        if type(rank) is not int or type(world_size) is not int or world_size != 2 or rank not in (0, 1):
            raise ValueError(f"the Qwen4 Marlin expert bank requires TP2 ranks 0 or 1, got {rank}/{world_size}")
        if (hidden, inter, experts) != _QWEN4_GEOMETRY or any(type(i) is not int for i in (hidden, inter, experts)):
            raise ValueError("the Qwen4 Marlin expert bank requires hidden=2048, full inter=512, experts=256")
        if swiglu_limit != 0.0:
            raise ValueError("the Qwen4 Marlin expert bank does not support SwiGLU clipping")
        if os.environ.get("POCKETLLM_NVFP4_A4") == "1":
            raise ValueError("the Qwen4 Marlin expert bank is W4A16; POCKETLLM_NVFP4_A4=1 is unsupported")

        self.hidden = hidden
        self.inter = inter
        self.local_inter = inter // world_size
        self.num_experts = experts
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(device)
        self._layers: dict[int, object] = {}
        self._forward = None
        self.calls = self.grouped_calls = 0
        self.stage_calls = self.stage_bytes = 0
        self.cache_hits = self.cache_capacity = 0

    def __len__(self) -> int:
        return len(self._layers)

    @property
    def layer_bytes(self) -> int:
        """FP4 codes, one E4M3 byte per 16 weights and two FP32 globals, per expert."""
        return self.num_experts * (3 * self.hidden * self.local_inter * 9 // 16 + 8)

    @property
    def resident_bytes(self) -> int:
        return len(self) * self.layer_bytes

    @staticmethod
    def _expert_prefix(prefix: str, layer: int, expert: int) -> str:
        return f"{prefix}.layers.{layer}.mlp.experts.{expert}"

    @staticmethod
    def _check_header(store: MmapSafetensors, key: str, dtype: str, shape: tuple[int, ...] | None) -> None:
        try:
            entry = store.entry(key)
        except KeyError:
            raise ValueError(f"incomplete Qwen4 Marlin expert bank: missing {key}") from None
        shapes = ((), (1,)) if shape is None else (shape,)
        nbytes = 4 if shape is None else math.prod(shape)
        if entry.dtype != dtype or entry.shape not in shapes or entry.nbytes != nbytes or entry.begin < 0:
            expected = "one scalar" if shape is None else str(shape)
            raise ValueError(
                f"invalid Qwen4 Marlin tensor {key}: expected {dtype} {expected} ({nbytes} bytes), "
                f"got {entry.dtype} {entry.shape} ({entry.nbytes} bytes)"
            )

    @staticmethod
    def _view(store: MmapSafetensors, key: str) -> torch.Tensor:
        # Avoid caching or copying the complete mapped tensors in the checkpoint reader.
        return store.entry_view(store.entry(key))

    def _validate_checkpoint(self, store: MmapSafetensors, prefix: str, layers: Sequence[int]) -> None:
        """Check all serialized metadata and scalar values before making any layer resident."""
        projections = (
            ("gate_proj", self.inter, self.hidden),
            ("up_proj", self.inter, self.hidden),
            ("down_proj", self.hidden, self.inter),
        )
        for layer in layers:
            for expert in range(self.num_experts):
                base = self._expert_prefix(prefix, layer, expert)
                globals_ = []
                for projection, n, k in projections:
                    name = f"{base}.{projection}"
                    self._check_header(store, f"{name}.weight", "U8", (n, k // 2))
                    self._check_header(store, f"{name}.weight_scale", "F8_E4M3", (n, k // 16))
                    for suffix, upper_bound in (("weight_scale_2", _MAX_GLOBAL), ("input_scale", math.inf)):
                        key = f"{name}.{suffix}"
                        self._check_header(store, key, "F32", None)
                        # CPU scalar only. ModelOpt input_scale is validated but not used for W4A16.
                        value = float(self._view(store, key).item())
                        if not math.isfinite(value) or not 0.0 < value <= upper_bound:
                            raise ValueError(f"invalid Qwen4 Marlin scale {key}: got {value}")
                        if suffix == "weight_scale_2":
                            globals_.append(value)
                if globals_[0] != globals_[1]:
                    raise ValueError(f"Qwen4 Marlin requires equal gate/up weight_scale_2 for {base}")

    def _pack_layer(self, store: MmapSafetensors, prefix: str, layer: int, device, prepare):
        """Gather only the rank's slice into one layer of CPU buffers, then repack once."""
        e, h, i = self.num_experts, self.hidden, self.local_inter
        lo, hi = self.rank * i, (self.rank + 1) * i
        gate_up_codes = torch.empty((e, 2 * i, h // 2), dtype=torch.uint8, device="cpu")
        gate_up_scales = torch.empty((e, 2 * i, h // 16), dtype=torch.uint8, device="cpu")
        down_codes = torch.empty((e, h, i // 2), dtype=torch.uint8, device="cpu")
        down_scales = torch.empty((e, h, i // 16), dtype=torch.uint8, device="cpu")
        gate_up_global = torch.empty(e, dtype=torch.float32, device="cpu")
        down_global = torch.empty(e, dtype=torch.float32, device="cpu")
        for expert in range(e):
            base = self._expert_prefix(prefix, layer, expert)
            for start, projection in ((0, "gate_proj"), (i, "up_proj")):
                name = f"{base}.{projection}"
                gate_up_codes[expert, start : start + i].copy_(self._view(store, f"{name}.weight")[lo:hi])
                gate_up_scales[expert, start : start + i].copy_(
                    self._view(store, f"{name}.weight_scale").view(torch.uint8)[lo:hi]
                )
            # The down projection is row-parallel: slice packed K bytes and its
            # corresponding group-16 columns, not H output rows.
            name = f"{base}.down_proj"
            down_codes[expert].copy_(self._view(store, f"{name}.weight")[:, lo // 2 : hi // 2])
            down_scales[expert].copy_(self._view(store, f"{name}.weight_scale").view(torch.uint8)[:, lo // 16 : hi // 16])
            gate_up_global[expert].copy_(self._view(store, f"{base}.gate_proj.weight_scale_2").reshape(()))
            down_global[expert].copy_(self._view(store, f"{name}.weight_scale_2").reshape(()))
        if int(gate_up_scales.max()) >= 0x7F or int(down_scales.max()) >= 0x7F:
            raise ValueError(f"invalid Qwen4 Marlin E4M3 group scale in layer {layer} on rank {self.rank}")
        # Pass the original multiplicative FP32 globals; relic-core handles
        # the encoding factor. The packed result does not retain these inputs.
        return prepare(*(t.to(device) for t in (
            gate_up_codes, gate_up_scales, gate_up_global, down_codes, down_scales, down_global,
        )))

    @torch.inference_mode()
    def load(
        self,
        store: MmapSafetensors,
        *,
        prefix: str,
        layer_indices: Sequence[int],
        reserve_bytes: int = 0,
        verbose: bool = False,
    ) -> None:
        """Load all requested layers or leave the bank empty on failure."""
        if self._layers:
            raise RuntimeError("the Qwen4 Marlin expert bank is already loaded")
        layers = tuple(layer_indices)
        if not layers or any(type(layer) is not int or layer < 0 for layer in layers) or len(set(layers)) != len(layers):
            raise ValueError("the Qwen4 Marlin expert bank needs nonempty, unique, nonnegative integer layer IDs")
        if type(reserve_bytes) is not int or reserve_bytes < 0:
            raise ValueError("the Qwen4 Marlin workspace reserve must be a nonnegative integer byte count")
        self._validate_checkpoint(store, prefix, layers)

        device = self.device
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        prepare, forward = _marlin_ops(device)
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            required = len(layers) * self.layer_bytes
            # The post-load reserve can be reused during startup. Budget for a
            # serialized layer and its scale/repack temporaries, in addition to
            # the final bank; the extra allowance is deliberately conservative.
            margin = max(reserve_bytes, 2 * self.layer_bytes)
            if required + margin > free:
                raise RuntimeError(
                    f"rank {self.rank}: Qwen4 Marlin needs {required / (1 << 30):.2f} GiB resident "
                    f"and {margin / (1 << 30):.2f} GiB load/reserve space; "
                    f"only {free / (1 << 30):.2f} GiB free on {device}; no offload fallback"
                )

        loaded = {}
        try:
            for layer in layers:
                loaded[layer] = self._pack_layer(store, prefix, layer, device, prepare)
                if verbose:
                    print(f"[nvfp4-marlin] rank {self.rank} layer {layer} resident, "
                          f"{self.num_experts} experts x {self.local_inter} channels", flush=True)
        except Exception:
            loaded.clear()
            raise
        self.device = device
        self._forward = forward
        self._layers = loaded

    @torch.inference_mode()
    def __call__(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        packed = self._layers.get(layer_idx)
        if packed is None or self._forward is None:
            raise RuntimeError(f"the Qwen4 Marlin expert bank has no layer {layer_idx}; no staging fallback")
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.hidden:
            raise ValueError(f"Qwen4 Marlin activations must be [rows, {self.hidden}]")
        rows = hidden_states.shape[0]
        if not 1 <= rows <= 4096:
            raise ValueError(f"Qwen4 Marlin requires 1..4096 activation rows per call, got {rows}")
        if (indices.ndim != 2 or indices.shape != weights.shape or indices.shape[0] != rows
                or not 1 <= indices.shape[1] <= min(8, self.num_experts)):
            raise ValueError("Qwen4 Marlin route IDs and weights must have matching [rows, top_k <= 8] shapes")
        if indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("Qwen4 Marlin route IDs must be int32 or int64")
        if hidden_states.dtype not in _FLOAT_DTYPES or weights.dtype not in _FLOAT_DTYPES:
            raise TypeError("Qwen4 Marlin activations and route weights must be FP16, BF16, or FP32")
        if any(t.device != self.device for t in (hidden_states, indices, weights)):
            raise ValueError(f"Qwen4 Marlin activations and routes must be on the bank's device ({self.device})")

        x = hidden_states.to(torch.float16).contiguous()
        if x.storage_offset() % 8:
            x = x.clone()  # The CUDA GEMM reads int4 vectors from the inputs.
        # All ranks see the same global route IDs; nothing selects by expert % TP.
        out = self._forward(x, packed, weights.to(torch.float32).contiguous(), indices.contiguous())
        self.calls += 1
        self.grouped_calls += 1
        return out.to(hidden_states.dtype)
