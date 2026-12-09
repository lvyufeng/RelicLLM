# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for relic-core: standalone contiguous single-request prefill launcher.
"""Optional compressed-key QSA indexer for Turing prefill.

The score and expand kernels are adapted from the pinned image's
qsa_indexer.py; see _qsa_indexer_prefill_kernels.py for its exact provenance.
The native top-k API is from vllm-project/vllm@62d4bc3c7e33b1b6c906e233e6af2d3506c482ca:
https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/topk.cu
https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/persistent_topk.cuh
"""

from __future__ import annotations

import torch


__all__ = ["qsa_indexer_prefill"]


_NATIVE_SHORT_MAX_VISIBLE = 1024


def _registered_persistent_topk():
    # For shapes beyond the standalone cutset the caller must register the
    # upstream native implementation explicitly. Do not import vLLM here.
    op = getattr(torch.ops._C, "persistent_topk", None)
    if op is None:
        raise RuntimeError(
            "QSA standalone persistent top-k requires SM75 and at most 1024 visible "
            "compressed columns; otherwise register torch.ops._C.persistent_topk or "
            "explicitly request topk_backend='torch' for non-parity comparisons"
        )
    return op


def qsa_indexer_prefill(
    q: torch.Tensor,
    compressed_keys: torch.Tensor,
    past_len: int,
    token_topk: int = 2048,
    *,
    compress_ratio: int = 4,
    topk_backend: str = "persistent",
    out: torch.Tensor | None = None,
    max_logits_bytes: int = 64 << 20,
    reference_dispatch: bool = False,
) -> torch.Tensor:
    """Select one request's logical QSA token IDs and pack the per-row counts.

    ``q`` is ``[rows, 4, 128]``, ``compressed_keys`` is ``[groups, 128]`` (or
    ``[groups, 1, 128]``) in logical order, and the first query has absolute
    position ``past_len``. The cache must include the completed groups through
    this chunk, not just the newly appended groups. Q and K are resident FP16
    or BF16 with unit inner strides. Both dot operands use FP16 in-register on
    SM75 (use finite inputs in FP16 range); head-wise ReLU and the head sum
    operate on FP32 scores as in the image.

    The result is contiguous int32 ``[rows, token_topk + 4]`` at ratio 4,
    optionally written into ``out`` (same shape, dtype and device, no aliasing).
    ``packed[:, :-1]`` contains the selected absolute IDs, ``-1`` padded, and
    ``packed[:, -1]`` contains the count. Up to ``token_topk`` tokens from
    completed groups are selected, followed immediately by 0–3 causal tokens
    in the open group. Within-budget rows remain chronological and do not
    need top-k. A budget must be a positive multiple of four, at most 2048.

    For over-budget rows, ``topk_backend='persistent'`` uses the isolated CUDA
    extension on SM75 with at most 1024 visible compressed columns (4096
    tokens). The first applicable call may JIT-build it; call
    ``relic_core.kernels.qwen4_indexer_sm75.load_extension()`` before profiling.
    Beyond that domain, exact mode requires a caller-registered native op.
    Exact mode selects 512 compressed groups (``token_topk=2048``); only the
    greater-than-pivot prefix and equal-pivot suffix are guaranteed, not
    stable order within them or stable choice among equal scores.
    ``topk_backend='torch'`` explicitly opts into masked ``torch.topk`` for
    comparisons; its tie membership and order may differ. No backend is
    called if all rows are within budget by default. With ``reference_dispatch=True``,
    use the image's SM75 FP16 4K sequence of score -> persistent top-k ->
    expansion even for within-budget spans. The FP32 logits stride is rounded
    to 64 columns; actual visible row lengths, not padded columns, bound loads.
    This mode neither changes the tie policy nor promises deterministic ordering.
    ``max_logits_bytes`` bounds the reusable FP32 workspace apart from a one-row
    minimum, not the Torch mask.
    """
    if type(reference_dispatch) is not bool:
        raise ValueError("reference_dispatch must be a bool")
    if reference_dispatch and (topk_backend != "persistent" or token_topk != 2048 or q.dtype != torch.float16):
        raise ValueError("reference dispatch requires FP16, persistent top-k and token budget 2048")
    if type(compress_ratio) is not int or compress_ratio != 4:
        raise ValueError("QSA indexer prefill supports compress_ratio=4 only")
    if type(token_topk) is not int or not 0 < token_topk <= 2048 or token_topk % 4:
        raise ValueError("QSA token_topk must be a positive multiple of four up to 2048")
    if type(past_len) is not int or past_len < 0:
        raise ValueError("QSA past_len must be a nonnegative host integer")
    if topk_backend not in ("persistent", "torch"):
        raise ValueError("QSA topk_backend must be 'persistent' or 'torch'")
    if type(max_logits_bytes) is not int or max_logits_bytes <= 0:
        raise ValueError("QSA max_logits_bytes must be a positive host integer")
    if q.ndim != 3 or q.shape[1:] != (4, 128) or q.stride(2) != 1:
        raise ValueError("QSA indexer Q must be [rows, 4, 128] with unit inner stride")
    if compressed_keys.ndim == 3 and compressed_keys.shape[1] == 1:
        compressed_keys = compressed_keys.squeeze(1)
    if (
        compressed_keys.ndim != 2 or compressed_keys.shape[1] != 128
        or compressed_keys.stride(1) != 1
    ):
        raise ValueError("QSA compressed keys must be [groups, 128] with unit inner stride")
    if q.dtype not in (torch.float16, torch.bfloat16) or compressed_keys.dtype not in (
        torch.float16, torch.bfloat16
    ):
        raise ValueError("QSA indexer Q and compressed keys must be FP16 or BF16")
    if compressed_keys.device != q.device:
        raise ValueError("QSA indexer Q and compressed keys must share one device")
    rows = q.shape[0]
    seq_len = past_len + rows
    if seq_len >= 2**31:
        raise ValueError("QSA absolute sequence length must fit int32")
    max_visible = seq_len // compress_ratio
    if rows and compressed_keys.shape[0] < max_visible:
        raise ValueError("QSA compressed keys must include all completed groups through this chunk")
    block_topk = token_topk // compress_ratio
    needs_topk = rows > 0 and max_visible > block_topk
    if reference_dispatch and (seq_len > 4096 or compressed_keys.dtype != q.dtype):
        raise ValueError("reference dispatch requires a <=4096-token prefix and matching FP16 compressed keys")
    run_selector = needs_topk or (reference_dispatch and rows > 0 and max_visible > 0)
    use_native = run_selector and topk_backend == "persistent"
    if use_native and block_topk != 512:
        raise ValueError("QSA native over-budget top-k requires token_topk=2048 at ratio 4")
    output_shape = (rows, token_topk + compress_ratio)
    if out is not None and (
        out.shape != output_shape or out.dtype != torch.int32 or out.device != q.device
        or not out.is_contiguous()
    ):
        raise ValueError("QSA indexer out must be contiguous int32 [rows, token_topk + 4]")
    if not q.is_cuda or torch.version.hip is not None:
        raise RuntimeError("QSA indexer prefill requires NVIDIA CUDA with Turing-compatible Triton")
    use_local_native = (
        use_native and max_visible <= _NATIVE_SHORT_MAX_VISIBLE
        and torch.cuda.get_device_capability(q.device) == (7, 5)
    )
    if reference_dispatch and torch.cuda.get_device_capability(q.device) != (7, 5):
        raise RuntimeError("reference dispatch is qualified only on SM75")
    if use_local_native:
        from .qwen4_indexer_sm75 import load_extension

        native_topk = load_extension().persistent_short_topk
    elif use_native:
        native_topk = _registered_persistent_topk()
    else:
        native_topk = None
    if out is None:
        out = torch.empty(output_shape, dtype=torch.int32, device=q.device)
    if not rows:
        return out

    try:
        from ._qsa_indexer_prefill_kernels import (
            _expand_qsa_indices_kernel,
            _qsa_mqa_paged_prefill_kernel,
            triton,
        )
    except ModuleNotFoundError as exc:
        if exc.name == "triton":
            raise RuntimeError("QSA indexer prefill requires Triton") from exc
        raise

    with torch.cuda.device(q.device):
        if not run_selector:
            block_indices = out  # constexpr-dead input to expansion
        else:
            # Logical key bounds are enforced by per-row visibility in the score
            # kernel. The reference pads the *logits* row to 64 columns where
            # the physical cache permits; no padded K rows need to be loaded.
            rounded = max(64, 64 * triton.cdiv(triton.cdiv(seq_len, compress_ratio), 64))
            logits_width = rounded if reference_dispatch else min(rounded, compressed_keys.shape[0])
            if use_local_native:
                logits_width = min(logits_width, _NATIVE_SHORT_MAX_VISIBLE)
            chunk_rows = min(rows, max(1, max_logits_bytes // (logits_width * 4)))
            logits_workspace = torch.empty(
                (chunk_rows, logits_width), dtype=torch.float32, device=q.device
            )
            visible_workspace = torch.empty((chunk_rows,), dtype=torch.int32, device=q.device)
            block_indices = torch.empty((rows, block_topk), dtype=torch.int32, device=q.device)
            if use_native and not use_local_native:
                topk_workspace = torch.empty((1 << 20,), dtype=torch.uint8, device=q.device)
            elif not use_native:
                columns = torch.arange(logits_width, dtype=torch.int32, device=q.device)
            # SM75 image values for the tuned four-head FP16 geometry.
            tile_r, block_n, k_tiles = 8, 32, 8
            for offset in range(0, rows, chunk_rows):
                active = min(chunk_rows, rows - offset)
                logits = logits_workspace[:active]
                visible = visible_workspace[:active]
                chosen = block_indices[offset:offset + active]
                _qsa_mqa_paged_prefill_kernel[(
                    triton.cdiv(active, tile_r), triton.cdiv(logits_width, block_n * k_tiles)
                )](
                    q, compressed_keys, logits, visible,
                    q.stride(0), q.stride(1), compressed_keys.stride(0),
                    logits_width, active, offset, past_len,
                    COMPRESS_RATIO=compress_ratio, NUM_HEADS=4, HEAD_DIM=128,
                    TILE_R=tile_r, BLOCK_N=block_n, K_TILES=k_tiles, STAGES=1,
                    num_warps=4, num_stages=1,
                )
                if use_local_native and reference_dispatch:
                    # Exact score arithmetic of the existing Triton MQA kernel.
                    # Stable descending sort breaks ties by ascending logical group;
                    # unlike native atomic insertion, both membership and order are fixed.
                    group = torch.arange(logits_width, device=q.device, dtype=torch.int32)
                    masked = logits.masked_fill(group[None, :] >= visible[:, None], -float('inf'))
                    ranked = torch.argsort(masked, descending=True, stable=True, dim=1)[:, :block_topk]
                    identity = torch.arange(block_topk, device=q.device, dtype=torch.int32)
                    chosen.copy_(torch.where(visible[:, None] <= block_topk, identity[None, :], ranked))
                elif use_local_native:
                    native_topk(logits, visible, chosen, logits_width)
                elif use_native:
                    native_topk(logits, visible, chosen, topk_workspace, block_topk, logits_width)
                else:
                    logits.masked_fill_(columns[None, :] >= visible[:, None], -float("inf"))
                    chosen.copy_(torch.topk(logits, block_topk, dim=1).indices)

        _expand_qsa_indices_kernel[(rows, triton.cdiv(output_shape[1] - 1, 256))](
            block_indices, out, block_indices.stride(0), out.stride(0), past_len,
            BLOCK_TOPK=block_topk, COMPRESS_RATIO=compress_ratio, COLUMN_BLOCK=256,
            HAS_SELECTION=needs_topk, REFERENCE_SELECTION=reference_dispatch and run_selector, num_warps=4,
        )
    return out
