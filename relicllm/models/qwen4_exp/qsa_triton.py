"""Fused sparse GQA for the tiered QSA path, in Triton.

The eager block evaluates four query rows at a time with two ``einsum`` calls and a softmax
between them, so a 1,024-row span runs 256 tiles' worth of small kernels. This computes the
same result with one kernel per query row.

Why one program per query row: ``einsum("rkgd,rskd->rkgs")`` keeps ``r`` on *both* operands,
so every query row owns the K/V block gathered for its own selected positions. That is not
one GEMM -- it is ``rows`` independent ``[1,256] x [256,2048]`` products, each reading 1 MiB
of K. A row-block tile would need a right operand shared across the block, which does not
exist here.

The score has to be visible to the value pass at a *runtime* offset, which a Triton register
tile cannot do. So the score is written to a caller-provided scratch buffer and read back;
that is one extra device round trip of ``rows * sel_width`` floats per call, against the
1 MiB of K each row already reads.

Numerics, all measured against the eager block on SM75 rather than assumed:

* score: BF16 operands, FP32 accumulate over ``d``. A ``tl.dot`` over any ``d`` tile width
  reproduced the eager result bit for bit in 7 of 8 random draws; the eighth differed in
  one element of 2,048 by 4e-6, which the softmax absorbs completely (0 of 8,192 output
  elements changed).
* ``* scaling`` in FP32, then narrowed to BF16.
* ``F.softmax(..., dtype=torch.float32).to(bf16)``: masked positions become exactly ``0``.
* value: BF16 operands, FP32 accumulate over ``s``. A blocked reduction with chunks up to
  128 is bit-identical to the sequential one; a tree or ``sum()`` reduction is not (~4.5).

The measured top-2 greedy margin on the formal checkpoint is as small as 0.0625, so a kernel
that moved the logits by more than that would change sampled tokens. The parity test compares
bits, and reports the observed maximum difference wherever it cannot claim equality.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

#: BF16 finite minimum, the value the eager block masks padded positions with. Triton only
#: lets a kernel read a module global that is itself a `constexpr`.
_BF16_MIN = tl.constexpr(-3.3895313892515355e38)


@triton.jit
def _sparse_gqa_row_kernel(
    q_ptr, k_ptr, v_ptr, sel_ptr, out_ptr, score_ptr,
    sel_width,
    stride_qr, stride_qk, stride_qg, stride_qd,
    stride_kr, stride_ks, stride_kk, stride_kd,
    stride_or, stride_ok, stride_og, stride_od,
    scaling,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One query row of one (KV head, query group) pair; grid is ``(rows, kv_heads, groups)``."""
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    group = tl.program_id(2)

    offs_d = tl.arange(0, HEAD_DIM)
    q_base = q_ptr + row * stride_qr + kv_head * stride_qk + group * stride_qg
    k_base = k_ptr + row * stride_kr + kv_head * stride_kk
    v_base = v_ptr + row * stride_kr + kv_head * stride_kk
    score_base = score_ptr + (row * tl.num_programs(1) * tl.num_programs(2)
                              + kv_head * tl.num_programs(2) + group) * sel_width

    # --- score: FP32 accumulation over d, one BLOCK_S slice of selected rows at a time ---
    # `tl.dot` rather than `tl.sum(kb * qb)`: measured against the eager block, the dot's
    # blocked FP32 reduction reproduces it bit for bit, while a `tl.sum` elementwise
    # reduction differs in a few hundred elements of 2,048.
    row_max = _BF16_MIN
    for s0 in range(0, sel_width, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S)
        s_ok = offs_s < sel_width
        acc = tl.zeros((1, BLOCK_S), dtype=tl.float32)
        for d0 in range(0, HEAD_DIM, BLOCK_D):
            offs_t = d0 + tl.arange(0, BLOCK_D)
            qb = tl.load(q_base + offs_t * stride_qd)[None, :]
            kb = tl.load(
                k_base + offs_s[:, None] * stride_ks + offs_t[None, :] * stride_kd,
                mask=s_ok[:, None], other=0.0,
            )
            acc += tl.dot(qb, tl.trans(kb), out_dtype=tl.float32)
        acc = tl.sum(acc, axis=0)
        # Narrow as the eager block does, then mask padding with the BF16 minimum.
        acc = (acc * scaling).to(tl.bfloat16).to(tl.float32)
        sel = tl.load(sel_ptr + row * sel_width + offs_s, mask=s_ok, other=-1)
        acc = tl.where(sel < 0, _BF16_MIN, acc)
        tl.store(score_base + offs_s, acc, mask=s_ok)
        row_max = tl.maximum(row_max, tl.max(tl.where(s_ok, acc, _BF16_MIN), axis=0))

    # --- softmax denominator, in FP32 as F.softmax(dtype=float32) does ---
    den = 0.0
    for s0 in range(0, sel_width, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S)
        s_ok = offs_s < sel_width
        acc = tl.load(score_base + offs_s, mask=s_ok, other=_BF16_MIN)
        den += tl.sum(tl.where(s_ok, tl.exp(acc - row_max), 0.0), axis=0)

    # --- value: FP32 accumulation over s, probabilities narrowed to BF16 ---
    # `tl.sum` over s, not `tl.dot`: measured against the eager value einsum with identical
    # BF16 operands, the sum reduction reproduced it bit for bit at every block width from
    # 8 to 128, while `tl.dot` differed in a few dozen elements. The eager einsum's own
    # reduction over s is a sequential FP32 add, which `tl.sum`'s per-slice accumulation
    # matches and a tensor-core dot does not.
    out = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for s0 in range(0, sel_width, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S)
        s_ok = offs_s < sel_width
        acc = tl.load(score_base + offs_s, mask=s_ok, other=_BF16_MIN)
        w = (tl.exp(acc - row_max) / den).to(tl.bfloat16).to(tl.float32)
        w = tl.where(s_ok, w, 0.0)
        vb = tl.load(
            v_base + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
            mask=s_ok[:, None], other=0.0,
        )
        out += tl.sum(vb.to(tl.float32) * w[:, None], axis=0)

    tl.store(
        out_ptr + row * stride_or + kv_head * stride_ok + group * stride_og + offs_d * stride_od,
        out.to(tl.bfloat16),
    )


def fused_sparse_gqa(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, selected: torch.Tensor, scaling: float,
    *, scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """``query`` ``[rows, kv_heads, groups, head_dim]``, ``key``/``value``
    ``[rows, sel_width, kv_heads, head_dim]``, ``selected`` ``[rows, sel_width]``.

    Returns ``[rows, kv_heads, groups, head_dim]`` in the query dtype. ``scratch`` holds the
    per-row scores between the two passes; it is allocated when not supplied.
    """
    rows, kv_heads, groups, head_dim = query.shape
    sel_width = key.shape[1]
    if scratch is None:
        scratch = torch.empty(rows * kv_heads * groups * sel_width, device=query.device, dtype=torch.float32)
    out = torch.empty_like(query)
    _sparse_gqa_row_kernel[(rows, kv_heads, groups)](
        query, key, value, selected, out, scratch,
        sel_width,
        query.stride(0), query.stride(1), query.stride(2), query.stride(3),
        key.stride(0), key.stride(1), key.stride(2), key.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        scaling,
        HEAD_DIM=head_dim,
        BLOCK_S=64,
        BLOCK_D=64,
        num_warps=4,
        num_stages=2,
    )
    return out
