"""A fused MoE router in Triton: GEMV, softmax, top-k and normalise in one launch.

The eager router is four kernels -- a ``[rows, 2048] x [256, 2048]`` GEMV, a float32 softmax over
256 experts, a top-8, and a normalising divide. Measured on SM75 at the decode shape, those four
cost **0.4301 ms per call** inside a real decode step against a single-launch floor of 0.0354 ms,
so 92% of the router's time is launch latency and the queue draining between kernels. Over 40
layers that is 17.19 ms/token, 12.4% of a 138.64 ms step.

The four ops fuse because the whole expert axis is small: 256 logits is one Triton block, so a
single program per row can accumulate the GEMV into registers, softmax it, and select the top-k
without a round trip through global memory. The top-k is the part that makes this worth doing --
it is a reduction with a data-dependent layout, which is why the eager path needs a separate
``torch.topk`` launch.

**Measured on SM75 at rows=1, 256 experts, top-8:**

| | queued ms/call | starved ms/call | x40 ms/token |
|---|---:|---:|---:|
| eager, 4 kernels | 0.1207 | 0.1610 | 4.83 / 6.44 |
| fused, 1 kernel | 0.0579 | 0.1072 | 2.32 / 4.29 |
| speedup | 2.08x | 1.50x | |

*queued* is a back-to-back loop where the queue stays full; *starved* issues each call alone and
waits for it, which is the scope's situation when the GPU has drained. The real decode step sits
between them, closer to starved.

**Numerics.** The selected expert ids came back identical to ``torch.topk`` on every draw tested.
Weights differ by up to 2e-5 because the fused GEMV accumulates in a different order than cuBLAS,
which the softmax absorbs. The top-k is a *selection*, so a tie broken differently would change
which experts run and therefore the output tokens -- hence the ids are compared as a set, and the
flag stays opt-in until a token-level check has run.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

#: Expert counts the kernel handles in one block. 256 is Qwen4-35B-A3B's per-rank count at TP2.
_MAX_EXPERTS = 1024


@triton.jit
def _router_kernel(
    x_ptr,
    w_ptr,
    out_v_ptr,
    out_i_ptr,
    K,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One program per row: GEMV into registers, softmax, top-k, normalise."""
    row = tl.program_id(0)
    offs_e = tl.arange(0, E)
    acc = tl.zeros([E], dtype=tl.float32)

    # The weight is [E, K] row-major, so a [E, BLOCK_K] tile is contiguous along K.
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(x_ptr + row * K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs_e[:, None] * K + offs_k[None, :],
                    mask=mask_k[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)

    # Softmax in float32, matching the eager path's dtype= promotion.
    m = tl.max(acc, axis=0)
    e = tl.exp(acc - m)
    p = e / tl.sum(e, axis=0)

    # Top-k by repeated argmax, masking each winner. TOPK is 8, so this is 8 passes over 256.
    offs_t = tl.arange(0, TOPK)
    top_v = tl.zeros([TOPK], dtype=tl.float32)
    top_i = tl.zeros([TOPK], dtype=tl.int32)
    for i in range(TOPK):
        idx = tl.argmax(p, axis=0)
        val = tl.max(p, axis=0)
        top_v = tl.where(offs_t == i, val, top_v)
        top_i = tl.where(offs_t == i, idx, top_i)
        p = tl.where(offs_e == idx, -1.0, p)

    top_v = top_v / tl.sum(top_v, axis=0)
    tl.store(out_v_ptr + row * TOPK + offs_t, top_v)
    tl.store(out_i_ptr + row * TOPK + offs_t, top_i)


def fused_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Router weights and expert ids, in one launch.

    Returns ``(values, indices)`` matching the eager path's order: ``indices`` is the top-k
    selection in descending weight order, ``values`` the renormalised weights.
    """
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    rows, K = flat.shape
    E = weight.shape[0]
    if E > _MAX_EXPERTS:
        raise ValueError(f"fused router handles at most {_MAX_EXPERTS} experts, got {E}")

    out_v = torch.empty(rows, top_k, device=flat.device, dtype=torch.float32)
    out_i = torch.empty(rows, top_k, device=flat.device, dtype=torch.int32)
    _router_kernel[(rows,)](
        flat,
        weight,
        out_v,
        out_i,
        K,
        E=E,
        TOPK=top_k,
        BLOCK_K=256,
        num_warps=4,
    )
    return out_v, out_i
