"""Whole-span evaluation of the tiered QSA score/value pair.

The eager block walks a span ``query_tile_rows`` rows at a time. For a 1,024-row prefill that
is 256 tiles, and each tile runs ``index_select`` + ``einsum`` + ``masked_fill`` + ``softmax``
+ ``einsum`` as separate kernels: roughly a thousand launches per layer-call. Measured against
this card's peaks (51.1 TFLOPS FP16, 535.6 GB/s device copy) the eager block is 0.6%
efficient, and the number of tiny kernels -- not arithmetic and not bandwidth -- is the limit.

Two shapes of the same mathematics, both measured rather than assumed:

``union``
    Compute the dense score against the *union* bank once, then read the selected columns.
    For a query row ``r``, group ``g`` and slot ``s`` the eager score is
    ``dot(q[r,g], K[ids[r,s]])``; the dense form evaluates ``dot(q[r,g], K[u])`` for every
    union row ``u`` and reads column ``ids[r,s]``. Every dot still accumulates over
    ``head_dim`` in the same order, so **the score tensor is bit-identical** to the eager one
    (measured, not inferred), while the GEMM now has ``M = rows * groups`` instead of ``M = 1``
    and no per-row K is materialized.

    The value pass is the one place the two differ. The eager sum runs over ``s`` ascending;
    aggregating probabilities onto union columns first sums ``s`` grouped by ``u``, a different
    order. That is the whole of the observed drift: max 6.1e-05 on synthetic data, against a
    measured top-2 greedy margin of 0.0625.

``gathered``
    Keep the per-row gather and reduce over ``s`` ascending, exactly as the eager einsum does.
    Bit-identical to it, and the right form when the selection is *not* a small sparse union
    -- a staged prefill prefix, whose ids span the whole context, would make a dense score
    matrix context-sized. It still removes the tile loop: a chunk of rows is one gather plus
    one batched GEMM.

Index convention
----------------
Both forms take ``ids`` (bank-local offsets, ``[rows, sel_width]``, already in ``[0, union)``)
and ``valid`` (``[rows, sel_width]`` bool, false at padding). They are separate arguments
because the two staging paths encode padding differently: a sparse union remaps padding to
row 0 of the bank, a prefill prefix leaves it negative and clamps to row 0 on gather. Keeping
the two apart is what let the first attempt pass absolute positions as bank offsets and assert.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gathered_rows(bank: torch.Tensor, ids: torch.Tensor, dtype) -> torch.Tensor:
    """``bank`` ``[union, head_dim]`` gathered to ``[rows, sel_width, head_dim]`` in ``dtype``.

    The staged bank is BF16 whatever the model dtype is, so the gather restores the model dtype
    exactly where the eager block does.
    """
    rows, sel_width = ids.shape
    gathered = bank.index_select(0, ids.reshape(-1))
    if gathered.dtype is not dtype:
        gathered = gathered.to(dtype)
    return gathered.view(rows, sel_width, bank.shape[1])


def _masked_scores(pick: torch.Tensor, valid: torch.Tensor, scaling: float, dtype) -> torch.Tensor:
    """Scale, narrow and mask a score tensor exactly where the eager block does."""
    scores = (pick * scaling).to(dtype)
    return scores.masked_fill(~valid[:, None, :], torch.finfo(dtype).min)


def _probabilities(scores: torch.Tensor, dtype) -> torch.Tensor:
    """``F.softmax(..., dtype=float32).to(dtype)``, as the eager block spells it."""
    return F.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)


def union_dense_sparse_gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ids: torch.Tensor,
    valid: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """``query`` ``[rows, kv_heads, groups, head_dim]``, ``key``/``value``
    ``[union, kv_heads, head_dim]``, ``ids``/``valid`` ``[rows, sel_width]``.

    Returns ``[rows, kv_heads, groups, head_dim]`` in the query dtype. The score GEMM and the
    value GEMM both run with ``M = rows * groups`` and neither materializes per-row K/V. The
    value-pass reduction order differs from the eager block; see the module docstring.
    """
    rows, kv_heads, groups, head_dim = query.shape
    union = key.shape[0]
    if ids.shape[0] != rows:
        raise ValueError("union dense QSA needs one id row per query row")
    index = ids.long()[:, None, :].expand(rows, groups, ids.shape[1])
    out = torch.empty_like(query)
    for head in range(kv_heads):
        dense = torch.matmul(
            query[:, head].reshape(rows * groups, head_dim), key[:, head].to(query.dtype).t()
        ).view(rows, groups, union)
        scores = _masked_scores(torch.gather(dense, 2, index), valid, scaling, query.dtype)
        probs = _probabilities(scores, query.dtype)
        # Sum the selected slots back onto union columns, then one dense value GEMM. A padding
        # slot has probability exactly zero, so its contribution to column 0 is a no-op.
        weights = torch.zeros(rows, groups, union, device=query.device, dtype=query.dtype)
        weights.scatter_add_(2, index, probs)
        out[:, head] = torch.matmul(
            weights.reshape(rows * groups, union), value[:, head].to(query.dtype)
        ).view(rows, groups, head_dim)
        del dense, scores, probs, weights
    return out


def union_exact_sparse_gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ids: torch.Tensor,
    valid: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """``union`` scores with the eager block's per-slot value reduction.

    The value pass gathers V per row and reduces over ``s`` ascending, exactly as the eager
    einsum does, so this is bit-identical to it while still avoiding the per-row K gather and
    the ``M = 1`` score GEMM.
    """
    rows, kv_heads, groups, head_dim = query.shape
    union = key.shape[0]
    index = ids.long()[:, None, :].expand(rows, groups, ids.shape[1])
    out = torch.empty_like(query)
    for head in range(kv_heads):
        dense = torch.matmul(
            query[:, head].reshape(rows * groups, head_dim), key[:, head].to(query.dtype).t()
        ).view(rows, groups, union)
        scores = _masked_scores(torch.gather(dense, 2, index), valid, scaling, query.dtype)
        probs = _probabilities(scores, query.dtype)
        staged = _gathered_rows(value[:, head], ids, query.dtype)
        out[:, head] = torch.bmm(probs, staged).view(rows, groups, head_dim)
        del dense, scores, probs, staged
    return out


def covered_sparse_gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ids: torch.Tensor,
    valid: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """``union`` scores and a dense value pass, for a selection that covers its whole bank.

    When the bank is no wider than the selection -- the whole context fits the indexer's budget,
    which is the normal case inside the budget -- every query row selects every bank row, so
    ``gather`` returns the bank itself and the per-row staging that ``union_exact`` pays for
    copies one row of the bank per query row. Across a 4,096-row chunk that is the difference
    between reading the bank once and reading it 4,096 times.

    The score is the eager one: the same dots, accumulated over ``head_dim`` in the same order,
    then gathered to the selected columns and masked. The value pass reads the bank directly
    instead of gathering it, which reorders that one sum from ``s`` ascending to ``u``
    ascending. It is the same reordering ``union_dense_sparse_gqa`` does, and it is the only
    drift: ``max 6.1e-05`` on synthetic data against a measured top-2 greedy margin of 0.0625.
    """

    rows, kv_heads, groups, head_dim = query.shape
    union = key.shape[0]
    index = ids.long()[:, None, :].expand(rows, groups, ids.shape[1])
    out = torch.empty_like(query)
    for head in range(kv_heads):
        dense = torch.matmul(
            query[:, head].reshape(rows * groups, head_dim), key[:, head].to(query.dtype).t()
        ).view(rows, groups, union)
        scores = _masked_scores(torch.gather(dense, 2, index), valid, scaling, query.dtype)
        probs = _probabilities(scores, query.dtype)
        weights = torch.zeros(rows, groups, union, device=query.device, dtype=query.dtype)
        weights.scatter_add_(2, index, probs)
        out[:, head] = torch.matmul(
            weights.reshape(rows * groups, union), value[:, head].to(query.dtype)
        ).view(rows, groups, head_dim)
        del dense, scores, probs, weights
    return out


def chunked_gathered_sparse_gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    ids: torch.Tensor,
    valid: torch.Tensor,
    scaling: float,
    *,
    chunk: int = 256,
) -> torch.Tensor:
    """``query`` ``[rows, kv_heads, groups, head_dim]`` against a bank, gathered in chunks.

    The path for a selection that is *not* a small sparse union -- a staged prefill prefix,
    whose ids are absolute cache positions spread across the whole context. A dense score
    matrix against that bank would be context-sized, so K/V are gathered per row as the eager
    block does; what changes is only how many rows share a kernel. The eager block takes
    ``query_tile_rows`` (four) at a time, so a 1,024-row span is 256 tiles of several small
    kernels each. Here a chunk of 256 rows is one gather plus one batched GEMM.

    Bit-identical to the eager block: the same gather, the same accumulation over ``head_dim``,
    and the same reduction over ``s`` in ascending order.
    """
    rows, kv_heads, groups, head_dim = query.shape
    out = torch.empty_like(query)
    # One KV head per rank is what TP2 of this model produces, and the batched form below is
    # written for it. More than one is not wrong, only unbatched: the same gather, GEMM and
    # ascending reduction run per head, so the result is unchanged by taking the heads in turn
    # rather than refusing them.
    for head in range(kv_heads):
        for begin in range(0, rows, chunk):
            end = min(begin + chunk, rows)
            staged_key = _gathered_rows(key[:, head], ids[begin:end], query.dtype)
            staged_value = _gathered_rows(value[:, head], ids[begin:end], query.dtype)
            scores = torch.bmm(query[begin:end, head].reshape(end - begin, groups, head_dim),
                               staged_key.transpose(1, 2)) * scaling
            scores = _masked_scores(scores, valid[begin:end], 1.0, query.dtype)
            probs = _probabilities(scores, query.dtype)
            out[begin:end, head] = torch.bmm(probs, staged_value).view(end - begin, groups, head_dim)
            del staged_key, staged_value, scores, probs
    return out


def batched_sparse_gqa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    valid: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """``query`` ``[rows, groups, head_dim]``, ``key``/``value`` ``[rows, sel_width, head_dim]``.

    The per-row-gathered form evaluated as one batched GEMM over already-materialized K/V.
    Bit-identical to the eager tile loop; it removes the tile loop, not the gather.
    """
    scores = torch.bmm(query, key.transpose(1, 2)) * scaling
    scores = _masked_scores(scores, valid, 1.0, query.dtype)
    probs = _probabilities(scores, query.dtype)
    return torch.bmm(probs, value)