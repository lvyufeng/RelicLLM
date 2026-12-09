"""DFlash2 draft kernels, in Triton.

DFlash2 is not an autoregressive draft. It predicts a whole block of `block_size` positions in one
forward pass -- every position is a ``<|MASK|>`` token that attends causally to the trunk's context
states -- and then scores the candidate set with a graph constraint over a token-pair codebook.
That is why its acceptance is several tokens a step where a chained MTP head reaches 1.23.

Two kernels carry the parts that are not expressible as plain PyTorch:

`grouped_conv` is the draft layer's `attention_conv`: a depthwise causal convolution whose
coefficients are a per-row delta on top of a shared base, so each position's kernel differs. The
base is `[TAPS, C]` and the delta is `[rows, TAPS, C / GROUP_SIZE]`, which broadcasts over groups.
The causal mask is `position >= tap` inside a block of `block_size` rows.

`score_edges` is the candidate selector. For every step it builds a `[TOP_K, TOP_K]` transition
score from the predecessor and successor codebooks: an edge from candidate `p` at step `s-1` to
candidate `c` at step `s` scores `(predecessor[p] * hidden) . successor[c]`. The first step's
predecessor is the anchor token, which is why `anchor_token_ids` is passed. This is the piece that
keeps a parallel block coherent -- the unary logits alone would let each position pick its own
favourite regardless of its neighbour.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    output_stride_row,
    NUM_CHANNELS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    ELEMENT_BLOCK: tl.constexpr,
):
    """Depthwise causal conv with a per-row delta on a shared base kernel.

    `position = row % BLOCK_SIZE` indexes within the predicted block, so the causal mask never
    reaches back into the previous block: a draft position cannot see a context position through
    the convolution.
    """
    row = tl.program_id(0) // triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    col_block = tl.program_id(0) % triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    channels = col_block * ELEMENT_BLOCK + tl.arange(0, ELEMENT_BLOCK)
    mask = channels < NUM_CHANNELS
    groups = channels // GROUP_SIZE
    position = row % BLOCK_SIZE

    delta_row = delta_ptr + row * delta_stride_row
    x_row = x_ptr + row * x_stride_row
    accumulator = (
        tl.load(base_ptr + channels, mask=mask, other=0.0).to(tl.float32)
        + tl.load(delta_row + groups, mask=mask, other=0.0).to(tl.float32)
    ) * tl.load(x_row + channels, mask=mask, other=0.0).to(tl.float32)

    for tap in tl.static_range(1, TAPS):
        tap_mask = mask & (position >= tap)
        coefficient = tl.load(
            base_ptr + tap * base_stride_tap + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32) + tl.load(
            delta_row + tap * delta_stride_tap + groups,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            x_ptr + (row - tap) * x_stride_row + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        accumulator += coefficient * x

    tl.store(output_ptr + row * output_stride_row + channels, accumulator, mask=mask)


def grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
    output_fp32: bool = False,
) -> torch.Tensor:
    """`x` is `[rows, C]`; `base` is `[TAPS, C]`; `delta` is `[rows, TAPS, C // GROUP_SIZE]`."""
    num_rows, num_channels = x.shape
    output = torch.empty_like(x, dtype=torch.float32 if output_fp32 else x.dtype)
    if num_rows == 0:
        return output

    element_block = 1024 if num_rows >= 128 and num_channels % 1024 == 0 else 512
    grid = (num_rows * triton.cdiv(num_channels, element_block),)
    _grouped_conv_kernel[grid](
        x,
        delta,
        base,
        output,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        output.stride(0),
        NUM_CHANNELS=num_channels,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=base.shape[0],
        ELEMENT_BLOCK=element_block,
        num_warps=4,
    )
    return output


@triton.jit
def _score_edges_kernel(
    predecessor_ptr,
    successor_ptr,
    candidate_ptr,
    unary_ptr,
    hidden_ptr,
    anchor_ptr,
    output_ptr,
    anchor_stride,
    vocab_size,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    RANK: tl.constexpr,
    ADD_UNARY: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """`[TOP_K, TOP_K]` transition scores for one step of one request."""
    position = tl.program_id(0)
    req_idx = position // NUM_STEPS
    step = position % NUM_STEPS
    k = tl.arange(0, BLOCK_K)
    r = tl.arange(0, BLOCK_R)
    k_mask = k < TOP_K
    r_mask = r < RANK
    candidate_ids = tl.load(candidate_ptr + position * TOP_K + k, mask=k_mask, other=0).to(tl.int64)
    if step == 0:
        # The first step's predecessor is the anchor token, not a candidate.
        anchor = tl.load(anchor_ptr + req_idx * anchor_stride).to(tl.int64)
        anchor = tl.minimum(tl.maximum(0, anchor), vocab_size - 1)
        predecessor_ids = tl.zeros_like(candidate_ids) + anchor
    else:
        predecessor_ids = tl.load(
            candidate_ptr + (position - 1) * TOP_K + k, mask=k_mask, other=0
        ).to(tl.int64)

    unary = tl.load(unary_ptr + position * TOP_K + k, mask=k_mask, other=0.0)
    hidden = tl.load(hidden_ptr + position * RANK + r, mask=r_mask, other=0.0)
    mask = k_mask[:, None] & r_mask[None, :]
    predecessors = tl.load(
        predecessor_ptr + predecessor_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    successors = tl.load(
        successor_ptr + candidate_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    weighted = predecessors.to(tl.float32) * hidden[None, :].to(tl.float32)
    edges = tl.dot(weighted.to(successors.dtype), tl.trans(successors))
    edges = edges.to(tl.float32)
    if ADD_UNARY:
        edges = unary[None, :].to(tl.float32) + edges
    tl.store(
        output_ptr + (position * TOP_K + k[:, None]) * TOP_K + k[None, :],
        edges,
        mask=k_mask[:, None] & k_mask[None, :],
    )


def score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    add_unary: bool = True,
) -> torch.Tensor:
    """Transition scores for every step: `[requests, steps, TOP_K, TOP_K]`."""
    num_reqs, steps, top_k = candidate_ids.shape
    output = candidate_ids.new_empty((num_reqs, steps, top_k, top_k), dtype=torch.float32)
    if num_reqs * steps == 0:
        return output
    vocab_size, rank = predecessor_table.shape
    _score_edges_kernel[(num_reqs * steps,)](
        predecessor_table,
        successor_table,
        candidate_ids.contiguous(),
        unary_logits.contiguous(),
        hidden.contiguous(),
        anchor_token_ids,
        output,
        anchor_token_ids.stride(0),
        vocab_size,
        NUM_STEPS=steps,
        TOP_K=top_k,
        RANK=rank,
        ADD_UNARY=add_unary,
        BLOCK_K=max(16, triton.next_power_of_2(top_k)),
        BLOCK_R=max(16, triton.next_power_of_2(rank)),
        num_warps=4,
    )
    return output


def score_edges_reference(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    """The same scores in plain PyTorch, for a correctness check against the kernel."""
    top_k = candidate_ids.shape[-1]
    anchor_token_ids = anchor_token_ids.clamp(0, predecessor_table.shape[0] - 1)
    successors = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        (anchor_token_ids[:, None, None].expand(-1, 1, top_k), candidate_ids[:, :-1]),
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits.float()[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )
