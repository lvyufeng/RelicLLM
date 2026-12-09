"""A W4A16 grouped GEMM for the resident NVFP4 experts, written in Triton.

The eager grouped path unpacks every resident expert's weights to FP16 in global memory before
the GEMM. Measured on this card at a 1,024-row prefill, that unpacking is **87% of the MoE
time**: 4.05 ms for the gate/up projection and 3.94 ms for the down projection, against 0.59
and 0.69 ms for the GEMMs themselves, and it writes 512 MiB per projection that the GEMM reads
straight back. Per layer-call that is 1 GiB written and 1 GiB read for weights that never
change.

Marlin's answer, and this kernel's, is to never write them: unpack a tile of packed 4-bit
weights into registers, feed it to the tensor core, and let the unpacked values die with the
tile. The traffic becomes the packed weights alone -- 72 MiB per projection instead of 584.

The decoding is arithmetic rather than a table gather. NVFP4 stores an E2M1 value per nibble,
whose eight magnitudes are ``0, .5, 1, 1.5, 2, 3, 4, 6`` with the top nibble bit as the sign,
so three nested selects decode it; the per-16-group scale is E4M3, whose 256 values are read
from a 256-entry table that stays in cache.

**Measured outcome: correct but slower, so this is not wired in.** Against the eager path's
4.69 ms it reaches 11.57 ms at the best tile, and every larger tile is dramatically worse
(125 ms at BLOCK_N=128), which is register spilling: the decode materializes six intermediates
of the weight tile (packed byte, nibble, magnitude, value, scale index, scale) before the dot
can consume them, so the register pressure forbids the tiling a GEMM needs to reach peak. The
eager path wins precisely because cuBLAS then runs an unencumbered GEMM on the unpacked
weights. Marlin beats it only with hand-scheduled assembly that interleaves the unpack with
the MMA and controls every register. Kept as a recorded negative result rather than deleted,
because "unpack in registers" is the obvious idea and this is what it costs in Triton.

Numerics match the eager path in the one place that matters: the per-expert ``weight_scale_2``
multiplies the FP32 accumulator after the dot, exactly as the eager block multiplies its FP32
bmm result, rather than being folded into the FP16 weights. Every dot accumulates over ``K``
in FP16 with an FP32 result, and the packed weights decode to values the FP16 format represents
exactly before the group scale is applied.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

#: The eight E2M1 magnitudes, addressed by the low three bits of a nibble.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@triton.jit
def _w4a16_tile_kernel(
    a_ptr, codes_ptr, scales_ptr, gscale_ptr, experts_ptr, lut_ptr, out_ptr,
    N, K,
    stride_a_m, stride_a_k,
    stride_c_e, stride_c_n, stride_c_k,
    stride_s_e, stride_s_n, stride_s_k,
    stride_o_m, stride_o_n,
    WIDTH: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One (route tile, output-column block): ``acts[WIDTH, K] @ dequant(W[expert])[K, N]``.

    Grid is ``(tiles, cdiv(N, BLOCK_N))``. A tile is one expert's run of routes, padded to
    ``WIDTH`` rows, so ``M`` is the constant ``WIDTH`` for the whole launch.
    """
    tile = tl.program_id(0)
    block_n = tl.program_id(1)
    expert = tl.load(experts_ptr + tile)

    offs_m = tl.arange(0, WIDTH)
    offs_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    a_tile = a_ptr + tile * WIDTH * stride_a_m
    c_base = codes_ptr + expert * stride_c_e
    s_base = scales_ptr + expert * stride_s_e
    acc = tl.zeros((WIDTH, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        acts = tl.load(
            a_tile + offs_m[:, None] * stride_a_m + offs_k[None, :] * stride_a_k
        ).to(tl.float16)

        # Build the weight tile already K-major, so the dot needs no shared-memory transpose:
        # the packed weights are stored [N, K/2], but `tl.dot` wants [K, N] on the right.
        # Two nibbles per byte, low nibble first, so even k reads the low half.
        byte = tl.load(
            c_base + offs_n[None, :] * stride_c_n + (offs_k[:, None] // 2) * stride_c_k,
            mask=n_mask[None, :], other=0,
        ).to(tl.int32)
        nibble = tl.where(offs_k[:, None] % 2 == 0, byte & 15, (byte >> 4) & 15)

        magnitude = nibble & 7
        value = tl.where(
            magnitude < 4,
            tl.where(magnitude < 2,
                     tl.where(magnitude == 0, 0.0, 0.5),
                     tl.where(magnitude == 2, 1.0, 1.5)),
            tl.where(magnitude < 6,
                     tl.where(magnitude == 4, 2.0, 3.0),
                     tl.where(magnitude == 6, 4.0, 6.0)),
        )
        value = tl.where(nibble < 8, value, -value)

        scale_index = tl.load(
            s_base + offs_n[None, :] * stride_s_n + (offs_k[:, None] // 16) * stride_s_k,
            mask=n_mask[None, :], other=0,
        ).to(tl.int32)
        scale = tl.load(lut_ptr + scale_index)

        weights = (value * scale).to(tl.float16)
        acc = tl.dot(acts, weights, acc, out_dtype=tl.float32)

    # `weight_scale_2` multiplies the FP32 result, exactly where the eager block applies it.
    acc = acc * tl.load(gscale_ptr + expert)
    tl.store(
        out_ptr + tile * WIDTH * stride_o_m
        + offs_m[:, None] * stride_o_m + offs_n[None, :] * stride_o_n,
        acc, mask=n_mask[None, :],
    )


def grouped_w4a16(
    acts: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    gscale: torch.Tensor,
    experts: torch.Tensor,
    scale_lut: torch.Tensor,
    *,
    width: int,
    out: torch.Tensor | None = None,
    block_n: int = 128,
    block_k: int = 64,
    num_warps: int = 8,
    num_stages: int = 3,
) -> torch.Tensor:
    """``acts`` ``[tiles*width, K]`` FP16 against per-tile experts' packed weights.

    ``codes`` ``[experts, N, K//2]`` uint8, ``scales`` ``[experts, N, K//16]`` uint8 E4M3,
    ``gscale`` ``[experts]`` float32, ``experts`` ``[tiles]`` integer, ``scale_lut`` ``[256]``
    FP16. Returns ``[tiles*width, N]`` float32.
    """
    tiles, k = acts.shape[0] // width, acts.shape[1]
    if acts.shape != (tiles * width, k):
        raise ValueError("W4A16 activations must be [tiles*width, K]")
    n = codes.shape[1]
    if out is None:
        out = torch.empty((tiles * width, n), dtype=torch.float32, device=acts.device)
    elif out.shape != (tiles * width, n) or out.dtype is not torch.float32:
        raise ValueError("W4A16 output must be the same [tiles*width, N] float32")
    # Tile sizes are arguments so they can be swept on the card rather than guessed. K is a
    # multiple of 16 by construction, which the per-16 group scale already requires.
    _w4a16_tile_kernel[(tiles, triton.cdiv(n, block_n))](
        acts, codes, scales, gscale, experts, scale_lut, out,
        n, k,
        acts.stride(0), acts.stride(1),
        codes.stride(0), codes.stride(1), codes.stride(2),
        scales.stride(0), scales.stride(1), scales.stride(2),
        out.stride(0), out.stride(1),
        WIDTH=width,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out