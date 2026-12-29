# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert GEMMs of bf16 activations on Intel XPU, by batch size:

- decode: a GEMV over each tile's rows that decodes NVFP4 by bit placement
  and applies each block scale once per 16 products;
- mid-size: `nvfp4_bmm.bmm_a16` with tiles suited to PVC;
- prefill: the layer's experts are decoded once to bf16 `[E, K, N]` for the
  CUTLASS grouped GEMM of `vllm_xpu_kernels`.

Where `vllm_xpu_kernels` has an NVFP4 grouped GEMM, it replaces these for all
but the smallest and largest batches (`packed_nvfp4`), and takes the packed
weights and e4m3 block scales directly.

MXFP8 experts, stored as `[E, K, N]`, run on the grouped GEMM at every size.
It takes each expert's rows contiguous and in expert order, which is the
tile-padded layout of `ops.moe.route`, so `rows_per_expert[e]` is expert
`e`'s tile count times the tile (padding rows are ignored).

The other paths take NVFP4 block scales as fp16 (exact for e4m3): PVC has no
fp8 conversion instructions.
"""

from functools import cache

import torch

from vllm.triton_utils import tl, triton

from .nvfp4_bmm import _dequant, bmm_a16
from .triton_bmm import ExpertPlan

GEMV_MAX_TOKENS = 32
XPU_GROUPED_MIN_TOKENS = 512
NVFP4_GROUPED_MIN_TOKENS = 6
NVFP4_GROUPED_MAX_TOKENS = 4096
_A16_CONFIG = dict(BM=16, BN=256, BK=128, num_warps=8, num_stages=1)


@cache
def has_nvfp4_grouped() -> bool:
    import vllm_xpu_kernels._xpu_C  # noqa: F401

    return hasattr(torch.ops._xpu_C, "cutlass_grouped_gemm_nvfp4")


def packed_nvfp4(tokens: int) -> bool:
    """Whether NVFP4 experts run on the grouped GEMM of packed weights. Above
    its range, decoding each expert once to bf16 is faster."""
    return (
        NVFP4_GROUPED_MIN_TOKENS <= tokens <= NVFP4_GROUPED_MAX_TOKENS
        and has_nvfp4_grouped()
    )


def use_grouped(nvfp4: bool, tokens: int) -> bool:
    return not nvfp4 or tokens >= XPU_GROUPED_MIN_TOKENS or packed_nvfp4(tokens)


def grouped_tile(tokens: int) -> int:
    """Tile of the grouped GEMM, which also computes the padding rows."""
    small = 1024 if has_nvfp4_grouped() else XPU_GROUPED_MIN_TOKENS - 1
    return 16 if tokens <= small else 64


_scratch: dict[torch.device, torch.Tensor] = {}


def _scratch_buffer(numel: int, device: torch.device) -> torch.Tensor:
    buf = _scratch.get(device)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, dtype=torch.bfloat16, device=device)
        _scratch[device] = buf
    return buf[:numel]


@triton.jit
def _rows_per_expert_kernel(
    Tiles,
    Rows,
    max_ctas,
    NUM_EXPERTS: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    experts = tl.arange(0, NUM_EXPERTS)
    counts = tl.zeros((NUM_EXPERTS,), tl.int32)
    num_tiles = tl.load(Tiles + 2 * max_ctas)
    for start in range(0, max_ctas, BLOCK):
        t = start + tl.arange(0, BLOCK)
        e = tl.load(Tiles + t, t < num_tiles, other=-1)
        counts += tl.sum((e[:, None] == experts[None, :]).to(tl.int32), 0)
    tl.store(Rows + experts, counts * TILE)


@triton.jit(do_not_specialize=["max_ctas"])
def _gemv_kernel(
    Act,
    RowIndex,
    ExpertScale,
    Weight,
    WeightScale,
    Out,
    Tiles,
    max_ctas,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GATHER: tl.constexpr,
):
    """NVFP4 rows of each tile, one at a time. Weights are read as int32
    words `[BN, G, 2]` (G scale groups of 16 values), whose nibble `j` is
    the e2m1 code `c` of k = 8 * word + j; `((c & 7) << 9) | ((c & 8) <<
    12)` is its fp16 times 2^-14, exactly."""
    G: tl.constexpr = BK // 16
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * max_ctas):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    stop = tl.minimum(tl.load(Tiles + max_ctas + tile), (tile + 1) * TILE)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    w_rows = expert * N + cols.to(tl.int64)
    groups = tl.arange(0, G)
    word = 2 * groups[:, None] + tl.arange(0, 2)[None, :]
    expert_scale = tl.load(ExpertScale + expert) * 16384.0
    for row in range(tile * TILE, stop):
        src = tl.load(RowIndex + row).to(tl.int64) if GATHER else row
        acc = tl.zeros((BN, G), tl.float32)
        for k in range(K // BK):
            w = tl.load(Weight + w_rows[:, None, None] * (K // 8) + k * G * 2 + word)
            act = Act + src * K + k * BK + 8 * word
            dot = tl.zeros((BN, G, 2), tl.float32)
            for j in tl.static_range(8):
                c = w >> (4 * j)
                v = (((c & 7) << 9) | ((c & 8) << 12)).to(tl.uint16)
                v = v.to(tl.float16, bitcast=True).to(tl.float32)
                dot += v * tl.load(act + j).to(tl.float32)[None]
            scale = tl.load(WeightScale + w_rows[:, None] * (K // 16) + k * G + groups)
            acc += tl.sum(dot, axis=2) * scale.to(tl.float32)
        out = tl.sum(acc, axis=1) * expert_scale
        tl.store(Out + row * N + cols, out.to(tl.bfloat16))


def _gemv(act, row_index, weight, weight_scale, expert_scale, tiles, plan):
    n, k = weight.shape[1], weight.shape[2] * 2
    bn = 8
    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    _gemv_kernel[(plan.max_ctas, n // bn)](
        act,
        row_index,
        expert_scale,
        weight.view(torch.int32),
        weight_scale,
        out,
        tiles,
        plan.max_ctas,
        N=n,
        K=k,
        TILE=plan.tile,
        BN=bn,
        BK=128,
        GATHER=row_index is not None,
        num_warps=1,
    )
    return out


@triton.jit
def _dequant_kernel(
    Weight,
    WeightScale,
    ExpertScale,
    Rows,
    Out,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """bf16 `Out[e, k, n]` of expert `e`'s weights `[N, K]` (skipped for
    experts without rows)."""
    expert = tl.program_id(0).to(tl.int64)
    if tl.load(Rows + expert) == 0:
        return
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.program_id(2) * BK + tl.arange(0, BK)
    w_rows = expert * N + cols.to(tl.int64)
    packed = tl.program_id(2) * (BK // 2) + tl.arange(0, BK // 2)
    groups = tl.program_id(2) * (BK // 16) + tl.arange(0, BK // 16)
    w = tl.load(Weight + w_rows[:, None] * (K // 2) + packed[None, :])
    s = tl.load(WeightScale + w_rows[:, None] * (K // 16) + groups[None, :])
    values = _dequant(w, s, BN, BK).to(tl.float32) * tl.load(ExpertScale + expert)
    out = Out + expert * K * N + kk[:, None].to(tl.int64) * N + cols[None, :]
    tl.store(out, tl.trans(values.to(tl.bfloat16)))


def dequant_experts(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_scale: torch.Tensor,
    rows_per_expert: torch.Tensor,
) -> torch.Tensor:
    """bf16 `[E, K, N]` (a shared scratch buffer) of NVFP4 expert weights
    `[E, N, K / 2]`; experts without rows are left stale."""
    num_experts, n = weight.shape[:2]
    k = weight.shape[2] * 2
    out = _scratch_buffer(num_experts * k * n, weight.device).view(num_experts, k, n)
    bn, bk = 64, 128
    assert n % bn == 0 and k % bk == 0
    _dequant_kernel[(num_experts, n // bn, k // bk)](
        weight,
        weight_scale,
        expert_scale,
        rows_per_expert,
        out,
        N=n,
        K=k,
        BN=bn,
        BK=bk,
        num_warps=8,
    )
    return out


def rows_per_expert(
    tiles: torch.Tensor, plan: ExpertPlan, num_experts: int
) -> torch.Tensor:
    rows = torch.empty(num_experts, dtype=torch.int32, device=tiles.device)
    _rows_per_expert_kernel[(1,)](
        tiles,
        rows,
        plan.max_ctas,
        NUM_EXPERTS=num_experts,
        TILE=plan.tile,
        BLOCK=64,
        num_warps=4,
    )
    return rows


def gemm(
    act: torch.Tensor,
    row_index: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_scale: torch.Tensor | None,
    tiles: torch.Tensor,
    plan: ExpertPlan,
    tokens: int,
    grouped_rows: torch.Tensor | None,
) -> torch.Tensor:
    """`nvfp4_bmm.bmm_a16` on XPU. `grouped_rows` (`rows_per_expert`) is for
    the batches of `use_grouped`; MXFP8 weights are `[E, K, N]`."""
    if grouped_rows is not None:
        return _grouped_gemm(
            act, row_index, weight, weight_scale, expert_scale, grouped_rows, plan
        )
    if tokens <= GEMV_MAX_TOKENS:
        return _gemv(act, row_index, weight, weight_scale, expert_scale, tiles, plan)
    return bmm_a16(
        act,
        weight,
        weight_scale,
        expert_scale,
        tiles,
        plan,
        row_index,
        max_rows=tokens,
        config=_A16_CONFIG,
    )


def _grouped_gemm(
    act: torch.Tensor,
    row_index: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_scale: torch.Tensor | None,
    rows: torch.Tensor,
    plan: ExpertPlan,
) -> torch.Tensor:
    """bf16 `[plan.rows, N]` expert GEMM of bf16 rows (`act[row_index[r]]`
    for layout row `r`, or `act[r]`), as `nvfp4_bmm.bmm_a16`; `rows` is
    `rows_per_expert(tiles, plan, E)`."""
    import vllm_xpu_kernels._xpu_C  # noqa: F401

    scale: torch.Tensor | None = weight_scale
    packed = expert_scale is not None and weight_scale.dtype == torch.float8_e4m3fn
    if expert_scale is not None and not packed:
        weight = dequant_experts(weight, weight_scale, expert_scale, rows)
        scale = None
    if row_index is not None:
        # Padding rows of the layout hold stale indices: clamp them in range.
        a = act.index_select(0, row_index.clamp(0, act.shape[0] - 1))
    else:
        a = act[: plan.rows]
    if packed:
        num_experts, n, k = weight.shape[0], weight.shape[1], weight.shape[2] * 2
        out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
        torch.ops._xpu_C.cutlass_grouped_gemm_nvfp4(
            a, weight, weight_scale, expert_scale, out, rows, n, k, num_experts
        )
        return out
    num_experts, k, n = weight.shape
    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(
        ptr_A=a,
        ptr_A_scale=None,
        ptr_B=weight,
        ptr_B_scale=scale,
        ptr_bias=None,
        ptr_D=out,
        rows_per_expert=rows,
        N=n,
        K=k,
        num_experts=num_experts,
    )
    return out
