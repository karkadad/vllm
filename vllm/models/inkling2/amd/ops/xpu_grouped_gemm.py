# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Large-batch expert GEMMs on Intel XPU: the layer's NVFP4 / MXFP8 experts
are decoded once to bf16 `[E, K, N]` for the CUTLASS grouped GEMM of
`vllm_xpu_kernels`, much faster than decoding in the K loop of `bmm_a16`.

The grouped GEMM takes each expert's rows contiguous and in expert order,
which is the tile-padded layout of `ops.moe.route`, so `rows_per_expert[e]`
is expert `e`'s tile count times the tile (padding rows are ignored).
"""

import torch

from vllm.triton_utils import tl, triton

from .nvfp4_bmm import _dequant, _dequant_mxfp8
from .triton_bmm import ExpertPlan

# Small tiles waste few padding rows, which CUTLASS computes.
XPU_GROUPED_TILE = 64
XPU_GROUPED_MIN_TOKENS = 256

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
    NVFP4: tl.constexpr,
):
    """bf16 `Out[e, k, n]` of expert `e`'s weights `[N, K]` (skipped for
    experts without rows)."""
    expert = tl.program_id(0).to(tl.int64)
    if tl.load(Rows + expert) == 0:
        return
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.program_id(2) * BK + tl.arange(0, BK)
    w_rows = expert * N + cols.to(tl.int64)
    if NVFP4:
        packed = tl.program_id(2) * (BK // 2) + tl.arange(0, BK // 2)
        groups = tl.program_id(2) * (BK // 16) + tl.arange(0, BK // 16)
        w = tl.load(Weight + w_rows[:, None] * (K // 2) + packed[None, :])
        s = tl.load(WeightScale + w_rows[:, None] * (K // 16) + groups[None, :])
        values = _dequant(w, s, BN, BK).to(tl.float32) * tl.load(ExpertScale + expert)
    else:
        groups = tl.program_id(2) * (BK // 32) + tl.arange(0, BK // 32)
        w = tl.load(Weight + w_rows[:, None] * K + kk[None, :])
        s = tl.load(WeightScale + w_rows[:, None] * (K // 32) + groups[None, :])
        values = _dequant_mxfp8(w, s, BN, BK)
    out = Out + expert * K * N + kk[:, None].to(tl.int64) * N + cols[None, :]
    tl.store(out, tl.trans(values.to(tl.bfloat16)))


def dequant_experts(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_scale: torch.Tensor | None,
    rows_per_expert: torch.Tensor,
) -> torch.Tensor:
    """bf16 `[E, K, N]` (a shared scratch buffer) of NVFP4 (uint8) or MXFP8
    expert weights `[E, N, K(/2)]`; experts without rows are left stale."""
    nvfp4 = weight.dtype == torch.uint8
    num_experts, n = weight.shape[:2]
    k = weight.shape[2] * (2 if nvfp4 else 1)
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
        NVFP4=nvfp4,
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


def grouped_gemm(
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

    num_experts, n = weight.shape[:2]
    w = dequant_experts(weight, weight_scale, expert_scale, rows)
    k = w.shape[1]
    if row_index is not None:
        # Padding rows of the layout hold stale indices: clamp them in range.
        a = act.index_select(0, row_index.clamp(0, act.shape[0] - 1))
    else:
        a = act[: plan.rows]
    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(
        ptr_A=a,
        ptr_A_scale=None,
        ptr_B=w,
        ptr_B_scale=None,
        ptr_bias=None,
        ptr_D=out,
        rows_per_expert=rows,
        N=n,
        K=k,
        num_experts=num_experts,
    )
    return out
