"""Optional MAX adapter for synchronous, caller-owned grid generation."""

from kindling import Sampler, Grid
from max.gpu import WARP_SIZE, global_idx, grid_dim, block_dim
from max.gpu.host import DeviceAttribute, DeviceBuffer, DeviceContext
from std.math import ceildiv
from max.gpu.host.info import (
    default_accelerator,
    try_default_accelerator_succeeds,
)

comptime HAS_FP64 = try_default_accelerator_succeeds() and default_accelerator().stdlib_plugin.supports_float64


def _generate[
    dtype: DType
](
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    grid: Grid,
    offset: Int64,
    n: Int64,
):
    var i = global_idx.x
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    # Each lane owns its indices. The host checks both bounds before launch.
    while i < Int(n):
        dst.unsafe_offset(i)[] = grid.sample[dtype](Int(offset) + i)
        i += stride


def fill_device[
    dtype: DType, //
](
    sampler: Sampler,
    mut dst: DeviceBuffer[dtype],
    ctx: DeviceContext[],
    *,
    offset: Int = 0,
) raises:
    """Fill a device buffer or sub-buffer synchronously at flat cell offsets.

    The caller owns the allocation. Finish any allocation or previous use
    on a different stream before submitting to ctx on the same device.
    """
    comptime assert dtype == .float32 or dtype == .float64
    comptime guard dtype == .float32 or HAS_FP64 else:
        raise Error("This accelerator does not support FP64 generation")
    var n = len(dst)
    if offset < 0 or (n and offset > Int.max - (n - 1)):
        raise Error("Invalid sample interval")
    var owner = dst.context_unknown()
    if (
        ctx.api() == "cpu"
        or ctx.api() != owner.api()
        or ctx.device().id != owner.device().id
    ):
        raise Error("Expected a GPU buffer on the selected device")
    if n == 0:
        return
    if sampler.features < 1:
        raise Error("Invalid sample width")
    comptime threads = WARP_SIZE * 4
    var limit = Int(ctx.device().get_attribute(DeviceAttribute.MAX_GRID_DIM_X))
    var blocks = min(ceildiv(n, threads), max(1, limit), (1 << 30) // threads)
    try:
        ctx.enqueue_function[_generate[dtype]](
            dst,
            sampler.grid(),
            Int64(offset),
            Int64(n),
            grid_dim=blocks,
            block_dim=threads,
        )
    finally:
        ctx.synchronize()
