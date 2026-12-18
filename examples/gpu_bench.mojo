"""Compare host generation plus upload with direct device generation."""
from std.memory import bitcast
from std.sys import argv
from std.time import perf_counter
from kindling import Sampler
from kindling_max.device import HAS_FP64
from kindling_max import fill_device, fill_parallel
from max.gpu.host import DeviceContext


def run[
    dtype: DType
](
    ctx: DeviceContext[],
    n: Int,
    workers: Int,
    pattern: String,
    missing: Int,
) raises:
    comptime bits = DType.uint32 if dtype == .float32 else DType.uint64
    var sampler = Sampler.create(32, 20260915, missing, pattern)
    var generated = ctx.enqueue_create_buffer[dtype](n)
    var uploaded = ctx.enqueue_create_buffer[dtype](n)
    var input = ctx.enqueue_create_host_buffer[dtype](n)
    var output = ctx.enqueue_create_host_buffer[dtype](n)
    ctx.synchronize()
    # Both host buffers own exactly n elements for the entire call.
    var cells = Span(unsafe_ptr=input.unsafe_ptr(), length=n)
    var repeats = 1
    for trial in range(8):
        var offset = n * trial + 3
        var host: Float64 = 0
        var upload: Float64 = 0
        var device: Float64 = 0
        for step in range(2):
            var start = perf_counter()
            if (trial + step) % 2:
                fill_parallel(sampler, cells, workers, offset=offset)
                host = perf_counter() - start
                start = perf_counter()
                ctx.enqueue_copy(uploaded, input)
                ctx.synchronize()
                upload = perf_counter() - start
            else:
                for _ in range(repeats):
                    fill_device(sampler, generated, ctx, offset=offset)
                device = (perf_counter() - start) / Float64(repeats)
        # Download from both paths and check every bit outside the timer.
        for check in range(2):
            if check:
                ctx.enqueue_copy(output, uploaded)
            else:
                ctx.enqueue_copy(output, generated)
            ctx.synchronize()
            for i in range(n):
                if bitcast[bits](cells[i]) != bitcast[bits](
                    output.unsafe_ptr()[unsafe_offset=i]
                ):
                    raise Error("Generated values disagree")
        if trial:
            print(
                dtype,
                pattern,
                missing,
                trial,
                workers,
                n,
                repeats,
                host,
                upload,
                device,
            )
        else:
            # One warm-up also initializes kernels. Calibrate after it.
            var t = perf_counter()
            for _ in range(8):
                fill_device(sampler, generated, ctx, offset=offset)
            repeats = max(
                1, min(8192, Int(0.08 / max(1e-8, perf_counter() - t)))
            )


def main() raises:
    var args = argv()
    var n = Int(args[1]) if len(args) > 1 else 8388608
    var workers = Int(args[2]) if len(args) > 2 else 8
    var ordinal = Int(args[3]) if len(args) > 3 else 0
    if (
        n < 1
        or n > 1 << 27
        or workers < 1
        or workers > 256
        or ordinal < 0
        or len(args) > 4
    ):
        raise Error("Usage: gpu_bench [values [workers [device]]]")
    var ctx = DeviceContext(ordinal)
    for pattern in ["iid", "repeated", "heldout", "correlated"]:
        for missing in [0, 10]:
            run[.float32](ctx, n, workers, pattern, missing)
            comptime if HAS_FP64:
                run[.float64](ctx, n, workers, pattern, missing)
