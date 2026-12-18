"""Compare the scalar grid oracle with a caller-owned bulk fill."""

from std.memory import bitcast
from std.sys import argv, simd_width_of
from std.time import perf_counter
from kindling import Sampler


def run[dtype: DType](n: Int, missing: Int) raises:
    comptime bits = DType.uint32 if dtype == DType.float32 else DType.uint64
    var a = List(length=n, fill=Scalar[dtype](0))
    var b = List(length=n, fill=Scalar[dtype](0))
    var sampler = Sampler.create(32, 20260915, missing, "iid")
    for trial in range(8):
        var scalar: Float64 = 0
        var bulk: Float64 = 0
        var start = 3 + trial * n
        for j in range(2):
            var t = perf_counter()
            if (trial + j) % 2:
                sampler.fill(Span(b), offset=start)
                bulk = perf_counter() - t
            else:
                for i in range(n):
                    a[i] = sampler.sample[dtype](start + i)
                scalar = perf_counter() - t
        for i in range(n):
            if bitcast[bits](a[i]) != bitcast[bits](b[i]):
                raise Error("Generated values disagree")
        if trial:
            print(dtype, missing, trial, n, scalar, bulk)


def main() raises:
    var args = argv()
    var n = Int(args[1]) if len(args) == 2 else 2097152
    if n < 1 or n > 1 << 27 or len(args) > 2:
        raise Error("Usage: grid_bench [values from 1 to 134217728]")
    print("UInt64 lanes", simd_width_of[DType.uint64]())
    for missing in [0, 10]:
        run[.float32](n, missing)
        run[.float64](n, missing)
