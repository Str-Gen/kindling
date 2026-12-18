"""Test joined CPU partitions on non-row-aligned ranges."""
from kindling import Sampler
from kindling_max import fill_parallel
from std.testing import assert_raises, assert_equal, TestSuite
from std.memory import bitcast


def check[dtype: DType]() raises:
    comptime bits = DType.uint32 if dtype == .float32 else DType.uint64
    comptime n = 196621
    var data = List(length=n + 2, fill=Scalar[dtype](35))
    var start = Int.max - (n - 1)
    for pattern in ["iid", "heldout", "repeated", "correlated"]:
        var sampler = Sampler.create(41, 12, 9, pattern)
        fill_parallel(sampler, Span(data)[1 : n + 1], 5, offset=start)
        for i in range(n):
            var expected = sampler.sample[dtype](start + i)
            assert_equal(bitcast[bits](expected), bitcast[bits](data[i + 1]))
        assert_equal(data[0], Scalar[dtype](35))
        assert_equal(data[n + 1], Scalar[dtype](35))
    var one = Sampler.create(3, 5, 0, "iid")
    fill_parallel(one, Span(data)[:0], 1)
    with assert_raises():
        fill_parallel(one, Span(data), 0)
    with assert_raises():
        fill_parallel(one, Span(data), 257)
    with assert_raises():
        fill_parallel(one, Span(data), 5, offset=start)


def test_disjoint_intervals() raises:
    check[.float32]()
    check[.float64]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
