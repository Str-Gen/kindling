"""Validate every historical stream on caller-owned MAX device storage."""

from kindling import Sampler
from kindling_max.device import HAS_FP64
from kindling_max import fill_device
from max.gpu.host import DeviceContext
from std.memory import bitcast
from std.testing import assert_equal, assert_raises, TestSuite


def check[dtype: DType](ctx: DeviceContext[]) raises:
    comptime bits = DType.uint32 if dtype == .float32 else DType.uint64
    comptime n = 4099
    var values = ctx.enqueue_create_buffer[dtype](n + 2)
    var host = ctx.enqueue_create_host_buffer[dtype](n + 2)
    var first = values.create_sub_buffer[dtype](1, 37)
    var second = values.create_sub_buffer[dtype](38, n - 37)
    var empty = values.create_sub_buffer[dtype](0, 0)
    for pattern in [
        "legacy",
        "coherent",
        "divergent",
        "xorshift-v1",
        "iid",
        "correlated",
        "repeated",
        "heldout",
    ]:
        for missing in [0, 1, 50, 100]:
            var sampler = Sampler.create(13, 0xFFFFFFFF, missing, pattern)
            for start in [0, (1 << 32) - 3, Int.max - (n - 1)]:
                values.enqueue_fill(37)
                fill_device(sampler, empty, ctx, offset=start)
                fill_device(sampler, first, ctx, offset=start)
                fill_device(sampler, second, ctx, offset=start + 37)
                ctx.enqueue_copy(host, values)
                ctx.synchronize()
                assert_equal(
                    host.unsafe_ptr()[unsafe_offset=0], Scalar[dtype](37)
                )
                assert_equal(
                    host.unsafe_ptr()[unsafe_offset=n + 1], Scalar[dtype](37)
                )
                for i in range(n):
                    var expected = sampler.sample[dtype](start + i)
                    var actual = host.unsafe_ptr()[unsafe_offset=1 + i]
                    assert_equal(bitcast[bits](expected), bitcast[bits](actual))
    var sample = Sampler.create(5, 0, 0, "iid")
    with assert_raises():
        fill_device(sample, first, ctx, offset=-1)
    with assert_raises():
        fill_device(sample, second, ctx, offset=Int.max)


def test_device_streams() raises:
    var ctx = DeviceContext()
    check[.float32](ctx)
    comptime if HAS_FP64:
        check[.float64](ctx)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
