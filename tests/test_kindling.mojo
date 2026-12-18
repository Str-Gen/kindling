from kindling import Column, Table, Sampler, shuffle_rows, suite
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_true, assert_raises


def chunks[dtype: DType]() raises:
    for workload in suite(17):
        var width = workload.table.width()
        var n = min(workload.rows, 65)
        var values = List(length=n * width, fill=Scalar[dtype](0))
        var parts = List(length=n * width, fill=Scalar[dtype](0))
        workload.table.fill(Span(values))
        for start in range(0, n, 13):
            workload.table.fill(
                Span(parts)[start * width : min(n, start + 13) * width],
                start=start,
            )
        for i in range(len(values)):
            var a = values[i]
            var b = parts[i]
            assert_true(a == b or (a != a and b != b))


def test_chunks() raises:
    chunks[.float32]()
    chunks[.float64]()


def test_logical_columns() raises:
    var t = Table(
        [
            Column.integer(1, -5, 7),
            Column.boolean(1, 0),
            Column.boolean(1, 1),
            Column.one_hot(5),
            Column.lognormal(),
            Column.constant(1, 42),
        ]
    )
    var x = List(length=1000, fill=Float64(0))
    t.fill(Span(x))
    for i in range(0, len(x), 10):
        assert_equal(Float64(Int(x[i])), x[i])
        assert_true(x[i] >= -5 and x[i] <= 7)
        assert_equal(x[i + 1], 0)
        assert_equal(x[i + 2], 1)
        var total: Float64 = 0
        for j in range(3, 8):
            assert_true(x[i + j] == 0 or x[i + j] == 1)
            total += x[i + j]
        assert_equal(total, 1)
        assert_true(x[i + 8] > 0)
        assert_equal(x[i + 9], 42)


def test_statistics() raises:
    comptime n = 32768
    var x = List(length=n * 4, fill=Float64(0))
    var t = Table(
        [Column.normal(2), Column.boolean(1, 0.1), Column.uniform()],
        seed=11,
        correlation=0.25,
    )
    t.fill(Span(x))
    var mean: Float64 = 0
    var variance: Float64 = 0
    var cross: Float64 = 0
    var flags: Float64 = 0
    for i in range(0, len(x), 4):
        mean += x[i]
        variance += x[i] * x[i]
        cross += x[i] * x[i + 1]
        flags += x[i + 2]
        assert_true(x[i + 3] >= -2 and x[i + 3] <= 2)
    assert_true(abs(mean / n) < 0.04)
    assert_true(abs(variance / n - 1) < 0.05)
    assert_true(abs(cross / n - 0.25) < 0.05)
    assert_true(abs(flags / n - 0.1) < 0.012)


def test_masks_and_order() raises:
    var x = List(length=4096, fill=Float32(0))
    var t = Table([Column.normal(4)], missing=0.25, group_missing=True)
    t.fill(Span(x))
    var missing = 0
    for i in range(0, len(x), 4):
        var masked = x[i] != x[i]
        missing += Int(masked)
        for j in range(1, 4):
            assert_equal(x[i + j] != x[i + j], masked)
    assert_true(missing > 185 and missing < 330)
    Table([Column.constant(4, 1)], zero=1).fill(Span(x))
    for v in x:
        assert_equal(v, 0)
    Table([Column.normal(4)], repeat=8).fill(Span(x))
    for i in range(len(x)):
        assert_equal(x[i], x[i // 32 * 32 + i % 4])
    Table([Column.normal(4)], constant_prefix=7).fill(Span(x))
    for i in range(28):
        assert_equal(x[i], x[i % 4])
    assert_true(x[28] != x[0])
    for i in range(len(x)):
        x[i] = Float32(i)
    shuffle_rows(Span(x), 4, 17)
    var seen = List(length=1024, fill=False)
    for i in range(0, len(x), 4):
        var row = Int(x[i]) // 4
        assert_true(not seen[row])
        seen[row] = True
        for j in range(4):
            assert_equal(x[i + j], Float32(4 * row + j))
    assert_true(x[0] != 0)


def test_invalid() raises:
    with assert_raises():
        _ = Table([])
    with assert_raises():
        _ = Table([Column.boolean(1, 1.1)])
    with assert_raises():
        _ = Table([Column.integer(2, 5, 1)])
    with assert_raises():
        _ = Table([Column.uniform()], repeat=0)
    var x = List(length=5, fill=Float32(0))
    with assert_raises():
        Table([Column.normal(2)]).fill(Span(x))
    with assert_raises():
        Table([Column.normal()]).fill(Span(x), start=-1)


def test_grid() raises:
    var grid = Sampler.create(32, 20260915, 0, "iid")
    var repeated = Sampler.create(32, 20260915, 0, "repeated")
    for i in range(32):
        assert_equal(
            grid.sample[.float32](i), repeated.sample[.float32](i + 32)
        )


def grid_chunks[dtype: DType]() raises:
    for pattern in [
        "iid",
        "legacy",
        "coherent",
        "divergent",
        "xorshift-v1",
        "correlated",
        "repeated",
        "heldout",
    ]:
        for missing in [0, 1, 50, 100]:
            var sampler = Sampler.create(13, 0xFFFFFFFF, missing, pattern)
            var output = List(length=1031, fill=Scalar[dtype](37))
            sampler.fill(Span(output)[1:1])
            sampler.fill(Span(output)[1:44], offset=7)
            sampler.fill(Span(output)[44:1030], offset=50)
            for i in range(1, 1030):
                var expected = sampler.sample[dtype](6 + i)
                comptime bits = DType.uint32 if dtype == DType.float32 else DType.uint64
                assert_equal(bitcast[bits](output[i]), bitcast[bits](expected))
            assert_equal(output[0], Scalar[dtype](37))
            assert_equal(output[1030], Scalar[dtype](37))


def test_grid_fill() raises:
    grid_chunks[.float32]()
    grid_chunks[.float64]()
    var sampler = Sampler.create(17, 0, 1, "iid")
    var dst = List(length=31, fill=Float32(0))
    sampler.fill(Span(dst), offset=Int.max - 30)
    for i in range(len(dst)):
        var expected = sampler.sample[.float32](Int.max - 30 + i)
        if expected != expected:
            assert_true(dst[i] != dst[i])
        else:
            assert_equal(dst[i], expected)
    with assert_raises():
        sampler.fill(Span(dst), offset=-1)
    with assert_raises():
        sampler.fill(Span(dst), offset=Int.max - 29)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
