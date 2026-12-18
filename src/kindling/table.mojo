"""Generate logical features directly into dense, row-major floating point storage."""

from std.math import cos, exp, log, nan, sqrt
from .grid import _mix64


def _unit(bits: UInt64) -> Float64:
    # Midpoints of 2**52 equal bins keep log inputs strictly positive.
    return (Float64(bits >> 12) + 0.5) / 4503599627370496.0


def _draw(key: UInt64, index: Int, stream: Int) -> UInt64:
    # Mix the stream independently so row, column and mask domains stay separate.
    return _mix64(
        key ^ _mix64(UInt64(index)) ^ (UInt64(stream) * 0x9E3779B97F4A7C15)
    )


@fieldwise_init
struct Column(ImplicitlyCopyable):
    """One feature or a contiguous group of equally distributed features."""

    comptime UNIFORM = 0
    comptime INTEGER = 1
    comptime FLAG = 2
    comptime NORMAL = 3
    comptime LOGNORMAL = 4
    comptime ONE_HOT = 5
    comptime CONSTANT = 6

    var kind: Int
    var count: Int
    var a: Float64
    var b: Float64

    @staticmethod
    def uniform(count: Int = 1, low: Float64 = -2, high: Float64 = 2) -> Self:
        return Self(Self.UNIFORM, count, low, high)

    @staticmethod
    def integer(count: Int = 1, low: Int = 0, high: Int = 100) -> Self:
        """Inclusive integer bounds, exactly representable even in FP32."""
        return Self(Self.INTEGER, count, Float64(low), Float64(high))

    @staticmethod
    def boolean(count: Int = 1, probability: Float64 = 0.5) -> Self:
        return Self(Self.FLAG, count, probability, 0)

    @staticmethod
    def normal(count: Int = 1, mean: Float64 = 0, sigma: Float64 = 1) -> Self:
        return Self(Self.NORMAL, count, mean, sigma)

    @staticmethod
    def lognormal(
        count: Int = 1, mean: Float64 = 0, sigma: Float64 = 1
    ) -> Self:
        return Self(Self.LOGNORMAL, count, mean, sigma)

    @staticmethod
    def one_hot(categories: Int) -> Self:
        return Self(Self.ONE_HOT, categories, 0, 0)

    @staticmethod
    def constant(count: Int, value: Float64) -> Self:
        return Self(Self.CONSTANT, count, value, 0)

    def _validate(self) raises:
        if self.count <= 0 or self.kind < 0 or self.kind > Self.CONSTANT:
            raise Error("Invalid column kind or count")
        if self.kind == Self.UNIFORM and not self.a < self.b:
            raise Error("Expected low < high")
        if self.kind == Self.INTEGER:
            if (
                not (
                    self.a >= -16777216
                    and self.a <= self.b
                    and self.b <= 16777216
                )
                or self.a != Float64(Int(self.a))
                or self.b != Float64(Int(self.b))
            ):
                raise Error(
                    "Expected ordered, exactly representable integer bounds"
                )
        if self.kind == Self.FLAG and not (self.a >= 0 and self.a <= 1):
            raise Error("Expected a probability in [0, 1]")
        if (
            self.kind == Self.NORMAL or self.kind == Self.LOGNORMAL
        ) and not self.b > 0:
            raise Error("Expected positive sigma")

    def _value(self, bits: UInt64, second: UInt64) -> Float64:
        if self.kind == Self.INTEGER:
            return self.a + Float64(bits % UInt64(self.b - self.a + 1))
        if self.kind == Self.FLAG:
            return 1 if _unit(bits) < self.a else 0
        if self.kind == Self.CONSTANT:
            return self.a
        if self.kind == Self.NORMAL or self.kind == Self.LOGNORMAL:
            var z = sqrt(-2 * log(_unit(bits))) * cos(
                6.283185307179586 * _unit(second)
            )
            var x = self.a + self.b * z
            return exp(x) if self.kind == Self.LOGNORMAL else x
        return self.a + (self.b - self.a) * _unit(bits)


struct Table(Copyable, Movable):
    """Reusable schema. Row addresses are absolute, independent of chunk size.
    """

    comptime VERSION = 1
    var _groups: List[Column]
    var _width: Int
    var _key: UInt64
    var _missing: Float64
    var _zero: Float64
    var _share: Float64
    var _repeat: Int
    var _prefix: Int
    var _group_missing: Bool

    def __init__(
        out self,
        var columns: List[Column],
        *,
        seed: UInt64 = 0,
        missing: Float64 = 0,
        zero: Float64 = 0,
        correlation: Float64 = 0,
        repeat: Int = 1,
        constant_prefix: Int = 0,
        group_missing: Bool = False,
    ) raises:
        if not (
            missing >= 0
            and missing <= 1
            and zero >= 0
            and zero <= 1
            and correlation >= 0
            and correlation <= 1
        ):
            raise Error("Expected probabilities in [0, 1]")
        if repeat < 1 or constant_prefix < 0 or not columns:
            raise Error("Invalid repeat, prefix or empty schema")
        var width = 0
        for group in columns:
            group._validate()
            if group.count > Int.max - width:
                raise Error("Feature count overflow")
            width += group.count
        self._width = width
        self._groups = columns^
        self._key = _mix64(seed + 0xD1B54A32D192ED03)
        self._missing = missing
        self._zero = zero
        self._share = sqrt(correlation)
        self._repeat = repeat
        self._prefix = constant_prefix
        self._group_missing = group_missing

    def width(self) -> Int:
        return self._width

    def fill[
        dtype: DType, //
    ](self, dst: Span[mut=True, Scalar[dtype], _], *, start: Int = 0) raises:
        """Fill whole rows beginning at logical row start, borrowing dst only here.
        """
        comptime assert dtype == .float32 or dtype == .float64
        var rows, tail = divmod(len(dst), self._width)
        if tail or start < 0 or start > Int.max // self._width - rows:
            raise Error("Expected whole rows within the addressable range")
        for r in range(rows):
            var row = (start + r) // self._repeat
            if start + r < self._prefix:
                row = 0
            var col = 0
            for group in self._groups:
                var base = row * self._width + col
                var hot = (
                    Int(
                        _draw(self._key, base, 7) % UInt64(group.count)
                    ) if group.kind
                    == Column.ONE_HOT else -1
                )
                for j in range(group.count):
                    var i = base + j
                    var pos = r * self._width + col + j
                    var mask = base if self._group_missing else i
                    if (
                        self._missing > 0
                        and _unit(_draw(self._key, mask, 3)) < self._missing
                    ):
                        dst[pos] = nan[dtype]()
                    elif (
                        self._zero > 0
                        and _unit(_draw(self._key, i, 4)) < self._zero
                    ):
                        dst[pos] = 0
                    elif group.kind == Column.ONE_HOT:
                        dst[pos] = 1 if hot == j else 0
                    else:
                        var shared = (
                            self._share > 0
                            and _unit(_draw(self._key, i, 2)) < self._share
                        )
                        var idx = base if shared else i
                        var stream = 5 if shared else 0
                        var bits = _draw(self._key, idx, stream)
                        var second = _draw(self._key, idx, stream + 1)
                        dst[pos] = Scalar[dtype](group._value(bits, second))
                col += group.count


def shuffle_rows[
    dtype: DType, //
](dst: Span[mut=True, Scalar[dtype], _], width: Int, seed: UInt64) raises:
    """Permute complete rows in place without regenerating their values."""
    if width <= 0 or len(dst) % width != 0:
        raise Error("Expected whole rows")
    for row in range(len(dst) // width - 1, 0, -1):
        var other = Int(_draw(_mix64(seed), row, 8) % UInt64(row + 1))
        for col in range(width):
            var i = row * width + col
            var j = other * width + col
            var tmp = dst[i]
            dst[i] = dst[j]
            dst[j] = tmp
