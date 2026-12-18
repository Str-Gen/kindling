"""Reproducible grid streams, including archived Pyre v1 and v2 inputs."""
from std.builtin.simd_length import SIMDLength
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer
from std.math import iota, nan
from std.sys import simd_width_of


def mix(value: UInt32) -> UInt32:
    var x = value
    x ^= x << 13
    x ^= x >> 17
    x ^= x << 5
    return x


def _mix64[
    width: SIMDLength, //
](var x: SIMD[DType.uint64, width]) -> SIMD[DType.uint64, width]:
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB
    return x ^ (x >> 31)


@fieldwise_init
struct Grid(DevicePassable, TrivialRegisterPassable):
    """Pointer-free sampler snapshot for scalar host and device evaluation.

    Construct with Sampler.grid(). Indices are flat, nonnegative cell offsets.
    """

    comptime IID = 0
    comptime HELDOUT = 1
    comptime CORRELATED = 2
    comptime REPEATED = 3
    comptime LEGACY = 4
    comptime XORSHIFT = 5
    comptime COHERENT = 6

    var features: Int64
    var key: UInt64
    var seed: UInt32
    var missing: Int32
    var mode: Int32

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields(self, target)

    def _draw(self, counter: UInt64) -> UInt64:
        return _mix64(self.key + counter * 0x9E3779B97F4A7C15)

    @inline(.always)
    def sample[dtype: DType](self, var i: Int) -> Scalar[dtype]:
        if self.mode == Self.LEGACY:
            return Scalar[dtype](Int32(i % 13) - 6) * 0.25
        if self.mode == Self.COHERENT or self.mode == Self.XORSHIFT:
            var index = (
                i % Int(self.features) if self.mode == Self.COHERENT else i
            )
            var old = mix(UInt32(index) + self.seed)
            if Int(mix(old ^ UInt32(0x9E3779B9)) % 100) < Int(self.missing):
                return nan[dtype]()
            return Scalar[dtype](Int32(old % 4096) - 2048) * (1.0 / 1024)
        if self.mode == Self.REPEATED:
            i = i // Int(self.features) // 8 * Int(self.features) + i % Int(
                self.features
            )
        var counter = UInt64(i) * 4
        if self.missing > 0 and Int(self._draw(counter + 3) % 100) < Int(
            self.missing
        ):
            return nan[dtype]()
        var h = self._draw(counter)
        # Each column copies the common row draw half the time, giving rho=1/4.
        if (
            self.mode == Self.CORRELATED
            and (self._draw(counter + 1) >> 63) != 0
        ):
            h = self._draw(UInt64(i // Int(self.features)) * 4 + 2)
        if self.mode == Self.HELDOUT:
            # The old FP64 subtraction was exact. Center the integer first,
            # then scale by a power of two. This needs only FP32 even on GPU.
            var centered = Int64(h >> 11) - (Int64(1) << 52)
            return Scalar[dtype](Float32(centered) * (1.0 / 2251799813685248.0))
        return Scalar[dtype](Int32(h >> 52) - 2048) * (1.0 / 1024)


@fieldwise_init
struct Sampler(Copyable, Movable):
    var features: Int
    var seed: UInt32
    var key: UInt64
    var missing: Int
    var pattern: String

    @staticmethod
    def create(
        features: Int, seed: Int, missing: Int, pattern: String
    ) raises -> Self:
        if (
            features < 1
            or seed < 0
            or seed > 0xFFFFFFFF
            or missing < 0
            or missing > 100
        ):
            raise Error("Invalid sample parameters")
        if pattern not in (
            "legacy",
            "coherent",
            "divergent",
            "xorshift-v1",
            "iid",
            "correlated",
            "repeated",
            "heldout",
        ):
            raise Error("Unknown sample pattern")
        return Self(
            features,
            UInt32(seed),
            _mix64(UInt64(seed)),
            missing,
            pattern.copy(),
        )

    def grid(self) -> Grid:
        """Snapshot this pattern for repeated draws without borrowing a string.
        """
        var mode: Int
        if self.pattern == "iid":
            mode = Grid.IID
        elif self.pattern == "heldout":
            mode = Grid.HELDOUT
        elif self.pattern == "correlated":
            mode = Grid.CORRELATED
        elif self.pattern == "repeated":
            mode = Grid.REPEATED
        elif self.pattern == "legacy":
            mode = Grid.LEGACY
        elif self.pattern == "coherent":
            mode = Grid.COHERENT
        else:
            mode = Grid.XORSHIFT
        return self._snapshot(mode)

    @inline(.always)
    def _snapshot(self, mode: Int) -> Grid:
        return Grid(
            Int64(self.features),
            self.key,
            self.seed,
            Int32(self.missing),
            Int32(mode),
        )

    def sample[dtype: DType](self, i: Int) -> Scalar[dtype]:
        # Expose the common independent stream as a compile-time mode.
        # This lets scalar calls eliminate the other patterns entirely.
        if self.pattern == "iid":
            return self._snapshot(Grid.IID).sample[dtype](i)
        return self.grid().sample[dtype](i)

    def fill[
        dtype: DType, //
    ](self, dst: Span[mut=True, Scalar[dtype], _], *, offset: Int = 0) raises:
        """Write samples at flat indices [offset, offset + len(dst)).

        The caller owns the span. Independent slices may be filled concurrently
        with their respective logical offsets, including non-row boundaries.
        """
        comptime assert dtype == .float32 or dtype == .float64
        if offset < 0 or (len(dst) and offset > Int.max - (len(dst) - 1)):
            raise Error("Invalid sample interval")
        var i = 0
        var snapshot = self.grid()
        if snapshot.mode == Grid.IID:
            # Use the same unsigned counter arithmetic and high twelve bits
            # as sample(). These dyadic fractions are exact in both formats.
            comptime lanes = simd_width_of[DType.uint64]()
            comptime step = UInt64(0x9E3779B97F4A7C15)
            comptime vector = SIMD[DType.uint64, lanes]
            var key = vector(self.key)
            while i <= len(dst) - lanes:
                var counter = iota[DType.uint64, lanes](UInt64(offset + i)) * 4
                var bits = _mix64(key + counter * step)
                var values = ((bits >> 52).cast[DType.int32]() - 2048).cast[
                    dtype
                ]() * (1.0 / 1024)
                if self.missing:
                    var mask = (_mix64(key + (counter + 3) * step) % 100).lt(
                        UInt64(self.missing)
                    )
                    values = mask.select(
                        SIMD[dtype, lanes](nan[dtype]()), values
                    )
                # SAFETY: i + lanes never exceeds the caller's span, and
                # no alignment beyond that of a scalar is required.
                dst.unsafe_ptr().unsafe_offset(i).unsafe_store[width=lanes](
                    values
                )
                i += lanes
        while i < len(dst):
            dst[i] = snapshot.sample[dtype](offset + i)
            i += 1
