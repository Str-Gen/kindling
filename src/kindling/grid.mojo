"""Reproducible grid streams, including archived Pyre v1 and v2 inputs."""
from std.math import nan


def mix(value: UInt32) -> UInt32:
    var x = value
    x ^= x << 13
    x ^= x >> 17
    x ^= x << 5
    return x


def _mix64(var x: UInt64) -> UInt64:
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB
    return x ^ (x >> 31)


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

    def _draw(self, counter: UInt64) -> UInt64:
        return _mix64(self.key + counter * 0x9E3779B97F4A7C15)

    def sample[dtype: DType](self, var i: Int) -> Scalar[dtype]:
        if self.pattern == "legacy":
            return Scalar[dtype](Float64(i % 13 - 6) * 0.25)
        if (
            self.pattern == "coherent"
            or self.pattern == "divergent"
            or self.pattern == "xorshift-v1"
        ):
            var index = i % self.features if self.pattern == "coherent" else i
            var old = mix(UInt32(index) + self.seed)
            if Int(mix(old ^ UInt32(0x9E3779B9)) % 100) < self.missing:
                return nan[dtype]()
            return Scalar[dtype](Float64(Int(old % 4096) - 2048) / 1024)

        if self.pattern == "repeated":
            i = i // (8 * self.features) * self.features + i % self.features
        var counter = UInt64(i) * 4
        if (
            self.missing > 0
            and Int(self._draw(counter + 3) % 100) < self.missing
        ):
            return nan[dtype]()
        var h = self._draw(counter)
        # Each column copies the common row draw half the time, giving rho=1/4.
        if (
            self.pattern == "correlated"
            and (self._draw(counter + 1) >> 63) != 0
        ):
            h = self._draw(UInt64(i // self.features) * 4 + 2)
        if self.pattern == "heldout":
            return Scalar[dtype](
                Float32(Float64(h >> 11) / 2251799813685248.0 - 2)
            )
        return Scalar[dtype](Float64(Int(h >> 52) - 2048) / 1024)
