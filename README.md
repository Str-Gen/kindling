# Kindling

Kindling generates deterministic synthetic tables in Mojo. A schema describes
the logical features. A caller supplies contiguous row-major FP32 or FP64
storage, chooses the batch size and keeps ownership. The core uses only the
Mojo standard library.

## Run locally

[CI](.github/workflows/ci.yml) tests the core and parallel MAX API from
source and from precompiled modules on Linux x86-64. The `kindling-linux-64`
artifact includes both modules, SHA256 checksums and the source commit.
The parallel checks use the CPU target. Device tests require a GPU.

```sh
pixi install --locked
pixi run --locked test
pixi run --locked example
pixi run --locked suite
pixi run --locked package
pixi run --locked test-package
```

The lockfile targets Linux x86-64 and Mojo 1.3.0. Add `-I path/to/kindling/src`
to a consumer's build, or use the directory containing the precompiled
`kindling.mojoc` from the same toolchain.

## Fill a batch

```mojo
from kindling import Column, Table

def main() raises:
    var table = Table(
        [Column.normal(2), Column.integer(1, 0, 7), Column.boolean(1, 0.1),
         Column.one_hot(4)],
        seed=42,
    )
    var batch = List(length=128 * table.width(), fill=Float32(0))
    table.fill(Span(batch))
    print(batch[0])
    table.fill(Span(batch), start=128)
```

The second call overwrites the same allocation with rows 128 through 255.
A mutable span must cover whole rows. Empty batches are valid. Generation is
synchronous and holds no reference to the destination after return. If a
consumer queues asynchronous reads, keep the buffer alive and wait for those
reads to finish before refilling it.

Pyre's benchmark adapter in `tools/gpu_samples.mojo` exposes
`fill_table(x, table, start=...)` for a contiguous NuMojo NDArray. Choose the
model's physical precision and feature order. Integer and Boolean features
are encoded numerically. A sparse workload still occupies dense storage.

## Controls

Each entry in the list defines one group of adjacent features. Use
`Column.uniform`, `normal`, `lognormal`, `constant`, `integer`, `boolean` or
`one_hot`. Integer bounds are inclusive within ±2²⁴ for exact FP32 values.
Lognormal parameters describe the underlying normal. Each one-hot group
activates one category before masks.

| Table option | Effect |
|---|---|
| `seed` | Select a deterministic stream. Use different seeds for training and held-out inputs. |
| `correlation` | Within each nonconstant numerical group, independently share a common draw with probability √ρ. This targets pairwise correlation ρ before masking. One-hot groups retain their categorical constraint. |
| `missing` | Probability of replacing a cell with NaN. |
| `group_missing` | Share a missingness decision across a row's entire column group. |
| `zero` | Probability of forcing an observed cell to zero. This may remove a one-hot group's active entry. |
| `repeat` | Reuse a row and its masks for this many adjacent rows. |
| `constant_prefix` | Map the first N rows to row zero. Subsequent rows retain their absolute addresses. |

Use `shuffle_rows(Span(batch), table.width(), seed)` to permute the supplied
rows in place. Shuffling separate chunks only permutes within each chunk.
Generation itself is invariant to chunk boundaries. For byte reproducibility
record `Table.VERSION`, schema, controls, precision, seed, row range and locked
toolchain. Transcendental functions may differ across platforms.

## Workload suite

`suite(seed)` returns small descriptors with a name, row count and table.
[The streaming example](examples/suite.mojo) processes all eleven cases using
at most 1,024 rows of scratch storage at a time.

| Workload | Rows × features |
|---|---:|
| Single request | 1 × 8 |
| Short and wide | 33 × 2,000 |
| Tall and skinny | 1,048,576 × 13 |
| Mixed business features | 4,096 × 64 |
| Integer and one-hot groups | 16,384 × 54 |
| 99% forced zeros | 65,536 × 1,024 |
| Group missingness | 65,537 × 32 |
| Independent, correlated, eight repeats and biased prefix | 262,144 × 32 each |

The last four share a seed and underlying normal features for paired
comparisons. The suite supplies inputs only. Model training, labels, transfers,
timing and result aggregation belong to consumers.

## Historical grids

`Sampler.create(width, seed, missing_percent, pattern)` preserves Pyre's
existing streams. Call `sampler.sample[.float32](flat_index)` for a single
row-major element. Here missingness uses integer percentages, whereas Table
uses probabilities. Supported patterns are `iid`, `heldout`, `correlated`,
`repeated`, `xorshift-v1` (also `divergent`), `coherent` and `legacy`.
The historical grid and Table use different random streams.

### Bulk sampling

Use `sampler.fill(Span(values), offset=i)` to overwrite a mutable FP32
or FP64 slice starting at flat sample index `i`. This offset counts
elements. The table API above uses rows. Slices may start and end inside
a row. Each element equals `sampler.sample[dtype](i + j)`, including
the missingness decision. For parallel generation, schedule disjoint
mutable slices with the corresponding flat offsets, keep the sampler
unchanged and join the workers before consuming the storage. The library
has no thread pool or accelerator dependency.

`pixi run --locked bench-grid` times single-thread generation into
preallocated buffers. It varies the starting index, alternates the order
of scalar and bulk fills and compares every bit after each repetition.
Each output line gives type, missing percent, trial, elements, scalar
seconds and bulk seconds. One warm-up is excluded.

On a Ryzen 9 5950X using Mojo 1.3.0 and four UInt64 SIMD lanes, 2,097,152
`iid` values gave the following medians in ms over seven trials. Parentheses
give the sample standard deviation. Measurements include generation only.
The optimized scalar path makes the independent mode a compile-time
constant before sampling. Run the compiled worker pinned to one CPU with
`taskset -c 14 build/grid-bench` after
`pixi run --locked mojo build -O3 -I src examples/grid_bench.mojo -o build/grid-bench`
in a checkout with a build directory.

| Precision | Missing | Scalar ms | Bulk ms | Speedup |
|---|---:|---:|---:|---:|
| FP32 | 0% | 3.273 (0.023) | 2.099 (0.015) | 1.56× |
| FP64 | 0% | 3.114 (0.025) | 2.209 (0.016) | 1.41× |
| FP32 | 10% | 8.134 (0.049) | 5.025 (0.009) | 1.62× |
| FP64 | 10% | 8.167 (0.023) | 4.931 (0.016) | 1.66× |

The bulk path uses native-width unsigned counter arithmetic for `iid`.
The other historical patterns retain their scalar definitions.

### Optional parallel and GPU fills

The `gpu` Pixi environment adds MAX 26.8.0. The optional `kindling_max`
module supports joined CPU tasks and direct generation on general-purpose
GPU cores. Both functions accept flat offsets and fill the caller’s existing
storage, including partial rows. They use the historical `Sampler` streams.
The general `Table` API stays CPU-only.

```mojo
from kindling import Sampler
from kindling_max import fill_parallel, fill_device
from max.gpu.host import DeviceContext

def main() raises:
    var stream = Sampler.create(32, 20260915, 10, "iid")
    var host = List(length=131072, fill=Float32(0))
    fill_parallel(stream, Span(host), 4, offset=19)
    var ctx = DeviceContext()
    var device = ctx.enqueue_create_buffer[.float32](len(host))
    fill_device(stream, device, ctx, offset=19)
```

`fill_parallel` accepts 1–256 workers and keeps small calls serial. For
`fill_device`, use a context on the buffer’s GPU. Complete any allocation
and previous access on other streams first. Both operations join before
returning. Integer counters use wrapping UInt64 arithmetic. The held-out
stream centers the 53-bit draw as an integer before converting to FP32 and
scaling by an exact power of two. FP32 generation requires no FP64 arithmetic.
For a custom fused kernel, pass `stream.grid()` by value and call
`grid.sample[.float32](index)` on a nonnegative flat index. The snapshot
has no references to the original sampler.

```sh
pixi run --locked -e gpu test-parallel
pixi run --locked -e gpu test-gpu
pixi run --locked -e gpu test-max-package
pixi run --locked -e gpu bench-gpu 8388608 16 0
```

The benchmark takes element count, worker limit and device ordinal. It
alternates CPU generation plus pinned upload with generation directly into
device memory. The latter uses a calibrated group of synchronized calls.
Every trial downloads and checks both buffers bit for bit outside the timer.
Lines contain precision, pattern, missing percentage, trial, workers, elements,
device repeats and seconds per host fill, upload and device fill. One warmup
is excluded. The tests cover all eight patterns, guard cells, non-row splits,
empty spans, overflow and offsets above 2³².

On the Ryzen 5950X and RTX 5090 with 16 host workers, 8,388,608 elements
gave the following microseconds per fill over seven trials. Each cell gives
the median and sample standard deviation. Buffers were already allocated.
This measures synthetic input preparation. It excludes consumer computation
and says nothing about uploading data obtained outside the generator.

| Pattern | Type | Missing | CPU plus upload µs | Direct GPU µs |
|---|---|---:|---:|---:|
| iid | float32 | 0% | 2576.92 (64.59) | 36.77 (3.83) |
| iid | float64 | 0% | 4453.76 (402.45) | 44.39 (5.03) |
| iid | float32 | 10% | 3800.71 (67.91) | 36.83 (2.20) |
| iid | float64 | 10% | 5130.40 (146.90) | 44.29 (1.94) |
| repeated | float32 | 10% | 6570.12 (1071.26) | 46.33 (2.42) |
| repeated | float64 | 10% | 8818.23 (301.01) | 48.14 (0.18) |
| heldout | float32 | 10% | 5908.78 (376.12) | 37.88 (2.17) |
| heldout | float64 | 10% | 5580.54 (743.69) | 45.60 (2.65) |
| correlated | float32 | 10% | 8159.67 (255.07) | 46.91 (2.50) |
| correlated | float64 | 10% | 9602.32 (62.97) | 47.06 (0.77) |

FP64 tests and benchmarks are conditional on the compiler target reporting
FP64 support. An explicit unsupported request raises an error. The GPU
adapter uses fixed-width kernel arguments and derives the workgroup size
from the compiled warp size. For portability checks without device execution,
compile the CPU tests with `--target-triple=aarch64-unknown-linux-gnu` or
`--target-triple=arm64-apple-darwin` and the GPU tests with an installed
accelerator backend.

```sh
mkdir -p build
pixi run --locked mojo build --emit object -I src --target-accelerator=none \
    --target-triple=aarch64-unknown-linux-gnu tests/test_kindling.mojo -o build/arm.o
pixi run --locked -e gpu mojo build --emit object -I src --target-accelerator=gfx942 \
    tests/test_gpu.mojo -o build/gpu.o
```

## License

Kindling is licensed under [Apache-2.0](LICENSE).
