# Kindling

Kindling generates deterministic synthetic tables in Mojo. A schema describes
the logical features. A caller supplies contiguous row-major FP32 or FP64
storage, chooses the batch size and keeps ownership. The core uses only the
Mojo standard library.

## Run locally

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

| Precision | Missing | Scalar ms | Bulk ms | Speedup |
|---|---:|---:|---:|---:|
| FP32 | 0% | 8.622 (0.042) | 2.036 (0.012) | 4.23× |
| FP64 | 0% | 9.960 (0.030) | 2.136 (0.017) | 4.66× |
| FP32 | 10% | 12.669 (0.018) | 4.929 (0.038) | 2.57× |
| FP64 | 10% | 13.452 (0.062) | 4.774 (0.014) | 2.82× |

The bulk path uses native-width unsigned counter arithmetic for `iid`.
The other historical patterns retain their scalar definitions.
