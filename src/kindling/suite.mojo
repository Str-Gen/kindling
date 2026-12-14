"""Small reproducible scenarios. Consumers choose storage and chunk sizes."""

from .table import Column, Table


@fieldwise_init
struct Workload(Copyable, Movable):
    var name: String
    var rows: Int
    var table: Table


def suite(seed: UInt64 = 42) raises -> List[Workload]:
    """Build descriptors only. No sample storage is allocated."""
    return [
        Workload("single", 1, Table([Column.uniform(8)], seed=seed)),
        Workload("short-wide", 33, Table([Column.normal(2000)], seed=seed)),
        Workload(
            "tall-skinny", 1048576, Table([Column.uniform(13)], seed=seed)
        ),
        Workload(
            "mixed",
            4096,
            Table(
                [
                    Column.normal(16),
                    Column.integer(8, 0, 255),
                    Column.boolean(12, 0.1),
                    Column.integer(4, 1, 5),
                    Column.one_hot(16),
                    Column.lognormal(8),
                ],
                seed=seed,
            ),
        ),
        Workload(
            "one-hot",
            16384,
            Table(
                [
                    Column.integer(10, -100, 100),
                    Column.one_hot(4),
                    Column.one_hot(40),
                ],
                seed=seed,
            ),
        ),
        Workload(
            "sparse", 65536, Table([Column.normal(1024)], seed=seed, zero=0.99)
        ),
        Workload(
            "group-missing",
            65537,
            Table(
                [Column.normal(16), Column.boolean(8), Column.lognormal(8)],
                seed=seed,
                missing=0.25,
                group_missing=True,
            ),
        ),
        Workload("independent", 262144, Table([Column.normal(32)], seed=seed)),
        Workload(
            "correlated",
            262144,
            Table([Column.normal(32)], seed=seed, correlation=0.9),
        ),
        Workload(
            "repeated", 262144, Table([Column.normal(32)], seed=seed, repeat=8)
        ),
        Workload(
            "biased-prefix",
            262144,
            Table([Column.normal(32)], seed=seed, constant_prefix=16384),
        ),
    ]
