from kindling import Column, Table, shuffle_rows


def main() raises:
    var table = Table(
        [
            Column.normal(2),
            Column.integer(1, 1, 5),
            Column.boolean(),
            Column.one_hot(4),
        ],
        seed=42,
    )
    var batch = List(length=3 * table.width(), fill=Float32(0))
    for start in range(0, 9, 3):
        table.fill(Span(batch), start=start)
        print(batch)
    shuffle_rows(Span(batch), table.width(), 42)
