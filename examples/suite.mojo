"""Stream the complete suite through bounded scratch storage."""
from kindling import suite
from std.math import isnan


def main() raises:
    for workload in suite():
        var width = workload.table.width()
        var chunk = min(workload.rows, 1024)
        var storage = List(length=chunk * width, fill=Float32(0))
        var missing = 0
        for start in range(0, workload.rows, chunk):
            var rows = min(chunk, workload.rows - start)
            var data = Span(storage)[: rows * width]
            workload.table.fill(data, start=start)
            for x in data:
                missing += Int(isnan(x))
        print(workload.name, workload.rows, "x", width, "missing", missing)
