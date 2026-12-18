"""Chunked CPU generation for ordinary and pinned host storage."""

from kindling import Sampler
from max.algorithm import parallelize


def fill_parallel[
    dtype: DType, //
](
    sampler: Sampler,
    dst: Span[mut=True, Scalar[dtype], _],
    workers: Int,
    *,
    offset: Int = 0,
) raises:
    """Fill a flat interval using at most workers synchronous CPU tasks.

    Give each task at least 32K elements to amortize dispatch. The caller
    retains storage and grants exclusive access for the duration of the call.
    """
    if workers < 1 or workers > 256:
        raise Error("Expected between 1 and 256 producer threads")
    var count = len(dst)
    if offset < 0 or (count and offset > Int.max - (count - 1)):
        raise Error("Invalid sample interval")
    var parts = min(workers, count // 32768)
    if parts < 2:
        sampler.fill(dst, offset=offset)
        return
    var width = count // parts
    var tail = count % parts
    var failures = List[UInt8](length=parts, fill=0)
    var status = failures.unsafe_ptr()

    def produce(i: Int) {imm}:
        var begin = i * width + min(i, tail)
        var end = begin + width + Int(i < tail)
        try:
            # Slices cover the caller's span exactly once. Both borrows
            # stay live until parallelize joins all workers.
            sampler.fill(dst[begin:end], offset=offset + begin)
        except:
            # Each worker owns a single in-bounds status byte.
            status.unsafe_offset(i)[] = 1

    parallelize(produce, parts, parts)
    for failed in failures:
        if failed:
            raise Error("Failed to fill sample interval")
