"""SIMD-accelerated CPU helper kernels for vibration statistical feature extraction."""

from std.math import sqrt
from std.sys.info import simd_width_of


def simd_sum_and_sumsq(
    ptr: UnsafePointer[Float32, MutAnyOrigin],
    n: Int,
) -> Tuple[Float64, Float64]:
    """Compute (sum, sum_of_squares) with SIMD vectorization and Float64 accumulation."""
    comptime width = simd_width_of[DType.float32]()
    var sum_vec = SIMD[DType.float64, width](0.0)
    var sq_vec = SIMD[DType.float64, width](0.0)
    var i = 0
    while i + width <= n:
        var v = ptr.load[width=width](i).cast[DType.float64]()
        sum_vec += v
        sq_vec += v * v
        i += width

    var total_sum: Float64 = sum_vec.reduce_add()
    var total_sq: Float64 = sq_vec.reduce_add()
    while i < n:
        var v = Float64(ptr[i])
        total_sum += v
        total_sq += v * v
        i += 1
    return (total_sum, total_sq)
