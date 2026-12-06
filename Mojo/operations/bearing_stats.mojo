"""Custom Mojo operators for bearing vibration statistics, window RMS, and feature scaling."""

from extensibility import register, InputTensor, OutputTensor
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_gpu
from max.gpu import global_idx
from std.math import abs, max, min, sqrt


def _time_stats_gpu_kernel(
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    in_ptr: UnsafePointer[Float32, MutAnyOrigin],
    b_cnt: Int64,
    n_cnt: Int64,
):
    """GPU kernel computing 11 time-domain vibration statistics per snapshot row.

    Output columns per row:
      0: rms, 1: mean, 2: std, 3: variance, 4: min, 5: max,
      6: abs_peak, 7: peak_to_peak, 8: skewness, 9: kurtosis (excess), 10: crest_factor
    """
    var row = Int64(global_idx.x)
    if row >= b_cnt:
        return

    var n = Int(n_cnt)
    var base = Int(row * n_cnt)
    var inv_n = 1.0 / Float64(n)

    var sum_x: Float64 = 0.0
    var sum_sq: Float64 = 0.0
    var first_val = Float64(in_ptr[base])
    var min_v: Float64 = first_val
    var max_v: Float64 = first_val

    for j in range(n):
        var v = Float64(in_ptr[base + j])
        sum_x += v
        sum_sq += v * v
        if v < min_v:
            min_v = v
        if v > max_v:
            max_v = v

    var mean_v = sum_x * inv_n
    var rms_v = sqrt(sum_sq * inv_n)
    var abs_peak = max(abs(min_v), abs(max_v))
    var p2p = max_v - min_v

    var m2: Float64 = 0.0
    var m3: Float64 = 0.0
    var m4: Float64 = 0.0
    for j in range(n):
        var d = Float64(in_ptr[base + j]) - mean_v
        var d2 = d * d
        m2 += d2
        m3 += d2 * d
        m4 += d2 * d2

    var var_v = m2 * inv_n
    var std_v = sqrt(var_v)
    var skew_v: Float64 = 0.0
    var kurt_v: Float64 = 0.0
    if std_v > 1e-12 and n >= 4:
        skew_v = (m3 * inv_n) / (std_v * std_v * std_v)
        kurt_v = ((m4 * inv_n) / (var_v * var_v)) - 3.0

    var cf_v: Float64 = 0.0
    if rms_v > 1e-12:
        cf_v = abs_peak / rms_v

    var out_base = Int(row) * 11
    out_ptr[out_base + 0] = Float32(rms_v)
    out_ptr[out_base + 1] = Float32(mean_v)
    out_ptr[out_base + 2] = Float32(std_v)
    out_ptr[out_base + 3] = Float32(var_v)
    out_ptr[out_base + 4] = Float32(min_v)
    out_ptr[out_base + 5] = Float32(max_v)
    out_ptr[out_base + 6] = Float32(abs_peak)
    out_ptr[out_base + 7] = Float32(p2p)
    out_ptr[out_base + 8] = Float32(skew_v)
    out_ptr[out_base + 9] = Float32(kurt_v)
    out_ptr[out_base + 10] = Float32(cf_v)


@register("bearing_time_stats")
struct BearingTimeStats:
    """Compute 11 time-domain vibration features (including Fisher excess kurtosis) for (B, N)."""

    @staticmethod
    def execute[
        target: StaticString,
    ](
        output: OutputTensor[dtype = DType.float32, rank=2, static_spec=_],
        x: InputTensor[dtype = DType.float32, rank=2, static_spec=_],
        ctx: DeviceContext,
    ) raises:
        var batch = x.dim_size(0)
        var n = x.dim_size(1)
        if n <= 0:
            raise Error("bearing_time_stats requires N > 0")

        comptime if is_gpu[target]():
            ctx.enqueue_function[_time_stats_gpu_kernel](
                output.unsafe_ptr(),
                x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                Int64(batch),
                Int64(n),
                grid_dim=batch,
                block_dim=1,
            )
        else:
            var inv_n = 1.0 / Float64(n)
            for b in range(batch):
                var sum_x: Float64 = 0.0
                var sum_sq: Float64 = 0.0
                var min_v = Float64(x[b, 0])
                var max_v = min_v
                for j in range(n):
                    var v = Float64(x[b, j])
                    sum_x += v
                    sum_sq += v * v
                    if v < min_v:
                        min_v = v
                    if v > max_v:
                        max_v = v

                var mean_v = sum_x * inv_n
                var rms_v = sqrt(sum_sq * inv_n)
                var abs_peak = max(abs(min_v), abs(max_v))
                var p2p = max_v - min_v

                var m2: Float64 = 0.0
                var m3: Float64 = 0.0
                var m4: Float64 = 0.0
                for j in range(n):
                    var d = Float64(x[b, j]) - mean_v
                    var d2 = d * d
                    m2 += d2
                    m3 += d2 * d
                    m4 += d2 * d2

                var var_v = m2 * inv_n
                var std_v = sqrt(var_v)
                var skew_v: Float64 = 0.0
                var kurt_v: Float64 = 0.0
                if std_v > 1e-12 and n >= 4:
                    skew_v = (m3 * inv_n) / (std_v * std_v * std_v)
                    kurt_v = ((m4 * inv_n) / (var_v * var_v)) - 3.0

                var cf_v: Float64 = 0.0
                if rms_v > 1e-12:
                    cf_v = abs_peak / rms_v

                output[b, 0] = Float32(rms_v)
                output[b, 1] = Float32(mean_v)
                output[b, 2] = Float32(std_v)
                output[b, 3] = Float32(var_v)
                output[b, 4] = Float32(min_v)
                output[b, 5] = Float32(max_v)
                output[b, 6] = Float32(abs_peak)
                output[b, 7] = Float32(p2p)
                output[b, 8] = Float32(skew_v)
                output[b, 9] = Float32(kurt_v)
                output[b, 10] = Float32(cf_v)


def _window_rms_gpu_kernel(
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    in_ptr: UnsafePointer[Float32, MutAnyOrigin],
    b_cnt: Int64,
    n_cnt: Int64,
    w_cnt: Int64,
    win_len: Int64,
):
    """GPU kernel computing non-overlapping window RMS reductions."""
    var row = Int64(global_idx.x)
    var win_idx = Int64(global_idx.y)
    if row >= b_cnt or win_idx >= w_cnt:
        return

    var base = Int(row * n_cnt + win_idx * win_len)
    var wlen = Int(win_len)
    var acc: Float64 = 0.0
    for j in range(wlen):
        var v = Float64(in_ptr[base + j])
        acc += v * v
    out_ptr[Int(row * w_cnt + win_idx)] = Float32(sqrt(acc / Float64(wlen)))


@register("bearing_window_rms")
struct BearingWindowRms:
    """Compute non-overlapping sub-window RMS across (B, N) into output (B, num_windows)."""

    @staticmethod
    def execute[
        target: StaticString,
    ](
        output: OutputTensor[dtype = DType.float32, rank=2, static_spec=_],
        x: InputTensor[dtype = DType.float32, rank=2, static_spec=_],
        ctx: DeviceContext,
    ) raises:
        var batch = x.dim_size(0)
        var n = x.dim_size(1)
        var num_win = output.dim_size(1)
        var win_len = n // num_win
        if win_len <= 0:
            raise Error("Invalid window count for input length")

        comptime if is_gpu[target]():
            ctx.enqueue_function[_window_rms_gpu_kernel](
                output.unsafe_ptr(),
                x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                Int64(batch),
                Int64(n),
                Int64(num_win),
                Int64(win_len),
                grid_dim=(batch, num_win),
                block_dim=1,
            )
        else:
            for b in range(batch):
                for w in range(num_win):
                    var start = w * win_len
                    var acc: Float64 = 0.0
                    for j in range(win_len):
                        var v = Float64(x[b, start + j])
                        acc += v * v
                    output[b, w] = Float32(sqrt(acc / Float64(win_len)))


def _zscore_gpu_kernel(
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    in_ptr: UnsafePointer[Float32, MutAnyOrigin],
    center_ptr: UnsafePointer[Float32, MutAnyOrigin],
    scale_ptr: UnsafePointer[Float32, MutAnyOrigin],
    b_cnt: Int64,
    d_cnt: Int64,
):
    var idx = Int64(global_idx.x)
    var total = b_cnt * d_cnt
    if idx >= total:
        return
    var col = Int(idx % d_cnt)
    var s = scale_ptr[col]
    if abs(s) < 1e-12:
        s = 1.0
    out_ptr[Int(idx)] = (in_ptr[Int(idx)] - center_ptr[col]) / s


@register("bearing_zscore_norm")
struct BearingZScoreNorm:
    """Normalize (B, D) feature matrix using fitted center and scale vectors."""

    @staticmethod
    def execute[
        target: StaticString,
    ](
        output: OutputTensor[dtype = DType.float32, rank=2, static_spec=_],
        x: InputTensor[dtype = DType.float32, rank=2, static_spec=_],
        center: InputTensor[dtype = DType.float32, rank=1, static_spec=_],
        scale: InputTensor[dtype = DType.float32, rank=1, static_spec=_],
        ctx: DeviceContext,
    ) raises:
        var batch = x.dim_size(0)
        var dim = x.dim_size(1)
        comptime if is_gpu[target]():
            var total = batch * dim
            var block = 256
            var grid = (total + block - 1) // block
            ctx.enqueue_function[_zscore_gpu_kernel](
                output.unsafe_ptr(),
                x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                center.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                scale.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                Int64(batch),
                Int64(dim),
                grid_dim=grid,
                block_dim=block,
            )
        else:
            for b in range(batch):
                for j in range(dim):
                    var s = scale[j]
                    if abs(s) < 1e-12:
                        s = 1.0
                    output[b, j] = (x[b, j] - center[j]) / s
