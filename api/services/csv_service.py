"""CSV upload parsing, validation, preview, and inference adapter."""

from __future__ import annotations

import csv
import io
from typing import Any

import numpy as np

from Training.inference_engine import predict_bearing_rul
from Training.model_loader import LoadedBearingRULBundle


def parse_and_validate_vibration_csv(
    file_bytes: bytes,
    filename: str,
    expected_snapshot_length: int = 20480,
    channel_index: int | None = None,
    sampling_rate: int = 20000,
) -> dict[str, Any]:
    """Parse uploaded vibration CSV and strictly validate structure, finiteness, and dimensions."""
    if not file_bytes or len(file_bytes.strip()) == 0:
        raise ValueError(f"Uploaded file {filename!r} is empty.")
    if sampling_rate <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}")

    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"File {filename!r} is not valid UTF-8 text: {exc}") from exc

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Uploaded file {filename!r} contains no non-empty rows.")

    # Detect delimiter (comma, tab, or whitespace)
    sample_line = lines[0]
    delimiter = "," if "," in sample_line else ("\t" if "\t" in sample_line else None)

    def _split_row(raw_line: str) -> list[str]:
        if delimiter is None:
            return raw_line.strip().split()
        return [cell.strip() for cell in next(csv.reader([raw_line], delimiter=delimiter))]

    first_tokens = _split_row(lines[0])
    if not first_tokens:
        raise ValueError("First row has zero columns.")

    # Detect optional header row if any token in row 0 is non-numeric
    has_header = False
    header_names: list[str] = []
    for tok in first_tokens:
        try:
            float(tok)
        except ValueError:
            has_header = True
            break

    data_lines = lines[1:] if has_header else lines
    if has_header:
        header_names = first_tokens
    else:
        header_names = [f"ch_{i + 1}" for i in range(len(first_tokens))]

    if not data_lines:
        raise ValueError("CSV contains only a header row and no measurement samples.")

    num_cols = len(first_tokens)
    rows: list[list[float]] = []
    for row_idx, raw_line in enumerate(data_lines, start=(2 if has_header else 1)):
        tokens = _split_row(raw_line)
        if len(tokens) != num_cols:
            raise ValueError(
                f"Inconsistent column count at line {row_idx}: expected {num_cols}, got {len(tokens)}."
            )
        parsed_row: list[float] = []
        for col_idx, tok in enumerate(tokens):
            if tok == "" or tok.lower() in {"na", "nan", "null", "none"}:
                raise ValueError(
                    f"Missing or NaN value at line {row_idx}, column {col_idx + 1} ({tok!r})."
                )
            try:
                val = float(tok)
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric value {tok!r} at line {row_idx}, column {col_idx + 1}."
                ) from exc
            if not np.isfinite(val):
                raise ValueError(
                    f"Non-finite value ({val}) at line {row_idx}, column {col_idx + 1}."
                )
            parsed_row.append(val)
        rows.append(parsed_row)

    matrix = np.asarray(rows, dtype=np.float64)
    total_rows = int(matrix.shape[0])

    # Determine whether input represents:
    # (A) Multi-snapshot wide format: each column is a chronological snapshot of length 20,480
    # (B) Multi-snapshot long stacked format: total_rows is a multiple of 20,480 (e.g. N * 20,480)
    # (C) Single snapshot of length 20,480 with 1 or more selectable sensor channels
    if total_rows == expected_snapshot_length:
        if num_cols == 1:
            mode_detected = "single_snapshot_1ch"
            snapshots = matrix[:, 0][np.newaxis, :]
            selected_col = 0
        elif channel_index is not None:
            if channel_index < 0 or channel_index >= num_cols:
                raise ValueError(
                    f"channel_index {channel_index} out of range for {num_cols} column(s)."
                )
            mode_detected = "single_snapshot_selected_channel"
            snapshots = matrix[:, channel_index][np.newaxis, :]
            selected_col = channel_index
        else:
            # Ambiguous multi-column 20,480 rows: treat columns as chronological snapshots only if > 2 cols
            # unless user selects a specific channel. Expose preview & require explicit choice if needed.
            mode_detected = "multi_column_20480"
            snapshots = matrix.T  # (num_cols, 20480) chronological snapshots
            selected_col = None
    elif total_rows > expected_snapshot_length and total_rows % expected_snapshot_length == 0:
        num_snaps = total_rows // expected_snapshot_length
        col = 0 if channel_index is None else channel_index
        if col < 0 or col >= num_cols:
            raise ValueError(f"channel_index {col} out of range for {num_cols} column(s).")
        mode_detected = "stacked_chronological_snapshots"
        snapshots = matrix[:, col].reshape(num_snaps, expected_snapshot_length)
        selected_col = col
    else:
        raise ValueError(
            f"Invalid snapshot length: got {total_rows} data rows. Expected {expected_snapshot_length} "
            f"(single snapshot) or an exact multiple of {expected_snapshot_length} (chronological sequence)."
        )

    preview_rows = matrix[: min(10, total_rows), : min(8, num_cols)].tolist()
    return {
        "filename": filename,
        "has_header": has_header,
        "columns": header_names,
        "num_columns": num_cols,
        "total_rows": total_rows,
        "detected_layout": mode_detected,
        "num_snapshots": int(snapshots.shape[0]),
        "samples_per_snapshot": int(snapshots.shape[1]),
        "selected_channel_index": selected_col,
        "sampling_rate_hz": int(sampling_rate),
        "timestamps_supplied": False,
        "preview_rows": preview_rows,
        "snapshots_array": snapshots,
    }


def run_csv_inference(
    parsed_csv: dict[str, Any],
    bundle: LoadedBearingRULBundle,
    bearing_id: str = "CSV_Uploaded_Bearing",
    nominal_rpm: float = 2000.0,
    threshold_mode: str = "automatic",
    manual_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Pass validated CSV vibration array directly into Training.inference_engine.predict_bearing_rul."""
    snapshots: np.ndarray = parsed_csv["snapshots_array"]
    sampling_rate = int(parsed_csv["sampling_rate_hz"])

    # Run predict_bearing_rul on the validated chronological sequence
    result = predict_bearing_rul(
        raw_signal=snapshots,
        sampling_rate=sampling_rate,
        bearing_metadata={
            "bearing_id": bearing_id,
            "source": "csv_upload",
            "filename": parsed_csv["filename"],
            "nominal_rpm": float(nominal_rpm),
            "timestamps_supplied": False,
        },
        threshold_mode=threshold_mode,
        manual_thresholds=manual_thresholds,
        bundle=bundle,
    )
    return {
        "source": "csv_upload",
        "filename": parsed_csv["filename"],
        "detected_layout": parsed_csv["detected_layout"],
        "num_snapshots": parsed_csv["num_snapshots"],
        "samples_per_snapshot": parsed_csv["samples_per_snapshot"],
        "sampling_rate_hz": sampling_rate,
        "timestamps_note": "No acquisition timestamps supplied in CSV; chronological row/column order preserved.",
        "inference": result,
    }
