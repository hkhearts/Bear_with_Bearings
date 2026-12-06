"""Unit tests for raw file parsing, timestamp ordering, and bearing channel selection."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from Training.data_loader import (
    extract_bearing_channels,
    list_snapshot_records,
    load_snapshot_matrix,
)
from Training.timestamp_parser import compute_interval_statistics, parse_ims_timestamp


def test_parse_ims_timestamp_valid_and_invalid() -> None:
    ts = parse_ims_timestamp("2004.02.12.10.32.39")
    assert ts == datetime(2004, 2, 12, 10, 32, 39)
    with pytest.raises(ValueError):
        parse_ims_timestamp("2004.02.12.10.32.39:Zone.Identifier")


def test_chronological_ordering_and_ignored_files(tmp_path: Path) -> None:
    exp_dir = tmp_path / "2nd_test"
    exp_dir.mkdir(parents=True)
    for fname in ("2004.02.12.10.42.39", "2004.02.12.10.32.39", "notes.txt"):
        (exp_dir / fname).write_text("0.1\t0.2\t0.3\t0.4\n", encoding="utf-8")

    records, ignored = list_snapshot_records("2nd_test", raw_dir=tmp_path)
    assert [r.filename for r in records] == ["2004.02.12.10.32.39", "2004.02.12.10.42.39"]
    assert [p.name for p in ignored] == ["notes.txt"]


def test_channel_extraction_and_mismatch(tmp_path: Path) -> None:
    fpath = tmp_path / "2003.10.22.12.06.24"
    arr = np.arange(80, dtype=np.float64).reshape(10, 8)
    np.savetxt(fpath, arr, delimiter="\t")

    loaded = load_snapshot_matrix(fpath, expected_channels=8)
    assert loaded.shape == (10, 8)

    b3 = extract_bearing_channels(loaded, [4, 5])
    assert b3.shape == (10, 2)
    np.testing.assert_allclose(b3, arr[:, [4, 5]])

    with pytest.raises(IndexError):
        extract_bearing_channels(loaded, [8])

    with pytest.raises(ValueError):
        load_snapshot_matrix(fpath, expected_channels=4)


def test_interval_statistics_preserves_gaps() -> None:
    ts = [
        datetime(2003, 10, 22, 12, 0, 0),
        datetime(2003, 10, 22, 12, 10, 0),
        datetime(2003, 10, 22, 15, 10, 0),
    ]
    stats = compute_interval_statistics(ts)
    assert stats["large_gap_count_gt_1h"] == 1
    assert stats["max_delta_seconds"] == 10800.0
