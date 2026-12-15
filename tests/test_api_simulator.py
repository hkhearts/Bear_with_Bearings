"""Integration tests for BEARING LAB FastAPI backend, replay state machine, CSV validation, and WebSockets."""

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


def test_status_datasets_and_diagnostics(client: TestClient) -> None:
    resp = client.get("/api/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["backend_connected"] is True
    assert data["model_bundle_loaded"] is True
    assert data["sequence_length"] == 32
    assert data["thresholds"]["warning_rms"] > 0

    ds = client.get("/api/datasets").json()
    assert ds["dataset_ok"] is True
    ids = [item["id"] for item in ds["selectable_experiments"]]
    assert ids == ["set2_bearing1", "set1_bearing3", "set1_bearing4"]

    diag = client.get("/api/diagnostics").json()
    assert "torch_version" in diag
    assert "max_mojo_compatibility" in diag


def test_replay_warmup_seeking_and_emergency_stop(client: TestClient) -> None:
    init_resp = client.post(
        "/api/experiments/init",
        json={
            "experiment_name": "2nd_test",
            "bearing_name": "Bearing_1",
            "start_index": 0,
            "end_index": 120,
            "playback_speed": 10.0,
        },
    )
    assert init_resp.status_code == 200
    sess = init_resp.json()
    sid = sess["session_id"]
    assert sess["state"] == "IDLE"
    assert sess["processed_count"] == 1
    assert sess["warmup_remaining"] == 31
    assert sess["latest_snapshot"]["inference"]["rul_available"] is False

    # Step next chronologically
    step_resp = client.post(f"/api/experiments/{sid}/control", json={"action": "next"})
    assert step_resp.status_code == 200
    step_data = step_resp.json()
    assert step_data["current_index"] == 1
    assert step_data["processed_count"] == 2
    assert step_data["warmup_remaining"] == 30

    # Seek to index 40 -> rebuilds 32+ chronological snapshots and enables GRU RUL
    seek_resp = client.post(
        f"/api/experiments/{sid}/control", json={"action": "seek", "seek_index": 40}
    )
    assert seek_resp.status_code == 200
    seek_data = seek_resp.json()
    assert seek_data["current_index"] == 40
    assert seek_data["warmup_remaining"] == 0
    assert seek_data["latest_snapshot"]["inference"]["rul_available"] is True
    assert np.isfinite(seek_data["latest_snapshot"]["inference"]["predicted_rul_hours"])

    # WebSocket initial sync returns authoritative state without duplicating inference
    with client.websocket_connect(f"/ws/simulation/{sid}") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "initial_sync"
        assert msg["session"]["current_index"] == 40

    # Emergency stop locks session until reset
    estop = client.post(f"/api/experiments/{sid}/control", json={"action": "emergency_stop"})
    assert estop.status_code == 200
    assert estop.json()["state"] == "EMERGENCY_STOP"
    blocked = client.post(f"/api/experiments/{sid}/control", json={"action": "start"})
    assert blocked.status_code == 409

    # Reset restores initial state cleanly
    rst = client.post(f"/api/experiments/{sid}/control", json={"action": "reset"})
    assert rst.status_code == 200
    assert rst.json()["state"] == "IDLE"
    assert rst.json()["current_index"] == 0

    # Clean up
    client.delete(f"/api/experiments/{sid}")


def test_csv_validation_and_inference(client: TestClient) -> None:
    # Malformed empty CSV -> 422
    bad_empty = client.post(
        "/api/inference/csv/preview",
        files={"file": ("empty.csv", b"", "text/csv")},
        data={"sampling_rate": "20000"},
    )
    assert bad_empty.status_code == 422

    # NaN CSV -> 422
    nan_rows = "\n".join(["0.01"] * 20479 + ["NaN"])
    bad_nan = client.post(
        "/api/inference/csv/preview",
        files={"file": ("nan.csv", nan_rows.encode("utf-8"), "text/csv")},
        data={"sampling_rate": "20000"},
    )
    assert bad_nan.status_code == 422

    # Valid single-snapshot 20480-row CSV -> preview & run (RUL unavailable because 1 snapshot < 32)
    rng = np.random.default_rng(7)
    vals = rng.normal(0.0, 0.08, size=20480)
    csv_bytes = "\n".join(f"{v:.6f}" for v in vals).encode("utf-8")

    prev = client.post(
        "/api/inference/csv/preview",
        files={"file": ("snap.csv", csv_bytes, "text/csv")},
        data={"sampling_rate": "20000"},
    )
    assert prev.status_code == 200
    assert prev.json()["num_snapshots"] == 1
    assert prev.json()["samples_per_snapshot"] == 20480

    run = client.post(
        "/api/inference/csv/run",
        files={"file": ("snap.csv", csv_bytes, "text/csv")},
        data={"sampling_rate": "20000", "bearing_id": "Test_CSV"},
    )
    assert run.status_code == 200
    inf = run.json()["inference"]
    assert inf["rul_available"] is False
    assert 0.0 <= inf["health_index"] <= 100.0


def test_synthetic_stress_labeled_separately(client: TestClient) -> None:
    resp = client.post(
        "/api/inference/whatif/synthetic-stress",
        json={
            "experiment_name": "2nd_test",
            "bearing_name": "Bearing_1",
            "snapshot_index": 10,
            "amplitude_multiplier": 3.5,
            "impulse_amplitude": 0.4,
            "noise_std": 0.02,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["is_synthetic"] is True
    assert "SYNTHETIC" in payload["warning_banner"]
    assert payload["inference"]["rms"] > 0.2


def test_cloud_feature_fallback_without_raw_dataset(tmp_path) -> None:
    """When 7.1GB raw NASA data is absent on cloud hosts, replay runs cleanly on verified feature CSVs."""
    from backend.schemas.lab_schemas import ExperimentInitRequest
    from backend.services.lab_service import LabService
    from backend.simulator.replay_engine import SimulationSession

    cloud_lab = LabService(device="cpu")
    cloud_lab.paths.raw_dir = tmp_path / "missing_raw"
    cloud_lab.initialize()

    records, mode = cloud_lab.get_records_for_bearing("2nd_test", "Bearing_1")
    assert mode == "PRE_EXTRACTED_FEATURES_CLOUD"
    assert len(records) == 984

    sess = SimulationSession(
        "cloud-test",
        ExperimentInitRequest(experiment_name="2nd_test", bearing_name="Bearing_1"),
        cloud_lab,
    )
    snap0 = sess._compute_snapshot(0, include_visuals=True)
    assert snap0["data_source_mode"] == "PRE_EXTRACTED_FEATURES_CLOUD"
    assert len(snap0["signals"]["waveform"]["time_ms"]) == 600
    assert len(snap0["signals"]["fft_spectrum"]["magnitudes"]) > 100
    assert len(snap0["signals"]["envelope_spectrum"]["magnitudes"]) > 100
    assert len(snap0["signals"]["spectral_kurtosis"]["sk_values"]) > 50
    assert snap0["inference"]["rul_available"] is False

    import asyncio

    asyncio.run(sess.seek(35))
    snap35 = sess.latest_snapshot_payload
    assert snap35 is not None
    assert snap35["inference"]["rul_available"] is True
    assert snap35["inference"]["predicted_rul_hours"] is not None
