"""Central configuration for the NASA IMS Bearing RUL prediction pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ExperimentSpec:
    """Metadata and channel mapping for a NASA IMS experiment."""

    name: str
    readme_set_id: str
    raw_subdir: str
    expected_channels: int
    expected_samples: int
    sampling_rate_hz: int
    bearing_channels: dict[str, list[int]]
    documented_file_count: int
    documented_failures: dict[str, str]


EXPERIMENTS: dict[str, ExperimentSpec] = {
    "2nd_test": ExperimentSpec(
        name="2nd_test",
        readme_set_id="Set No. 2",
        raw_subdir="2nd_test",
        expected_channels=4,
        expected_samples=20480,
        sampling_rate_hz=20000,
        bearing_channels={
            "Bearing_1": [0],
            "Bearing_2": [1],
            "Bearing_3": [2],
            "Bearing_4": [3],
        },
        documented_file_count=984,
        documented_failures={"Bearing_1": "outer_race_failure"},
    ),
    "1st_test": ExperimentSpec(
        name="1st_test",
        readme_set_id="Set No. 1",
        raw_subdir="1st_test",
        expected_channels=8,
        expected_samples=20480,
        sampling_rate_hz=20000,
        bearing_channels={
            "Bearing_1": [0, 1],
            "Bearing_2": [2, 3],
            "Bearing_3": [4, 5],
            "Bearing_4": [6, 7],
        },
        documented_file_count=2156,
        documented_failures={
            "Bearing_3": "inner_race_defect",
            "Bearing_4": "roller_element_defect",
        },
    ),
    "4th_test": ExperimentSpec(
        name="4th_test",
        readme_set_id="Set No. 3 (extracted as 4th_test/txt from 3rd_test.rar)",
        raw_subdir="4th_test/txt",
        expected_channels=4,
        expected_samples=20480,
        sampling_rate_hz=20000,
        bearing_channels={
            "Bearing_1": [0],
            "Bearing_2": [1],
            "Bearing_3": [2],
            "Bearing_4": [3],
        },
        documented_file_count=4448,
        documented_failures={"Bearing_3": "outer_race_failure"},
    ),
}


@dataclass
class PathConfig:
    """Filesystem layout for dataset, models, evaluation, and results."""

    root: Path = PROJECT_ROOT
    dataset_dir: Path = field(init=False)
    raw_dir: Path = field(init=False)
    inspected_dir: Path = field(init=False)
    processed_dir: Path = field(init=False)
    features_dir: Path = field(init=False)
    manifests_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    max_artifacts_dir: Path = field(init=False)
    mojo_artifacts_dir: Path = field(init=False)
    exports_dir: Path = field(init=False)
    evaluation_dir: Path = field(init=False)
    results_dir: Path = field(init=False)
    plots_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)
    metrics_dir: Path = field(init=False)
    training_history_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.dataset_dir = self.root / "dataset"
        self.raw_dir = self.dataset_dir / "raw"
        self.inspected_dir = self.dataset_dir / "inspected"
        self.processed_dir = self.dataset_dir / "processed"
        self.features_dir = self.dataset_dir / "features"
        self.manifests_dir = self.dataset_dir / "manifests"

        self.models_dir = self.root / "Models"
        self.max_artifacts_dir = self.models_dir / "max_artifacts"
        self.mojo_artifacts_dir = self.models_dir / "mojo_artifacts"
        self.exports_dir = self.models_dir / "exports"

        self.evaluation_dir = self.root / "evaluation"
        self.results_dir = self.root / "results"
        self.plots_dir = self.results_dir / "plots"
        self.logs_dir = self.results_dir / "logs"
        self.metrics_dir = self.results_dir / "metrics"
        self.training_history_dir = self.results_dir / "training_history"

    def ensure_all(self) -> None:
        """Create required output directories if missing."""
        for p in (
            self.inspected_dir,
            self.processed_dir,
            self.features_dir,
            self.manifests_dir,
            self.models_dir,
            self.max_artifacts_dir,
            self.mojo_artifacts_dir,
            self.exports_dir,
            self.evaluation_dir / "bearing3",
            self.evaluation_dir / "bearing4",
            self.evaluation_dir / "reports",
            self.evaluation_dir / "comparison",
            self.plots_dir,
            self.logs_dir,
            self.metrics_dir,
            self.training_history_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class PipelineConfig:
    """Hyperparameters and scientific constants for training and evaluation."""

    seed: int = 42
    sampling_rate_hz: int = 20000
    expected_snapshot_length: int = 20480
    nominal_rpm: float = 2000.0
    kurtosis_convention: str = "excess"  # Fisher excess kurtosis (normal = 0.0)

    # Set 2 Bearing 1 chronological split fractions (ordered by timestamp, no shuffling across split)
    train_fraction: float = 0.80
    val_fraction: float = 0.20

    # Healthy baseline selection parameters (verified from Set 2 Bearing 1 feature stability)
    baseline_max_fraction: float = 0.55
    baseline_min_fraction: float = 0.20

    # Threshold configuration
    threshold_std_warning: float = 3.0
    threshold_std_critical: float = 6.0
    threshold_quantile_warning: float = 0.99
    threshold_quantile_critical: float = 0.999
    threshold_hysteresis_count: int = 3

    # Autoencoder defaults and search grid
    ae_latent_dims: tuple[int, ...] = (4, 6, 8)
    ae_hidden_dims: tuple[tuple[int, ...], ...] = ((32, 16), (64, 32))
    ae_learning_rates: tuple[float, ...] = (1e-3, 5e-4)
    ae_batch_size: int = 32
    ae_max_epochs: int = 120
    ae_patience: int = 15
    ae_weight_decay: float = 1e-4

    # GRU defaults and search grid
    gru_seq_lengths: tuple[int, ...] = (16, 24, 32)
    gru_hidden_dims: tuple[int, ...] = (32, 64)
    gru_num_layers: tuple[int, ...] = (1, 2)
    gru_dropouts: tuple[float, ...] = (0.1, 0.2)
    gru_learning_rates: tuple[float, ...] = (2e-3, 1e-3)
    gru_batch_sizes: tuple[int, ...] = (32,)
    gru_max_epochs: int = 120
    gru_patience: int = 18
    gru_weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    use_amp: bool = True

    # RUL target configuration
    rul_unit: str = "hours"
    evaluate_capped_rul_hours: tuple[float | None, ...] = (None, 100.0)

    # Multi-channel aggregation for 2-channel Set 1 evaluation bearings
    dual_channel_strategy: str = "rms_dominant_channel_per_snapshot_mean_features"

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to plain JSON-compatible dict."""
        return {
            "seed": self.seed,
            "sampling_rate_hz": self.sampling_rate_hz,
            "expected_snapshot_length": self.expected_snapshot_length,
            "nominal_rpm": self.nominal_rpm,
            "kurtosis_convention": self.kurtosis_convention,
            "train_fraction": self.train_fraction,
            "val_fraction": self.val_fraction,
            "baseline_max_fraction": self.baseline_max_fraction,
            "baseline_min_fraction": self.baseline_min_fraction,
            "threshold_std_warning": self.threshold_std_warning,
            "threshold_std_critical": self.threshold_std_critical,
            "threshold_quantile_warning": self.threshold_quantile_warning,
            "threshold_quantile_critical": self.threshold_quantile_critical,
            "threshold_hysteresis_count": self.threshold_hysteresis_count,
            "ae_latent_dims": list(self.ae_latent_dims),
            "ae_hidden_dims": [list(x) for x in self.ae_hidden_dims],
            "ae_learning_rates": list(self.ae_learning_rates),
            "ae_batch_size": self.ae_batch_size,
            "ae_max_epochs": self.ae_max_epochs,
            "ae_patience": self.ae_patience,
            "ae_weight_decay": self.ae_weight_decay,
            "gru_seq_lengths": list(self.gru_seq_lengths),
            "gru_hidden_dims": list(self.gru_hidden_dims),
            "gru_num_layers": list(self.gru_num_layers),
            "gru_dropouts": list(self.gru_dropouts),
            "gru_learning_rates": list(self.gru_learning_rates),
            "gru_batch_sizes": list(self.gru_batch_sizes),
            "gru_max_epochs": self.gru_max_epochs,
            "gru_patience": self.gru_patience,
            "gru_weight_decay": self.gru_weight_decay,
            "grad_clip_norm": self.grad_clip_norm,
            "use_amp": self.use_amp,
            "rul_unit": self.rul_unit,
            "evaluate_capped_rul_hours": list(self.evaluate_capped_rul_hours),
            "dual_channel_strategy": self.dual_channel_strategy,
        }
