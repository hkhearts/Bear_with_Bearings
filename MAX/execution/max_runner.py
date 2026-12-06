"""Load and run MAX Graph executables for bearing Autoencoder and GRU models."""

from __future__ import annotations

import max.driver as md
import max.engine as me
import numpy as np

from MAX.model_compilation.compile_models import (
    build_autoencoder_max_graph,
    build_gru_step_max_graph,
    execute_gru_sequence_max,
)
from Training.health_index import BearingAutoencoder
from Training.train_gru import BearingRULGRU


class MAXBearingRunner:
    """Portable MAX Engine execution backend supporting CPU and GPU Accelerator."""

    def __init__(
        self,
        ae_model: BearingAutoencoder,
        gru_model: BearingRULGRU,
        seq_length: int,
        prefer_gpu: bool = True,
    ) -> None:
        acc_count = int(md.accelerator_count())
        if prefer_gpu and acc_count > 0:
            self.device: md.Device = md.Accelerator()
            self.device_label = "max_gpu"
        else:
            self.device = md.CPU()
            self.device_label = "max_cpu"

        self.num_layers = int(gru_model.num_layers)
        self.hidden_dim = int(gru_model.hidden_dim)
        self.seq_length = int(seq_length)

        self.session = me.InferenceSession(devices=[self.device])
        ae_graph = build_autoencoder_max_graph(ae_model.eval().cpu(), self.device)
        gru_graph = build_gru_step_max_graph(gru_model.eval().cpu(), self.device)
        self.ae_exec = self.session.load(ae_graph)
        self.gru_exec = self.session.load(gru_graph)

    def run_autoencoder_mse(self, scaled_features: np.ndarray) -> np.ndarray:
        """Execute Autoencoder reconstruction error on MAX Engine."""
        arr = np.ascontiguousarray(scaled_features.astype(np.float32))
        buf = md.Buffer.from_numpy(arr).to(self.device)
        _, mse_buf = self.ae_exec.execute(buf)
        return mse_buf.to_numpy().astype(np.float64)

    def run_gru_rul(self, scaled_sequences: np.ndarray) -> np.ndarray:
        """Execute GRU RUL regression on MAX Engine."""
        arr = np.ascontiguousarray(scaled_sequences.astype(np.float32))
        return execute_gru_sequence_max(
            self.gru_exec,
            arr,
            num_layers=self.num_layers,
            hidden_dim=self.hidden_dim,
            dev=self.device,
        )
