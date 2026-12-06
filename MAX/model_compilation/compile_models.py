"""Compile trained PyTorch Autoencoder and GRU Step Cell into native MAX Graph executables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import max.driver as md
from max.dtype import DType
import max.engine as me
import max.graph as mg
import max.graph.ops as ops
import numpy as np
import torch

from Training.health_index import BearingAutoencoder
from Training.train_gru import BearingRULGRU


def _const(arr: np.ndarray, dev_ref: mg.DeviceRef) -> mg.TensorValue:
    return ops.constant(np.ascontiguousarray(arr.astype(np.float32)), DType.float32, dev_ref)


def _linear(x: mg.TensorValue, weight: np.ndarray, bias: np.ndarray, dev_ref: mg.DeviceRef) -> mg.TensorValue:
    # Avoid MAX 26.7 GPU matmul N=1 stride issue by using dot-product reduction for 1-output heads
    if weight.shape[0] == 1:
        return ops.sum(x * _const(weight[0], dev_ref), axis=1) + _const(bias, dev_ref)
    return ops.matmul(x, _const(weight.T, dev_ref)) + _const(bias, dev_ref)


def _layer_norm(
    x: mg.TensorValue,
    gamma: np.ndarray,
    beta: np.ndarray,
    dev_ref: mg.DeviceRef,
    eps: float = 1e-5,
) -> mg.TensorValue:
    return ops.layer_norm(x, _const(gamma, dev_ref), _const(beta, dev_ref), eps)


def _softplus(x: mg.TensorValue, dev_ref: mg.DeviceRef) -> mg.TensorValue:
    one = _const(np.array(1.0, dtype=np.float32), dev_ref)
    return ops.relu(x) + ops.log(one + ops.exp(-ops.abs(x)))


def build_autoencoder_max_graph(
    ae_model: BearingAutoencoder,
    dev: md.Device,
) -> mg.Graph:
    """Build a MAX Graph executing BearingAutoencoder reconstruction and per-sample MSE."""
    state = {k: v.detach().cpu().numpy() for k, v in ae_model.state_dict().items()}
    arch = ae_model.get_arch_config()
    input_dim = int(arch["input_dim"])
    dev_ref = mg.DeviceRef.from_device(dev)

    def _extract_sequential_ops(seq: torch.nn.Sequential, prefix: str) -> list[tuple[str, dict[str, np.ndarray]]]:
        ops_list: list[tuple[str, dict[str, np.ndarray]]] = []
        for idx, mod in enumerate(seq):
            key = f"{prefix}.{idx}"
            if isinstance(mod, torch.nn.Linear):
                ops_list.append(("linear", {"w": state[f"{key}.weight"], "b": state[f"{key}.bias"]}))
            elif isinstance(mod, torch.nn.LayerNorm):
                ops_list.append(("layernorm", {"w": state[f"{key}.weight"], "b": state[f"{key}.bias"]}))
            elif isinstance(mod, torch.nn.SiLU):
                ops_list.append(("silu", {}))
        return ops_list

    enc_ops = _extract_sequential_ops(ae_model.encoder, "encoder")
    dec_ops = _extract_sequential_ops(ae_model.decoder, "decoder")

    def forward(x: mg.TensorValue) -> tuple[mg.TensorValue, mg.TensorValue]:
        h = x
        for op_type, params in enc_ops + dec_ops:
            if op_type == "linear":
                h = _linear(h, params["w"], params["b"], dev_ref)
            elif op_type == "layernorm":
                h = _layer_norm(h, params["w"], params["b"], dev_ref)
            elif op_type == "silu":
                h = ops.silu(h)
        diff = h - x
        mse = ops.squeeze(ops.mean(diff * diff, axis=1), axis=1)
        return h, mse

    return mg.Graph(
        "bearing_autoencoder_max",
        forward=forward,
        input_types=[mg.TensorType(DType.float32, ("batch", input_dim), dev_ref)],
    )


def build_gru_step_max_graph(
    gru_model: BearingRULGRU,
    dev: md.Device,
) -> mg.Graph:
    """Build a compact single-step GRU + regression head MAX Graph.

    Inputs:
      x_step: (batch, input_dim)
      h_prev_0, ..., h_prev_{L-1}: each (batch, hidden_dim)
    Outputs:
      pred_rul: (batch,)
      h_next_0, ..., h_next_{L-1}: each (batch, hidden_dim)
    """
    state = {k: v.detach().cpu().numpy() for k, v in gru_model.state_dict().items()}
    arch = gru_model.get_arch_config()
    input_dim = int(arch["input_dim"])
    hidden_dim = int(arch["hidden_dim"])
    num_layers = int(arch["num_layers"])
    dev_ref = mg.DeviceRef.from_device(dev)

    head_ops: list[tuple[str, dict[str, np.ndarray]]] = []
    for idx, mod in enumerate(gru_model.head):
        key = f"head.{idx}"
        if isinstance(mod, torch.nn.Linear):
            head_ops.append(("linear", {"w": state[f"{key}.weight"], "b": state[f"{key}.bias"]}))
        elif isinstance(mod, torch.nn.LayerNorm):
            head_ops.append(("layernorm", {"w": state[f"{key}.weight"], "b": state[f"{key}.bias"]}))
        elif isinstance(mod, torch.nn.SiLU):
            head_ops.append(("silu", {}))
        elif isinstance(mod, torch.nn.ReLU):
            head_ops.append(("relu", {}))
        elif isinstance(mod, torch.nn.Softplus):
            head_ops.append(("softplus", {}))

    has_input_norm = "input_norm.weight" in state

    def forward(*inputs: mg.TensorValue) -> tuple[mg.TensorValue, ...]:
        x_step = inputs[0]
        h_prev_list = list(inputs[1:])
        xt = (
            _layer_norm(x_step, state["input_norm.weight"], state["input_norm.bias"], dev_ref)
            if has_input_norm
            else x_step
        )
        one_c = _const(np.array(1.0, dtype=np.float32), dev_ref)
        next_states: list[mg.TensorValue] = []

        for layer_idx in range(num_layers):
            h_prev = h_prev_list[layer_idx]
            w_ih = state[f"gru.weight_ih_l{layer_idx}"]
            w_hh = state[f"gru.weight_hh_l{layer_idx}"]
            b_ih = state[f"gru.bias_ih_l{layer_idx}"]
            b_hh = state[f"gru.bias_hh_l{layer_idx}"]

            w_ir, w_iz, w_in = np.split(w_ih, 3, axis=0)
            w_hr, w_hz, w_hn = np.split(w_hh, 3, axis=0)
            b_ir, b_iz, b_in = np.split(b_ih, 3, axis=0)
            b_hr, b_hz, b_hn = np.split(b_hh, 3, axis=0)

            r_t = ops.sigmoid(
                _linear(xt, w_ir, b_ir, dev_ref) + _linear(h_prev, w_hr, b_hr, dev_ref)
            )
            z_t = ops.sigmoid(
                _linear(xt, w_iz, b_iz, dev_ref) + _linear(h_prev, w_hz, b_hz, dev_ref)
            )
            n_t = ops.tanh(
                _linear(xt, w_in, b_in, dev_ref) + r_t * _linear(h_prev, w_hn, b_hn, dev_ref)
            )
            h_t = (one_c - z_t) * n_t + z_t * h_prev
            next_states.append(h_t)
            xt = h_t

        out = xt
        for op_type, params in head_ops:
            if op_type == "linear":
                out = _linear(out, params["w"], params["b"], dev_ref)
            elif op_type == "layernorm":
                out = _layer_norm(out, params["w"], params["b"], dev_ref)
            elif op_type == "silu":
                out = ops.silu(out)
            elif op_type == "relu":
                out = ops.relu(out)
            elif op_type == "softplus":
                out = _softplus(out, dev_ref)
        return (ops.squeeze(out, axis=1), *next_states)

    input_types = [mg.TensorType(DType.float32, ("batch", input_dim), dev_ref)] + [
        mg.TensorType(DType.float32, ("batch", hidden_dim), dev_ref) for _ in range(num_layers)
    ]
    return mg.Graph(
        "bearing_gru_step_max",
        forward=forward,
        input_types=input_types,
    )


def execute_gru_sequence_max(
    gru_step_exec: me.Model,
    x_seq: np.ndarray,
    num_layers: int,
    hidden_dim: int,
    dev: md.Device,
) -> np.ndarray:
    """Execute compiled MAX GRU step graph across a sequence (B, T, D)."""
    batch, seq_len, _ = x_seq.shape
    h_bufs = [
        md.Buffer.from_numpy(np.zeros((batch, hidden_dim), dtype=np.float32)).to(dev)
        for _ in range(num_layers)
    ]
    pred_buf = None
    for t in range(seq_len):
        xt = np.ascontiguousarray(x_seq[:, t, :].astype(np.float32))
        x_buf = md.Buffer.from_numpy(xt).to(dev)
        outputs = gru_step_exec.execute(x_buf, *h_bufs)
        pred_buf = outputs[0]
        h_bufs = list(outputs[1:])
    assert pred_buf is not None
    return pred_buf.to_numpy().astype(np.float64)


def compile_and_export_max_models(
    ae_model: BearingAutoencoder,
    gru_model: BearingRULGRU,
    seq_length: int,
    max_artifacts_dir: Path,
    device_preference: str = "auto",
) -> dict[str, Any]:
    """Compile Autoencoder & GRU Step MAX Graphs, verify vs PyTorch, and export MEF artefacts."""
    max_artifacts_dir.mkdir(parents=True, exist_ok=True)
    acc_count = int(md.accelerator_count())

    targets: list[tuple[str, md.Device]] = [("cpu", md.CPU())]
    if acc_count > 0 and device_preference in ("auto", "gpu", "cuda"):
        targets.append(("gpu", md.Accelerator()))

    summary: dict[str, Any] = {"targets": {}}
    rng = np.random.default_rng(42)
    x_ae_np = rng.normal(0.0, 1.0, size=(8, ae_model.input_dim)).astype(np.float32)
    x_gru_np = rng.normal(0.0, 1.0, size=(8, seq_length, gru_model.input_dim)).astype(np.float32)

    ae_cpu = ae_model.eval().cpu()
    gru_cpu = gru_model.eval().cpu()
    with torch.no_grad():
        pt_ae_recon = ae_cpu(torch.from_numpy(x_ae_np))
        pt_ae_mse = torch.mean((pt_ae_recon - torch.from_numpy(x_ae_np)) ** 2, dim=1).numpy()
        pt_gru_out = gru_cpu(torch.from_numpy(x_gru_np)).numpy()

    for label, dev in targets:
        mef_dir = max_artifacts_dir / label
        mef_dir.mkdir(parents=True, exist_ok=True)
        try:
            sess = me.InferenceSession(devices=[dev], export_mefs=mef_dir)
            ae_graph = build_autoencoder_max_graph(ae_cpu, dev)
            gru_graph = build_gru_step_max_graph(gru_cpu, dev)

            ae_exec = sess.load(ae_graph)
            gru_exec = sess.load(gru_graph)

            ae_res = ae_exec.execute(md.Buffer.from_numpy(x_ae_np).to(dev))
            gru_pred = execute_gru_sequence_max(
                gru_exec,
                x_gru_np,
                num_layers=gru_cpu.num_layers,
                hidden_dim=gru_cpu.hidden_dim,
                dev=dev,
            )

            ae_max_diff = float(np.max(np.abs(ae_res[1].to_numpy() - pt_ae_mse)))
            gru_max_diff = float(np.max(np.abs(gru_pred - pt_gru_out)))

            # Measure MAX execution latency using the already-compiled executables (batch=32)
            import time as _time

            x_ae_b32 = rng.normal(0.0, 1.0, size=(32, ae_model.input_dim)).astype(np.float32)
            x_gru_b32 = rng.normal(0.0, 1.0, size=(32, seq_length, gru_model.input_dim)).astype(np.float32)
            _ = ae_exec.execute(md.Buffer.from_numpy(x_ae_b32).to(dev))
            _ = execute_gru_sequence_max(gru_exec, x_gru_b32, gru_cpu.num_layers, gru_cpu.hidden_dim, dev)
            _t0 = _time.perf_counter()
            for _ in range(10):
                _ = ae_exec.execute(md.Buffer.from_numpy(x_ae_b32).to(dev))
                _ = execute_gru_sequence_max(gru_exec, x_gru_b32, gru_cpu.num_layers, gru_cpu.hidden_dim, dev)
            max_b32_ms = ((_time.perf_counter() - _t0) / 10) * 1000.0

            mef_files = sorted([p.name for p in mef_dir.glob("*.mef")])
            summary["targets"][label] = {
                "compiled": True,
                "device": str(dev),
                "ae_mse_max_abs_diff_vs_pytorch": ae_max_diff,
                "gru_rul_max_abs_diff_vs_pytorch": gru_max_diff,
                "batch32_latency_ms": round(max_b32_ms, 4),
                "exported_mef_files": mef_files,
            }
        except Exception as exc:
            summary["targets"][label] = {
                "compiled": False,
                "device": str(dev),
                "error": f"{type(exc).__name__}: {exc}",
            }

    manifest_path = max_artifacts_dir / "max_compilation_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
