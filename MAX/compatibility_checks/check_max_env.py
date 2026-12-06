"""Inspect OS, Python, PyTorch CUDA, Mojo CLI, MAX Graph, and CustomOpLibrary compatibility."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import numpy as np
import torch


def check_max_and_mojo_compatibility(
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run genuine runtime compatibility checks for MAX, Mojo, and PyTorch CUDA."""
    report: dict[str, Any] = {
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_compute_capability": (
            f"{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}"
            if torch.cuda.is_available()
            else None
        ),
        "modular_version": None,
        "max_version": None,
        "mojo_version": None,
        "max_driver_cpu": False,
        "max_driver_accelerator_count": 0,
        "max_graph_cpu_ok": False,
        "max_graph_gpu_ok": False,
        "mojo_custom_op_library_ok": False,
        "errors": [],
    }

    for pkg, key in (("modular", "modular_version"), ("max", "max_version"), ("mojo", "mojo_version")):
        try:
            report[key] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass

    try:
        mojo_bin = Path(sys.executable).parent / "mojo"
        if not mojo_bin.exists():
            mojo_bin = Path("mojo")
        proc = subprocess.run([str(mojo_bin), "--version"], capture_output=True, text=True, check=True)
        report["mojo_cli_version"] = proc.stdout.strip()
    except Exception as exc:
        report["errors"].append(f"mojo --version failed: {exc}")

    try:
        import max.driver as md
        import max.engine as me
        import max.graph as mg
        from max.dtype import DType

        cpu_dev = md.CPU()
        report["max_driver_cpu"] = True
        acc_count = int(md.accelerator_count())
        report["max_driver_accelerator_count"] = acc_count

        for flag_key, dev in [("max_graph_cpu_ok", cpu_dev)] + (
            [("max_graph_gpu_ok", md.Accelerator())] if acc_count > 0 else []
        ):
            try:
                g = mg.Graph(
                    f"compat_{flag_key}",
                    forward=lambda x: x + 1.0,
                    input_types=[mg.TensorType(DType.float32, (4,), mg.DeviceRef.from_device(dev))],
                )
                sess = me.InferenceSession(devices=[dev])
                model = sess.load(g)
                res = model.execute(md.Buffer.from_numpy(np.ones(4, dtype=np.float32)).to(dev))
                report[flag_key] = bool(np.allclose(res[0].to_numpy(), 2.0))
            except Exception as exc:
                report["errors"].append(f"{flag_key} failed: {exc}")
    except Exception as exc:
        report["errors"].append(f"max import failed: {exc}")

    try:
        from Mojo.python_bindings.mojo_ops import get_mojo_op_library

        lib, err = get_mojo_op_library()
        report["mojo_custom_op_library_ok"] = lib is not None
        if err:
            report["errors"].append(f"CustomOpLibrary: {err}")
    except Exception as exc:
        report["errors"].append(f"CustomOpLibrary check failed: {exc}")

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
