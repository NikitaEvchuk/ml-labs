"""Tasks 2, 3, 5: Dynamic & Static Post-Training Quantization, calibration, size & latency."""

from __future__ import annotations

import copy
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.ao.quantization import convert, get_default_qconfig, prepare, quantize_dynamic
from torch.utils.data import DataLoader, Subset, TensorDataset


def detect_and_set_quant_backend(requested: str = "auto") -> dict[str, Any]:
    """Select and configure the appropriate PyTorch quantized backend for the host CPU.

    - Intel / AMD x86-64 -> 'fbgemm'
    - Apple Silicon (Darwin arm64) -> 'qnnpack'
    """
    arch = platform.machine().lower()
    system = platform.system().lower()
    supported = list(torch.backends.quantized.supported_engines)

    if requested != "auto":
        backend = requested
    elif arch in ("arm64", "aarch64") or (system == "darwin" and "arm" in arch):
        backend = "qnnpack"
    else:
        backend = "fbgemm"

    if backend not in supported:
        raise RuntimeError(
            f"Requested quantized backend '{backend}' is not supported. Available: {supported}"
        )

    torch.backends.quantized.engine = backend
    return {
        "backend": backend,
        "active_engine": torch.backends.quantized.engine,
        "supported_engines": supported,
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
    }


def apply_dynamic_quantization(model: nn.Module) -> nn.Module:
    """Apply post-training dynamic INT8 quantization to all nn.Linear layers."""
    model_fp32 = copy.deepcopy(model).eval()
    quantized_model = quantize_dynamic(model_fp32, {nn.Linear}, dtype=torch.qint8)
    quantized_model.eval()
    return quantized_model


def build_calibration_subsets(
    train_ds: Subset,
    n_samples: int = 500,
    batch_size: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Build the representative 500-image training calibration loader plus diagnostic controls."""
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_ds), generator=gen)[:n_samples].tolist()
    rep_subset = Subset(train_ds, perm)

    # Record class distribution of the 500 random training images
    class_counts = [0] * 10
    rep_xs = []
    rep_ys = []
    for idx in perm:
        x_i, y_i = train_ds[idx]
        rep_xs.append(x_i)
        rep_ys.append(int(y_i))
        class_counts[int(y_i)] += 1
    rep_x_tensor = torch.stack(rep_xs, dim=0)
    rep_y_tensor = torch.tensor(rep_ys, dtype=torch.long)

    rep_loader = DataLoader(rep_subset, batch_size=batch_size, shuffle=False)

    # Diagnostic control 1: Random Gaussian noise (unrepresentative synthetic data)
    noise_gen = torch.Generator().manual_seed(seed + 100)
    noise_x = torch.randn((n_samples, 1, 28, 28), generator=noise_gen)
    noise_y = torch.zeros(n_samples, dtype=torch.long)
    noise_loader = DataLoader(TensorDataset(noise_x, noise_y), batch_size=batch_size, shuffle=False)

    # Diagnostic control 2: Single-class skewed subset (only class 0 = T-shirt/top)
    class0_indices = []
    for i in range(len(train_ds)):
        _, y_i = train_ds[i]
        if int(y_i) == 0:
            class0_indices.append(i)
            if len(class0_indices) == n_samples:
                break
    single_class_loader = DataLoader(
        Subset(train_ds, class0_indices), batch_size=batch_size, shuffle=False
    )

    # Diagnostic control 3: Severe dynamic range mismatch (unnormalized / 10x scaled inputs)
    scaled_x = rep_x_tensor * 10.0
    scaled_loader = DataLoader(
        TensorDataset(scaled_x, rep_y_tensor), batch_size=batch_size, shuffle=False
    )

    return {
        "representative_loader": rep_loader,
        "noise_loader": noise_loader,
        "single_class_loader": single_class_loader,
        "scaled_outlier_loader": scaled_loader,
        "representative_stats": {
            "n_samples": n_samples,
            "seed": seed,
            "class_counts": {str(c): class_counts[c] for c in range(10)},
            "input_mean": float(rep_x_tensor.mean().item()),
            "input_std": float(rep_x_tensor.std().item()),
            "input_min": float(rep_x_tensor.min().item()),
            "input_max": float(rep_x_tensor.max().item()),
        },
    }


def apply_static_quantization(
    model: nn.Module,
    calib_loader: DataLoader,
    backend: str = "fbgemm",
) -> nn.Module:
    """Fuse Conv+ReLU / Linear+ReLU, attach observers, calibrate, and convert to static INT8."""
    torch.backends.quantized.engine = backend
    model_q = copy.deepcopy(model).eval()
    if hasattr(model_q, "fuse_model"):
        model_q.fuse_model()

    model_q.qconfig = get_default_qconfig(backend)
    prepare(model_q, inplace=True)

    # Calibration pass on representative training data
    with torch.inference_mode():
        for x, _ in calib_loader:
            _ = model_q(x)

    convert(model_q, inplace=True)
    model_q.eval()
    return model_q


def save_and_measure_model_size(model: nn.Module, save_path: Path) -> dict[str, Any]:
    """Serialize model state_dict to disk and return exact file size in bytes and MB."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    size_bytes = save_path.stat().st_size
    return {
        "checkpoint_path": str(save_path),
        "size_bytes": int(size_bytes),
        "size_kb": float(size_bytes / 1024.0),
        "size_mb": float(size_bytes / (1024.0 * 1024.0)),
    }


def measure_pytorch_latency(
    model: nn.Module,
    warmup_single: int = 50,
    iters_single: int = 400,
    warmup_batch: int = 15,
    iters_batch: int = 60,
    batch_size: int = 128,
    seed: int = 42,
) -> dict[str, float]:
    """Measure CPU inference latency at batch_size=1 and batch_size=128."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    x_single = torch.randn((1, 1, 28, 28), generator=gen)
    x_batch = torch.randn((batch_size, 1, 28, 28), generator=gen)

    single_times_ms: list[float] = []
    batch_times_ms: list[float] = []

    with torch.inference_mode():
        for _ in range(warmup_single):
            _ = model(x_single)
        for _ in range(iters_single):
            t0 = time.perf_counter()
            _ = model(x_single)
            single_times_ms.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(warmup_batch):
            _ = model(x_batch)
        for _ in range(iters_batch):
            t0 = time.perf_counter()
            _ = model(x_batch)
            batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

    s_arr = np.asarray(single_times_ms, dtype=np.float64)
    b_arr = np.asarray(batch_times_ms, dtype=np.float64)
    b_mean_s = float(b_arr.mean()) / 1000.0

    return {
        "single_mean_ms": float(s_arr.mean()),
        "single_p50_ms": float(np.percentile(s_arr, 50)),
        "single_p95_ms": float(np.percentile(s_arr, 95)),
        "single_std_ms": float(s_arr.std()),
        "batch_size": int(batch_size),
        "batch_mean_ms": float(b_arr.mean()),
        "batch_p50_ms": float(np.percentile(b_arr, 50)),
        "batch_p95_ms": float(np.percentile(b_arr, 95)),
        "batch_throughput_samples_s": float(batch_size / b_mean_s),
    }


def inspect_quantized_layers(model: nn.Module) -> list[dict[str, str]]:
    """Return a concise inventory of leaf modules and their runtime class names."""
    layers = []
    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0 and name:
            layers.append({"name": name, "type": type(mod).__name__})
    return layers
