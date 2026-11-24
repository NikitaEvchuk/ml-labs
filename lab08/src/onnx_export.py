"""Task 4: ONNX export, numerical validation (<1e-4), and ONNX Runtime CPU benchmarking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def export_and_validate_onnx(
    model: nn.Module,
    onnx_path: Path,
    test_loader: DataLoader,
    opset_version: int = 17,
    tolerance: float = 1e-4,
    warmup_single: int = 50,
    iters_single: int = 400,
    warmup_batch: int = 15,
    iters_batch: int = 60,
    batch_size: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    """Export PyTorch model to ONNX, verify numerical parity within `tolerance`, and benchmark ORT."""
    model.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    # Structural validation with onnx.checker
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    op_types = [node.op_type for node in onnx_model.graph.node]
    onnx_size_bytes = onnx_path.stat().st_size

    # Create ONNX Runtime CPU session matching PyTorch's intra-op thread count
    torch_threads = torch.get_num_threads()
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = torch_threads
    sess_opts.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Numerical agreement across the ENTIRE 10,000-image Fashion-MNIST test set
    max_abs_diff_all = 0.0
    sum_abs_diff_all = 0.0
    total_elements = 0
    total_samples = 0
    pt_correct = 0
    ort_correct = 0
    top1_agreement = 0

    single_check_diff = None
    batch_check_diff = None

    with torch.inference_mode():
        for batch_idx, (x, y) in enumerate(test_loader):
            pt_logits = model(x).numpy()
            ort_logits = session.run([output_name], {input_name: x.numpy()})[0]

            abs_diff = np.abs(pt_logits - ort_logits)
            batch_max = float(abs_diff.max())
            if batch_idx == 0:
                batch_check_diff = batch_max
                # Also explicitly check single sample (bs=1)
                x1 = x[:1]
                pt1 = model(x1).numpy()
                ort1 = session.run([output_name], {input_name: x1.numpy()})[0]
                single_check_diff = float(np.abs(pt1 - ort1).max())

            max_abs_diff_all = max(max_abs_diff_all, batch_max)
            sum_abs_diff_all += float(abs_diff.sum())
            total_elements += int(abs_diff.size)

            y_np = y.numpy()
            pt_pred = pt_logits.argmax(axis=1)
            ort_pred = ort_logits.argmax(axis=1)
            pt_correct += int((pt_pred == y_np).sum())
            ort_correct += int((ort_pred == y_np).sum())
            top1_agreement += int((pt_pred == ort_pred).sum())
            total_samples += int(y_np.shape[0])

    mean_abs_diff_all = sum_abs_diff_all / max(total_elements, 1)
    within_tolerance = bool(max_abs_diff_all < tolerance)
    assert within_tolerance, (
        f"ONNX output mismatch! max_abs_diff={max_abs_diff_all:.3e} >= {tolerance:.1e}"
    )

    # Latency benchmark in ONNX Runtime (bs=1 and bs=128)
    gen = torch.Generator().manual_seed(seed)
    x_single_np = torch.randn((1, 1, 28, 28), generator=gen).numpy()
    x_batch_np = torch.randn((batch_size, 1, 28, 28), generator=gen).numpy()

    single_times_ms: list[float] = []
    batch_times_ms: list[float] = []

    for _ in range(warmup_single):
        _ = session.run([output_name], {input_name: x_single_np})
    for _ in range(iters_single):
        t0 = time.perf_counter()
        _ = session.run([output_name], {input_name: x_single_np})
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    for _ in range(warmup_batch):
        _ = session.run([output_name], {input_name: x_batch_np})
    for _ in range(iters_batch):
        t0 = time.perf_counter()
        _ = session.run([output_name], {input_name: x_batch_np})
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

    s_arr = np.asarray(single_times_ms, dtype=np.float64)
    b_arr = np.asarray(batch_times_ms, dtype=np.float64)
    b_mean_s = float(b_arr.mean()) / 1000.0

    return {
        "onnx_path": str(onnx_path),
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "opset_version": opset_version,
        "providers": session.get_providers(),
        "intra_op_num_threads": torch_threads,
        "graph_op_types": op_types,
        "num_graph_nodes": len(op_types),
        "onnx_checker_passed": True,
        "size_bytes": int(onnx_size_bytes),
        "size_kb": float(onnx_size_bytes / 1024.0),
        "size_mb": float(onnx_size_bytes / (1024.0 * 1024.0)),
        "tolerance": float(tolerance),
        "within_tolerance": within_tolerance,
        "single_sample_max_abs_diff": single_check_diff,
        "first_batch_max_abs_diff": batch_check_diff,
        "full_testset_max_abs_diff": float(max_abs_diff_all),
        "full_testset_mean_abs_diff": float(mean_abs_diff_all),
        "pytorch_test_acc": 100.0 * pt_correct / total_samples,
        "onnxruntime_test_acc": 100.0 * ort_correct / total_samples,
        "top1_prediction_agreement_pct": 100.0 * top1_agreement / total_samples,
        "latency": {
            "single_mean_ms": float(s_arr.mean()),
            "single_p50_ms": float(np.percentile(s_arr, 50)),
            "single_p95_ms": float(np.percentile(s_arr, 95)),
            "single_std_ms": float(s_arr.std()),
            "batch_size": int(batch_size),
            "batch_mean_ms": float(b_arr.mean()),
            "batch_p50_ms": float(np.percentile(b_arr, 50)),
            "batch_p95_ms": float(np.percentile(b_arr, 95)),
            "batch_throughput_samples_s": float(batch_size / b_mean_s),
        },
    }
