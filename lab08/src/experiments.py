"""Automated experiment runner and plotting suite for Lab 8 (Tasks 1-5).

Usage:
    python -m lab08.src.experiments --step all
    python lab08/src/experiments.py --step manual
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab08.src.manual_quant import run_manual_quantization_experiment
from lab08.src.models import (
    count_parameters,
    evaluate_model,
    load_baseline_model,
    load_distilled_student_model,
    load_fashion_mnist_datasets,
    load_pruned_structured_model,
    set_seed,
)
from lab08.src.onnx_export import export_and_validate_onnx
from lab08.src.ptq import (
    apply_dynamic_quantization,
    apply_static_quantization,
    build_calibration_subsets,
    detect_and_set_quant_backend,
    inspect_quantized_layers,
    measure_pytorch_latency,
    save_and_measure_model_size,
)


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_system_info(backend_info: dict[str, Any]) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    return {
        **backend_info,
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
    }


def compute_pareto_indices(xs: list[float], ys: list[float]) -> list[int]:
    """Return indices on the Pareto frontier minimizing x (latency/size) and maximizing y (acc)."""
    order = sorted(range(len(xs)), key=lambda i: (xs[i], -ys[i]))
    pareto: list[int] = []
    best_y = -float("inf")
    for idx in order:
        if ys[idx] > best_y + 1e-9:
            pareto.append(idx)
            best_y = ys[idx]
    return pareto


def plot_manual_quantization(manual_res: dict[str, Any], out_path: Path) -> None:
    """Plot Task 1: MSE & SQNR across 8/4/2-bit (per-tensor vs per-channel) + channel range."""
    comparisons = manual_res["comparisons"]
    bits = [c["num_bits"] for c in comparisons]
    x = np.arange(len(bits))
    width = 0.34

    pt_mse = [c["per_tensor_mse"] for c in comparisons]
    pc_mse = [c["per_channel_mse"] for c in comparisons]
    pt_sqnr = [c["per_tensor_sqnr_db"] for c in comparisons]
    pc_sqnr = [c["per_channel_sqnr_db"] for c in comparisons]

    w_orig = manual_res["_w_orig"]
    reduce_dims = tuple(range(1, w_orig.ndim))
    ch_max = w_orig.abs().amax(dim=reduce_dims).numpy()
    ch_max_sorted = np.sort(ch_max)[::-1]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    # Panel 1: MSE (log scale)
    ax = axes[0]
    bars_pt = ax.bar(x - width / 2, pt_mse, width, label="Per-Tensor", color="#2563eb", alpha=0.9)
    bars_pc = ax.bar(x + width / 2, pc_mse, width, label="Per-Channel", color="#16a34a", alpha=0.9)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}-bit\n(q_max={(1<<(b-1))-1})" for b in bits])
    ax.set_ylabel("Reconstruction MSE (log scale)")
    ax.set_title("Symmetric Quantization MSE")
    ax.legend(frameon=True)
    for i, c in enumerate(comparisons):
        top = max(pt_mse[i], pc_mse[i])
        ax.text(
            x[i],
            top * 1.35,
            f"-{c['mse_reduction_pct']:.0f}%\n({c['mse_reduction_factor']:.1f}x)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#15803d",
        )
    ax.set_ylim(min(pc_mse) * 0.3, max(pt_mse) * 5.0)

    # Panel 2: SQNR (dB)
    ax = axes[1]
    ax.plot(bits, pt_sqnr, marker="o", linewidth=2.2, markersize=7, label="Per-Tensor", color="#2563eb")
    ax.plot(bits, pc_sqnr, marker="s", linewidth=2.2, markersize=7, label="Per-Channel", color="#16a34a")
    ax.invert_xaxis()
    ax.set_xticks(bits)
    ax.set_xticklabels([f"{b}-bit" for b in bits])
    ax.set_ylabel("SQNR (dB)")
    ax.set_title("Signal-to-Quantization-Noise Ratio")
    ax.legend(frameon=True)
    for i, b in enumerate(bits):
        ax.annotate(
            f"{pt_sqnr[i]:.1f} dB",
            (b, pt_sqnr[i]),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.5,
            color="#1d4ed8",
        )
        ax.annotate(
            f"{pc_sqnr[i]:.1f} dB",
            (b, pc_sqnr[i]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            color="#15803d",
        )
    ax.set_ylim(min(pt_sqnr) - 5, max(pc_sqnr) + 6)

    # Panel 3: Per-channel max(|W_c|) vs global max(|W|)
    ax = axes[2]
    ch_idx = np.arange(len(ch_max_sorted))
    ax.fill_between(ch_idx, ch_max_sorted, color="#16a34a", alpha=0.25)
    ax.plot(ch_idx, ch_max_sorted, color="#16a34a", linewidth=2.0, label="Per-channel max(|W_c|)")
    ax.axhline(
        float(ch_max.max()),
        color="#2563eb",
        linestyle="--",
        linewidth=1.8,
        label=f"Global max(|W|) = {ch_max.max():.3f}",
    )
    ax.set_xlabel("Output Channel (sorted by magnitude)")
    ax.set_ylabel("Channel max(|W_c|)")
    ax.set_title(f"Channel Dynamic Range ({manual_res['tensor_stats']['tensor_name']})")
    ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        f"Task 1: Manual Symmetric Quantization on {manual_res['tensor_stats']['tensor_name']} "
        f"{tuple(manual_res['tensor_stats']['shape'])}",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_sensitivity(static_res: dict[str, Any], out_path: Path) -> None:
    """Plot Task 3: Static PTQ test accuracy across representative vs non-representative calibration."""
    controls = static_res["calibration_ablation"]
    labels = [c["label"] for c in controls]
    accs = [c["test_acc"] for c in controls]
    deltas = [c["acc_delta_vs_fp32"] for c in controls]
    colors = ["#475569", "#16a34a", "#f59e0b", "#ef4444", "#b91c1c"][: len(labels)]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=160)
    x = np.arange(len(labels))
    bars = ax.bar(x, accs, color=colors, width=0.56, edgecolor="#1e293b", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Fashion-MNIST Test Accuracy (%)")
    ax.set_title("Task 3: Static Quantization Calibration Subset Sensitivity (500 Samples)")

    y_low = max(0.0, min(accs) - 2.0)
    y_high = min(100.0, max(accs) + 1.4)
    ax.set_ylim(y_low, y_high)
    ax.axhline(accs[0], color="#475569", linestyle="--", linewidth=1.2, alpha=0.6)

    for i, (bar, acc, delta) in enumerate(zip(bars, accs, deltas)):
        delta_txt = "baseline" if i == 0 else f"{delta:+.2f}%"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            acc + 0.14,
            f"{acc:.2f}%\n({delta_txt})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0f172a",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_variant_tradeoffs(combined_res: dict[str, Any], out_path: Path) -> None:
    """Plot Task 5: Accuracy vs Latency (bs=1 & bs=128) and Accuracy vs Size with Pareto frontiers."""
    variants = combined_res["variants"]

    palette = {
        "baseline": ("#1e293b", "o"),
        "baseline_onnx": ("#0284c7", "D"),
        "pruned": ("#7c3aed", "s"),
        "distilled": ("#d97706", "^"),
        "dynamic_quant": ("#2563eb", "P"),
        "static_quant": ("#059669", "X"),
        "pruned_static_quant": ("#9333ea", "*"),
        "distilled_static_quant": ("#dc2626", "v"),
    }

    panel_offsets = [
        # Panel 0: Single-sample latency
        {
            "baseline": (-6, -15),
            "baseline_onnx": (7, 8),
            "pruned": (7, -12),
            "distilled": (7, 6),
            "dynamic_quant": (-6, -15),
            "static_quant": (-6, 9),
            "pruned_static_quant": (7, -12),
            "distilled_static_quant": (7, -12),
        },
        # Panel 1: Batched latency
        {
            "baseline": (-7, -15),
            "baseline_onnx": (7, -15),
            "pruned": (7, -12),
            "distilled": (7, 6),
            "dynamic_quant": (-7, 8),
            "static_quant": (-7, 9),
            "pruned_static_quant": (7, -12),
            "distilled_static_quant": (7, -12),
        },
        # Panel 2: Model size (log x)
        {
            "baseline": (-8, 9),
            "baseline_onnx": (-8, -16),
            "pruned": (7, -12),
            "distilled": (7, 6),
            "dynamic_quant": (7, -15),
            "static_quant": (-7, 9),
            "pruned_static_quant": (7, -12),
            "distilled_static_quant": (7, -12),
        },
    ]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=160)

    panels = [
        (
            axes[0],
            [v["latency"]["single_p50_ms"] for v in variants],
            "Single-Sample Latency p50 (ms, bs=1)",
            "Accuracy vs. Single-Sample Latency",
            False,
            panel_offsets[0],
        ),
        (
            axes[1],
            [v["latency"]["batch_mean_ms"] for v in variants],
            "Batched Latency Mean (ms, bs=128)",
            "Accuracy vs. Batched Latency",
            False,
            panel_offsets[1],
        ),
        (
            axes[2],
            [v["size_mb"] for v in variants],
            "Serialized Model Size (MB)",
            "Accuracy vs. Model Size",
            True,
            panel_offsets[2],
        ),
    ]

    accs = [v["test_acc"] for v in variants]
    y_min = min(accs) - 0.50
    y_max = max(accs) + 0.50

    for ax, xs, xlabel, title, use_log_x, offsets in panels:
        pareto_idx = compute_pareto_indices(xs, accs)
        p_xs = [xs[i] for i in pareto_idx]
        p_ys = [accs[i] for i in pareto_idx]
        ax.plot(
            p_xs,
            p_ys,
            linestyle="--",
            color="#64748b",
            linewidth=1.5,
            alpha=0.85,
            label="Pareto frontier",
            zorder=2,
        )

        for i, v in enumerate(variants):
            color, marker = palette.get(v["key"], ("#334155", "o"))
            ms = 145 if marker == "*" else 95
            z = 5 if v["key"] == "baseline_onnx" else 4
            ax.scatter(
                xs[i],
                accs[i],
                c=color,
                marker=marker,
                s=ms,
                edgecolors="white",
                linewidths=0.9,
                label=v["short_label"],
                zorder=z,
            )

        for i, v in enumerate(variants):
            dx, dy = offsets.get(v["key"], (6, 6))
            ha = "right" if dx < 0 else "left"
            ax.annotate(
                v["plot_tag"],
                (xs[i], accs[i]),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                fontsize=8.3,
                fontweight="medium",
                color="#0f172a",
                zorder=6,
            )

        if use_log_x:
            ax.set_xscale("log")
            ax.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0, 4.0])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_xlim(0.08, 5.2)
        else:
            x_span = max(xs) - min(xs)
            ax.set_xlim(min(xs) - 0.12 * x_span, max(xs) + 0.12 * x_span)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Fashion-MNIST Test Accuracy (%)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(y_min, y_max)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.09),
        frameon=True,
        fontsize=8.8,
    )
    fig.suptitle(
        "Task 5: Compression & Quantization Trade-Offs (Fashion-MNIST, AMD64 CPU / fbgemm)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_step_manual(cfg: dict[str, Any], test_loader: DataLoader, results_dir: Path) -> dict[str, Any]:
    print("\n=== Task 1: Manual Symmetric Quantization (8-bit, 4-bit, 2-bit) ===")
    baseline = load_baseline_model(cfg, REPO_ROOT)
    mq_cfg = cfg["manual_quantization"]
    res = run_manual_quantization_experiment(
        baseline,
        test_loader=test_loader,
        target_tensor_name=mq_cfg["target_tensor"],
        bit_widths=tuple(mq_cfg["bit_widths"]),
    )
    plot_manual_quantization(res, results_dir / "manual_quant_analysis.png")

    # Strip non-serializable tensors before JSON export
    json_payload = {k: v for k, v in res.items() if not k.startswith("_")}
    save_json(json_payload, results_dir / "manual_quant_results.json")

    for c in json_payload["comparisons"]:
        print(
            f"  {c['num_bits']}-bit | Per-Tensor MSE={c['per_tensor_mse']:.3e} "
            f"(SQNR={c['per_tensor_sqnr_db']:.2f} dB, Acc={c['per_tensor_acc']:.2f}%) | "
            f"Per-Channel MSE={c['per_channel_mse']:.3e} "
            f"(SQNR={c['per_channel_sqnr_db']:.2f} dB, Acc={c['per_channel_acc']:.2f}%) | "
            f"MSE Reduction={c['mse_reduction_factor']:.2f}x"
        )
    return json_payload


def run_step_dynamic(
    cfg: dict[str, Any],
    test_loader: DataLoader,
    backend_info: dict[str, Any],
    results_dir: Path,
    ckpts_dir: Path,
) -> dict[str, Any]:
    print("\n=== Task 2: Post-Training Dynamic Quantization (fbgemm) ===")
    bm = cfg["benchmark"]
    baseline = load_baseline_model(cfg, REPO_ROOT)
    dyn_model = apply_dynamic_quantization(baseline)

    base_eval = evaluate_model(baseline, test_loader)
    dyn_eval = evaluate_model(dyn_model, test_loader)

    base_size = save_and_measure_model_size(baseline, ckpts_dir / "baseline_fp32.pt")
    dyn_size = save_and_measure_model_size(dyn_model, ckpts_dir / "baseline_dynamic_int8.pt")

    base_lat = measure_pytorch_latency(
        baseline,
        warmup_single=bm["warmup_single"],
        iters_single=bm["iters_single"],
        warmup_batch=bm["warmup_batch"],
        iters_batch=bm["iters_batch"],
        batch_size=bm["latency_batch_size"],
        seed=cfg["seed"],
    )
    dyn_lat = measure_pytorch_latency(
        dyn_model,
        warmup_single=bm["warmup_single"],
        iters_single=bm["iters_single"],
        warmup_batch=bm["warmup_batch"],
        iters_batch=bm["iters_batch"],
        batch_size=bm["latency_batch_size"],
        seed=cfg["seed"],
    )

    payload = {
        "system": collect_system_info(backend_info),
        "quantized_layer_types": ["nn.Linear"],
        "fp32_baseline": {
            "test_acc": base_eval["acc"],
            "test_loss": base_eval["loss"],
            "params": count_parameters(baseline),
            **base_size,
            "latency": base_lat,
        },
        "dynamic_quantized": {
            "test_acc": dyn_eval["acc"],
            "test_loss": dyn_eval["loss"],
            "acc_delta_vs_baseline": dyn_eval["acc"] - base_eval["acc"],
            "size_compression_ratio": base_size["size_bytes"] / dyn_size["size_bytes"],
            "single_speedup_p50": base_lat["single_p50_ms"] / dyn_lat["single_p50_ms"],
            "batch_speedup_mean": base_lat["batch_mean_ms"] / dyn_lat["batch_mean_ms"],
            **dyn_size,
            "latency": dyn_lat,
            "layers": inspect_quantized_layers(dyn_model),
        },
    }
    save_json(payload, results_dir / "dynamic_quant_results.json")

    print(
        f"  Backend: {backend_info['backend']} ({backend_info['machine']}) | "
        f"FP32: {base_eval['acc']:.2f}%, {base_size['size_mb']:.2f} MB, "
        f"p50={base_lat['single_p50_ms']:.3f} ms, bs128={base_lat['batch_mean_ms']:.2f} ms"
    )
    print(
        f"  Dynamic INT8: {dyn_eval['acc']:.2f}%, {dyn_size['size_mb']:.2f} MB "
        f"({payload['dynamic_quantized']['size_compression_ratio']:.2f}x smaller), "
        f"p50={dyn_lat['single_p50_ms']:.3f} ms, bs128={dyn_lat['batch_mean_ms']:.2f} ms"
    )
    return payload


def run_step_static(
    cfg: dict[str, Any],
    train_ds: Any,
    test_loader: DataLoader,
    backend_info: dict[str, Any],
    results_dir: Path,
    ckpts_dir: Path,
) -> dict[str, Any]:
    print("\n=== Task 3: Post-Training Static Quantization (500-image Calibration) ===")
    bm = cfg["benchmark"]
    q_cfg = cfg["quantization"]
    backend = backend_info["backend"]

    baseline = load_baseline_model(cfg, REPO_ROOT)
    base_eval = evaluate_model(baseline, test_loader)
    base_size = save_and_measure_model_size(baseline, ckpts_dir / "baseline_fp32.pt")
    base_lat = measure_pytorch_latency(
        baseline,
        warmup_single=bm["warmup_single"],
        iters_single=bm["iters_single"],
        warmup_batch=bm["warmup_batch"],
        iters_batch=bm["iters_batch"],
        batch_size=bm["latency_batch_size"],
        seed=cfg["seed"],
    )

    calib = build_calibration_subsets(
        train_ds,
        n_samples=int(q_cfg["calibration_samples"]),
        batch_size=int(q_cfg["calibration_batch_size"]),
        seed=int(cfg["seed"]),
    )

    # Representative 500-image calibration
    static_rep = apply_static_quantization(baseline, calib["representative_loader"], backend=backend)
    static_rep_eval = evaluate_model(static_rep, test_loader)
    static_rep_size = save_and_measure_model_size(static_rep, ckpts_dir / "baseline_static_int8.pt")
    static_rep_lat = measure_pytorch_latency(
        static_rep,
        warmup_single=bm["warmup_single"],
        iters_single=bm["iters_single"],
        warmup_batch=bm["warmup_batch"],
        iters_batch=bm["iters_batch"],
        batch_size=bm["latency_batch_size"],
        seed=cfg["seed"],
    )

    # Diagnostic controls demonstrating WHY calibration data must represent real data
    static_single_cls = apply_static_quantization(
        baseline, calib["single_class_loader"], backend=backend
    )
    single_cls_eval = evaluate_model(static_single_cls, test_loader)

    static_noise = apply_static_quantization(baseline, calib["noise_loader"], backend=backend)
    noise_eval = evaluate_model(static_noise, test_loader)

    static_outlier = apply_static_quantization(
        baseline, calib["scaled_outlier_loader"], backend=backend
    )
    outlier_eval = evaluate_model(static_outlier, test_loader)

    calibration_ablation = [
        {
            "key": "fp32_baseline",
            "label": "FP32 Baseline\n(No Quant)",
            "test_acc": base_eval["acc"],
            "test_loss": base_eval["loss"],
            "acc_delta_vs_fp32": 0.0,
        },
        {
            "key": "representative_500",
            "label": "Representative\n500 Train Imgs",
            "test_acc": static_rep_eval["acc"],
            "test_loss": static_rep_eval["loss"],
            "acc_delta_vs_fp32": static_rep_eval["acc"] - base_eval["acc"],
        },
        {
            "key": "single_class_500",
            "label": "Single-Class\n(Class 0 Only)",
            "test_acc": single_cls_eval["acc"],
            "test_loss": single_cls_eval["loss"],
            "acc_delta_vs_fp32": single_cls_eval["acc"] - base_eval["acc"],
        },
        {
            "key": "gaussian_noise_500",
            "label": "Random Gaussian\nNoise N(0,1)",
            "test_acc": noise_eval["acc"],
            "test_loss": noise_eval["loss"],
            "acc_delta_vs_fp32": noise_eval["acc"] - base_eval["acc"],
        },
        {
            "key": "scaled_outlier_500",
            "label": "10x Range-Shifted\nInputs",
            "test_acc": outlier_eval["acc"],
            "test_loss": outlier_eval["loss"],
            "acc_delta_vs_fp32": outlier_eval["acc"] - base_eval["acc"],
        },
    ]

    payload = {
        "system": collect_system_info(backend_info),
        "qconfig": str(torch.ao.quantization.get_default_qconfig(backend)),
        "fused_blocks": [
            "features.0+1 (Conv+ReLU)",
            "features.3+4 (Conv+ReLU)",
            "features.6+7 (Conv+ReLU)",
            "classifier.1+2 (Linear+ReLU)",
        ],
        "calibration_stats": calib["representative_stats"],
        "fp32_baseline": {
            "test_acc": base_eval["acc"],
            "test_loss": base_eval["loss"],
            **base_size,
            "latency": base_lat,
        },
        "static_quantized": {
            "test_acc": static_rep_eval["acc"],
            "test_loss": static_rep_eval["loss"],
            "acc_delta_vs_baseline": static_rep_eval["acc"] - base_eval["acc"],
            "size_compression_ratio": base_size["size_bytes"] / static_rep_size["size_bytes"],
            "single_speedup_p50": base_lat["single_p50_ms"] / static_rep_lat["single_p50_ms"],
            "batch_speedup_mean": base_lat["batch_mean_ms"] / static_rep_lat["batch_mean_ms"],
            **static_rep_size,
            "latency": static_rep_lat,
            "layers": inspect_quantized_layers(static_rep),
        },
        "calibration_ablation": calibration_ablation,
    }
    save_json(payload, results_dir / "static_quant_results.json")
    plot_calibration_sensitivity(payload, results_dir / "calibration_sensitivity.png")

    print(
        f"  Static INT8 (500 real): {static_rep_eval['acc']:.2f}% "
        f"(delta={payload['static_quantized']['acc_delta_vs_baseline']:+.2f}%), "
        f"size={static_rep_size['size_mb']:.2f} MB "
        f"({payload['static_quantized']['size_compression_ratio']:.2f}x smaller), "
        f"p50={static_rep_lat['single_p50_ms']:.3f} ms "
        f"({payload['static_quantized']['single_speedup_p50']:.2f}x), "
        f"bs128={static_rep_lat['batch_mean_ms']:.2f} ms "
        f"({payload['static_quantized']['batch_speedup_mean']:.2f}x)"
    )
    print(
        f"  Calibration controls -> Single-class: {single_cls_eval['acc']:.2f}%, "
        f"Gaussian noise: {noise_eval['acc']:.2f}%, 10x range-shifted: {outlier_eval['acc']:.2f}%"
    )
    return payload


def run_step_onnx(
    cfg: dict[str, Any],
    test_loader: DataLoader,
    backend_info: dict[str, Any],
    results_dir: Path,
    ckpts_dir: Path,
) -> dict[str, Any]:
    print("\n=== Task 4: ONNX Export, Parity Validation (<1e-4), and ONNX Runtime Latency ===")
    bm = cfg["benchmark"]
    onnx_cfg = cfg["onnx"]

    baseline = load_baseline_model(cfg, REPO_ROOT)
    pt_lat = measure_pytorch_latency(
        baseline,
        warmup_single=bm["warmup_single"],
        iters_single=bm["iters_single"],
        warmup_batch=bm["warmup_batch"],
        iters_batch=bm["iters_batch"],
        batch_size=bm["latency_batch_size"],
        seed=cfg["seed"],
    )
    pt_size = save_and_measure_model_size(baseline, ckpts_dir / "baseline_fp32.pt")

    onnx_res = export_and_validate_onnx(
        baseline,
        onnx_path=ckpts_dir / "baseline_oversized.onnx",
        test_loader=test_loader,
        opset_version=int(onnx_cfg["opset_version"]),
        tolerance=float(onnx_cfg["tolerance"]),
        warmup_single=bm["warmup_single"],
        iters_single=bm["iters_single"],
        warmup_batch=bm["warmup_batch"],
        iters_batch=bm["iters_batch"],
        batch_size=bm["latency_batch_size"],
        seed=cfg["seed"],
    )

    payload = {
        "system": collect_system_info(backend_info),
        "pytorch_fp32": {
            "size_bytes": pt_size["size_bytes"],
            "size_mb": pt_size["size_mb"],
            "latency": pt_lat,
        },
        "onnx_runtime_fp32": onnx_res,
        "speedup_ort_vs_pytorch_single_p50": pt_lat["single_p50_ms"] / onnx_res["latency"]["single_p50_ms"],
        "speedup_ort_vs_pytorch_batch_mean": pt_lat["batch_mean_ms"] / onnx_res["latency"]["batch_mean_ms"],
    }
    save_json(payload, results_dir / "onnx_results.json")

    print(
        f"  ONNX export validated (opset {onnx_res['opset_version']}, {onnx_res['num_graph_nodes']} nodes, "
        f"{onnx_res['size_mb']:.2f} MB)"
    )
    print(
        f"  Max abs diff (10k test set): {onnx_res['full_testset_max_abs_diff']:.3e} "
        f"(within {onnx_res['tolerance']:.1e}: {onnx_res['within_tolerance']}) | "
        f"Top-1 agreement: {onnx_res['top1_prediction_agreement_pct']:.2f}%"
    )
    print(
        f"  Latency ORT vs PyTorch -> single p50: {onnx_res['latency']['single_p50_ms']:.3f} vs "
        f"{pt_lat['single_p50_ms']:.3f} ms ({payload['speedup_ort_vs_pytorch_single_p50']:.2f}x) | "
        f"bs128 mean: {onnx_res['latency']['batch_mean_ms']:.2f} vs {pt_lat['batch_mean_ms']:.2f} ms "
        f"({payload['speedup_ort_vs_pytorch_batch_mean']:.2f}x)"
    )
    return payload


def run_step_combined(
    cfg: dict[str, Any],
    train_ds: Any,
    test_loader: DataLoader,
    backend_info: dict[str, Any],
    results_dir: Path,
    ckpts_dir: Path,
) -> dict[str, Any]:
    print("\n=== Task 5: Combined Compression + Quantization Unified Benchmark ===")
    bm = cfg["benchmark"]
    q_cfg = cfg["quantization"]
    backend = backend_info["backend"]

    calib = build_calibration_subsets(
        train_ds,
        n_samples=int(q_cfg["calibration_samples"]),
        batch_size=int(q_cfg["calibration_batch_size"]),
        seed=int(cfg["seed"]),
    )
    rep_loader = calib["representative_loader"]

    baseline = load_baseline_model(cfg, REPO_ROOT)
    pruned = load_pruned_structured_model(cfg, REPO_ROOT)
    distilled = load_distilled_student_model(cfg, REPO_ROOT)

    dyn_baseline = apply_dynamic_quantization(baseline)
    static_baseline = apply_static_quantization(baseline, rep_loader, backend=backend)

    pruned_static = apply_static_quantization(pruned, rep_loader, backend=backend)
    pruned_dynamic = apply_dynamic_quantization(pruned)

    distilled_static = apply_static_quantization(distilled, rep_loader, backend=backend)
    distilled_dynamic = apply_dynamic_quantization(distilled)

    specs = [
        (
            "baseline",
            "Baseline (FP32)",
            "Baseline FP32",
            "Baseline",
            "PyTorch FP32",
            baseline,
            count_parameters(baseline),
            "baseline_fp32.pt",
        ),
        (
            "pruned",
            "Pruned (Structured -50% FP32)",
            "Pruned (-50% FP32)",
            "Pruned",
            "PyTorch FP32",
            pruned,
            count_parameters(pruned),
            "pruned_structured_50_fp32.pt",
        ),
        (
            "distilled",
            "Distilled (StudentCNN FP32)",
            "Distilled (FP32)",
            "Distilled",
            "PyTorch FP32",
            distilled,
            count_parameters(distilled),
            "distilled_fp32.pt",
        ),
        (
            "dynamic_quant",
            "Dynamic Quant (Baseline INT8 Linear)",
            "Dynamic Quant",
            "Dyn Quant",
            f"PyTorch INT8 ({backend})",
            dyn_baseline,
            count_parameters(baseline),
            "baseline_dynamic_int8.pt",
        ),
        (
            "static_quant",
            "Static Quant (Baseline INT8 Full)",
            "Static Quant",
            "Static Quant",
            f"PyTorch INT8 ({backend})",
            static_baseline,
            count_parameters(baseline),
            "baseline_static_int8.pt",
        ),
        (
            "pruned_static_quant",
            "Pruned + Static Quant (INT8)",
            "Pruned + Static Q",
            "Pruned+Q",
            f"PyTorch INT8 ({backend})",
            pruned_static,
            count_parameters(pruned),
            "pruned_static_int8.pt",
        ),
        (
            "distilled_static_quant",
            "Distilled + Static Quant (INT8)",
            "Distilled + Static Q",
            "Distilled+Q",
            f"PyTorch INT8 ({backend})",
            distilled_static,
            count_parameters(distilled),
            "distilled_static_int8.pt",
        ),
    ]

    variants: list[dict[str, Any]] = []
    for key, name, short_label, plot_tag, runtime, mdl, params, ckpt_file in specs:
        ev = evaluate_model(mdl, test_loader)
        sz = save_and_measure_model_size(mdl, ckpts_dir / ckpt_file)
        lat = measure_pytorch_latency(
            mdl,
            warmup_single=bm["warmup_single"],
            iters_single=bm["iters_single"],
            warmup_batch=bm["warmup_batch"],
            iters_batch=bm["iters_batch"],
            batch_size=bm["latency_batch_size"],
            seed=cfg["seed"],
        )
        variants.append(
            {
                "key": key,
                "name": name,
                "short_label": short_label,
                "plot_tag": plot_tag,
                "runtime": runtime,
                "params": int(params),
                "test_acc": ev["acc"],
                "test_loss": ev["loss"],
                "size_bytes": sz["size_bytes"],
                "size_kb": sz["size_kb"],
                "size_mb": sz["size_mb"],
                "latency": lat,
            }
        )

    # Also evaluate dynamic-quantized pruned & distilled as supplementary records
    extra_dynamic: list[dict[str, Any]] = []
    for key, name, mdl, params, ckpt_file in [
        ("pruned_dynamic_quant", "Pruned + Dynamic Quant (INT8 Linear)", pruned_dynamic, count_parameters(pruned), "pruned_dynamic_int8.pt"),
        ("distilled_dynamic_quant", "Distilled + Dynamic Quant (INT8 Linear)", distilled_dynamic, count_parameters(distilled), "distilled_dynamic_int8.pt"),
    ]:
        ev = evaluate_model(mdl, test_loader)
        sz = save_and_measure_model_size(mdl, ckpts_dir / ckpt_file)
        lat = measure_pytorch_latency(
            mdl,
            warmup_single=bm["warmup_single"],
            iters_single=bm["iters_single"],
            warmup_batch=bm["warmup_batch"],
            iters_batch=bm["iters_batch"],
            batch_size=bm["latency_batch_size"],
            seed=cfg["seed"],
        )
        extra_dynamic.append(
            {
                "key": key,
                "name": name,
                "runtime": f"PyTorch INT8 ({backend})",
                "params": int(params),
                "test_acc": ev["acc"],
                "test_loss": ev["loss"],
                "size_bytes": sz["size_bytes"],
                "size_kb": sz["size_kb"],
                "size_mb": sz["size_mb"],
                "latency": lat,
            }
        )

    # Include ONNX Runtime baseline if available from Task 4
    onnx_json_path = results_dir / "onnx_results.json"
    if onnx_json_path.exists():
        onnx_data = load_json(onnx_json_path)["onnx_runtime_fp32"]
        variants.append(
            {
                "key": "baseline_onnx",
                "name": "Baseline (ONNX Runtime FP32)",
                "short_label": "Baseline (ORT FP32)",
                "plot_tag": "ORT FP32",
                "runtime": "ONNX Runtime CPU",
                "params": int(count_parameters(baseline)),
                "test_acc": onnx_data["onnxruntime_test_acc"],
                "test_loss": None,
                "size_bytes": onnx_data["size_bytes"],
                "size_kb": onnx_data["size_kb"],
                "size_mb": onnx_data["size_mb"],
                "latency": onnx_data["latency"],
            }
        )

    # Compute relative ratios against FP32 baseline
    base_rec = variants[0]
    for v in variants + extra_dynamic:
        v["acc_delta_vs_baseline"] = v["test_acc"] - base_rec["test_acc"]
        v["size_ratio_vs_baseline"] = base_rec["size_bytes"] / v["size_bytes"]
        v["single_speedup_vs_baseline"] = (
            base_rec["latency"]["single_p50_ms"] / v["latency"]["single_p50_ms"]
        )
        v["batch_speedup_vs_baseline"] = (
            base_rec["latency"]["batch_mean_ms"] / v["latency"]["batch_mean_ms"]
        )

    payload = {
        "system": collect_system_info(backend_info),
        "variants": variants,
        "supplementary_dynamic_combos": extra_dynamic,
    }
    save_json(payload, results_dir / "combined_variants_results.json")
    plot_variant_tradeoffs(payload, results_dir / "variant_tradeoffs.png")

    print("\n  Unified Variant Summary:")
    print(
        f"  {'Variant':34s} | {'Acc (%)':>7s} | {'Size (MB)':>9s} | "
        f"{'bs=1 p50':>9s} | {'bs=128 ms':>9s} | {'Thru img/s':>10s}"
    )
    print("  " + "-" * 92)
    for v in variants:
        print(
            f"  {v['name']:34s} | {v['test_acc']:7.2f} | {v['size_mb']:9.3f} | "
            f"{v['latency']['single_p50_ms']:7.3f}ms | {v['latency']['batch_mean_ms']:7.2f}ms | "
            f"{v['latency']['batch_throughput_samples_s']:10.0f}"
        )
    for v in extra_dynamic:
        print(
            f"  [extra] {v['name']:26s} | {v['test_acc']:7.2f} | {v['size_mb']:9.3f} | "
            f"{v['latency']['single_p50_ms']:7.3f}ms | {v['latency']['batch_mean_ms']:7.2f}ms | "
            f"{v['latency']['batch_throughput_samples_s']:10.0f}"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 8 Quantization and ONNX Export Suite")
    parser.add_argument(
        "--config",
        type=str,
        default="lab08/config.yaml",
        help="Path to Lab 8 YAML configuration.",
    )
    parser.add_argument(
        "--step",
        type=str,
        default="all",
        choices=["all", "manual", "dynamic", "static", "onnx", "combined", "plots"],
        help="Which Lab 8 step to execute.",
    )
    args = parser.parse_args()

    cfg_path = REPO_ROOT / args.config
    cfg = load_config(cfg_path)
    set_seed(int(cfg["seed"]))

    backend_info = detect_and_set_quant_backend(cfg["quantization"]["backend"])
    print(
        f"Lab 8 initialized | Backend={backend_info['backend']} | "
        f"PyTorch={backend_info['torch_version']} | Threads={backend_info['num_threads']} | "
        f"CPU={backend_info['machine']}"
    )

    results_dir = REPO_ROOT / cfg["paths"]["results_dir"]
    ckpts_dir = REPO_ROOT / cfg["paths"]["checkpoints_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpts_dir.mkdir(parents=True, exist_ok=True)

    if args.step == "plots":
        if (results_dir / "static_quant_results.json").exists():
            plot_calibration_sensitivity(
                load_json(results_dir / "static_quant_results.json"),
                results_dir / "calibration_sensitivity.png",
            )
        if (results_dir / "combined_variants_results.json").exists():
            plot_variant_tradeoffs(
                load_json(results_dir / "combined_variants_results.json"),
                results_dir / "variant_tradeoffs.png",
            )
        print("Regenerated plots from saved JSON results.")
        return

    d_cfg = cfg["data"]
    train_ds, _, test_ds = load_fashion_mnist_datasets(
        root=REPO_ROOT / d_cfg["root"],
        train_size=int(d_cfg["train_size"]),
        val_size=int(d_cfg["val_size"]),
        seed=int(cfg["seed"]),
        download=bool(d_cfg["download"]),
    )
    test_loader = DataLoader(test_ds, batch_size=int(d_cfg["eval_batch_size"]), shuffle=False)

    if args.step in ("all", "manual"):
        run_step_manual(cfg, test_loader, results_dir)
    if args.step in ("all", "dynamic"):
        run_step_dynamic(cfg, test_loader, backend_info, results_dir, ckpts_dir)
    if args.step in ("all", "static"):
        run_step_static(cfg, train_ds, test_loader, backend_info, results_dir, ckpts_dir)
    if args.step in ("all", "onnx"):
        run_step_onnx(cfg, test_loader, backend_info, results_dir, ckpts_dir)
    if args.step in ("all", "combined"):
        run_step_combined(cfg, train_ds, test_loader, backend_info, results_dir, ckpts_dir)


if __name__ == "__main__":
    main()
