"""Task 1: Manual symmetric quantization (8-bit, 4-bit, 2-bit; per-tensor vs per-channel)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .models import evaluate_model


def quantize_dequantize_symmetric(
    weight: torch.Tensor,
    num_bits: int,
    granularity: str = "per_tensor",
) -> dict[str, Any]:
    """Manually apply symmetric uniform quantization (zero_point = 0) and reconstruct W_hat.

    For signed symmetric b-bit quantization:
        q_max = 2^(b - 1) - 1   (8-bit: 127, 4-bit: 7, 2-bit: 1)
        scale = max(|W|) / q_max
        zero_point = 0
        W_q = clamp(round(W / scale), -q_max, q_max)   [stored as int8]
        W_hat = W_q.float() * scale
    """
    if num_bits not in (8, 4, 2):
        raise ValueError(f"Unsupported bit width: {num_bits}. Expected one of (8, 4, 2).")
    if granularity not in ("per_tensor", "per_channel"):
        raise ValueError(f"Unsupported granularity: {granularity}.")

    w = weight.detach().float().clone()
    q_max = (1 << (num_bits - 1)) - 1  # 127, 7, 1
    q_min = -q_max

    if granularity == "per_tensor":
        abs_max = w.abs().max()
        scale = torch.clamp(abs_max / float(q_max), min=1e-12)
        scale_broadcast = scale
        scale_summary = {
            "num_scales": 1,
            "scale_min": float(scale.item()),
            "scale_max": float(scale.item()),
            "scale_mean": float(scale.item()),
        }
    else:
        # Per output channel (dim=0): reduce over all trailing dimensions
        reduce_dims = tuple(range(1, w.ndim))
        abs_max_ch = w.abs().amax(dim=reduce_dims, keepdim=True)
        scale = torch.clamp(abs_max_ch / float(q_max), min=1e-12)
        scale_broadcast = scale
        scale_flat = scale.view(-1)
        scale_summary = {
            "num_scales": int(scale_flat.numel()),
            "scale_min": float(scale_flat.min().item()),
            "scale_max": float(scale_flat.max().item()),
            "scale_mean": float(scale_flat.mean().item()),
        }

    # Quantize to integer grid [-q_max, q_max] with zero_point = 0
    w_q = torch.clamp(torch.round(w / scale_broadcast), min=q_min, max=q_max).to(torch.int8)

    # Map back (dequantize) to FP32
    w_hat = w_q.float() * scale_broadcast

    # Error metrics
    err = w - w_hat
    mse = float(torch.mean(err ** 2).item())
    rmse = float(np.sqrt(mse))
    mae = float(torch.mean(err.abs()).item())
    max_abs_err = float(err.abs().max().item())

    signal_power = float(torch.mean(w ** 2).item())
    sqnr_db = float(10.0 * np.log10(signal_power / max(mse, 1e-30)))
    rel_l2_pct = float(100.0 * torch.norm(err) / torch.clamp(torch.norm(w), min=1e-12))

    zero_frac_pct = float(100.0 * (w_q == 0).float().mean().item())
    unique_levels = int(torch.unique(w_q).numel())

    return {
        "num_bits": num_bits,
        "granularity": granularity,
        "q_min": q_min,
        "q_max": q_max,
        "zero_point": 0,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "max_abs_error": max_abs_err,
        "sqnr_db": sqnr_db,
        "relative_l2_error_pct": rel_l2_pct,
        "zero_fraction_pct": zero_frac_pct,
        "unique_quant_levels_used": unique_levels,
        "max_possible_levels": 2 * q_max + 1,
        **scale_summary,
        "w_q": w_q,
        "w_hat": w_hat,
        "error_tensor": err,
    }


def run_manual_quantization_experiment(
    model: nn.Module,
    test_loader: DataLoader,
    target_tensor_name: str = "features.6.weight",
    bit_widths: tuple[int, ...] = (8, 4, 2),
) -> dict[str, Any]:
    """Run Task 1 manual quantization sweep on one weight tensor across bit widths & granularities."""
    state_dict = model.state_dict()
    if target_tensor_name not in state_dict:
        raise KeyError(f"Tensor '{target_tensor_name}' not found in model state_dict.")

    w_orig = state_dict[target_tensor_name].detach().float().clone()
    reduce_dims = tuple(range(1, w_orig.ndim))
    ch_abs_max = w_orig.abs().amax(dim=reduce_dims)

    baseline_eval = evaluate_model(model, test_loader)

    tensor_stats = {
        "tensor_name": target_tensor_name,
        "shape": list(w_orig.shape),
        "numel": int(w_orig.numel()),
        "num_output_channels": int(w_orig.shape[0]),
        "min": float(w_orig.min().item()),
        "max": float(w_orig.max().item()),
        "abs_max": float(w_orig.abs().max().item()),
        "mean": float(w_orig.mean().item()),
        "std": float(w_orig.std().item()),
        "channel_abs_max_min": float(ch_abs_max.min().item()),
        "channel_abs_max_median": float(ch_abs_max.median().item()),
        "channel_abs_max_max": float(ch_abs_max.max().item()),
        "channel_dynamic_range_ratio": float(
            (ch_abs_max.max() / torch.clamp(ch_abs_max.min(), min=1e-12)).item()
        ),
        "baseline_test_acc": baseline_eval["acc"],
        "baseline_test_loss": baseline_eval["loss"],
    }

    records: list[dict[str, Any]] = []
    reconstructions: dict[tuple[int, str], torch.Tensor] = {}

    for bits in bit_widths:
        for granularity in ("per_tensor", "per_channel"):
            res = quantize_dequantize_symmetric(w_orig, num_bits=bits, granularity=granularity)
            w_hat = res.pop("w_hat")
            w_q = res.pop("w_q")
            err = res.pop("error_tensor")

            # Verify integer bounds strictly respected
            assert int(w_q.min().item()) >= res["q_min"]
            assert int(w_q.max().item()) <= res["q_max"]

            # Measure end-to-end model accuracy when replacing ONLY this weight tensor
            model_copy = copy.deepcopy(model).eval()
            with torch.no_grad():
                sd_copy = model_copy.state_dict()
                sd_copy[target_tensor_name].copy_(w_hat)
            eval_res = evaluate_model(model_copy, test_loader)

            res["test_acc_single_layer_quant"] = eval_res["acc"]
            res["acc_drop_vs_baseline_pct"] = baseline_eval["acc"] - eval_res["acc"]
            records.append(res)
            reconstructions[(bits, granularity)] = w_hat
            del err

    # Compute per-tensor / per-channel MSE improvement ratios for each bit width
    comparisons: list[dict[str, Any]] = []
    for bits in bit_widths:
        pt = next(r for r in records if r["num_bits"] == bits and r["granularity"] == "per_tensor")
        pc = next(r for r in records if r["num_bits"] == bits and r["granularity"] == "per_channel")
        mse_reduction_factor = pt["mse"] / max(pc["mse"], 1e-30)
        sqnr_gain_db = pc["sqnr_db"] - pt["sqnr_db"]
        comparisons.append(
            {
                "num_bits": bits,
                "per_tensor_mse": pt["mse"],
                "per_channel_mse": pc["mse"],
                "mse_reduction_factor": float(mse_reduction_factor),
                "mse_reduction_pct": float(100.0 * (1.0 - pc["mse"] / max(pt["mse"], 1e-30))),
                "per_tensor_sqnr_db": pt["sqnr_db"],
                "per_channel_sqnr_db": pc["sqnr_db"],
                "sqnr_gain_db": float(sqnr_gain_db),
                "per_tensor_acc": pt["test_acc_single_layer_quant"],
                "per_channel_acc": pc["test_acc_single_layer_quant"],
            }
        )

    return {
        "tensor_stats": tensor_stats,
        "records": records,
        "comparisons": comparisons,
        "_w_orig": w_orig,
        "_reconstructions": reconstructions,
    }
