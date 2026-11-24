# Lab 8: Quantization and Export

## Overview
Post-training quantization and ONNX export experiments on **Fashion-MNIST** building on Lab 7's trained `OversizedCNN` baseline (~1.01M params), structured L2-pruned (`-50%` filters, ~488k params) CNN, and distilled `StudentCNN` (~99.6k params). Covers **Tasks 1–5** (Task 6 individual project milestone is deferred for now).

## Structure
- `config.yaml`: Single YAML configuration file driving all Lab 8 tasks.
- `src/`:
  - `models.py`: `QuantizableOversizedCNN`, `QuantizableStudentCNN` (with `QuantStub`, `DeQuantStub`, and `Conv+ReLU`/`Linear+ReLU` fusion), Lab 7 checkpoint loaders, and deterministic Fashion-MNIST dataset splits.
  - `manual_quant.py`: Task 1 hand-implemented symmetric quantization (`8-bit`, `4-bit`, `2-bit`) comparing per-tensor vs. per-channel scaling via MSE, SQNR, and single-layer test accuracy.
  - `ptq.py`: Tasks 2, 3, and 5 dynamic (`nn.Linear`) and static (full fused INT8) post-training quantization on `fbgemm`, 500-image representative calibration + sensitivity controls, disk size, and CPU latency benchmarking.
  - `onnx_export.py`: Task 4 `torch.onnx.export` (`opset=17`, dynamic batch size), `onnx.checker` validation, full 10k-sample numerical parity verification (`< 1e-4`), and ONNX Runtime CPU latency benchmarking.
  - `experiments.py`: Automated CLI runner for Tasks 1–5 and visualization generator.
- `results/`:
  - `manual_quant_results.json`, `manual_quant_analysis.png`: Task 1 manual quantization error & SQNR analysis.
  - `dynamic_quant_results.json`: Task 2 post-training dynamic quantization (`fbgemm`) metrics.
  - `static_quant_results.json`, `calibration_sensitivity.png`: Task 3 static quantization and calibration distribution ablation.
  - `onnx_results.json`: Task 4 ONNX export parity check and ONNX Runtime latency comparison.
  - `combined_variants_results.json`, `variant_tradeoffs.png`: Task 5 unified variant comparison table and Accuracy vs. Latency/Size Pareto plots.
- `report.md`: Complete engineering report with graded evidence, analysis, and Cloud/Edge/Mobile/TinyML deployment recommendations.

## Quickstart
Run the full Lab 8 suite (Tasks 1–5):
```bash
python lab08/src/experiments.py --step all
```

Run an individual stage (`manual`, `dynamic`, `static`, `onnx`, `combined`, `plots`):
```bash
python lab08/src/experiments.py --step onnx
```
