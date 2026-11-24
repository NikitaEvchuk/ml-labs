# Lab 8: Quantization and Export

**Student:** Mykyta Yevchuk (ID: 73369)  
**Environment:** Windows x86-64 CPU (`AMD64`, `6` PyTorch intra-op threads, `15.27 GB` RAM), `torch==2.3.1+cpu`, `onnx==1.16.1`, `onnxruntime==1.18.0`, Quantization Backend: **`fbgemm`** (`supported_engines=['none', 'onednn', 'x86', 'fbgemm']`)  
**Config & Runner:** [`lab08/config.yaml`](file:///c:/Users/nikit/Documents/repo/lab08/config.yaml), [`lab08/src/experiments.py`](file:///c:/Users/nikit/Documents/repo/lab08/src/experiments.py)  
**Scope Note:** Covers **Tasks 1–5** (manual quantization, dynamic PTQ, static PTQ + calibration analysis, ONNX export & validation, and combined compression + quantization deployment selection). Task 6 (individual project milestone) is intentionally deferred for now.

---

## 1. Manual Symmetric Quantization Analysis (Task 1)

We manually quantized the third convolutional layer weight tensor **`features.6.weight`** from the pretrained Lab 7 `OversizedCNN` baseline ([`quantize_dequantize_symmetric`](file:///c:/Users/nikit/Documents/repo/lab08/src/manual_quant.py#L17-L95), [`manual_quant_results.json`](file:///c:/Users/nikit/Documents/repo/lab08/results/manual_quant_results.json)):

- **Selected Tensor**: `features.6.weight`, shape `(160, 48, 3, 3)` (`69,120` FP32 weights, `160` output channels)
- **Weight Statistics**: `min = -0.2383`, `max = +0.1829`, `max(|W|) = 0.2383`, `std = 0.0397`
- **Channel Dynamic Range Spread**: `min_c max(|W_c|) = 0.000674`, `median_c = 0.1307`, `max_c = 0.2383` (**`353.4×`** dynamic range ratio across output channels)

### Symmetric Quantization Equations
For signed symmetric $b$-bit quantization ($b \in \{8, 4, 2\}$) with zero-point $z = 0$ and $q_{\max} = 2^{b-1} - 1 \in \{127, 7, 1\}$:

$$s = \frac{\max(|W|)}{q_{\max}}, \qquad W_q = \text{clamp}\!\left(\text{round}\!\left(\frac{W}{s}\right), -q_{\max}, q_{\max}\right), \qquad \hat{W} = s \cdot W_q$$

Per-tensor scaling uses a single scalar $s$ across all `69,120` weights, whereas per-channel scaling computes an independent scale $s_c = \max(|W_c|) / q_{\max}$ for each of the `160` output channels (`dim=0`).

### Error & Reconstruction Metrics Across Bit Widths

| Bit Width | $q_{\max}$ | Granularity | Scale(s) | Reconstruction MSE | RMSE | Max Abs Error | SQNR (dB) | Zero Fraction | Single-Layer Test Acc |
| :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **8-bit** | `127` | Per-Tensor | `1` (`1.88e-3`) | `2.897e-07` | `5.383e-4` | `9.380e-4` | `37.37 dB` | `3.94%` | `91.68%` (`-0.01%`) |
| **8-bit** | `127` | Per-Channel | `160` (`5.31e-6 – 1.88e-3`) | **`9.102e-08`** | `3.017e-4` | `9.321e-4` | **`42.40 dB`** | `2.08%` | **`91.69%`** (`0.00%`) |
| **4-bit** | `7` | Per-Tensor | `1` (`3.40e-2`) | `9.221e-05` | `9.603e-3` | `1.702e-2` | `12.34 dB` | `35.82%` | `91.67%` (`-0.02%`) |
| **4-bit** | `7` | Per-Channel | `160` (`9.63e-5 – 3.40e-2`) | **`2.990e-05`** | `5.468e-3` | `1.696e-2` | **`17.23 dB`** | `19.89%` | `91.47%` (`-0.22%`) |
| **2-bit** | `1` | Per-Tensor | `1` (`2.38e-1`) | `1.540e-03` | `3.925e-2` | `1.191e-1` | `0.11 dB` | **`99.50%`** | `45.82%` (`-45.87%`) |
| **2-bit** | `1` | Per-Channel | `160` (`6.74e-4 – 2.38e-1`) | **`1.149e-03`** | `3.390e-2` | `1.165e-1` | **`1.39 dB`** | `88.79%` | **`85.82%`** (`-5.87%`) |

![Manual Quantization Analysis](results/manual_quant_analysis.png)

**Analysis:**
1. **Exponential Error Growth with Bit Reduction**: Moving from `8-bit` (`255` symmetric levels) to `4-bit` (`15` levels) multiplies per-tensor MSE by **`318×`** (`2.90e-7` → `9.22e-5`, losing `25.0 dB` SQNR, matching the theoretical $\approx 6.02\text{ dB/bit}$ rule). Moving to symmetric `2-bit` (`3` ternary levels `{-1, 0, +1}`) pushes per-tensor SQNR down to `0.11 dB` (`98.7%` relative L2 error).
2. **Per-Tensor vs. Per-Channel Scaling**: Because output channel scales in `features.6.weight` span a `353×` range (right panel), per-tensor scaling lets a single high-magnitude filter (`0.2383`) dictate the step size for all `160` filters. Per-channel scaling reduces MSE by **`3.18×` (`-68.6%`, `+5.03 dB`)** at 8-bit and **`3.08×` (`-67.6%`, `+4.89 dB`)** at 4-bit while adding negligible metadata (`160` FP32 scales = `640` bytes vs. `69,120` weights).
3. **Catastrophic Collapse Rescued at 2-bit**: At 2-bit symmetric quantization, per-tensor scaling forces **`99.50%`** of weights in `features.6.weight` to round to `0` (since `|w| < 0.1191` maps to `0`), collapsing end-to-end test accuracy from `91.69%` to **`45.82%`**. Per-channel scaling preserves each filter's relative sign structure (`88.79%` zeros), rescuing test accuracy by **`+40.00%`** to **`85.82%`**.

---

## 2. Post-Training Dynamic Quantization (Task 2)

Post-training dynamic INT8 quantization (`torch.ao.quantization.quantize_dynamic` targeting `{nn.Linear}`, `dtype=torch.qint8`) was applied to `OversizedCNN` ([`apply_dynamic_quantization`](file:///c:/Users/nikit/Documents/repo/lab08/src/ptq.py#L46-L51), [`dynamic_quant_results.json`](file:///c:/Users/nikit/Documents/repo/lab08/results/dynamic_quant_results.json)):

- **Recorded Quantization Backend**: **`fbgemm`** (`torch.backends.quantized.engine = 'fbgemm'`, selected automatically for **AMD64** x86-64 CPU; Apple Silicon ARM64 would select `qnnpack`).
- **Quantized Modules**: `classifier.1` (`Linear(1440, 640)`) and `classifier.3` (`Linear(640, 10)`) converted to `DynamicQuantizedLinear` (`LinearPackedParams`, INT8 weights + runtime dynamic activation quantization). All three `Conv2d` layers remain FP32.

| Metric | FP32 Baseline (`OversizedCNN`) | Dynamic Quant (`fbgemm`, `nn.Linear`) | Change / Ratio |
| :--- | ---: | ---: | ---: |
| **Test Accuracy (%)** | `91.69%` | **`91.75%`** | `+0.06%` |
| **Test Loss** | `0.2320` | `0.2321` | `+0.0001` |
| **Serialized `.pt` Size** | `3.851 MB` (`4,038,412 B`) | **`1.198 MB`** (`1,256,040 B`) | **`3.22×` smaller** |
| **Single-Sample Latency (`bs=1` p50 / mean)** | `0.704 / 0.706 ms` | `0.696 / 0.695 ms` | `1.01×` |
| **Batched Latency (`bs=128` mean)** | `21.20 ms` | `20.93 ms` | `1.01×` |
| **Batched Throughput (`bs=128`)** | `6,037 img/s` | `6,116 img/s` | `+1.3%` |

**Analysis:**
- **Why Size Drops `3.22×` While Latency Barely Changes**: In `OversizedCNN`, the two `Linear` layers hold **`92.1%`** of total parameters (`928,650 / 1,008,586`), so quantizing `Linear` weights from FP32 to INT8 yields a `3.22×` on-disk reduction with zero accuracy loss (`+0.06%` slight noise regularization). However, `Conv2d` layers account for **`~85%` of total MACs** (`5.59M / 6.52M`) and remain in FP32 under dynamic quantization, while per-call runtime min/max activation quantization adds overhead on `Linear` inputs. Thus dynamic PTQ is ideal for **memory-bound linear/MLP/Transformer workloads** (Reddi §10.5.5.1), whereas CNNs require **static quantization** to accelerate convolutions.

---

## 3. Post-Training Static Quantization & Calibration Analysis (Task 3)

Static INT8 quantization was applied to `QuantizableOversizedCNN` ([`apply_static_quantization`](file:///c:/Users/nikit/Documents/repo/lab08/src/ptq.py#L112-L129), [`static_quant_results.json`](file:///c:/Users/nikit/Documents/repo/lab08/results/static_quant_results.json)):

1. **Operator Fusion**: Fused `features.0+1`, `features.3+4`, `features.6+7` (`Conv2d + ReLU` → `ConvReLU2d`) and `classifier.1+2` (`Linear + ReLU` → `LinearReLU`), eliminating intermediate dequantize/requantize boundaries.
2. **QConfig (`fbgemm`)**: `HistogramObserver(reduce_range=True)` for activations (asymmetric uint8) and `PerChannelMinMaxObserver(qscheme=per_channel_symmetric)` for weights (int8).
3. **Calibration**: Forward pass over **`500` random training images** (`seed=42`, covering all 10 Fashion-MNIST classes with `36–69` samples per class, `mean=-0.051`, `std=0.972`, `range=[-0.810, +2.023]`).

| Metric | FP32 Baseline | Static Quant (`fbgemm`, 500 Train Imgs) | Change / Ratio |
| :--- | ---: | ---: | ---: |
| **Test Accuracy (%)** | `91.69%` | **`91.67%`** | **`-0.02%`** |
| **Test Loss** | `0.2320` | `0.2318` | `-0.0002` |
| **Serialized `.pt` Size** | `3.851 MB` (`4,038,412 B`) | **`0.988 MB`** (`1,035,914 B`) | **`3.90×` smaller** |
| **Single-Sample Latency (`bs=1` p50 / mean)** | `0.718 / 0.716 ms` | **`0.625 / 0.604 ms`** | **`1.15×` faster** |
| **Batched Latency (`bs=128` mean)** | `21.10 ms` | **`8.27 ms`** | **`2.55×` faster** |
| **Batched Throughput (`bs=128`)** | `6,066 img/s` | **`15,470 img/s`** | **`2.55×`** |

### Why the Calibration Subset Must Represent Real Data

In static PTQ, activation scales $s_a$ and zero-points $z_a$ are **frozen after calibration** and reused for every future inference sample (Reddi §10.5.5.1). If the calibration set fails to match the true production input distribution, two failure modes occur:
- **Over-wide / Outlier-skewed Calibration Range** (e.g., forgetting input normalization or calibrating on range-shifted data): Observers inflate $s_a$ to cover non-real extremes, wasting most of the `256` INT8 levels on empty range and compressing real activations into a handful of coarse bins (high rounding noise).
- **Under-wide / Narrow Calibration Range** (e.g., calibrating on dark or missing-class images whose feature maps never excite specific filters): Real test activations exceed the observed `[min, max]` bounds and get **hard-clipped** (high saturation error).

To verify this empirically, we compared our representative 500-image training subset against three non-representative 500-sample calibration controls:

| Calibration Subset (500 Samples) | Static INT8 Test Acc | Test Loss | Delta vs. FP32 | Interpretation |
| :--- | ---: | ---: | ---: | :--- |
| **FP32 Baseline (Reference)** | `91.69%` | `0.2320` | `0.00%` | Unquantized reference |
| **Representative 500 Train Images** | **`91.67%`** | `0.2318` | **`-0.02%`** | Matches real test activation histograms across all 10 classes |
| **Single-Class (Class 0: T-shirt Only)** | `91.69%` | `0.2316` | `0.00%` | Fashion-MNIST classes share similar grayscale contrast/range, masking single-class drift here (riskier on multi-domain RGB datasets) |
| **Random Gaussian Noise $\mathcal{N}(0,1)$** | `91.68%` | `0.2330` | `-0.01%` | Standardized Fashion-MNIST happens to have `mean≈0, std≈1`, so input range coincidentally aligns (`loss` slightly worse) |
| **10× Range-Shifted Inputs** | **`89.95%`** | `0.2781` | **`-1.74%`** | Observer inflates activation scale ~10× (wasting ~3.3 bits of INT8 precision), visibly degrading accuracy and loss |

![Calibration Subset Sensitivity](results/calibration_sensitivity.png)

---

## 4. ONNX Export, Parity Validation & ONNX Runtime Benchmark (Task 4)

The FP32 `OversizedCNN` baseline was exported using `torch.onnx.export` (`opset_version=17`, `do_constant_folding=True`, dynamic batch dimension `batch_size`), validated with `onnx.checker.check_model`, and executed in `onnxruntime==1.18.0` (`CPUExecutionProvider`, `ORT_ENABLE_ALL`, `intra_op_num_threads=6` matching PyTorch) ([`onnx_export.py`](file:///c:/Users/nikit/Documents/repo/lab08/src/onnx_export.py), [`onnx_results.json`](file:///c:/Users/nikit/Documents/repo/lab08/results/onnx_results.json)):

- **Exported Graph**: `13` clean ONNX operators (`3×[Conv, Relu, MaxPool] -> Flatten -> Gemm -> Relu -> Gemm`), `3.850 MB` (`4,037,088 B`), **`onnx.checker.check_model` PASSED**.
- **Numerical Agreement Check (Target `< 1e-4`)**:
  - Single sample (`bs=1`) max absolute logit difference: **`1.431e-06`**
  - First batch (`bs=256`) max absolute logit difference: **`4.768e-06`**
  - **Entire 10,000-image Fashion-MNIST test set** max absolute logit difference: **`5.722e-06`** (`17.5×` tighter than the `1e-4` threshold; mean abs diff `6.203e-07`)
  - **Top-1 Prediction Agreement**: **`100.00%`** (`10,000 / 10,000` identical predictions; test accuracy `91.69%` vs. `91.69%`)

| Runtime (Same FP32 Baseline Model) | Size (MB) | Max Diff vs. PyTorch | `bs=1` p50 (ms) | `bs=1` Mean (ms) | `bs=128` Mean (ms) | Throughput (`bs=128`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch Eager FP32** (`6` threads) | `3.851` | `0.0` (ref) | `0.716 ms` | `0.733 ms` | `20.62 ms` | `6,206 img/s` |
| **ONNX Runtime FP32** (`6` threads, `ORT_ENABLE_ALL`) | `3.850` | **`5.722e-06`** (`PASS`) | **`0.175 ms`** (**`4.09×`**) | **`0.176 ms`** (**`4.15×`**) | **`8.98 ms`** (**`2.30×`**) | **`14,251 img/s`** |

**Why ONNX Runtime Is `4.09×` Faster at `bs=1` Even in FP32:**
At small batch sizes (`bs=1`), PyTorch eager execution spends a large fraction of wall-clock time on Python/C++ ATen dispatcher overhead and unfused operator launches. ONNX Runtime compiles the static 13-node graph once (`ORT_ENABLE_ALL`), fuses `Conv+Relu` and `Gemm+Relu` kernels in C++, optimizes NHWC/NCHW memory layouts, and eliminates Python dispatch overhead between layers—cutting `bs=1` median latency from `0.716 ms` to **`0.175 ms`** and boosting batched throughput by **`2.30×`**.

---

## 5. Combined Compression + Quantization & Deployment Selection (Task 5)

We combined Lab 7's **Structured L2 Filter-Pruned (`-50%` filters)** model (`487,946` params) and **Distilled `StudentCNN`** (`99,550` params) with `fbgemm` INT8 quantization and evaluated every variant under identical CPU benchmark settings ([`combined_variants_results.json`](file:///c:/Users/nikit/Documents/repo/lab08/results/combined_variants_results.json)):

### Unified Variant Comparison Table

| Model Variant | Runtime / Precision | Params | Test Acc | $\Delta$ Acc | Disk Size | Size Ratio | `bs=1` p50 (ms) | `bs=128` Mean (ms) | Throughput (img/s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | PyTorch FP32 | 1,008,586 | `91.69%` | `0.00%` | `3.851 MB` | `1.00×` | `0.693 ms` | `21.04 ms` | `6,084` |
| **Pruned (Structured -50%)** | PyTorch FP32 | 487,946 | `90.84%` | `-0.85%` | `1.866 MB` | `2.06×` | `0.411 ms` | `9.63 ms` | `13,295` |
| **Distilled (`StudentCNN`)** | PyTorch FP32 | 99,550 | `89.46%` | `-2.23%` | `0.383 MB` | `10.06×` | `0.293 ms` | `8.47 ms` | `15,116` |
| **Dynamic Quant** | PyTorch INT8 (`fbgemm`, Linear) | 1,008,586 | **`91.75%`** | **`+0.06%`** | `1.198 MB` | `3.22×` | `0.800 ms` | `20.49 ms` | `6,246` |
| **Static Quant** | PyTorch INT8 (`fbgemm`, Full) | 1,008,586 | `91.67%` | `-0.02%` | `0.988 MB` | `3.90×` | `0.641 ms` | `7.89 ms` | `16,222` |
| **Pruned + Static Quant** | PyTorch INT8 (`fbgemm`, Full) | 487,946 | `90.84%` | `-0.85%` | `0.489 MB` | **`7.87×`** | `0.601 ms` | `5.44 ms` | `23,530` |
| **Distilled + Static Quant** | PyTorch INT8 (`fbgemm`, Full) | 99,550 | `89.30%` | `-2.39%` | **`0.105 MB`** (`107.8 KB`) | **`36.59×`** | `0.514 ms` | **`4.86 ms`** | **`26,336`** |
| *Baseline (ONNX Runtime)* | *ORT CPU FP32* | *1,008,586* | *`91.69%`* | *`0.00%`* | *`3.850 MB`* | *`1.00×`* | ***`0.175 ms`*** | *`8.98 ms`* | *`14,251`* |

*Supplementary dynamic-quantization combinations: `Pruned + Dynamic Quant` achieves `90.84%`, `0.530 MB`, `0.558 ms` (`bs=1`), `9.79 ms` (`bs=128`); `Distilled + Dynamic Quant` achieves `89.41%`, `0.114 MB`, `0.518 ms` (`bs=1`), `8.80 ms` (`bs=128`). Static quantization strictly dominates dynamic quantization on both size and batched latency for CNNs.*

![Accuracy vs Latency and Model Size](results/variant_tradeoffs.png)

### Key Engineering Insights
1. **Multiplicative Compression Works Cleanly**: Combining orthogonal techniques from Reddi §10.4–10.5 stacks nearly without extra accuracy degradation:
   - `Pruned (-50% filters) + Static INT8` preserves the **exact** `90.84%` accuracy of the FP32 pruned model (`0.00%` quantization drop) while cutting disk size **`7.87×`** (`3.85 MB → 0.489 MB`) and accelerating batched inference **`3.87×`** (`21.04 ms → 5.44 ms`, `23,530 img/s`).
   - `Distilled + Static INT8` loses only `-0.16%` from quantization (`89.46% → 89.30%`) while shrinking the model **`36.6×`** to **`107.8 KB`** and hitting **`26,336 img/s`** (`4.33×` faster than baseline).
2. **Single-Sample Dispatch Overhead vs. Batched SIMD Amortization**: Notice that for very small CNNs (`StudentCNN`, `Pruned -50%`), PyTorch eager INT8 `fbgemm` is *slower* at `bs=1` (`0.514 ms` vs `0.293 ms` FP32) because per-call `Quantize`/`DeQuantize` and quantized kernel dispatch overhead exceeds the tiny compute savings on a single `28×28` image. Once batched (`bs=128`), INT8 AVX2 SIMD throughput dominates (`4.86 ms` vs `8.47 ms`). For ultra-low `bs=1` latency, exporting to a compiled runtime (like **ONNX Runtime**, which cut FP32 `bs=1` latency by `4.09×`) is essential.

### Platform-Specific Deployment Selection (Reddi §10.8)

| Deployment Target | Selected Variant (+ Export Format) | Why This Variant Fits Platform Constraints |
| :--- | :--- | :--- |
| **Cloud** (Server CPU / GPU clusters, high throughput & SLA-critical accuracy) | **Baseline (ONNX Runtime FP32)** for ultra-low `bs=1` latency (`0.175 ms`, `91.69%`), or **Static Quant (`Baseline INT8`)** (exported to ONNX/TensorRT INT8) for high-throughput batched serving (`16,222 img/s`, `91.67%`, `-0.02%`) | Cloud servers have ample RAM/storage (`3.85 MB` is negligible), so sacrificing `1–2%` accuracy via pruning/distillation is unnecessary. ONNX Runtime gives **`4.09×` lower single-request tail latency** with exact FP32 parity, while Static INT8 maximizes **batched requests/dollar** (`2.67×` throughput at `-0.02%` accuracy). |
| **Edge** (On-premise gateways, retail kiosks, Jetson / x86 industrial boxes) | **Pruned + Static Quant (INT8)** (`90.84%`, `0.489 MB`, `5.44 ms` @ `bs=128`, `23,530 img/s`) | Edge boxes run multi-stream camera feeds under tight power/thermal budgets (`10–30 W`) without datacenter GPUs. `Pruned + Static Quant` sits cleanly on the Pareto knee: **`7.87×` smaller** (fits comfortably in L2/L3 cache) and **`3.87×` higher batched throughput** while keeping accuracy above `90.8%`. |
| **Mobile** (Smartphones / tablets — ARM NEON / Apple Silicon, battery & app-bundle constrained) | **Pruned + Static Quant (INT8)** (if accuracy >`90.5%` is required, `0.489 MB`) or **Distilled + Static Quant (INT8)** (`0.105 MB`, `89.30%`) compiled with **`qnnpack` / XNNPACK / ONNX Runtime Mobile** | Mobile apps face strict binary size budgets, thermal throttling, and single-frame (`bs=1`) interactivity. Deploying via an ARM-optimized runtime (`qnnpack` / ORT Mobile / ExecuTorch) eliminates PyTorch eager `bs=1` dispatch overhead while keeping the model under `0.5 MB` (zero-latency RAM load and minimal battery drain per inference). |
| **TinyML** (Microcontrollers: Cortex-M4/M7, ESP32 — `256 KB–1 MB` Flash, `64–256 KB` SRAM, no FPU/OS) | **Distilled + Static Quant (INT8)** (`107.8 KB` weights, `89.30%`), deployed via **TFLite Micro / CMSIS-NN** (full integer INT8 pipeline) | TinyML MCUs cannot hold `0.49–3.85 MB` models or execute FP32 efficiently. `Distilled + Static Quant` compresses weights **`36.6×`** to **`~108 KB`** (`~100 KB` raw INT8 payload), fitting inside `256 KB–512 KB` Flash alongside peak activation tensor arena (`16×28×28 = 12.5 KB` INT8 in SRAM) while requiring zero floating-point operations. If an application demands `>90%` accuracy at MCU scale, **Quantization-Aware Training (QAT, Reddi §10.5.5.2)** + tuned knowledge distillation on `StudentCNN` would recover the remaining gap. |
