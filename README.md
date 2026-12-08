# ML Systems Engineering Labs

System benchmarks for Machine Learning Systems.

## Structure
- `lab01/`: Environment and first system measurements (Logistic Regression vs Random Forest on Breast Cancer Wisconsin).
- `lab02/`: Neural network from scratch in NumPy with analytical backpropagation and gradient checking.
- `lab03/`: Model architectures (MLP, CNN, Transformer) and efficiency benchmarking on FashionMNIST.
- `lab04/`: Data pipeline and quality (UCI Adult, schema validation, leakage-free transformation, feature engineering, data card).
- `lab05/`: Frameworks and automatic differentiation (scalar autograd engine, topological backprop, PyTorch autograd verification, eager vs traced/compiled execution, tensor contiguity benchmark).
- `lab06/`: YAML-driven CNN training pipeline, MLflow tracking, PyTorch profiling, DataLoader worker/batch-size/LR/optimizer/gradient-accumulation/resume studies, and individual project proposal.
- `lab07/`: Model compression via unstructured magnitude pruning (global and layer-wise), structured L2 filter pruning, dense vs. sparse storage/latency benchmarking, and knowledge distillation on FashionMNIST.
- `lab08/`: Manual symmetric quantization (8/4/2-bit, per-tensor vs. per-channel), dynamic & static PTQ (`fbgemm`), ONNX export & numerical validation (`<1e-4`), ONNX Runtime benchmarking, and combined pruning/distillation + quantization trade-off analysis (Tasks 1–5).
- `lab10/`: Deployment and MLOps — FastAPI ONNX inference service, pytest unit/API/regression tests, Locust load testing, GitHub Actions CI, request logging, and drift detection.
- `requirements.txt`: Pinned dependencies for reproducible runs.
