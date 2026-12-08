# Lab 10: Deployment and MLOps — Simple Report

## 1. Model Artifact and Schemas
- **Selected Artifact:** `lab10/model/model.onnx` (exported in Lab 8 from the Fashion-MNIST baseline CNN: 3.85 MB, 91.69% full test accuracy, 0.175 ms offline p50 in ONNX Runtime CPU).
- **Input Schema (`POST /predict`):** JSON object `{"image": [[...]]}` containing a `28×28` grayscale `float32` array normalized to `[0.0, 1.0]`. Internally standardized with Fashion-MNIST `(x - 0.2860) / 0.3530` and reshaped to `(1, 1, 28, 28)`.
- **Output Schema:** JSON object with `probabilities` (10 class probabilities summing to 1.0), `predicted_class` (`0..9`), and `confidence`.

---

## 2. FastAPI REST Service (`lab10/app.py`, `lab10/preprocess.py`)
- Loads `model.onnx` **once at startup** inside FastAPI's `lifespan` handler.
- `GET /health` returns `{"status": "ok", "model_loaded": true}`.
- `POST /predict` validates JSON structure, exact `(28, 28)` shape, finite numbers (no NaN/Inf), and pixel range `[0.0, 1.0]`, returning clear HTTP `400` errors on invalid inputs.
- Logs every valid request to `lab10/logs/requests.jsonl` (`time`, `input_hash`, `input_mean`, `prediction`, `confidence`, `latency_ms`).

---

## 3. Automated Testing (`lab10/tests/`)
All 13 pytest tests pass (`pytest lab10/tests -v`):
- **Preprocessing unit tests (`test_preprocess.py`):** 7 tests covering valid normalization/shape, wrong shape, 1D input, negative pixels, pixels > 1.0, NaN values, and softmax sum.
- **API tests (`test_api.py`):** 5 `TestClient` tests covering `/health`, valid `/predict` + JSONL logging, and HTTP 400 responses for wrong shape, out-of-range values, and missing `image` key.
- **Regression test (`test_regression.py`):** Evaluates the model on 1,000 fixed Fashion-MNIST test images (`lab10/assets/test_1000.npz`).
  - Lab 8 accuracy: `0.9169` → threshold: `0.9169 - 0.02 = 0.8969`.
  - Measured accuracy on the 1,000 fixed images: **`0.9300`** (`>= 0.8969`, PASS).

---

## 4. Load Testing with Locust (`lab10/locustfile.py`, `lab10/run_load_test.py`)
Tested against a single local `uvicorn` worker for 12 seconds per concurrency level (0 failures across all runs):

| Concurrency (Users) | Requests | Failures | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,297 | 0 | 296.34 | 3.0 | 4.0 | 6.0 |
| 10 | 5,381 | 0 | 485.78 | 19.0 | 26.0 | 51.0 |
| 50 | 5,075 | 0 | 457.96 | 96.0 | 140.0 | 180.0 |
| 100 | 5,036 | 0 | 452.32 | 200.0 | 240.0 | 800.0 |

### Comparison with Offline Results
*(Note: Lab 9 is not present in this repository, so online latency is compared against the Lab 8 offline single-sample ONNX Runtime benchmark in `lab08/results/onnx_results.json`.)*
- **Offline ONNX Runtime (batch=1):** `p50 = 0.175 ms`, `p95 = 0.199 ms`.
- **Online FastAPI (concurrency=1):** `p50 = 3.0 ms`, `p95 = 4.0 ms` (~17× higher than offline inference alone) due to HTTP/TCP overhead, JSON parsing of 784 floats, input validation, SHA-256 hashing, and synchronous file logging.
- **High concurrency (10 → 100 users):** Throughput saturates near ~450–485 req/s on a single worker, so requests queue and p50/p99 latency increase sharply (`p50: 19 ms → 200 ms`, `p99: 51 ms → 800 ms`).

---

## 5. GitHub Actions CI (`.github/workflows/lab10-ci.yml`)
- Runs on every `push` and `pull_request`: installs `lab10/requirements-ci.txt` and runs `pytest lab10/tests -v`.
- **Passing run:** `pytest lab10/tests -v` → `13 passed in 1.13s` (regression accuracy `0.9300 >= 0.8969`).
- **Deliberately failing run:** Setting `LAB10_ACCURACY_THRESHOLD=0.99` causes `test_regression_accuracy_on_1000_images` to fail with:
  ```text
  AssertionError: Regression failed: accuracy 0.9300 < threshold 0.9900
  FAILED lab10/tests/test_regression.py::test_regression_accuracy_on_1000_images
  1 failed, 12 passed in 1.39s
  ```
  *(To also show both runs in GitHub Actions UI once ready to push, push a temporary threshold change to trigger a red run, then revert it for a green run.)*

---

## 6. Monitoring, Drift Detection, Policy, and Technical Debt

### Request Logging (`lab10/logs/requests.jsonl`)
Sample logged request:
```json
{"time": "2026-12-08T17:07:14.003594+00:00", "input_hash": "24c91b3c704c51f4", "input_mean": 0.167347, "prediction": 9, "confidence": 0.999534, "latency_ms": 7.9162}
```

### Drift Detection & Alert Demonstration (`lab10/monitor.py`, `lab10/logs/drift_alerts.log`)
Compares recent request `input_mean` values (200 requests) against the training reference distribution (`lab10/assets/train_ref.npy`, 5,000 training images, mean `0.2861`) using two-sample KS test (`scipy.stats.ks_2samp`) and PSI. Alerts trigger if `p < 0.01` or `PSI > 0.2`.

| Scenario | Ref Mean | Recent Mean | KS Stat | p-value | PSI | Status |
|---|---:|---:|---:|---:|---:|---|
| Normal traffic (200 test images) | 0.2861 | 0.2950 | 0.0712 | `0.2718` | 0.0491 | **OK** |
| Simulated drift (`+0.25` brightness shift) | 0.2861 | 0.5225 | 0.6432 | `1.413e-77` | 6.9463 | **ALERT** |

Logged alert output (`lab10/logs/drift_alerts.log`):
```text
[2026-12-08T17:07:14.677733+00:00] [OK] scenario=normal_traffic ks_stat=0.0712 p_value=2.718e-01 psi=0.0491 (thresholds: p < 0.01 or PSI > 0.2)
[2026-12-08T17:07:15.256343+00:00] [ALERT] scenario=shifted_drift_plus_0.25 ks_stat=0.6432 p_value=1.413e-77 psi=6.9463 (thresholds: p < 0.01 or PSI > 0.2)
```

### Retraining Trigger Policy
1. **Data Drift Trigger:** Automatically schedule retraining if a drift alert (`p < 0.01` or `PSI > 0.2`) fires for **3 consecutive days**.
2. **Performance Trigger:** Immediately trigger retraining if labeled evaluation accuracy drops by **> 5%** below the baseline (`< 86.69%`).
3. **Validation Gate:** Any newly trained candidate model must pass the pytest unit, API, and regression suite before replacing `model.onnx`.

### Two Sources of Hidden Technical Debt
1. **Training–Serving Preprocessing Coupling (Glue Code / Pipeline Jungle):** The normalization constants (`MEAN = 0.2860`, `STD = 0.3530`) are duplicated in `lab10/preprocess.py` instead of being embedded inside the ONNX graph or loaded from shared model metadata. If training preprocessing changes later, serving can silently receive mis-scaled inputs.
2. **Synchronous Local File Logging and Manual Model Artifact Management:** Every `/predict` request appends synchronously to a local `requests.jsonl` file without rotation or async buffering, which hurts tail latency under load and risks filling disk space. In addition, `model.onnx` is copied manually into `lab10/model/` with no automated model registry or version pinning.

---

## 7. Task 7 Status
Skipped per request (no commit or individual project milestone yet).
