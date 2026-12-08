"""Monitoring and drift detection demo (KS test + PSI) using logged requests."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
from scipy.stats import ks_2samp

# Allow running directly via `python lab10/monitor.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lab10.app import app

BASE_DIR = Path(__file__).resolve().parent
TRAIN_REF_PATH = BASE_DIR / "assets" / "train_ref.npy"
TEST_DATA_PATH = BASE_DIR / "assets" / "test_1000.npz"
LOG_PATH = BASE_DIR / "logs" / "requests.jsonl"
ALERT_LOG_PATH = BASE_DIR / "logs" / "drift_alerts.log"
RESULTS_PATH = BASE_DIR / "results" / "drift_results.json"


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and recent values."""
    edges = np.quantile(expected, np.linspace(0.0, 1.0, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    # Small epsilon avoids division by zero or log(0)
    eps = 1e-6
    exp_pct = np.clip(exp_counts / len(expected), eps, None)
    act_pct = np.clip(act_counts / len(actual), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def check_drift(reference: np.ndarray, recent: np.ndarray, label: str) -> dict:
    """Compare recent input means against training reference with KS test and PSI."""
    ks_stat, p_value = ks_2samp(reference, recent)
    psi = compute_psi(reference, recent)
    alert = bool(p_value < 0.01 or psi > 0.2)

    result = {
        "scenario": label,
        "n_recent": int(len(recent)),
        "ref_mean": round(float(reference.mean()), 4),
        "recent_mean": round(float(recent.mean()), 4),
        "ks_stat": round(float(ks_stat), 4),
        "p_value": float(p_value),
        "psi": round(float(psi), 4),
        "alert": alert,
    }

    status = "ALERT" if alert else "OK"
    timestamp = datetime.now(timezone.utc).isoformat()
    line = (
        f"[{timestamp}] [{status}] scenario={label} "
        f"ks_stat={result['ks_stat']} p_value={result['p_value']:.3e} psi={result['psi']} "
        f"(thresholds: p < 0.01 or PSI > 0.2)"
    )
    print(line)
    with ALERT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    return result


def main():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Start with clean demo logs
    LOG_PATH.write_text("", encoding="utf-8")
    ALERT_LOG_PATH.write_text("", encoding="utf-8")

    train_ref = np.load(TRAIN_REF_PATH)
    test_images = np.load(TEST_DATA_PATH)["images"][:200].astype(np.float32) / 255.0

    with TestClient(app) as client:
        # 1. Send 200 normal test images through /predict
        for img in test_images:
            resp = client.post("/predict", json={"image": img.tolist()})
            assert resp.status_code == 200

        records = [json.loads(line) for line in LOG_PATH.read_text(encoding="utf-8").splitlines()]
        normal_means = np.array([r["input_mean"] for r in records[-200:]], dtype=np.float32)
        normal_res = check_drift(train_ref, normal_means, label="normal_traffic")

        # 2. Simulate input drift by shifting brightness (+0.25, clipped to [0, 1])
        drifted_images = np.clip(test_images + 0.25, 0.0, 1.0)
        for img in drifted_images:
            resp = client.post("/predict", json={"image": img.tolist()})
            assert resp.status_code == 200

        records = [json.loads(line) for line in LOG_PATH.read_text(encoding="utf-8").splitlines()]
        drifted_means = np.array([r["input_mean"] for r in records[-200:]], dtype=np.float32)
        drifted_res = check_drift(train_ref, drifted_means, label="shifted_drift_plus_0.25")

    output = {
        "total_logged_requests": len(records),
        "normal": normal_res,
        "drifted": drifted_res,
    }
    RESULTS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved drift results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
