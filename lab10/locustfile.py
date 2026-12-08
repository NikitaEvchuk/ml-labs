"""Locust load test for the FastAPI /predict endpoint."""

from pathlib import Path
from locust import HttpUser, task
import numpy as np

# Load one sample 28x28 normalized image once for all simulated users
DATA_PATH = Path(__file__).resolve().parent / "assets" / "test_1000.npz"
SAMPLE_IMAGE = (np.load(DATA_PATH)["images"][0].astype(np.float32) / 255.0).tolist()
PAYLOAD = {"image": SAMPLE_IMAGE}


class InferenceUser(HttpUser):
    """Simulated client sending continuous prediction requests."""

    @task
    def predict(self):
        self.client.post("/predict", json=PAYLOAD)
