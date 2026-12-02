"""
Automated unit test for FastAPI backend endpoints.
"""

from pathlib import Path
from fastapi.testclient import TestClient
from backend.main import app
from backend.config import DATASET_DIR

client = TestClient(app)


def test_all():
    print("1. Testing GET /api/health ...")
    res = client.get("/api/health")
    assert res.status_code == 200, res.text
    print("Health response:", res.json())

    print("\n2. Testing GET /api/samples ...")
    res = client.get("/api/samples?limit_per_class=2")
    assert res.status_code == 200, res.text
    samples = res.json().get("samples", [])
    print(f"Retrieved {len(samples)} sample images.")
    assert len(samples) > 0

    print("\n3. Testing GET /api/dataset/stats ...")
    res = client.get("/api/dataset/stats")
    assert res.status_code == 200, res.text
    stats = res.json()
    print(f"Total dataset images: {stats.get('total_images')}")
    print("8-class breakdown:", stats.get("classes_8"))
    assert stats.get("total_images") == 5837

    print("\n4. Testing GET /api/benchmarks ...")
    res = client.get("/api/benchmarks")
    assert res.status_code == 200, res.text
    benchmarks = res.json()
    print("ABO benchmark count:", len(benchmarks.get("abo", [])))
    print("8-class benchmark count:", len(benchmarks.get("8class", [])))

    print("\n5. Testing POST /api/predict (CNN model, ABO target) ...")
    sample_file = DATASET_DIR / "A+" / "cluster_0_2609.BMP"
    assert sample_file.exists(), f"Sample image {sample_file} not found"
    with open(sample_file, "rb") as f:
        res = client.post(
            "/api/predict",
            data={"model_type": "cnn", "target_type": "abo"},
            files={"file": ("sample.bmp", f, "image/bmp")},
        )
    assert res.status_code == 200, res.text
    data = res.json()
    print(f"Predicted Class: {data.get('predicted_class')}")
    print(f"Confidence: {data.get('confidence_pct')}")
    print(f"Latency: {data.get('latency_ms')} ms")
    print(f"Probabilities: {data.get('probabilities')}")
    assert "images" in data
    assert "raw_base64" in data["images"]
    assert "clahe_base64" in data["images"]

    print("\n6. Testing POST /api/predict (Random Forest, 8-class target) ...")
    with open(sample_file, "rb") as f:
        res = client.post(
            "/api/predict",
            data={"model_type": "random_forest", "target_type": "8class"},
            files={"file": ("sample.bmp", f, "image/bmp")},
        )
    assert res.status_code == 200, res.text
    rf_data = res.json()
    print(f"RF Predicted Class: {rf_data.get('predicted_class')}")
    print(f"RF Confidence: {rf_data.get('confidence_pct')}")
    print(f"RF Latency: {rf_data.get('latency_ms')} ms")

    print("\n7. Testing GET / (HTML index page) ...")
    res = client.get("/")
    assert res.status_code == 200, res.text
    assert "Blood Group Prediction" in res.text
    print("Index page served successfully with size:", len(res.text), "bytes")

    print("\n=======================================================")
    print("ALL 7 ENDPOINT TESTS PASSED WITH 100% SUCCESS!")
    print("=======================================================")


if __name__ == "__main__":
    test_all()
