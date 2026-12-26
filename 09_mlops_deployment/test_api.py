"""Project 09 (Part 3) - API tests using FastAPI TestClient
=========================================================
Covers: health check, sample fetch, happy-path prediction,
wrong-length validation (422), unknown route (404), metrics counter.

Run: python train.py  then  python test_api.py
(TestClient needs httpx installed - already in requirements.txt)
"""

from fastapi.testclient import TestClient

from app import app


def main():
    with TestClient(app) as client:   # 'with' triggers the lifespan startup (loads model)
        # 1. health
        r = client.get("/health")
        assert r.status_code == 200, r.text
        assert r.json()["model_loaded"] is True
        print("PASS /health ->", r.json())

        # 2. sample input from metadata
        r = client.get("/sample")
        assert r.status_code == 200, r.text
        sample = r.json()
        print("PASS /sample -> expected label:", sample["expected_label"],
              "| n features:", len(sample["features"]))

        # 3. happy path prediction
        r = client.post("/predict", json={"features": sample["features"]})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["prediction"] in (0, 1)
        assert 0.0 <= body["probability_malignant"] <= 1.0
        print("PASS /predict ->", body)

        # 4. validation error: wrong number of features -> 422
        r = client.post("/predict", json={"features": [1.0, 2.0]})
        assert r.status_code == 422, r.text
        print("PASS /predict wrong length -> 422:", r.json()["detail"])

        # 5. validation error: wrong type -> 422
        r = client.post("/predict", json={"features": "not-a-list"})
        assert r.status_code == 422, r.text
        print("PASS /predict wrong type -> 422")

        # 6. unknown route -> 404
        r = client.get("/does-not-exist")
        assert r.status_code == 404
        print("PASS unknown route -> 404")

        # 7. metrics counters
        r = client.get("/metrics")
        assert r.status_code == 200, r.text
        metrics = r.json()
        assert metrics["prediction_count"] >= 1
        print("PASS /metrics ->", metrics)

    print("\nAll API tests passed.")


if __name__ == "__main__":
    main()
