# Project 09 - Model API with FastAPI + Docker (MLOps)

> Visual overview: **[FLOWCHART.png](FLOWCHART.png)** (whole topic in one image) | Full study material: **[STUDY_GUIDE.md](STUDY_GUIDE.md)** (all concepts, algorithms, techniques) | Concept-by-concept references & reference projects: **[REFERENCES.md](REFERENCES.md)**

**Goal:** Take a trained model out of a notebook and serve it as a real, tested, containerized HTTP API -
the way production ML systems work.

## Concepts covered
- **Training script** (`train.py`): load data, split, train, evaluate, save model artifact
- **Model persistence**: `joblib.dump` (model) + `metadata.json` (feature names, metrics, sample input)
- **Serving API** (`app.py`, FastAPI):
  - `GET /health` - liveness/readiness check
  - `GET /sample` - example input from metadata
  - `POST /predict` - JSON in, JSON out
  - `GET /metrics` - model metrics + request/prediction counters + uptime
  - Pydantic request/response models (schema validation, 422 on bad input)
  - `lifespan` startup: load model once at boot
  - Error handling (503 if model missing, 422 wrong feature count, 500 prediction errors)
  - Logging middleware: method, path, status, latency in ms
- **Testing** (`test_api.py`): FastAPI `TestClient`, health check, happy path, validation error path
- **Containerization** (`Dockerfile`): python slim base, install deps, train at build time, run uvicorn on port 8000
- **Deployment concepts** (README): hosting options, environment variables, monitoring, drift, cost

## Files
- `train.py` - trains RandomForest on breast-cancer dataset, saves `models/`
- `app.py` - FastAPI service
- `test_api.py` - API tests
- `Dockerfile`, `.dockerignore` - container build
- `requirements.txt`

## How to run (locally)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python train.py          # creates models/model.joblib + metadata.json
python test_api.py       # runs API tests

# start the server
uvicorn app:app --reload --port 8000
# open http://127.0.0.1:8000/docs for the interactive Swagger UI
```

Example request (PowerShell):
```powershell
$sample = (Invoke-RestMethod http://127.0.0.1:8000/sample).features
$body = @{ features = $sample } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

## How to run with Docker
```powershell
docker build -t cancer-classifier-api .
docker run -p 8000:8000 cancer-classifier-api
# then open http://127.0.0.1:8000/docs
```

## Deployment options (pick one later)
- **Hugging Face Spaces** (Docker SDK) - free for demos
- **Render / Railway / Fly.io** - connect GitHub repo, auto deploy
- **AWS ECS / Azure Container Apps / Google Cloud Run** - production
- Always set env vars for config, never hardcode secrets.

## Your Turn
1. Add a `POST /predict/batch` endpoint that accepts a list of feature rows.
2. Add input range validation (e.g., reject negative values) with a clear 422 message.
3. Add a simple `predictions.log` file that stores each request + output (basic audit/monitoring).
4. Add a `Dockerfile` healthcheck: `HEALTHCHECK CMD curl -f http://localhost:8000/health || exit 1`.
5. Deploy to Hugging Face Spaces and put the live URL in your GitHub README.

## Monitoring / production questions
- What is data drift and how would you detect it in this API?
- Why log latency per request? What is p95 latency?
- How do you roll back a bad model version? (hint: versioned artifacts)
- What is the difference between liveness and readiness probes?
