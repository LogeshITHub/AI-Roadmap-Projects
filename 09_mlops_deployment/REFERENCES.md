# Project 09 - REFERENCES: Concept-by-Concept (MLOps & Deployment)

> **எப்படி use பண்றது:** `STUDY_GUIDE.md`-ல இருக்கிற ஒவ்வொரு concept / technique-க்கும் கீழே verified reference link கொடுத்திருக்கேன்.
> Concept படிங்க -> linked docs/repo-ல example பாருங்க -> `train.py`, `app.py`, `test_api.py`, `Dockerfile`-ல apply பண்ணுங்க -> Study Guide checklist tick.

---

## 1. CONCEPT-BY-CONCEPT REFERENCES

### 1.1 ML Lifecycle & MLOps Levels (Study Guide section 2)

| Stage / Concept | Code / GitHub | Docs / course |
|---|---|---|
| Stages 1-8: problem framing, data, experiment, evaluate, package, deploy, monitor, retrain | [DataTalksClub/mlops-zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp), [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) | [Made With ML](https://madewithml.com), [Google MLOps: Continuous delivery and automation pipelines](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) |
| MLOps levels (Google Level 0 manual, Level 1 ML pipeline automation, Level 2 CI/CD + CT) | [visenger/awesome-mlops](https://github.com/visenger/awesome-mlops) | [Google MLOps architecture](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning), [Made With ML](https://madewithml.com) |
| Tools map for each stage | [visenger/awesome-mlops](https://github.com/visenger/awesome-mlops) | [Made With ML](https://madewithml.com), [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) |

### 1.2 Reproducibility & Versioning (Study Guide section 3)

| Item | Code / GitHub | Docs / tool |
|---|---|---|
| Code (Git, small PRs, review) | [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) | [Made With ML](https://madewithml.com), [GitHub Actions docs](https://docs.github.com/en/actions) |
| Environment (pinned `requirements.txt`, Docker, virtual env) | `requirements.txt`, `Dockerfile` (this folder) | [Docker: Get started](https://docs.docker.com/get-started/), [Dockerfile best practices](https://docs.docker.com/build/building/best-practices/) |
| Data versioning (DVC, snapshots, dataset hashes) | [treeverse/dvc](https://github.com/treeverse/dvc) | [DVC docs](https://dvc.org/doc), [Made With ML](https://madewithml.com) |
| Config (env vars, YAML, never hardcode secrets/paths) | `app.py` (env vars), [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) | [FastAPI Deployment concepts](https://fastapi.tiangolo.com/deployment/concepts/), [Docker best practices](https://docs.docker.com/build/building/best-practices/) |
| Randomness (seeds), artifacts logged together (model + metrics + params + data version) | `train.py` (this folder), [mlflow/mlflow](https://github.com/mlflow/mlflow) | [MLflow docs](https://mlflow.org/docs/latest/), [Weights & Biases](https://wandb.ai/site) |

### 1.3 Experiment Tracking & Model Registry (Study Guide section 4)

| Concept | Code / GitHub | Docs / tool |
|---|---|---|
| Run, params, metrics, artifacts, run comparison | [mlflow/mlflow](https://github.com/mlflow/mlflow), [wandb/wandb](https://github.com/wandb/wandb) | [MLflow docs](https://mlflow.org/docs/latest/), [W&B](https://wandb.ai/site) |
| Model registry (versioning, stages: staging/production/archived) | [mlflow/mlflow](https://github.com/mlflow/mlflow) | [MLflow docs](https://mlflow.org/docs/latest/), [Made With ML](https://madewithml.com) |
| Model card (intended use, data, metrics, limitations, ethical notes) | [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) | [Made With ML](https://madewithml.com), [Interpretable ML book](https://christophm.github.io/interpretable-ml-book/) |
| End-to-end tracking workflow | [DataTalksClub/mlops-zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) | [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp), [MLflow docs](https://mlflow.org/docs/latest/) |

### 1.4 Serving Patterns & API Design (Study Guide section 5)

| Concept / Technique | Code / GitHub | Docs / tutorial |
|---|---|---|
| Serving patterns: batch, online API, streaming, serverless, edge | [bentoml/BentoML](https://github.com/bentoml/BentoML), [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) | [Ray Serve docs](https://docs.ray.io/en/latest/serve/index.html), [FastAPI Deployment concepts](https://fastapi.tiangolo.com/deployment/concepts/) |
| Endpoint + HTTP method (`GET /health`, `/sample`, `/metrics`; `POST /predict`) | `app.py` (this folder) | [FastAPI Tutorial](https://fastapi.tiangolo.com/tutorial/), [FastAPI repo](https://github.com/fastapi/fastapi) |
| Request/response schema + input validation (Pydantic `BaseModel`, feature count/type checks) | `app.py` (`PredictRequest`), [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) | [FastAPI Request Body](https://fastapi.tiangolo.com/tutorial/body/) |
| Status codes: 200, 422 validation, 404, 500, 503 model not ready | `app.py`, [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) | [FastAPI Handling Errors](https://fastapi.tiangolo.com/tutorial/handling-errors/) |
| Lifespan / startup: load model once (not per request) | `app.py` (`lifespan`) | [FastAPI Lifespan Events](https://fastapi.tiangolo.com/advanced/events/) |
| Logging middleware: method, path, status, latency ms | `app.py` (middleware) | [FastAPI Middleware](https://fastapi.tiangolo.com/tutorial/middleware/) |
| Health check, metrics endpoint, auto Swagger `/docs`, API versioning | `app.py`, `Dockerfile` (`HEALTHCHECK`) | [FastAPI Tutorial](https://fastapi.tiangolo.com/tutorial/), [FastAPI Deployment concepts](https://fastapi.tiangolo.com/deployment/concepts/) |
| Security (API key/OAuth2/JWT, least privilege), rate limiting, input size limits | [fastapi/fastapi](https://github.com/fastapi/fastapi), [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) | [FastAPI Security](https://fastapi.tiangolo.com/tutorial/security/) |
| Async for I/O-bound vs sync/threadpool for CPU models | [fastapi/fastapi](https://github.com/fastapi/fastapi) | [FastAPI Deployment concepts](https://fastapi.tiangolo.com/deployment/concepts/) |

### 1.5 Containers & Deployment Strategies (Study Guide section 6)

| Concept / Strategy | Code / GitHub | Docs / course |
|---|---|---|
| Docker image vs container, Dockerfile (`FROM`, `WORKDIR`, `COPY`, `RUN`, `EXPOSE`, `CMD`, `HEALTHCHECK`) | `Dockerfile`, `.dockerignore` (this folder) | [Docker: Get started](https://docs.docker.com/get-started/), [FastAPI in Containers - Docker](https://fastapi.tiangolo.com/deployment/docker/) |
| Layer caching (`requirements.txt` first), slim base image, `.dockerignore`, env vars, ports (`-p 8000:8000`) | `Dockerfile`, [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) | [Dockerfile best practices](https://docs.docker.com/build/building/best-practices/) |
| Container registry (Docker Hub, GHCR, ECR), Docker Compose | [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) | [Docker: Get started](https://docs.docker.com/get-started/), [FastAPI in Containers - Docker](https://fastapi.tiangolo.com/deployment/docker/) |
| Kubernetes (pods, deployments, services, autoscaling, probes) | - | [Kubernetes Concepts](https://kubernetes.io/docs/concepts/), [Ray Serve docs](https://docs.ray.io/en/latest/serve/index.html) |
| Serverless / PaaS; serving frameworks (BentoML, TorchServe, Triton, KServe/vLLM) | [bentoml/BentoML](https://github.com/bentoml/BentoML) | [Ray Serve docs](https://docs.ray.io/en/latest/serve/index.html), [FastAPI Deployment concepts](https://fastapi.tiangolo.com/deployment/concepts/) |
| Deployment strategies: Recreate, Rolling, **Blue-green**, **Canary**, Shadow, A/B test, Rollback | [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML), [DataTalksClub/mlops-zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) | [Made With ML](https://madewithml.com), [FastAPI Deployment concepts](https://fastapi.tiangolo.com/deployment/concepts/), [Kubernetes Concepts](https://kubernetes.io/docs/concepts/) |

### 1.6 Testing (Study Guide section 7)

| Test level | Code / GitHub | Docs / tool |
|---|---|---|
| Unit tests (preprocessing, schema validation) | `test_api.py` (this folder) | [FastAPI Testing](https://fastapi.tiangolo.com/tutorial/testing/), [Made With ML](https://madewithml.com) |
| Data tests (schema, nulls, ranges, distribution checks) | [fivetran/great_expectations](https://github.com/fivetran/great_expectations) | [Great Expectations docs](https://docs.greatexpectations.io/docs/), [Made With ML](https://madewithml.com) |
| Model tests (accuracy threshold on golden set, invariance, minimum functionality) | [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) | [Made With ML](https://madewithml.com) |
| API tests (`TestClient`: health, happy path, invalid input 422, 404, metrics) | `test_api.py` (this folder) | [FastAPI Testing](https://fastapi.tiangolo.com/tutorial/testing/) |
| Integration tests (build + train + serve + predict), smoke tests post-deploy | [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template), [DataTalksClub/mlops-zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) | [Docker: Get started](https://docs.docker.com/get-started/), [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) |
| CI: run tests on every push | [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) | [GitHub Actions docs](https://docs.github.com/en/actions) |

### 1.7 Monitoring & Observability (Study Guide section 8)

| Category / Signal | Code / GitHub | Docs / tool |
|---|---|---|
| System metrics (CPU, memory, GPU, disk, network) & service metrics (request rate, errors, latency p50/p95/p99, uptime) | [prometheus/prometheus](https://github.com/prometheus/prometheus), [grafana/grafana](https://github.com/grafana/grafana) | [Prometheus overview](https://prometheus.io/docs/introduction/overview/), [Grafana docs](https://grafana.com/docs/) |
| Model quality (accuracy/F1 on labelled feedback), prediction distribution, proxy metrics | [evidentlyai/evidently](https://github.com/evidentlyai/evidently), [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) | [Evidently docs](https://docs.evidentlyai.com), [Made With ML](https://madewithml.com) |
| **Data drift** (PSI, KS test, chi-square, JS), **concept drift**, label drift, prediction drift | [evidentlyai/evidently](https://github.com/evidentlyai/evidently) | [Evidently docs](https://docs.evidentlyai.com), [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) |
| Logging (structured logs, request id, model version), alerting, dashboards | [prometheus/prometheus](https://github.com/prometheus/prometheus), [grafana/grafana](https://github.com/grafana/grafana), [mlflow/mlflow](https://github.com/mlflow/mlflow) | [Grafana docs](https://grafana.com/docs/), [Prometheus overview](https://prometheus.io/docs/introduction/overview/), [MLflow docs](https://mlflow.org/docs/latest/) |

### 1.8 Retraining & Orchestration (Study Guide section 9)

| Trigger / Concept | Code / GitHub | Docs / tool |
|---|---|---|
| Retrain triggers (scheduled, drift threshold, performance drop, new data, manual) | [evidentlyai/evidently](https://github.com/evidentlyai/evidently), [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) | [Evidently docs](https://docs.evidentlyai.com), [Made With ML](https://madewithml.com) |
| Pipelines / orchestration (DAGs, schedules) | [apache/airflow](https://github.com/apache/airflow), [PrefectHQ/prefect](https://github.com/PrefectHQ/prefect), [dagster-io/dagster](https://github.com/dagster-io/dagster) | [Airflow docs](https://airflow.apache.org/docs/), [Prefect docs](https://docs.prefect.io), [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) |
| Feedback loops (predictions + delayed ground truth), champion vs challenger | [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML), [evidentlyai/evidently](https://github.com/evidentlyai/evidently) | [Made With ML](https://madewithml.com), [Evidently docs](https://docs.evidentlyai.com) |
| Full pipeline automation / CI-CD-CT (Kubeflow) | [kubeflow/kubeflow](https://github.com/kubeflow/kubeflow) | [Google MLOps architecture](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning), [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) |

### 1.9 Security, Cost, Governance, LLMOps (Study Guide sections 10-11)

| Topic | Code / GitHub | Docs / guide |
|---|---|---|
| Secrets (env vars / secret manager), auth (API keys, OAuth2, JWT), least-privilege service accounts | [fastapi/fastapi](https://github.com/fastapi/fastapi) | [FastAPI Security](https://fastapi.tiangolo.com/tutorial/security/), [Dockerfile best practices](https://docs.docker.com/build/building/best-practices/) |
| Input validation & size limits, PII minimization, supply chain (pin versions, scan images, Dependabot), audit (model + data version + request logs) | [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) | [GitHub Actions docs](https://docs.github.com/en/actions), [OWASP Top 10 for LLMs](https://owasp.org/www-project-top-10-for-large-language-model-applications/) |
| Cost (autoscaling, batching, caching, quantization, spot instances, distillation, right-sizing) | [bentoml/BentoML](https://github.com/bentoml/BentoML) | [Ray Serve docs](https://docs.ray.io/en/latest/serve/index.html), [FastAPI Deployment concepts](https://fastapi.tiangolo.com/deployment/concepts/) |
| Governance (model cards, lineage, approval, bias/fairness checks, compliance) | [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML), [mlflow/mlflow](https://github.com/mlflow/mlflow), [treeverse/dvc](https://github.com/treeverse/dvc) | [Made With ML](https://madewithml.com), [MLflow docs](https://mlflow.org/docs/latest/), [DVC docs](https://dvc.org/doc) |
| **LLMOps:** prompt versioning, eval suites, token/cost dashboards, guardrails, streaming, semantic cache, tracing, A/B tests, fallback models | [langfuse/langfuse](https://github.com/langfuse/langfuse), [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo), [vibrantlabsai/ragas](https://github.com/vibrantlabsai/ragas), [guardrails-ai/guardrails](https://github.com/guardrails-ai/guardrails), [NVIDIA-NeMo/Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) | [Langfuse docs](https://www.langfuse.com/docs), [RAGAS docs](https://docs.ragas.io), [OWASP Top 10 for LLMs](https://owasp.org/www-project-top-10-for-large-language-model-applications/) |

### 1.10 Formulas, Common Mistakes, Self-test (Study Guide sections 12-14)

| Need | Reference |
|---|---|
| Latency percentiles, error rate, PSI drift, z-score drift, availability ("nines") | [Evidently docs](https://docs.evidentlyai.com), [Prometheus overview](https://prometheus.io/docs/introduction/overview/), [Made With ML](https://madewithml.com) |
| Common mistakes (training-serving skew, model load per request, hardcoded secrets, no `/predict` smoke test, no input validation, missing logs, no rollback, drift ignored, tests calling live API, averages hiding p95) | [Made With ML](https://github.com/GokuMohandas/Made-With-ML), [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp), [FastAPI Testing](https://fastapi.tiangolo.com/tutorial/testing/) |
| Self-test (lifecycle drawing, skew example, 422/400/500/503, Docker layer caching, deployment strategies, drift vs concept drift, monitoring dashboard, CI test plan, cost cutting) | [Google MLOps architecture](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning), [Made With ML](https://madewithml.com), [FastAPI docs](https://fastapi.tiangolo.com/tutorial/) |

---

## 2. WHOLE-PROJECT GITHUB REPOS (Beginner -> Intermediate -> Advanced)

| Level | Repo | என்ன படிக்கணும் |
|---|---|---|
| Beginner | [fastapi/fastapi](https://github.com/fastapi/fastapi) | Official FastAPI repo: tutorial docs for bodies, validation, dependencies, middleware |
| Beginner | [DataTalksClub/mlops-zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) | Free MLOps course (code + videos): experiment tracking, orchestration, deployment, monitoring |
| Beginner | [visenger/awesome-mlops](https://github.com/visenger/awesome-mlops) | Curated MLOps map: tools & concepts (tracking, serving, monitoring, CI/CD) |
| Intermediate | [GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML) | End-to-end production ML project: testing, versioning, CI/CD, serving, monitoring - best overall reference |
| Intermediate | [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) | Production FastAPI template: project layout, Docker Compose, env config, testing |
| Intermediate | [mlflow/mlflow](https://github.com/mlflow/mlflow) | Experiment tracking + model registry |
| Intermediate | [treeverse/dvc](https://github.com/treeverse/dvc) | Data and model versioning |
| Intermediate | [wandb/wandb](https://github.com/wandb/wandb) | Experiment tracking, dashboards, artifacts |
| Intermediate | [evidentlyai/evidently](https://github.com/evidentlyai/evidently) | Data/prediction monitoring: data drift, target drift, quality reports |
| Intermediate | [prometheus/prometheus](https://github.com/prometheus/prometheus), [grafana/grafana](https://github.com/grafana/grafana) | Metrics collection + dashboards/alerting |
| Advanced | [bentoml/BentoML](https://github.com/bentoml/BentoML) | Model serving framework: adaptive batching, async serving, containerization |
| Advanced | [apache/airflow](https://github.com/apache/airflow) | Workflow orchestration (DAGs, schedules, retries) |
| Advanced | [PrefectHQ/prefect](https://github.com/PrefectHQ/prefect), [dagster-io/dagster](https://github.com/dagster-io/dagster) | Modern data/ML orchestration alternatives |
| Advanced | [kubeflow/kubeflow](https://github.com/kubeflow/kubeflow) | ML workflows on Kubernetes |
| Advanced | [langfuse/langfuse](https://github.com/langfuse/langfuse), [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo) | LLMOps: tracing, prompt evals, cost/latency monitoring |

---

## 3. OTHER SOURCES

- **FastAPI docs:** [Tutorial](https://fastapi.tiangolo.com/tutorial/) | [Request Body](https://fastapi.tiangolo.com/tutorial/body/) | [Handling Errors](https://fastapi.tiangolo.com/tutorial/handling-errors/) | [Testing](https://fastapi.tiangolo.com/tutorial/testing/) | [Security](https://fastapi.tiangolo.com/tutorial/security/) | [Middleware](https://fastapi.tiangolo.com/tutorial/middleware/) | [Lifespan Events](https://fastapi.tiangolo.com/advanced/events/) | [Deployment Concepts](https://fastapi.tiangolo.com/deployment/concepts/) | [FastAPI in Containers - Docker](https://fastapi.tiangolo.com/deployment/docker/)
- **Docker:** [Get started](https://docs.docker.com/get-started/) | [Dockerfile best practices](https://docs.docker.com/build/building/best-practices/)
- **Kubernetes Concepts:** https://kubernetes.io/docs/concepts/
- **Made With ML course:** https://madewithml.com
- **Google MLOps architecture (levels 0/1/2):** https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- **MLOps Zoomcamp:** https://github.com/DataTalksClub/mlops-zoomcamp (YouTube playlist linked in repo)
- **MLflow docs:** https://mlflow.org/docs/latest/ | **DVC docs:** https://dvc.org/doc | **Evidently docs:** https://docs.evidentlyai.com | **W&B:** https://wandb.ai/site
- **Prometheus:** https://prometheus.io/docs/introduction/overview/ | **Grafana:** https://grafana.com/docs/
- **Airflow:** https://airflow.apache.org/docs/ | **Prefect:** https://docs.prefect.io | **Ray Serve:** https://docs.ray.io/en/latest/serve/index.html
- **GitHub Actions:** https://docs.github.com/en/actions | **Great Expectations:** https://docs.greatexpectations.io/docs/
- **LLMOps:** [Langfuse docs](https://www.langfuse.com/docs) | [RAGAS docs](https://docs.ragas.io) | [OWASP Top 10 for LLMs](https://owasp.org/www-project-top-10-for-large-language-model-applications/)
- **DeepLearning.AI short courses:** https://www.deeplearning.ai/short-courses/ (search "ML model deployment", "MLflow")
- **YouTube:** StatQuest - https://www.youtube.com/@statquest

---

## 4. WHAT TO LOOK FOR IN REFERENCE CODE
1. Project structure: `train.py` / `serve` / `tests/` / `Dockerfile` / config via env vars.
2. Pydantic schemas + proper HTTP status codes (422 validation, 503 model missing).
3. Model versioning and metadata (feature order, metrics, sample request).
4. Logging + latency metrics + healthcheck in Dockerfile.
5. Tests with `TestClient`/pytest; CI workflow running tests on push.
6. Rollback / versioned artifacts / model registry usage.

## 5. FIND MORE YOURSELF
- GitHub search: `fastapi machine learning model deployment docker`, `mlops end to end project`, `mlflow fastapi tutorial`, `evidently data drift example`, `github actions ml pipeline`
- Kaggle / Hugging Face Spaces: deploy a demo space and share the link
