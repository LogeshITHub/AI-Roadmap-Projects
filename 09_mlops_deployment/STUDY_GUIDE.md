# Project 09 - STUDY GUIDE: All Concepts, Algorithms & Techniques
### MLOps & Deployment: Lifecycle, APIs, Containers, CI/CD, Monitoring

> Companions: `README.md`, `REFERENCES.md`, `train.py`, `app.py`, `test_api.py`, `Dockerfile`.

---

## 1. CONCEPT MAP
```
MLOps = DevOps + ML-specific concerns (data, models, experiments, drift)
 ├── Reproducibility: code + data + env + config versioning (Git, DVC, seeds)
 ├── Experiment tracking: params/metrics/artifacts (MLflow, W&B)
 ├── Training pipelines + orchestration + CI/CD/CT (Airflow, Prefect, Kubeflow)
 ├── Packaging + registry: joblib/ONNX, model metadata, model cards
 ├── Serving: batch / online (REST, gRPC) / streaming; containers; K8s; serverless
 ├── Testing: unit, data, model, API, integration
 ├── Deployment strategies: blue-green, canary, shadow, A/B, rollback
 ├── Monitoring: latency, errors, resources, data drift, concept drift, model quality
 └── Security + cost + governance (secrets, access, audit, model cards)
```

---

## 2. ML LIFECYCLE vs MLOPS LEVELS
| Stage | Activities | Tools |
|---|---|---|
| 1. Problem framing | define metric, business goal | — |
| 2. Data | collect, validate, version, label | DVC, Great Expectations |
| 3. Experiment | train, track params/metrics, compare | MLflow, W&B, TensorBoard |
| 4. Evaluate | offline metrics, slices, bias checks | sklearn, Evidently |
| 5. Package | serialize model + metadata | joblib, ONNX, TorchScript |
| 6. Deploy | API / batch / streaming | FastAPI, BentoML, KServe |
| 7. Monitor | latency, drift, quality | Evidently, Prometheus, Grafana |
| 8. Retrain | trigger on drift / schedule | Airflow, Prefect |

**MLOps levels (Google):** Level 0 manual, Level 1 ML pipeline automation (CT), Level 2 CI/CD + CT full automation.

---

## 3. REPRODUCIBILITY & VERSIONING
| Item | Technique |
|---|---|
| Code | Git, small PRs, code review |
| Environment | pinned `requirements.txt`, lockfile, Docker image, virtual env |
| Data | data versioning (DVC, LakeFS), immutable snapshots, dataset hashes |
| Config | env vars, YAML config, never hardcode paths/secrets |
| Randomness | fix seeds (`random_state=42`, `torch.manual_seed`) |
| Artifacts | log model + metrics + params + data version together |
| Pipeline | scripted stages (`train.py`), DAG orchestration |

---

## 4. EXPERIMENT TRACKING & MODEL REGISTRY
| Concept | What to log |
|---|---|
| Run | one training execution (params, metrics, artifacts, git commit) |
| Param | hyperparameters (n_estimators, lr, max_depth) |
| Metric | accuracy, F1, loss per epoch |
| Artifact | model file, confusion matrix, plots, dataset hash |
| Comparison | table/plots across runs |
| Model Registry | versioned models + stage (staging/production/archived) + metadata |
| Model card | intended use, data, metrics, limitations, ethical notes |

---

## 5. SERVING PATTERNS
| Pattern | Latency | Use case |
|---|---|---|
| Batch / offline | minutes-hours | nightly scoring, reports |
| Online / real-time API | ms-seconds | interactive apps, fraud check |
| Streaming | event-driven | recommendations, anomaly alerts |
| Serverless | cold start | low/spiky traffic |
| Edge / on-device | local | privacy, offline, mobile |

### API design with FastAPI
| Concept | Detail / our code |
|---|---|
| Endpoint + HTTP method | GET `/health`, `/sample`, `/metrics`; POST `/predict` |
| Request/response schema | Pydantic `BaseModel` (types + validation) |
| Status codes | 200 OK, 422 validation error, 404, 500 server error, 503 model not ready |
| Input validation | feature count/type checks -> clear error message |
| Lifespan/startup | load model once in `lifespan` (not per request) |
| Logging middleware | log method, path, status, latency ms |
| Health check | `/health` for load balancer / Docker HEALTHCHECK |
| Observability | `/metrics` counters + uptime |
| API docs | auto Swagger `/docs` from FastAPI |
| Versioning | `/v1/predict`, separate model artifacts |
| Security | auth (API key/OAuth), rate limiting, input size limits |
| Async | `async def` for I/O-bound; sync or threadpool for CPU models |

---

## 6. CONTAINERS & DEPLOYMENT
| Concept | Detail |
|---|---|
| Docker image vs container | blueprint vs running instance |
| Dockerfile | `FROM`, `WORKDIR`, `COPY`, `RUN`, `EXPOSE`, `CMD`, `HEALTHCHECK` |
| Layer caching | copy `requirements.txt` & install before copying code |
| Slim base image | smaller, faster, fewer vulnerabilities |
| Env vars | `-e KEY=value`, `.env` (never commit) |
| Ports | `-p 8000:8000` host:container |
| `.dockerignore` | exclude `.venv`, `__pycache__`, large data |
| Container registry | Docker Hub, GHCR, ECR |
| Compose | multi-container (API + DB + Redis) |
| Kubernetes | pods, deployments, services, autoscaling, probes (concept) |
| Serverless / PaaS | Cloud Run, Render, Railway, HF Spaces |
| Serving frameworks | BentoML, TorchServe, Triton, KServe/vLLM (LLMs) |

### Deployment strategies
| Strategy | Idea |
|---|---|
| Recreate | stop old, start new (downtime) |
| Rolling | replace instances gradually |
| Blue-green | two environments; switch traffic; easy rollback |
| **Canary** | send small % live traffic to new version |
| Shadow | new model sees real traffic but isn't served (compare) |
| A/B test | split users; measure business metric |
| Rollback | revert to previous artifact/image |

---

## 7. TESTING (ML systems)
| Level | What to test |
|---|---|
| Unit tests | preprocessing functions, schema validation |
| Data tests | schema, nulls, ranges, distribution checks (`pytest` + pandera/GE) |
| Model tests | accuracy threshold on golden set, invariance (flip), minimum functionality |
| API tests | `TestClient`: health, happy path, invalid input 422, 404, metrics |
| Integration tests | full container: build + train + serve + predict |
| Smoke tests post-deploy | one real call after release |
| CI | run tests on every push (GitHub Actions) |

---

## 8. MONITORING & OBSERVABILITY
| Category | Metrics / signals |
|---|---|
| System | CPU, memory, GPU, disk, network |
| Service | request rate, error rate, latency p50/p95/p99, uptime |
| Model quality | accuracy/F1 on labelled feedback, prediction distribution |
| **Data drift** | input feature distribution shift: PSI, KS test, chi-square, Jensen-Shannon |
| **Concept drift** | relationship P(y\|x) changes (e.g., user behavior) |
| Label drift | target distribution changes |
| Prediction drift | output distribution changes |
| Proxy metrics | confidence score distribution, rejection rate |
| Logging | structured logs, request id, model version, inputs (privacy-safe) |
| Alerting | thresholds, anomaly detection, on-call |
| Dashboards | Grafana/Prometheus/Evidently |

**PSI (Population Stability Index) idea:** `Σ (actual% − expected%) · ln(actual%/expected%)`; > 0.2 often flags drift.

---

## 9. RETRAINING & IMPROVEMENT
| Trigger | Action |
|---|---|
| Scheduled | weekly/monthly retrain |
| Drift threshold | PSI/KS crosses limit |
| Performance drop | live metric below threshold |
| New data volume | enough labelled data arrived |
| Manual | business request |

**Feedback loops:** collect predictions + delayed ground truth -> retrain -> evaluate champion vs challenger.

---

## 10. SECURITY, COST, GOVERNANCE
- Secrets: env vars / secret manager, never in code or Docker image.
- Auth: API keys, OAuth2, JWT; least-privilege service accounts.
- Input validation & size limits (DoS, adversarial inputs).
- PII: minimize logging, mask sensitive fields, data retention policy.
- Supply chain: pin versions, scan images (Trivy), Dependabot.
- Audit: model version + data version + request logs.
- Cost: autoscaling, batching, caching, quantization, spot instances, model distillation, right-sizing.
- Governance: model cards, lineage, approval workflow, bias/fairness checks, compliance.

---

## 11. LLMOPS SPECIFICS (bonus)
Prompt versioning, eval suites (golden sets + LLM-as-judge), token/cost dashboards, guardrails (moderation, PII filters), streaming, semantic cache, trace per request (LangSmith/Langfuse), A/B tests of prompts/models, fallback models.

---

## 12. KEY FORMULAS
- Latency percentile: p95 = 95% of requests faster than this value.
- Error rate = failed requests / total requests.
- Drift PSI = `Σ (A% − E%) · ln(A%/E%)`.
- Z-score drift on a feature: `(mean_now − mean_ref)/std_ref`.
- Availability = uptime / (uptime + downtime) ("nines": 99.9% = 43.8 min/month downtime).

---

## 13. COMMON MISTAKES
1. Training and serving using different preprocessing (training-serving skew).
2. Loading the model on every request (slow).
3. Hardcoding paths/secrets; not using env vars.
4. Only checking `/health` but not testing a real `/predict` after deployment.
5. No input validation -> 500 errors instead of clean 422.
6. Not logging latency/model version -> impossible to debug.
7. No rollback plan.
8. Monitoring system metrics only, ignoring data drift / quality.
9. Tests that call the live external API.
10. Ignoring p95/p99 latency and looking only at averages.

---

## 14. SELF-TEST
1. Draw the ML lifecycle and put MLOps tools on each stage.
2. Explain training-serving skew with an example.
3. Why should the model be loaded in `lifespan` instead of per request?
4. When 422 vs 400 vs 500 vs 503? Give an example for each.
5. How does Docker layer caching work and why copy `requirements.txt` first?
6. Compare blue-green, canary, shadow, A/B deployment.
7. What is the difference between data drift and concept drift? How to detect each?
8. Design a monitoring dashboard for this API (which metrics?).
9. How would you test an ML API in CI?
10. List 5 ways to cut serving cost.

## 15. MASTERY CHECKLIST
- [ ] I can train, save and version a model with metadata
- [ ] I can serve a model with FastAPI (schemas, errors, lifespan, middleware)
- [ ] I can write API tests with TestClient and run them
- [ ] I can containerize the app and add a healthcheck
- [ ] I can explain Blue/Green, Canary, Shadow, A/B deployments
- [ ] I can explain drift types and compute basic drift metrics
- [ ] I can list security, cost, and governance practices
- [ ] I completed all "Your Turn" tasks in Project 09
