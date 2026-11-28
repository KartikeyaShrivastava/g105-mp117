# MP117 — Tea Leaf Plucking (Bhopal)

**Group:** G105  **Problem:** MP117  **Faculty:** Dr. Pulkit Dwivedi  **Batch:** 9

| Enrolment | Name |
|---|---|
| S24CSEU0871 | Chitturi VenkataAkhil |
| S24CSEU0926 | maanvigrover |
| S24CSEU0921 | kartikeyashrivastava |
| S24CSEU1008 | Anshika.. |

Client: Bhopal Tea Growers' Estate. We predict `kg_per_worker` (kg of leaf plucked per worker per day,
regression, scored with MAE) and serve it through a FastAPI service.

## Pipeline

```
data/raw/*.csv (DVC) -> src/mp117/cleaning.py -> train.py (MLflow, v1) -> monitor.py (PSI, v2, rule)
                                                      |                         |
                                              models/model.joblib  <-- @champion  --> predict.py -> predictions/
                                                      |
                                           app/main.py (FastAPI) -> Dockerfile -> k8s/
```

## What we found in `train.csv` (code: `src/mp117/checks.py`)

| Problem | Result |
|---|---|
| leaking_column | absent (no extra column vs holdout) |
| unit_mixup | absent (section medians agree for every column) |
| sentinel_value | **`bush_age_yr` = -1, 43 rows** |
| duplicate_rows | **59 extra copies** |
| stuck_sensor | absent (longest identical run is 3 rows) |
| target_typos | absent (max target 56 kg, no jump) |
| spelling_variants | **`flush`: 18 spellings -> 3 true levels** |

## Monitoring and retraining (train vs later.csv)

* Most drifted feature: `temp_c` (PSI 3.57; every other column below 0.07). July-Aug was much hotter than Jan-Jun.
* v1 MAE on later.csv per section: Upper Garden 14.20, Lower Garden 3.01, River Side 2.63 -> **Upper Garden is worst served**.
* v1 vs v2 on the last 30% of later.csv: **8.44 -> 4.19 (50% lower)**, so the 8% rule says **promote**; v2 is `@champion`.

## Run it

```bash
pip install -r requirements.txt            # dvc is in requirements-dev.txt
dvc pull                                   # or place the original CSVs in data/raw/
python -m pytest -q                        # tests need no CSVs
PYTHONPATH=src python -m mp117.run_all --fresh   # checks -> v1 -> v2 -> holdout -> findings
uvicorn app.main:app --port 8000           # needs PYTHONPATH=src:.
docker build -t mp117-api:1.0 . && docker run -p 8000:8000 mp117-api:1.0
kubectl apply -f k8s/
```

`POST /predict` body: `worker_exp_yr, rain_mm_week, slope_deg, temp_c, bush_age_yr, hours_worked, flush, section`.
Client rules are in the pydantic schema: `temp_c <= 55` and `hours_worked >= 2`, otherwise 422.
`GET /health` returns `{"status": "ok"}`. Each prediction writes one JSON log line to stdout.

All settings live in `params.yaml`.
