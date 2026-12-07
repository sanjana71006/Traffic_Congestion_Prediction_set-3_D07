# Traffic Congestion Prediction — MLOps Experiment

## Aim
Predict traffic congestion (`low`, `moderate`, `high`) from road and traffic conditions.

## Dataset
Copy `set3_traffic_congestion.csv` into `data/`. Required columns: `hour_of_day`, `day_type`, `rainfall_mm`, `vehicle_count`, `road_type`, `signal_wait_seconds`, and target `congestion_level`. The dataset is not included in this ZIP; use your supplied CSV.

## 1. Setup (Anaconda Prompt)
```bash
conda activate mlops_env
pip install -r requirements.txt
```
If needed, first create the environment: `conda create -n mlops_env python=3.11 -y`.

## 2. Train, evaluate, save and track models
Run from this project folder: `python -m src.train`
This checks the dataset, preprocesses columns, trains Logistic Regression and Random Forest, evaluates accuracy/precision/recall/F1 and confusion matrix, tracks runs in MLflow, and saves the best pipeline to `models/best_model.pkl`.

## 3. MLflow UI
Run `mlflow ui` and open the local URL shown in the terminal (usually http://127.0.0.1:5000).

## 4. Prefect workflow
Run `python -m src.workflow`.

## 5. FastAPI
After training, run `uvicorn app:app --reload`; open http://127.0.0.1:8000/docs and test `/predict`.

## 6. Tests
Run `pytest -q`.

## 7. Docker
After training, run `docker build -t traffic-congestion-api .` then `docker run --rm -p 8000:8000 traffic-congestion-api`.

## 8. GitHub Actions CI/CD
Push to GitHub. `.github/workflows/ci-cd.yml` runs checks/tests. Its deployment job is a placeholder; add your hosting provider's deploy command and secrets to perform real deployment.

## Structure
```text
.github/workflows/ci-cd.yml
data/
models/
src/{__init__.py,data_utils.py,preprocessing.py,evaluate.py,train.py,workflow.py}
tests/test_pipeline.py
app.py
Dockerfile
requirements.txt
README.md
.gitignore
```

