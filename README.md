# Traffic Congestion Prediction (MLOps)

Predicts traffic congestion as **low**, **moderate**, or **high** using road and traffic conditions.

**Tools:** Python, scikit-learn, MLflow, Prefect, FastAPI, Docker, GitHub Actions

## Input features

`hour_of_day`, `day_type`, `rainfall_mm`, `vehicle_count`, `road_type`, `signal_wait_seconds`

## Results

| Metric | Result |
|---|---:|
| Accuracy | 0.708 |
| Macro Precision | 0.661 |
| Macro Recall | 0.650 |
| Macro F1-score | 0.654 |

The best-performing model is selected using macro F1-score and saved as `models/best_model.pkl`.

## 1. Data and model evaluation

Dataset preview and class distribution:

![Dataset preview](outputs/a/dataset_preview.png)

![EDA analysis](outputs/a/eda_analysis.png)

Model confusion matrices:

![Logistic Regression confusion matrix](outputs/a/logistic_regression.png)

![Random Forest confusion matrix](outputs/a/random_forest.png)

## 2. MLflow experiment tracking

MLflow dashboard:

![MLflow dashboard](outputs/b/mlflow_dashboard.png)

Logistic Regression and Random Forest experiment results:

![MLflow Logistic Regression and Random Forest runs](outputs/b/mlflow_logistic_randomforest.png)

![Logistic Regression metrics](outputs/b/mlflow_logistic_regression.png)

![Random Forest metrics](outputs/b/mlflow_random_forest.png)

## 3. Prefect pipeline

Prefect dashboard and workflow execution:

![Prefect dashboard](outputs/c/prefect_dashboard.png)

![Prefect flow](outputs/c/prefect_flow.png)

![Prefect run](outputs/c/prefect_run.png)

## 4. GitHub repository and CI/CD

GitHub Actions workflow and repository:

![GitHub CI/CD workflow](outputs/d/ci-cd_workflow.png)

![GitHub repository](outputs/d/github_code.png)

## 5. FastAPI and Docker deployment

FastAPI application:

![FastAPI Swagger UI](outputs/e/fastapi_swagger.png)

Prediction request and response:

![FastAPI prediction](outputs/e/fastapi_swagger_pred.png)

Docker image and running container:

![Docker image](outputs/e/docker_image.png)

![Docker container](outputs/e/docker_container.png)

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the models:

```bash
python -m src.train
```

Run the API:

```bash
uvicorn app:app --reload
```

Build and run Docker:

```bash
docker build -t traffic-congestion-api .
docker run -d -p 8000:8000 --name traffic-congestion-container traffic-congestion-api
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to test the `/predict` endpoint.

## Project structure

```text
Traffic_Congestion_MLOps_Experiment/
├── .github/workflows/
├── data/
├── outputs/
│   ├── a/
│   ├── b/
│   ├── c/
│   ├── d/
│   └── e/
├── models/
├── src/
├── tests/
├── app.py
├── Dockerfile
├── MLOps_Experiment.ipynb
├── requirements.txt
└── README.md
```
