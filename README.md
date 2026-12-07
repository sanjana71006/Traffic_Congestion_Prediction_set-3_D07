# Traffic Congestion Prediction (MLOps)

Predicts traffic congestion as **low**, **moderate**, or **high** using road, weather, and traffic conditions.

**Tools:** Python, scikit-learn, MLflow, Prefect, FastAPI, Docker, GitHub Actions

## Input features

- `hour_of_day`
- `day_type`
- `rainfall_mm`
- `vehicle_count`
- `road_type`
- `signal_wait_seconds`

**Target:** `congestion_level`

## Results

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7077* | 0.6606* | 0.6501* | 0.6540* |
| Random Forest | See MLflow results | See MLflow results | See MLflow results | See MLflow results |

*The displayed metrics are from a recorded training run. Replace them with the corresponding model-specific metrics after checking your MLflow runs.*

The best model is selected based on macro F1 score and saved as `best_model.pkl`. The moderate congestion class was the most difficult to predict in the recorded evaluation.

## 1. Data and model evaluation

The dataset is loaded and inspected before model training. Data preprocessing handles numerical and categorical features. Logistic Regression and Random Forest are trained and evaluated using classification metrics.

![Dataset overview](outputs/a/1.png)

![Class distribution](outputs/a/2.png)

![Evaluation metrics](outputs/a/3.png)

![Confusion matrix](outputs/a/4.png)

![Model comparison](outputs/a/5.png)

## 2. MLflow experiment tracking

MLflow is used to track model experiments, parameters, evaluation metrics, and model artifacts. Each training run can be compared through the MLflow dashboard.

![MLflow experiments](outputs/b/1.png)

![MLflow training runs](outputs/b/2.png)

![Random Forest metrics](outputs/b/3.png)

![Logistic Regression metrics](outputs/b/4.png)

## 3. Prefect pipeline orchestration

Prefect orchestrates the machine learning workflow. It manages the training task and records flow execution status.

![Prefect flow run](outputs/c/1.png)

![Prefect task run](outputs/c/2.png)

## 4. GitHub repository and CI/CD

The project is maintained in GitHub. GitHub Actions automatically runs the configured code checks and unit tests when changes are pushed to the repository.

![GitHub repository](outputs/d/1.png)

![GitHub Actions workflow](outputs/d/2.png)

**Note:** The deployment job in the current workflow is a placeholder. It must be configured with a hosting provider and deployment credentials for actual automated deployment.

## 5. FastAPI and Docker deployment

FastAPI exposes the trained model through a prediction endpoint. Docker packages the application and its dependencies into a container.

![FastAPI application](outputs/e/1.png)

![Prediction request](outputs/e/2.png)

![Prediction response](outputs/e/3.png)

![Docker image](outputs/e/4.png)

![Running Docker container](outputs/e/5.png)

## How to run

### 1. Install dependencies

```bash
conda activate mlops_env
pip install -r requirements.txt
```

### 2. Train the models

Place `set3_traffic_congestion.csv` inside the `data/` folder, then run:

```bash
python -m src.train
```

### 3. Start MLflow

```bash
mlflow ui
```

Open http://127.0.0.1:5000.

### 4. Run the Prefect workflow

Start the Prefect server in one terminal:

```bash
prefect server start
```

Run the workflow in another terminal:

```bash
python -m src.workflow
```

Open http://127.0.0.1:4200.

### 5. Start FastAPI

```bash
uvicorn app:app --reload
```

Open http://127.0.0.1:8000/docs.

Send the following sample request to `/predict`:

```json
{
  "hour_of_day": 9,
  "day_type": "Weekday",
  "rainfall_mm": 2.5,
  "vehicle_count": 500,
  "road_type": "Urban",
  "signal_wait_seconds": 60
}
```

The API returns the predicted congestion level.

### 6. Run tests

```bash
pytest -v
```

### 7. Build and run Docker

```bash
docker build -t traffic-congestion-api .
docker run -d --name traffic-congestion-container -p 8000:8000 traffic-congestion-api
```

Open http://127.0.0.1:8000/docs to test the containerized API.

## Project structure

```text
Traffic_Congestion_MLOps_Experiment/
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml
│
├── data/
│   └── set3_traffic_congestion.csv
│
├── models/
│   └── best_model.pkl
│
├── outputs/
│   ├── a/
│   ├── b/
│   ├── c/
│   ├── d/
│   └── e/
│
├── src/
│   ├── __init__.py
│   ├── data_utils.py
│   ├── preprocessing.py
│   ├── evaluate.py
│   ├── train.py
│   └── workflow.py
│
├── tests/
│   └── test_pipeline.py
│
├── MLOps_Experiment.ipynb
├── app.py
├── Dockerfile
├── requirements.txt
├── README.md
└── .gitignore
```

## Conclusion

This project demonstrates an end-to-end MLOps workflow for traffic congestion prediction, including data preprocessing, model training, evaluation, experiment tracking, workflow orchestration, API development, containerization, and automated testing.
