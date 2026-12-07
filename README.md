# Traffic Congestion Prediction — MLOps Experiment

An end-to-end Machine Learning Operations (MLOps) project that predicts traffic congestion levels using traffic, road, and weather-related information.

The system classifies traffic congestion into three categories:

- **Low**
- **Moderate**
- **High**

The project demonstrates the complete machine learning lifecycle, including data preprocessing, model training, evaluation, experiment tracking, workflow orchestration, API development, containerization, and CI/CD automation.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| Matplotlib / Seaborn | Data visualization |
| MLflow | Experiment tracking and model logging |
| Prefect | Workflow orchestration |
| FastAPI | Model prediction API |
| Docker | Application containerization |
| Pytest | Automated testing |
| GitHub Actions | CI/CD automation |

## 1. Project Objective

The objective is to build a machine learning model that predicts traffic congestion based on road conditions, vehicle volume, rainfall, and traffic signal waiting time.

The trained model accepts traffic-related input features and predicts the corresponding congestion level.

This solution demonstrates how a machine learning model can be developed, tracked, tested, packaged, and served through an API.

## 2. Dataset Description

The dataset used in this experiment is:

`set3_traffic_congestion.csv`

The dataset contains traffic and environmental information used to predict congestion.

### Input Features

| Feature | Description | Type |
|---|---|---|
| `hour_of_day` | Hour when traffic is observed | Numerical |
| `day_type` | Weekday or weekend | Categorical |
| `rainfall_mm` | Rainfall measurement in millimeters | Numerical |
| `vehicle_count` | Number of vehicles observed | Numerical |
| `road_type` | Category of road | Categorical |
| `signal_wait_seconds` | Traffic signal waiting time in seconds | Numerical |

### Target Variable

`congestion_level`

The target variable contains three classes:

- `low`
- `moderate`
- `high`

Place the dataset inside the `data/` directory before running the training pipeline.

## 3. Data Preprocessing and Exploratory Data Analysis

The dataset is loaded and inspected to understand its structure, feature types, and target distribution.

The preprocessing pipeline handles numerical and categorical variables separately.

- Numerical features are processed using numerical preprocessing.
- Categorical features are encoded for machine learning.
- Training and testing datasets are created using a train-test split.
- Stratification is used to preserve class proportions.

Exploratory data analysis helps understand the distribution of congestion classes and the relationships between traffic-related features.

### Output Results

![Dataset Preview](outputs/a/dataset_preview.png)

*Figure 1: Dataset preview and initial inspection.*

![Exploratory Data Analysis](outputs/a/eda_analysis.png)

*Figure 2: Exploratory data analysis and feature visualization.*

## 4. Model Training and Evaluation

Two machine learning classification algorithms are trained and evaluated.

### Logistic Regression

Logistic Regression is used as a classification baseline to predict the congestion category.

### Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve classification performance.

### Evaluation Metrics

The models are evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix

Macro-averaged metrics give equal importance to each congestion class.

### Recorded Evaluation Results

The following metrics were recorded during a training run:

| Metric | Result |
|---|---:|
| Accuracy | 70.77% |
| Macro Precision | 66.06% |
| Macro Recall | 65.01% |
| Macro F1-score | 65.40% |

The moderate congestion class showed weaker prediction performance in the recorded classification report.

The best-performing model is selected based on macro F1-score and saved as:

`models/best_model.pkl`

### Model Evaluation Screenshots

![Logistic Regression Evaluation](outputs/a/logistic_regression.png)

*Figure 3: Logistic Regression evaluation.*

![Random Forest Evaluation](outputs/a/random_forest.png)

*Figure 4: Random Forest evaluation.*

![Prediction Results](outputs/a/prediction_result.png)

*Figure 5: Model prediction results.*

## 5. MLflow Experiment Tracking

MLflow is integrated into the training pipeline to track machine learning experiments.

It records:

- Experiment runs
- Model parameters
- Evaluation metrics
- Trained model artifacts
- Model performance comparisons

Each model training run is logged so that the performance of Logistic Regression and Random Forest can be compared.

The MLflow dashboard provides a visual interface for monitoring and analyzing experiments.

### MLflow Output Screenshots

![MLflow Dashboard](outputs/b/mlflow_dashboard.png)

*Figure 6: MLflow experiment dashboard.*

![MLflow Model Runs](outputs/b/mlflow_logistic_randomforest.png)

*Figure 7: Comparison of model experiment runs.*

![Logistic Regression MLflow](outputs/b/mlflow_logistic_regression.png)

*Figure 8: Logistic Regression experiment tracking.*

![Random Forest MLflow](outputs/b/mlflow_random_forest.png)

*Figure 9: Random Forest experiment tracking.*

### Start MLflow Dashboard

```bash
mlflow ui
```

Open the dashboard:

http://127.0.0.1:5000

## 6. Prefect Workflow Orchestration

Prefect is used to orchestrate the machine learning workflow.

It manages and monitors the execution of the training pipeline through flows and tasks.

The workflow integrates model training into an organized execution process.

### Prefect Output Screenshots

![Prefect Dashboard](outputs/c/prefect_dashboard.png)

*Figure 10: Prefect dashboard.*

![Prefect Flow](outputs/c/prefect_flow.png)

*Figure 11: Prefect workflow execution.*

![Prefect Run](outputs/c/prefect_run.png)

*Figure 12: Prefect flow run details.*

### Start Prefect Server

Open the first terminal:

```bash
prefect server start
```

Open another terminal and run:

```bash
python -m src.workflow
```

Open the Prefect dashboard:

http://127.0.0.1:4200

## 7. FastAPI Model Deployment

FastAPI is used to expose the trained machine learning model through a REST API.

The application loads the saved model and provides a prediction endpoint.

### API Endpoint

`POST /predict`

The endpoint accepts traffic-related input features and returns the predicted congestion category.

FastAPI also provides interactive API documentation through Swagger UI.

### FastAPI Output Screenshots

![FastAPI Swagger Interface](outputs/e/fastapi_swagger.png)

*Figure 13: FastAPI interactive Swagger documentation.*

![FastAPI Prediction Interface](outputs/e/fastapi_swagger_pred.png)

*Figure 14: Prediction request and response interface.*

### Start FastAPI

```bash
uvicorn app:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

### Sample Prediction Request

Use the following JSON input in the `/predict` endpoint:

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

## 8. Docker Containerization

Docker is used to package the FastAPI application and its dependencies into a container.

This allows the application to run in a consistent environment.

The Docker image contains the application code, dependencies, and model-serving configuration.

### Docker Output Screenshots

![Docker Image](outputs/e/docker_image.png)

*Figure 15: Built Docker image.*

![Docker Container](outputs/e/docker_container.png)

*Figure 16: Running Docker container.*

### Build Docker Image

```bash
docker build -t traffic-congestion-api .
```

### Run Docker Container

```bash
docker run -d --name traffic-congestion-container -p 8000:8000 traffic-congestion-api
```

### Check Running Containers

```bash
docker ps
```

Open the API documentation:

http://127.0.0.1:8000/docs

## 9. GitHub Repository and CI/CD

GitHub is used for source code management and project version control.

GitHub Actions automates the configured code checks and unit tests whenever changes are pushed to the repository.

The workflow includes:

- Repository checkout
- Python environment setup
- Dependency installation
- Python compilation checks
- Pytest execution

The current deployment job is a placeholder and requires hosting-provider configuration to perform actual automated deployment.

### GitHub Output Screenshots

![GitHub Actions Workflow](outputs/d/ci_cd_workflow.png)

*Figure 17: GitHub Actions workflow execution.*

![GitHub Repository](outputs/d/github_code.png)

*Figure 18: Project source code in GitHub.*

### Run Tests Locally

```bash
pytest -v
```

### Push Changes to GitHub

```bash
git add .
git commit -m "Update traffic congestion MLOps project"
git push origin main
```

## 10. Project Setup and Execution

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/sanjana71006/Traffic_Congestion_Prediction_set-3_D07.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Traffic_Congestion_Prediction_set-3_D07
```

### Step 3: Create and Activate Conda Environment

```bash
conda create -n mlops_env python=3.11 -y
conda activate mlops_env
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Add Dataset

Place the dataset in the following location:

```text
data/set3_traffic_congestion.csv
```

### Step 6: Train the Models

```bash
python -m src.train
```

This executes the training pipeline, evaluates both models, logs experiments in MLflow, and saves the selected model.

### Step 7: Run the Application

```bash
uvicorn app:app --reload
```

Open:

http://127.0.0.1:8000/docs

## 11. Project Directory Structure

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
│   │   ├── dataset_preview.png
│   │   ├── eda_analysis.png
│   │   ├── logistic_regression.png
│   │   ├── prediction_result.png
│   │   └── random_forest.png
│   │
│   ├── b/
│   │   ├── mlflow_dashboard.png
│   │   ├── mlflow_logistic_randomforest.png
│   │   ├── mlflow_logistic_regression.png
│   │   └── mlflow_random_forest.png
│   │
│   ├── c/
│   │   ├── prefect_dashboard.png
│   │   ├── prefect_flow.png
│   │   └── prefect_run.png
│   │
│   ├── d/
│   │   ├── ci_cd_workflow.png
│   │   └── github_code.png
│   │
│   └── e/
│       ├── docker_container.png
│       ├── docker_image.png
│       ├── fastapi_swagger.png
│       └── fastapi_swagger_pred.png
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

## 12. Conclusion

This project demonstrates an end-to-end MLOps implementation for traffic congestion prediction.

It combines machine learning model development with experiment tracking, workflow orchestration, API deployment, Docker containerization, automated testing, and GitHub Actions.

The experiment provides a practical example of how machine learning models can be developed, evaluated, monitored, and served through a structured MLOps workflow.

---

**Project:** Traffic Congestion Prediction — MLOps Experiment  
**Repository:** [Traffic Congestion Prediction on GitHub](https://github.com/sanjana71006/Traffic_Congestion_Prediction_set-3_D07)
