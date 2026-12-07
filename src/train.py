from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.data_utils import load_data, basic_report, TARGET, FEATURES
from src.preprocessing import build_preprocessor
from src.evaluate import evaluate_model

MODEL_PATH = Path("models/best_model.pkl")


def run_training():

    # Load and inspect dataset
    df = load_data()
    basic_report(df)

    # Separate features and target
    df = df.dropna(subset=[TARGET])
    X, y = df[FEATURES], df[TARGET]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced"
        ),
    }

    mlflow.set_experiment("Traffic_Congestion_Prediction")

    best_model = None
    best_f1 = -1.0
    best_name = None

    # Train and evaluate models
    for name, estimator in models.items():

        pipe = Pipeline(
            [("preprocessing", build_preprocessor()), ("classifier", estimator)]
        )

        with mlflow.start_run(run_name=name):

            pipe.fit(X_train, y_train)

            metrics = evaluate_model(pipe, X_test, y_test)

            mlflow.log_param("model", name)
            mlflow.log_param("test_size", 0.20)
            mlflow.log_param("random_state", 42)
            mlflow.log_metrics(metrics)

            # Log model using pickle serialization
            mlflow.sklearn.log_model(
                sk_model=pipe, name="model", serialization_format="pickle"
            )

        # Select best model using macro F1
        if metrics["f1_macro"] > best_f1:
            best_model = pipe
            best_f1 = metrics["f1_macro"]
            best_name = name

    # Save best model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    print("\nBest Model:", best_name)
    print("Best Macro F1:", round(best_f1, 4))
    print("Model saved at:", MODEL_PATH)

    return best_model


if __name__ == "__main__":
    run_training()
