from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/set3_traffic_congestion.csv")
TARGET = "congestion_level"
NUMERIC_FEATURES = ["hour_of_day", "rainfall_mm", "vehicle_count", "signal_wait_seconds"]
CATEGORICAL_FEATURES = ["day_type", "road_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = FEATURES + [TARGET]

def load_data(path=DATA_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Put set3_traffic_congestion.csv in data/.")
    df = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty")
    return df

def basic_report(df):
    print(df.head())
    print("Shape:", df.shape)
    print("Missing values:\n", df.isnull().sum())
    print("Duplicates:", df.duplicated().sum())
    print("Target counts:\n", df[TARGET].value_counts())
