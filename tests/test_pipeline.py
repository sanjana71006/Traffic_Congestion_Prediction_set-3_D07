import pandas as pd
from src.data_utils import FEATURES
from src.preprocessing import build_preprocessor

def test_preprocessor_fits_and_transforms():
    sample = pd.DataFrame([
        {"hour_of_day": 8, "rainfall_mm": 1.5, "vehicle_count": 250, "signal_wait_seconds": 45, "day_type": "Weekday", "road_type": "Urban"},
        {"hour_of_day": 18, "rainfall_mm": 0.0, "vehicle_count": 400, "signal_wait_seconds": 70, "day_type": "Weekend", "road_type": "Highway"},
    ], columns=FEATURES)
    result = build_preprocessor().fit_transform(sample)
    assert result.shape[0] == 2
    assert result.shape[1] > 0
