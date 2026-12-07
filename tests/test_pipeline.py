import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.preprocessing import build_preprocessor
from src.data_utils import FEATURES


def test_preprocessor_transforms_sample_rows():

    sample = pd.DataFrame([
        {
            "hour_of_day": 8,
            "rainfall_mm": 1.5,
            "vehicle_count": 250,
            "signal_wait_seconds": 45,
            "day_type": "Weekday",
            "road_type": "Urban"
        },
        {
            "hour_of_day": 18,
            "rainfall_mm": 0.0,
            "vehicle_count": 400,
            "signal_wait_seconds": 70,
            "day_type": "Weekend",
            "road_type": "Highway"
        }
    ], columns=FEATURES)

    transformed = build_preprocessor().fit_transform(sample)

    assert transformed.shape[0] == 2
    assert transformed.shape[1] > 0