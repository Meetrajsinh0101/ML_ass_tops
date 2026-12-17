"""Load the saved fest attendance model and run inference on sample students."""

import json
from pathlib import Path

from fest_pipeline import ThresholdModel

MODEL_PATH = Path(__file__).resolve().parent / "fest_model.json"


def main():
    saved = json.loads(MODEL_PATH.read_text())
    model = ThresholdModel.from_dict(saved)
    feature = saved["feature"]
    print(f"Loaded model: {saved['rule']}")

    students = [
        {"hostel_distance_km": 2, "reg_days_before": 3},
        {"hostel_distance_km": 7, "reg_days_before": 10},
        {"hostel_distance_km": 12, "reg_days_before": 25},
    ]
    for i, s in enumerate(students, start=1):
        pred = int(model.predict([s[feature]])[0])
        label = "will attend" if pred == 1 else "will not attend"
        print(
            f"Student {i}: {s['hostel_distance_km']} km from hostel, "
            f"registered {s['reg_days_before']} days before -> {pred} ({label})"
        )


if __name__ == "__main__":
    main()
