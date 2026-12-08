"""Input validation and single-admission prediction helper (Step 4).

Validates every user input against the numeric bounds and category lists
seen during training, rejects impossible values or unseen categories, and
returns the predicted mortality probability from the saved XGBoost model.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

MODEL_PATH = Path("artifacts/model.joblib")
METRICS_PATH = Path("artifacts/metrics.json")


class InputValidationError(ValueError):
    """Raised when an input value is out of bounds or not seen in training."""


def load_schema(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load the training schema (valid categories and numeric bounds)."""
    with open(metrics_path, encoding="utf-8") as f:
        return json.load(f)["schema"]


def validate_inputs(
    inputs: dict[str, Any], schema: dict[str, Any]
) -> dict[str, Any]:
    """Validate all 10 admission inputs; raise InputValidationError on bad input."""
    cleaned: dict[str, Any] = {}
    bounds = schema["bounds"]
    categories = schema["categories"]

    for col in schema["numeric_features"]:
        if col not in inputs or inputs[col] is None:
            raise InputValidationError(f"Missing required numeric field: {col}")
        try:
            val = float(inputs[col])
        except (TypeError, ValueError) as exc:
            raise InputValidationError(f"{col} must be a number.") from exc
        lo, hi = bounds[col]["min"], bounds[col]["max"]
        if val < lo or val > hi:
            raise InputValidationError(
                f"{col} must be between {lo} and {hi} (got {val})."
            )
        cleaned[col] = int(val) if col in ("age_at_admission", "came_from_ed", "prev_admissions") else val

    if cleaned["came_from_ed"] == 0 and cleaned["ed_hours"] > 0:
        raise InputValidationError(
            "ed_hours must be 0 when the patient did not come through the ED."
        )

    for col in schema["categorical_features"]:
        if col not in inputs or inputs[col] is None:
            raise InputValidationError(f"Missing required category field: {col}")
        val_str = str(inputs[col])
        allowed = categories[col]
        if val_str not in allowed:
            raise InputValidationError(
                f"Unrecognized category for {col}: '{val_str}'."
            )
        cleaned[col] = val_str

    return cleaned


def predict_admission(
    inputs: dict[str, Any],
    model: Any | None = None,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate inputs and return predicted mortality probability and exact row."""
    if schema is None:
        schema = load_schema()
    if model is None:
        model = joblib.load(MODEL_PATH)

    cleaned = validate_inputs(inputs, schema)
    ordered_cols = schema["numeric_features"] + schema["categorical_features"]
    row_df = pd.DataFrame([cleaned], columns=ordered_cols)
    prob = float(model.predict_proba(row_df)[0, 1])

    return {
        "probability": prob,
        "validated_inputs": cleaned,
    }
