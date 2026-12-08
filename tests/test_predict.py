"""Unit tests for input validation and single-admission prediction (Step 4)."""

import pytest

from src.predict import InputValidationError, load_schema, predict_admission


def _valid_sample() -> dict:
    schema = load_schema()
    return {
        "age_at_admission": 68,
        "came_from_ed": 1,
        "ed_hours": 4.5,
        "prev_admissions": 1,
        "gender": schema["categories"]["gender"][0],
        "admission_type": schema["categories"]["admission_type"][0],
        "admission_location": schema["categories"]["admission_location"][0],
        "insurance": schema["categories"]["insurance"][0],
        "marital_status": schema["categories"]["marital_status"][0],
        "language": schema["categories"]["language"][0],
    }


def test_valid_prediction_returns_probability():
    result = predict_admission(_valid_sample())
    assert 0.0 <= result["probability"] <= 1.0
    assert result["validated_inputs"]["age_at_admission"] == 68


def test_rejects_impossible_age_150():
    bad = _valid_sample()
    bad["age_at_admission"] = 150
    with pytest.raises(InputValidationError, match="age_at_admission"):
        predict_admission(bad)


def test_rejects_underage_or_negative_ed_hours():
    bad = _valid_sample()
    bad["ed_hours"] = -2.0
    with pytest.raises(InputValidationError, match="ed_hours"):
        predict_admission(bad)


def test_rejects_unknown_unseen_category():
    bad = _valid_sample()
    bad["insurance"] = "MadeUpInsurancePlan"
    with pytest.raises(InputValidationError, match="insurance"):
        predict_admission(bad)


def test_rejects_ed_hours_when_not_from_ed():
    bad = _valid_sample()
    bad["came_from_ed"] = 0
    bad["ed_hours"] = 3.0
    with pytest.raises(InputValidationError, match="ed_hours"):
        predict_admission(bad)
